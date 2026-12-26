"""Timeout-guarded differential compiler-bug and hang bisector across backends."""

from __future__ import annotations

import copy
import functools
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ._common import (
    BackendDiagnosis,
    BackendRun,
    RunStatus,
    _unwrap_term_and_schedule,
)
from .cast_safety import check_cast_safety

DEFAULT_BACKENDS: tuple[str, ...] = (
    "python_ref",
    "c_O0",
    "c_O3",
    "opencl_O0",
    "opencl_default",
)


def _copy_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in inputs.items():
        if hasattr(v, "copy"):
            out[k] = v.copy()
        else:
            out[k] = copy.deepcopy(v)
    return out


def _as_numpy_dict(
    raw: Mapping[str, Any], output_names: Sequence[str]
) -> dict[str, np.ndarray]:
    from loopty.backends.standalone import buffer_of

    out: dict[str, np.ndarray] = {}
    for name in output_names:
        if name in raw:
            out[name] = np.array(buffer_of(raw[name]), copy=True)
    return out


def _compare_outputs(
    got: Mapping[str, np.ndarray],
    ref: Mapping[str, np.ndarray],
    *,
    rtol: float,
    atol: float,
) -> tuple[
    bool,
    bool,
    float,
    float,
    str | None,
    tuple[int, ...] | None,
    Any,
    Any,
]:
    """Compare ``got`` against ``ref``.

    Returns ``(within_tol, is_numeric_drift, max_abs, max_rel, first_name,
    first_idx, got_val, ref_val)``.
    """
    max_abs = 0.0
    max_rel = 0.0
    first_name: str | None = None
    first_idx: tuple[int, ...] | None = None
    first_got: Any = None
    first_ref: Any = None
    within_tol = True
    drift_candidate = True

    for name in sorted(ref.keys()):
        if name not in got:
            return False, False, float("inf"), float("inf"), name, (), None, None
        a = np.asarray(got[name])
        b = np.asarray(ref[name])
        if a.shape != b.shape:
            return (
                False,
                False,
                float("inf"),
                float("inf"),
                name,
                (),
                a.shape,
                b.shape,
            )
        if a.size == 0:
            continue

        is_float = b.dtype.kind in "fc" or a.dtype.kind in "fc"
        if not is_float:
            mismatch = a != b
            if np.any(mismatch):
                within_tol = False
                drift_candidate = False
                idx = tuple(int(i) for i in np.argwhere(mismatch)[0])
                diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
                ma = float(np.max(diff))
                denom = np.maximum(np.abs(b.astype(np.float64)), 1.0)
                mr = float(np.max(diff / denom))
                max_abs = max(max_abs, ma)
                max_rel = max(max_rel, mr)
                if first_name is None:
                    first_name = name
                    first_idx = idx
                    first_got = a[idx].item()
                    first_ref = b[idx].item()
            continue

        af = a.astype(
            np.complex128 if np.iscomplexobj(a) or np.iscomplexobj(b) else np.float64
        )
        bf = b.astype(af.dtype)
        both_nan = np.isnan(af) & np.isnan(bf)
        same_inf = np.isinf(af) & np.isinf(bf) & (af == bf)
        nonfinite_bad = (~np.isfinite(af) | ~np.isfinite(bf)) & ~(both_nan | same_inf)
        abs_diff = np.where(both_nan | same_inf, 0.0, np.abs(af - bf))
        ref_mag = np.abs(bf)
        rel_diff = np.where(
            both_nan | same_inf,
            0.0,
            abs_diff / np.where(ref_mag > 0.0, ref_mag, 1.0),
        )
        bad = nonfinite_bad | (abs_diff > (atol + rtol * ref_mag))

        if np.any(nonfinite_bad):
            within_tol = False
            drift_candidate = False
            idx = tuple(int(i) for i in np.argwhere(nonfinite_bad)[0])
            max_abs = float("inf")
            max_rel = float("inf")
            if first_name is None:
                first_name = name
                first_idx = idx
                first_got = a[idx].item()
                first_ref = b[idx].item()
            continue

        cur_abs = float(np.max(abs_diff))
        cur_rel = float(np.max(rel_diff))
        max_abs = max(max_abs, cur_abs)
        max_rel = max(max_rel, cur_rel)

        if np.any(bad):
            within_tol = False
            idx = tuple(int(i) for i in np.argwhere(bad)[0])
            if first_name is None:
                first_name = name
                first_idx = idx
                first_got = a[idx].item()
                first_ref = b[idx].item()
            # Floating-point FMA/reassociation drift bound
            is_f32 = b.dtype in (np.dtype(np.float32), np.dtype(np.complex64))
            drift_r = max(1e-3 if is_f32 else 1e-6, rtol * 1e3)
            drift_a = max(1e-3 if is_f32 else 1e-6, atol * 1e3)
            exceeds_drift = np.any(abs_diff > (drift_a + drift_r * ref_mag))
            if exceeds_drift:
                drift_candidate = False

    return (
        within_tol,
        (not within_tol) and drift_candidate,
        max_abs,
        max_rel,
        first_name,
        first_idx,
        first_got,
        first_ref,
    )


def _backend_meta(name: str) -> tuple[str, str]:
    """Return ``(family, opt_level)`` for a backend matrix entry."""
    if name == "python_ref":
        return "python", "ref"
    if name.startswith("c_"):
        lvl = name[2:]
        return "c", ("O0" if lvl in ("O0", "opt0", "unopt") else "opt")
    if name.startswith("opencl_"):
        lvl = name[7:]
        return "opencl", ("O0" if lvl in ("O0", "opt_disable", "unopt") else "opt")
    if name.endswith("_O0"):
        return name[:-3], "O0"
    return name, "opt"


def _run_with_timeout(
    fn: Callable[[], Any], timeout_s: float
) -> tuple[bool, Any, BaseException | None]:
    """Run ``fn`` in a daemon thread enforcing ``timeout_s``."""
    result_box: list[Any] = []
    error_box: list[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(fn())
        except BaseException as exc:  # noqa: BLE001
            error_box.append(exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)
    if thread.is_alive():
        return False, None, None
    if error_box:
        return True, None, error_box[0]
    return True, result_box[0] if result_box else None, None


def _run_python_ref(
    sched: Any,
    term: Any,
    inputs: Mapping[str, Any],
    output_names: Sequence[str],
    timeout_s: float,
) -> tuple[RunStatus, dict[str, np.ndarray] | None, str, float]:
    t0 = time.perf_counter()

    def _exec() -> dict[str, np.ndarray]:
        from loopty.ir.interpret import interpret

        copied = _copy_inputs(inputs)
        with np.errstate(all="ignore"):
            interpret(term, copied)
        return _as_numpy_dict(copied, output_names)

    done, res, exc = _run_with_timeout(_exec, timeout_s)
    elapsed = time.perf_counter() - t0
    if not done:
        return "TIMEOUT", None, f"timed out after {timeout_s:g}s", elapsed
    if exc is not None:
        return "RUNTIME_ERROR", None, f"{type(exc).__name__}: {exc}", elapsed
    return "OK", res, "", elapsed


def _find_c_compiler() -> str | None:
    for env_var in ("LOOPTY_CC", "CC"):
        val = os.environ.get(env_var)
        if val:
            found = shutil.which(val)
            if found:
                return found
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _run_c_subprocess(
    sched: Any,
    inputs: Mapping[str, Any],
    *,
    opt_flag: str,
    timeout_s: float,
) -> tuple[RunStatus, dict[str, np.ndarray] | None, str, float]:
    """Compile and execute a standalone C harness in a timeout-guarded subprocess."""
    cc = _find_c_compiler()
    if cc is None:
        return "SKIPPED", None, "no C compiler (gcc/clang/cc) found", 0.0

    from loopty.backends import known_faults
    from loopty.backends.standalone import NotCovered, Stage, program_for

    t0 = time.perf_counter()
    try:
        stage = Stage.of(sched, "c")
        program = program_for(stage, [inputs])
    except NotCovered as exc:
        return "SKIPPED", None, f"standalone C skipped: {exc}", time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        return (
            "COMPILE_ERROR",
            None,
            f"C lowering failed: {type(exc).__name__}: {exc}",
            time.perf_counter() - t0,
        )

    flags = ["-std=c99", opt_flag, "-fwrapv"]
    with tempfile.TemporaryDirectory(prefix="loopty_diagnose_c_") as folder:
        source_path = Path(folder) / "kernel.c"
        bin_path = Path(folder) / "kernel"
        source_path.write_text(program.text(), encoding="utf-8")
        cmd = [cc, *flags, str(source_path), "-o", str(bin_path), "-lm"]
        try:
            made = known_faults.limited_run(cmd, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            cc_name = Path(cc).name
            return (
                "TIMEOUT",
                None,
                f"C compiler ({cc_name} {opt_flag}) timed out after {timeout_s:g}s",
                time.perf_counter() - t0,
            )
        if made.returncode != 0:
            err = (made.stderr or "").strip().splitlines()
            msg = err[0][:200] if err else f"exit code {made.returncode}"
            return "COMPILE_ERROR", None, msg, time.perf_counter() - t0

        rem = max(0.5, timeout_s - (time.perf_counter() - t0))
        try:
            ran = known_faults.limited_run([str(bin_path)], timeout=rem)
        except subprocess.TimeoutExpired:
            return (
                "TIMEOUT",
                None,
                f"C binary ({opt_flag}) timed out after {timeout_s:g}s",
                time.perf_counter() - t0,
            )
        if ran.returncode != 0:
            err = (ran.stderr or "").strip().splitlines()
            msg = err[0][:200] if err else f"exit code {ran.returncode}"
            return "RUNTIME_ERROR", None, msg, time.perf_counter() - t0

        numbers = [
            float.fromhex(tok) if "x" in tok or "n" in tok else int(tok)
            for tok in ran.stdout.split()
        ]
        raw_out = program.read(numbers)[0]
        outputs = stage.left(inputs, raw_out)
        return "OK", outputs, "", time.perf_counter() - t0


def _run_opencl_subprocess(
    sched: Any,
    inputs: Mapping[str, Any],
    *,
    build_flags: Sequence[str],
    timeout_s: float,
) -> tuple[RunStatus, dict[str, np.ndarray] | None, str, float]:
    """Compile and run an OpenCL kernel in an isolated timeout-guarded subprocess."""
    import importlib.util
    import json

    if importlib.util.find_spec("pyopencl") is None:
        return "SKIPPED", None, "pyopencl not installed", 0.0

    from loopty.backends import known_faults
    from loopty.backends.standalone import NotCovered, Stage, opencl_program

    devices, dev_state = known_faults.opencl_devices()
    if dev_state != "done" or not devices:
        return "SKIPPED", None, "no OpenCL device available", 0.0
    device = next((d for d in devices if d.has_doubles), devices[0])

    t0 = time.perf_counter()
    try:
        stage = Stage.of(sched, "opencl")
        program = opencl_program(stage, [inputs])
    except NotCovered as exc:
        return (
            "SKIPPED",
            None,
            f"standalone OpenCL skipped: {exc}",
            time.perf_counter() - t0,
        )
    except Exception as exc:  # noqa: BLE001
        return (
            "COMPILE_ERROR",
            None,
            f"OpenCL lowering failed: {type(exc).__name__}: {exc}",
            time.perf_counter() - t0,
        )

    with (
        tempfile.TemporaryDirectory(prefix="loopty_diagnose_cl_") as folder,
        tempfile.TemporaryFile("w+") as out_file,
    ):
        script = Path(folder) / "kernel_cl.py"
        script.write_text(program.text(), encoding="utf-8")
        cmd = [
            sys.executable,
            "-P",
            "-W",
            "ignore",
            str(script),
            str(device.platform),
            str(device.index),
            *build_flags,
        ]
        try:
            done = known_faults.limited_run(cmd, timeout=timeout_s, stdout=out_file)
        except subprocess.TimeoutExpired:
            opt_desc = " ".join(build_flags) or "default options"
            return (
                "TIMEOUT",
                None,
                f"OpenCL ({device.title}, {opt_desc}) timed out after {timeout_s:g}s",
                time.perf_counter() - t0,
            )
        out_file.seek(0)
        lines = out_file.read().splitlines()

    if done.returncode != 0:
        err = (done.stderr or "").strip().splitlines()
        msg = err[-1][:200] if err else f"exit code {done.returncode}"
        status: RunStatus = "COMPILE_ERROR" if done.returncode == 1 else "RUNTIME_ERROR"
        return status, None, msg, time.perf_counter() - t0

    prefix = "loopty "
    answers = [
        json.loads(line[len(prefix) :]) for line in lines if line.startswith(prefix)
    ]
    if len(answers) != len(program.calls):
        return (
            "RUNTIME_ERROR",
            None,
            "OpenCL driver exited without output",
            time.perf_counter() - t0,
        )

    call = program.calls[0]
    raw_out = {
        name: np.frombuffer(bytes.fromhex(hex_text), call[name].dtype)[
            : call[name].size
        ].reshape(call[name].shape)
        for name, hex_text in zip(program.outputs, answers[0], strict=True)
    }
    outputs = stage.left(inputs, raw_out)
    return "OK", outputs, "", time.perf_counter() - t0


def _workaround_for(family: str, *, is_hang: bool = False) -> str:
    if family == "opencl":
        return (
            'Pass `build_options=["-cl-opt-disable"]` (disables OpenCL backend '
            "optimizer passes such as SROA/InstCombine)."
        )
    if family == "c":
        if is_hang:
            return (
                'Compile with `opt_level=0` or `extra_flags=["-O1"]` to bypass '
                "the stalling C optimizer pass."
            )
        return (
            'Compile with `opt_level=1` (`extra_flags=["-O1"]`) or '
            "`opt_level=0` (`-O0`) as an immediate workaround, and bisect with "
            "`-fno-tree-vectorize` / `-fno-strict-aliasing`."
        )
    return (
        f"Disable optimization on backend `{family}` or switch to an unaffected target."
    )


def diagnose_backend_miscompile(
    sched: Any,
    inputs: Mapping[str, Any],
    *,
    backends: Sequence[str] | None = None,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    timeout_s: float = 30.0,
    expected: Mapping[str, np.ndarray] | None = None,
    runners: Mapping[str, Callable[[Any, Mapping[str, Any]], Mapping[str, np.ndarray]]]
    | None = None,
) -> BackendDiagnosis:
    """Differentially bisect compiler miscompiles and hangs across backends.

    Executes ``(python_ref, c_O0, c_O3, opencl_O0, opencl_default)`` by default,
    skipping unavailable backends cleanly and enforcing ``timeout_s`` per
    compile/run step so compiler hangs never deadlock.

    Parameters
    ----------
    sched:
        A Loopty :class:`~loopty.Schedule` or ``@kernel``.
    inputs:
        Mapping of kernel parameter names to NumPy arrays / scalars.
    backends:
        Explicit ordered sequence of backend names to probe; defaults to
        :data:`DEFAULT_BACKENDS`.
    rtol, atol:
        Relative and absolute comparison tolerances against ``python_ref``.
    timeout_s:
        Maximum wall-clock seconds per compile/run backend entry.
    expected:
        Optional ground-truth oracle mapping output array names to expected
        arrays; used to detect ``"MATH_OR_SPEC_BUG"`` when ``python_ref`` itself
        disagrees with the mathematical specification.
    runners:
        Optional mapping of ``backend_name -> callable(sched, copied_inputs) ->
        outputs_dict`` for testing or integrating custom backend harnesses.
    """
    from loopty.schedule import Schedule

    term, resolved_sched = _unwrap_term_and_schedule(sched)
    if resolved_sched is None:
        resolved_sched = Schedule(sched, target="c")

    # Determine output parameter names written by the kernel
    param_set = set(term.param_names)
    written = [
        name
        for name in dict.fromkeys(stmt.assignee.array for stmt in term.stmts)
        if name in param_set
    ]
    if not written and expected is not None:
        written = list(expected.keys())

    matrix = tuple(backends) if backends is not None else DEFAULT_BACKENDS
    custom = dict(runners or {})

    # 1. Always establish python_ref first
    raw_runs: dict[str, BackendRun] = {}
    ref_outputs: dict[str, np.ndarray] | None = None

    if "python_ref" in custom:
        t0 = time.perf_counter()
        done, res, exc = _run_with_timeout(
            lambda: _as_numpy_dict(
                custom["python_ref"](resolved_sched, _copy_inputs(inputs)), written
            ),
            timeout_s,
        )
        elapsed = time.perf_counter() - t0
        if not done:
            ref_status: RunStatus = "TIMEOUT"
            ref_detail = f"python_ref timed out after {timeout_s:g}s"
        elif exc is not None:
            ref_status = "RUNTIME_ERROR"
            ref_detail = f"{type(exc).__name__}: {exc}"
        else:
            ref_status = "OK"
            ref_outputs = res
            ref_detail = ""
    else:
        ref_status, ref_outputs, ref_detail, elapsed = _run_python_ref(
            resolved_sched, term, inputs, written, timeout_s
        )

    if ref_status != "OK" or ref_outputs is None:
        ref_run = BackendRun(
            backend="python_ref",
            family="python",
            opt_level="ref",
            status=ref_status,
            elapsed_s=elapsed,
            detail=ref_detail,
        )
        return BackendDiagnosis(
            classification="MATH_OR_SPEC_BUG",
            kernel_name=term.name,
            runs=(ref_run,),
            failing_backend="python_ref",
            summary=f"Python reference execution failed: {ref_detail}",
            workaround=(
                "Fix the kernel specification or input contract before comparing "
                "backends."
            ),
        )

    if expected is not None:
        exp_np = {k: np.asarray(v) for k, v in expected.items()}
        ok, _drift, ma, mr, fname, fidx, fgot, fref = _compare_outputs(
            ref_outputs, exp_np, rtol=rtol, atol=atol
        )
        if not ok:
            ref_run = BackendRun(
                backend="python_ref",
                family="python",
                opt_level="ref",
                status="DIVERGED",
                elapsed_s=elapsed,
                max_abs_err=ma,
                max_rel_err=mr,
                first_failing_output=fname,
                first_failing_index=fidx,
                got_value=fgot,
                ref_value=fref,
                detail="disagrees with expected oracle",
                outputs=ref_outputs,
            )
            return BackendDiagnosis(
                classification="MATH_OR_SPEC_BUG",
                kernel_name=term.name,
                runs=(ref_run,),
                failing_backend="python_ref",
                max_abs_err=ma,
                max_rel_err=mr,
                first_failing_output=fname,
                first_failing_index=fidx,
                summary=(
                    f"python_ref disagrees with expected oracle "
                    f"(max_abs={ma:.3e}, max_rel={mr:.3e})."
                ),
                workaround=(
                    "Fix the mathematical formula or domain bounds in the @kernel."
                ),
            )

    raw_runs["python_ref"] = BackendRun(
        backend="python_ref",
        family="python",
        opt_level="ref",
        status="OK",
        elapsed_s=elapsed,
        max_abs_err=0.0,
        max_rel_err=0.0,
        outputs=ref_outputs,
    )

    # 2. Run remaining backends in the differential matrix
    drift_flags: dict[str, bool] = {}

    for bname in matrix:
        if bname == "python_ref":
            continue
        family, opt_level = _backend_meta(bname)
        if bname in custom:
            t0 = time.perf_counter()
            fn = custom[bname]
            done, res, exc = _run_with_timeout(
                functools.partial(fn, resolved_sched, _copy_inputs(inputs)),
                timeout_s,
            )
            b_elapsed = time.perf_counter() - t0
            if not done:
                status: RunStatus = "TIMEOUT"
                b_out = None
                detail = f"{bname} timed out after {timeout_s:g}s"
            elif exc is not None:
                status = "RUNTIME_ERROR"
                b_out = None
                detail = f"{type(exc).__name__}: {exc}"
            elif res is None:
                status = "SKIPPED"
                b_out = None
                detail = "runner returned None (skipped)"
            else:
                status = "OK"
                b_out = _as_numpy_dict(res, written)
                detail = ""
        elif bname == "c_O0":
            status, b_out, detail, b_elapsed = _run_c_subprocess(
                resolved_sched, inputs, opt_flag="-O0", timeout_s=timeout_s
            )
        elif bname == "c_O3":
            status, b_out, detail, b_elapsed = _run_c_subprocess(
                resolved_sched, inputs, opt_flag="-O3", timeout_s=timeout_s
            )
        elif bname == "opencl_O0":
            status, b_out, detail, b_elapsed = _run_opencl_subprocess(
                resolved_sched,
                inputs,
                build_flags=["-cl-opt-disable"],
                timeout_s=timeout_s,
            )
        elif bname == "opencl_default":
            status, b_out, detail, b_elapsed = _run_opencl_subprocess(
                resolved_sched, inputs, build_flags=[], timeout_s=timeout_s
            )
        else:
            status = "SKIPPED"
            b_out = None
            detail = f"unknown backend {bname!r}"
            b_elapsed = 0.0

        if status == "OK" and b_out is not None:
            ok, is_drift, ma, mr, fname, fidx, fgot, fref = _compare_outputs(
                b_out, ref_outputs, rtol=rtol, atol=atol
            )
            drift_flags[bname] = is_drift
            raw_runs[bname] = BackendRun(
                backend=bname,
                family=family,
                opt_level=opt_level,
                status="OK" if ok else "DIVERGED",
                elapsed_s=b_elapsed,
                max_abs_err=ma,
                max_rel_err=mr,
                first_failing_output=None if ok else fname,
                first_failing_index=None if ok else fidx,
                got_value=None if ok else fgot,
                ref_value=None if ok else fref,
                detail="within tolerance"
                if ok
                else ("numeric drift" if is_drift else "diverged"),
                outputs=b_out,
            )
        else:
            drift_flags[bname] = False
            raw_runs[bname] = BackendRun(
                backend=bname,
                family=family,
                opt_level=opt_level,
                status=status,
                elapsed_s=b_elapsed,
                detail=detail,
            )

    ordered_runs = tuple(
        raw_runs[name]
        for name in dict.fromkeys(("python_ref", *matrix))
        if name in raw_runs
    )

    # 3. Group non-skipped non-python runs by backend family
    by_family: dict[str, list[BackendRun]] = {}
    for run in ordered_runs:
        if run.family == "python" or run.status == "SKIPPED":
            continue
        by_family.setdefault(run.family, []).append(run)

    # Priority 1: COMPILER_HANG — optimized timed out while unoptimized finished
    for family, fam_runs in by_family.items():
        opt_timeouts = [
            r for r in fam_runs if r.opt_level == "opt" and r.status == "TIMEOUT"
        ]
        unopt_ok = [
            r
            for r in fam_runs
            if r.opt_level == "O0" and r.status in ("OK", "DIVERGED")
        ]
        if opt_timeouts and unopt_ok:
            hung = opt_timeouts[0]
            fast = unopt_ok[0]
            return BackendDiagnosis(
                classification="COMPILER_HANG",
                kernel_name=term.name,
                runs=ordered_runs,
                failing_backend=hung.backend,
                summary=(
                    f"{hung.backend} timed out after {timeout_s:g}s while "
                    f"{fast.backend} completed in {fast.elapsed_s:.3f}s — "
                    "indicative of an optimizer pass hang."
                ),
                workaround=_workaround_for(family, is_hang=True),
            )

    # Priority 2: OPTIMIZER_MISCOMPILE — O0 matches while optimized diverges/fails
    for family, fam_runs in by_family.items():
        unopt_ok = [r for r in fam_runs if r.opt_level == "O0" and r.status == "OK"]
        opt_bad = [
            r
            for r in fam_runs
            if r.opt_level == "opt"
            and (
                (r.status == "DIVERGED" and not drift_flags.get(r.backend, False))
                or r.status in ("COMPILE_ERROR", "RUNTIME_ERROR")
            )
        ]
        if unopt_ok and opt_bad:
            bad = opt_bad[0]
            return BackendDiagnosis(
                classification="OPTIMIZER_MISCOMPILE",
                kernel_name=term.name,
                runs=ordered_runs,
                failing_backend=bad.backend,
                max_abs_err=bad.max_abs_err,
                max_rel_err=bad.max_rel_err,
                first_failing_output=bad.first_failing_output,
                first_failing_index=bad.first_failing_index,
                summary=(
                    f"{unopt_ok[0].backend} matches python_ref while {bad.backend} "
                    f"diverged ({bad.detail})."
                ),
                workaround=_workaround_for(family, is_hang=False),
            )

    # Priority 3: BACKEND_CODEGEN_BUG — both O0 and opt (or O0 alone) diverge/fail
    for family, fam_runs in by_family.items():
        severe_bad = [
            r
            for r in fam_runs
            if (r.status == "DIVERGED" and not drift_flags.get(r.backend, False))
            or r.status in ("COMPILE_ERROR", "RUNTIME_ERROR", "TIMEOUT")
        ]
        if severe_bad:
            bad = severe_bad[0]
            risky_casts = tuple(
                f
                for f in check_cast_safety(resolved_sched, include_safe=False)
                if f.status != "SAFE"
            )
            cast_note = (
                f" Found {len(risky_casts)} unsafe/unproven unsigned cast(s) that may "
                "explain undefined backend lowering."
                if risky_casts
                else ""
            )
            return BackendDiagnosis(
                classification="BACKEND_CODEGEN_BUG",
                kernel_name=term.name,
                runs=ordered_runs,
                failing_backend=bad.backend,
                max_abs_err=bad.max_abs_err,
                max_rel_err=bad.max_rel_err,
                first_failing_output=bad.first_failing_output,
                first_failing_index=bad.first_failing_index,
                summary=(
                    f"Backend `{family}` fails even without optimization "
                    f"({bad.backend}: {bad.status}, {bad.detail}) while python_ref "
                    f"succeeded.{cast_note}"
                ),
                workaround=(
                    "Inspect emitted target code with `emit_code(sched)` and audit "
                    "unsigned casts with `check_cast_safety(sched)`, or run on an "
                    "unaffected backend."
                ),
                cast_findings=risky_casts,
            )

    # Priority 4: NUMERIC_DRIFT — only small floating-point discrepancies remain
    drifted = [
        r
        for r in ordered_runs
        if r.status == "DIVERGED" and drift_flags.get(r.backend, False)
    ]
    if drifted:
        worst = max(drifted, key=lambda r: r.max_rel_err or 0.0)
        return BackendDiagnosis(
            classification="NUMERIC_DRIFT",
            kernel_name=term.name,
            runs=ordered_runs,
            failing_backend=worst.backend,
            max_abs_err=worst.max_abs_err,
            max_rel_err=worst.max_rel_err,
            first_failing_output=worst.first_failing_output,
            first_failing_index=worst.first_failing_index,
            summary=(
                f"{worst.backend} shows small finite floating-point drift "
                f"(max_abs={worst.max_abs_err:.3e}, max_rel={worst.max_rel_err:.3e}) "
                "consistent with FMA contraction or reassociation."
            ),
            workaround=(
                "Pass `-ffp-contract=off` / `MathPolicy.EXACT` for bit-reproducible "
                "IEEE-754 rounding, or relax `rtol`/`atol` if drift is acceptable."
            ),
        )

    return BackendDiagnosis(
        classification="ALL_MATCH",
        kernel_name=term.name,
        runs=ordered_runs,
        max_abs_err=max(
            (r.max_abs_err for r in ordered_runs if r.max_abs_err is not None),
            default=0.0,
        ),
        max_rel_err=max(
            (r.max_rel_err for r in ordered_runs if r.max_rel_err is not None),
            default=0.0,
        ),
        summary=(
            f"All {sum(1 for r in ordered_runs if r.status == 'OK')} executed "
            f"backend(s) match python_ref within rtol={rtol:g}, atol={atol:g}."
        ),
    )
