# SPDX-License-Identifier: MIT
"""Semantic-preservation differential testing, sentinel outputs, and ASan/UBSan.

Provides :func:`check_backends_agree` and supporting helpers for verifying that
every Loopty execution path (Python/NumPy specification, :func:`loopty.ir.interpret`,
``loopy`` C99, ``lir`` C99, ``optimize_lir()``, ``aot_native``, and optional
ASan/UBSan-instrumented C99 execution) produces identical results starting from
deterministic non-zero sentinel output buffers.

Example::

    import numpy as np
    from loopty import Arr, Dim, Fin, kernel
    from loopty.testing import check_backends_agree

    n = Dim("n")

    @kernel
    def scale(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
        for i in x.dom:
            y[i] = 2.0 * x[i]

    report = check_backends_agree(
        scale,
        {"x": np.array([-2.5, 0.0, 4.0]), "y": np.zeros(3)},
        ubsan=True,
    )
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "ALL_BACKENDS",
    "BackendAgreementReport",
    "BackendMismatchError",
    "SanitizerBatchCase",
    "SanitizerViolationError",
    "check_backends_agree",
    "check_mpi_sentinel_agreement",
    "make_sentinel_array",
    "probe_sanitizer_support",
    "run_c_batch_under_sanitizer",
    "run_c_under_sanitizer",
]

#: Default ordered execution backends compared by :func:`check_backends_agree`.
ALL_BACKENDS: tuple[str, ...] = (
    "python",
    "interpret",
    "loopy",
    "lir",
    "optimize_lir",
    "aot_native",
)

_BACKEND_ALIASES: dict[str, str] = {
    "py": "python",
    "python": "python",
    "numpy": "python",
    "interp": "interpret",
    "interpret": "interpret",
    "ir.interpret": "interpret",
    "c": "loopy",
    "loopy": "loopy",
    "compile": "loopy",
    "lir": "lir",
    "opt_lir": "optimize_lir",
    "optimize_lir": "optimize_lir",
    "aot": "aot_native",
    "aot_native": "aot_native",
}

_SIGNED_SENTINELS: tuple[int, ...] = (7, -13, 19, -23, 29, -31, 37, -41, 43, -47)
_UNSIGNED_SENTINELS: tuple[int, ...] = (7, 13, 19, 23, 29, 31, 37, 41, 43, 47)
_FLOAT_SENTINELS: tuple[float, ...] = (
    3.25,
    -7.5,
    11.125,
    -19.25,
    23.5,
    -29.75,
    31.125,
    -37.5,
)


class BackendMismatchError(AssertionError):
    """Raised when two Loopty backends disagree on an output array."""

    def __init__(
        self,
        *,
        kernel_name: str,
        reference_backend: str,
        failing_backend: str,
        output_name: str,
        index: tuple[int, ...],
        got: Any,
        expected: Any,
        max_abs_diff: float | None = None,
    ) -> None:
        self.kernel_name = kernel_name
        self.reference_backend = reference_backend
        self.failing_backend = failing_backend
        self.output_name = output_name
        self.index = index
        self.got = got
        self.expected = expected
        self.max_abs_diff = max_abs_diff
        idx_str = ", ".join(str(i) for i in index)
        diff_str = (
            f" (max_abs_diff={max_abs_diff:.3e})" if max_abs_diff is not None else ""
        )
        super().__init__(
            f"Backend mismatch in {kernel_name!r} for output {output_name!r}: "
            f"{failing_backend!r} != {reference_backend!r} at [{idx_str}]: "
            f"got {got!r}, expected {expected!r}{diff_str}"
        )


class SanitizerViolationError(AssertionError):
    """Raised when ASan/UBSan detects undefined behavior or memory corruption."""

    def __init__(
        self,
        *,
        label: str,
        flags: tuple[str, ...],
        returncode: int,
        stderr: str,
    ) -> None:
        self.label = label
        self.flags = flags
        self.returncode = returncode
        self.stderr = stderr
        snippet = stderr.strip()[:1200]
        super().__init__(
            f"Sanitizer failure in {label!r} (flags={' '.join(flags)}, "
            f"rc={returncode}):\n{snippet}"
        )


@dataclass(frozen=True)
class BackendAgreementReport:
    """Summary returned by :func:`check_backends_agree`."""

    kernel_name: str
    reference_backend: str
    backends_checked: tuple[str, ...]
    outputs: dict[str, np.ndarray]
    sentinel_outputs_used: tuple[str, ...]
    ubsan_backends_checked: tuple[str, ...] = ()
    ubsan_flags: tuple[str, ...] = ()
    ubsan_skipped_reason: str | None = None


@dataclass(frozen=True)
class SanitizerBatchCase:
    """One C99 kernel execution spec for :func:`run_c_batch_under_sanitizer`."""

    label: str
    c_source: str
    entry: str
    inputs: Mapping[str, Any]
    outputs: Mapping[str, np.ndarray]
    sizes: Mapping[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Deterministic Non-Zero Sentinel Buffers
# ---------------------------------------------------------------------------


def make_sentinel_array(
    shape: tuple[int, ...] | int,
    dtype: Any,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Allocate an array initialized with deterministic non-zero canary values.

    Never returns an all-zero buffer (for non-empty shapes), ensuring that
    uninitialized memory reads, clobbered ``+=`` accumulations, and corruption
    of untouched output elements are immediately visible.
    """
    dt = np.dtype(dtype)
    norm_shape = (shape,) if isinstance(shape, int) else tuple(int(s) for s in shape)
    size = int(np.prod(norm_shape, dtype=np.int64)) if norm_shape else 1
    if size == 0:
        return np.empty(norm_shape, dtype=dt)

    offset = int(seed) % 7
    if dt.kind == "b":
        # Start with True so even a 1-element bool array is non-zero.
        vals = [(i + offset) % 2 == 0 for i in range(size)]
        return np.array(vals, dtype=dt).reshape(norm_shape)
    if dt.kind == "i":
        info = np.iinfo(dt)
        pool = [v for v in _SIGNED_SENTINELS if info.min <= v <= info.max]
        vals = [pool[(i + offset) % len(pool)] for i in range(size)]
        return np.array(vals, dtype=dt).reshape(norm_shape)
    if dt.kind == "u":
        info = np.iinfo(dt)
        pool = [v for v in _UNSIGNED_SENTINELS if 0 < v <= info.max]
        vals = [pool[(i + offset) % len(pool)] for i in range(size)]
        return np.array(vals, dtype=dt).reshape(norm_shape)
    if dt.kind == "f":
        vals = [
            _FLOAT_SENTINELS[(i + offset) % len(_FLOAT_SENTINELS)] for i in range(size)
        ]
        return np.array(vals, dtype=dt).reshape(norm_shape)
    if dt.kind == "c":
        re_vals = [
            _FLOAT_SENTINELS[(i + offset) % len(_FLOAT_SENTINELS)] for i in range(size)
        ]
        im_vals = [
            _FLOAT_SENTINELS[(i + offset + 3) % len(_FLOAT_SENTINELS)]
            for i in range(size)
        ]
        return np.array(
            [complex(r, im) for r, im in zip(re_vals, im_vals, strict=True)],
            dtype=dt,
        ).reshape(norm_shape)
    raise TypeError(f"Unsupported dtype for sentinel array: {dt!r}")


# ---------------------------------------------------------------------------
# Compiler & Sanitizer Probing + Standalone ASan/UBSan C99 Runner
# ---------------------------------------------------------------------------


def _find_c_compiler(explicit: str | None = None) -> str | None:
    if explicit is not None:
        return shutil.which(explicit)
    for env_key in ("LOOPTY_CC", "CC"):
        val = os.environ.get(env_key)
        if val:
            found = shutil.which(val)
            if found:
                return found
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


@lru_cache(maxsize=8)
def probe_sanitizer_support(
    cc: str | None = None,
    *,
    include_asan: bool = True,
) -> tuple[str, tuple[str, ...]] | None:
    """Probe whether the host C compiler can build & run ASan/UBSan binaries.

    Returns ``(compiler_path, flags)`` or ``None`` if sanitizer runtimes are
    unavailable on this host.
    """
    compiler = _find_c_compiler(cc)
    if compiler is None:
        return None
    flag_sets: list[tuple[str, ...]] = []
    if include_asan:
        flag_sets.append(
            ("-fsanitize=undefined,address", "-fno-sanitize-recover=undefined")
        )
    flag_sets.append(("-fsanitize=undefined", "-fno-sanitize-recover=undefined"))

    probe_code = (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n"
        "int main(void) {\n"
        "  int32_t *p = (int32_t *)malloc(sizeof(int32_t));\n"
        "  if (!p) return 2;\n"
        "  p[0] = 42;\n"
        "  int r = (p[0] == 42) ? 0 : 1;\n"
        "  free(p);\n"
        "  return r;\n"
        "}\n"
    )
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

    with tempfile.TemporaryDirectory(prefix="loopty_san_probe_") as td:
        c_path = Path(td) / "probe.c"
        exe_path = Path(td) / "probe"
        c_path.write_text(probe_code, encoding="utf-8")
        for flags in flag_sets:
            try:
                build = subprocess.run(
                    [
                        compiler,
                        "-std=c99",
                        "-O1",
                        *flags,
                        str(c_path),
                        "-o",
                        str(exe_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=20,
                )
                if build.returncode != 0 or not exe_path.exists():
                    continue
                run = subprocess.run(
                    [str(exe_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                    env=env,
                    timeout=10,
                )
                if run.returncode == 0:
                    return compiler, flags
            except (OSError, subprocess.SubprocessError):
                continue
    return None


@dataclass(frozen=True)
class _ParsedCParam:
    name: str
    is_pointer: bool
    raw_type: str


def _parse_c_entry_params(c_source: str, entry: str) -> tuple[_ParsedCParam, ...]:
    """Parse the parameter list of ``void <entry>(...)`` in emitted C99 source."""
    pattern = re.compile(
        rf"(?m)^(?:static\s+)?void\s+{re.escape(entry)}\s*\(([^)]*)\)\s*(?:\{{|;|$)"
    )
    match = pattern.search(c_source)
    if match is None:
        raise ValueError(f"Could not find C99 entrypoint signature for {entry!r}")
    raw = match.group(1).strip()
    if not raw or raw == "void":
        return ()
    params: list[_ParsedCParam] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", tok)
        if m_name is None:
            raise ValueError(f"Could not parse C99 parameter {tok!r} in {entry!r}")
        pname = m_name.group(1)
        raw_type = tok[: m_name.start()].strip()
        params.append(
            _ParsedCParam(name=pname, is_pointer=("*" in raw_type), raw_type=raw_type)
        )
    return tuple(params)


def _c_scalar_literal(val: Any) -> str:
    if isinstance(val, bool | np.bool_):
        return "true" if bool(val) else "false"
    if isinstance(val, int | np.integer):
        iv = int(val)
        if iv == -(1 << 63):
            return "INT64_MIN"
        if isinstance(val, np.uint64) or iv > (1 << 63) - 1:
            return f"{iv}ULL"
        return f"{iv}LL"
    fv = float(val)
    if np.isnan(fv):
        return "NAN"
    if np.isinf(fv):
        return "INFINITY" if fv > 0 else "-INFINITY"
    return fv.hex()


def _emit_case_tu(
    case: SanitizerBatchCase,
    *,
    case_idx: int,
    td_path: Path,
) -> tuple[Path, str, list[tuple[str, Path, np.dtype[Any], tuple[int, ...]]]]:
    """Write one sanitized C99 translation unit and return its runner symbol."""
    params = _parse_c_entry_params(case.c_source, case.entry)
    runner_sym = f"loopty_san_run_{case_idx}"
    renamed_entry = f"loopty_san_entry_{case_idx}"

    # Rename the entrypoint (both forward declarations and definition) so
    # multiple cases with the same kernel name link cleanly in one batch binary.
    entry_re = re.compile(
        rf"(?m)^((?:static\s+)?void\s+){re.escape(case.entry)}(\s*\()"
    )
    tu_source = entry_re.sub(rf"static void {renamed_entry}\2", case.c_source)

    setup_lines: list[str] = []
    teardown_lines: list[str] = []
    call_args: list[str] = []
    expected_dumps: list[tuple[str, Path, np.dtype[Any], tuple[int, ...]]] = []

    merged_arrays: dict[str, np.ndarray] = {}
    for k, v in case.inputs.items():
        if isinstance(v, np.ndarray):
            merged_arrays[k] = np.ascontiguousarray(v)
    for k, v in case.outputs.items():
        merged_arrays[k] = np.ascontiguousarray(v)

    for p in params:
        if not p.is_pointer:
            if p.name in case.sizes:
                call_args.append(_c_scalar_literal(case.sizes[p.name]))
            elif p.name in case.inputs and not isinstance(
                case.inputs[p.name], np.ndarray
            ):
                call_args.append(_c_scalar_literal(case.inputs[p.name]))
            elif p.name.endswith("_re") and p.name[:-3] in case.inputs:
                call_args.append(_c_scalar_literal(complex(case.inputs[p.name[:-3]]).real))
            elif p.name.endswith("_im") and p.name[:-3] in case.inputs:
                call_args.append(_c_scalar_literal(complex(case.inputs[p.name[:-3]]).imag))
            else:
                raise KeyError(
                    f"Missing scalar/size value for C99 parameter {p.name!r} "
                    f"in {case.label!r}"
                )
            continue

        if p.name not in merged_arrays:
            raise KeyError(
                f"Missing array argument for C99 pointer {p.name!r} in {case.label!r}"
            )
        arr = merged_arrays[p.name]
        nbytes = int(arr.nbytes)
        in_bin = td_path / f"c{case_idx}_{p.name}_in.bin"
        if nbytes > 0:
            in_bin.write_bytes(arr.tobytes())
        # Allocate exact byte size so ASan detects even 1-byte OOB reads/writes.
        buf_var = f"buf_{p.name}"
        alloc_bytes = max(1, nbytes)
        setup_lines.append(f"  void *{buf_var} = malloc((size_t){alloc_bytes}ULL);")
        setup_lines.append(f"  if (!{buf_var}) abort();")
        if nbytes > 0:
            setup_lines.append(
                f'  {{ FILE *fp = fopen("{in_bin.as_posix()}", "rb"); '
                f"if (!fp || fread({buf_var}, 1, (size_t){nbytes}ULL, fp) "
                f"!= (size_t){nbytes}ULL) abort(); fclose(fp); }}"
            )
        # Cast void* to the exact declared C parameter type (minus restrict) so
        # C99/GCC14+ never rejects compatible typedefs (e.g. long vs long long,
        # loopty_fp16_bits, double _Complex) while ASan enforces exact byte size.
        cast_type = re.sub(r"\b(?:__restrict__|__restrict|restrict)\b", "", p.raw_type)
        cast_type = " ".join(cast_type.split())
        call_args.append(f"({cast_type}){buf_var}")

        if p.name in case.outputs:
            out_bin = td_path / f"c{case_idx}_{p.name}_out.bin"
            expected_dumps.append((p.name, out_bin, arr.dtype, arr.shape))
            if nbytes > 0:
                teardown_lines.append(
                    f'  {{ FILE *fp = fopen("{out_bin.as_posix()}", "wb"); '
                    f"if (!fp || fwrite({buf_var}, 1, (size_t){nbytes}ULL, fp) "
                    f"!= (size_t){nbytes}ULL) abort(); fclose(fp); }}"
                )
        teardown_lines.append(f"  free({buf_var});")

    tu_text = (
        "#include <math.h>\n"
        "#include <stdbool.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        f"{tu_source}\n"
        f"void {runner_sym}(void) {{\n"
        + "\n".join(setup_lines)
        + f"\n  {renamed_entry}({', '.join(call_args)});\n"
        + "\n".join(teardown_lines)
        + "\n}\n"
    )
    tu_path = td_path / f"case_{case_idx}.c"
    tu_path.write_text(tu_text, encoding="utf-8")
    return tu_path, runner_sym, expected_dumps


def run_c_batch_under_sanitizer(
    cases: Sequence[SanitizerBatchCase],
    *,
    include_asan: bool = True,
    cc: str | None = None,
    opt_level: int = 0,
    timeout: float = 60.0,
) -> tuple[list[dict[str, np.ndarray]], tuple[str, ...]]:
    """Compile and execute a batch of C99 kernels in one ASan/UBSan executable.

    Returns ``(outputs_per_case, sanitizer_flags)``. Raises
    :class:`SanitizerViolationError` on any sanitizer failure or compilation
    error, and :class:`RuntimeError` if no sanitizer-capable compiler exists.
    """
    if not cases:
        return [], ()
    # If multiple AOT wrapper TUs share global arena/manifest symbols, run each
    # AOT wrapper individually so link-time duplicate symbols cannot occur.
    if len(cases) > 1 and sum("loopty_arena_init(" in c.c_source for c in cases) > 1:
        merged_out: list[dict[str, np.ndarray]] = []
        last_flags: tuple[str, ...] = ()
        for single in cases:
            res_list, last_flags = run_c_batch_under_sanitizer(
                [single],
                include_asan=include_asan,
                cc=cc,
                opt_level=opt_level,
                timeout=timeout,
            )
            merged_out.extend(res_list)
        return merged_out, last_flags
    probed = probe_sanitizer_support(cc, include_asan=include_asan)
    if probed is None:
        raise RuntimeError(
            "No C99 compiler with working UBSan/ASan runtime found on host"
        )
    compiler, san_flags = probed

    with tempfile.TemporaryDirectory(prefix="loopty_san_batch_") as td:
        td_path = Path(td)
        tu_paths: list[Path] = []
        runner_syms: list[str] = []
        all_dumps: list[list[tuple[str, Path, np.dtype[Any], tuple[int, ...]]]] = []

        for idx, case in enumerate(cases):
            tu_path, rsym, dumps = _emit_case_tu(case, case_idx=idx, td_path=td_path)
            tu_paths.append(tu_path)
            runner_syms.append(rsym)
            all_dumps.append(dumps)

        decls = "\n".join(f"extern void {sym}(void);" for sym in runner_syms)
        calls = "\n".join(f"  {sym}();" for sym in runner_syms)
        main_path = td_path / "main.c"
        main_path.write_text(
            f"{decls}\nint main(void) {{\n{calls}\n  return 0;\n}}\n",
            encoding="utf-8",
        )
        exe_path = td_path / "san_driver"
        cmd = [
            compiler,
            "-std=c99",
            f"-O{int(opt_level)}",
            *san_flags,
            *(str(p) for p in tu_paths),
            str(main_path),
            "-o",
            str(exe_path),
            "-lm",
        ]
        build = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        if build.returncode != 0:
            labels = ", ".join(c.label for c in cases[:5])
            raise SanitizerViolationError(
                label=f"compile[{labels}]",
                flags=san_flags,
                returncode=build.returncode,
                stderr=build.stderr,
            )

        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=1"
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        run = subprocess.run(
            [str(exe_path)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=timeout,
        )
        if run.returncode != 0:
            labels = ", ".join(c.label for c in cases[:5])
            raise SanitizerViolationError(
                label=labels,
                flags=san_flags,
                returncode=run.returncode,
                stderr=run.stderr or run.stdout,
            )

        out_list: list[dict[str, np.ndarray]] = []
        for dumps in all_dumps:
            case_out: dict[str, np.ndarray] = {}
            for name, bin_path, dt, shape in dumps:
                n_elems = int(np.prod(shape, dtype=np.int64)) if shape else 1
                if n_elems == 0:
                    case_out[name] = np.empty(shape, dtype=dt)
                else:
                    raw = bin_path.read_bytes()
                    case_out[name] = np.frombuffer(raw, dtype=dt).copy().reshape(shape)
            out_list.append(case_out)
        return out_list, san_flags


def run_c_under_sanitizer(
    c_source: str,
    entry: str,
    inputs: Mapping[str, Any],
    outputs: Mapping[str, np.ndarray],
    *,
    sizes: Mapping[str, int] = (),  # type: ignore[assignment]
    label: str | None = None,
    include_asan: bool = True,
    cc: str | None = None,
    timeout: float = 30.0,
) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    """Compile and execute a single C99 kernel under ASan + UBSan."""
    case = SanitizerBatchCase(
        label=label or entry,
        c_source=c_source,
        entry=entry,
        inputs=inputs,
        outputs=outputs,
        sizes=dict(sizes) if sizes else {},
    )
    results, flags = run_c_batch_under_sanitizer(
        [case],
        include_asan=include_asan,
        cc=cc,
        timeout=timeout,
    )
    return results[0], flags


# ---------------------------------------------------------------------------
# Backend Comparison & Public Differential Oracle
# ---------------------------------------------------------------------------


def _normalize_backends(backends: Sequence[str] | None) -> tuple[str, ...]:
    if backends is None:
        return ALL_BACKENDS
    out: list[str] = []
    for raw in backends:
        key = _BACKEND_ALIASES.get(str(raw).strip().lower())
        if key is None:
            raise ValueError(
                f"Unknown backend {raw!r}; expected one of {ALL_BACKENDS}"
            )
        if key not in out:
            out.append(key)
    if not out:
        raise ValueError("backends must be non-empty")
    return tuple(out)


def _compare_outputs(
    *,
    kernel_name: str,
    ref_backend: str,
    ref_outputs: Mapping[str, np.ndarray],
    cand_backend: str,
    cand_outputs: Mapping[str, np.ndarray],
    rtol: float,
    atol: float,
    check_zero_sign: bool,
) -> None:
    for oname, want in ref_outputs.items():
        got = np.asarray(cand_outputs[oname])
        if got.shape != want.shape or got.dtype != want.dtype:
            raise BackendMismatchError(
                kernel_name=kernel_name,
                reference_backend=ref_backend,
                failing_backend=cand_backend,
                output_name=oname,
                index=(),
                got=f"shape={got.shape}, dtype={got.dtype}",
                expected=f"shape={want.shape}, dtype={want.dtype}",
            )
        if want.size == 0:
            continue
        if want.dtype.kind in ("f", "c"):
            close = np.isclose(got, want, rtol=rtol, atol=atol, equal_nan=True)
            if check_zero_sign and want.dtype.kind == "f":
                zero_both = (got == 0) & (want == 0)
                sign_ok = np.signbit(got) == np.signbit(want)
                close = close & (~zero_both | sign_ok)
            if not bool(np.all(close)):
                bad_idx = tuple(int(i) for i in np.argwhere(~close)[0])
                cmp_dt = np.complex128 if want.dtype.kind == "c" else np.float64
                abs_diff = np.abs(got.astype(cmp_dt) - want.astype(cmp_dt))
                finite = np.isfinite(abs_diff)
                max_diff = (
                    float(np.max(abs_diff[finite]))
                    if np.any(finite)
                    else float("inf")
                )
                raise BackendMismatchError(
                    kernel_name=kernel_name,
                    reference_backend=ref_backend,
                    failing_backend=cand_backend,
                    output_name=oname,
                    index=bad_idx,
                    got=got[bad_idx].item(),
                    expected=want[bad_idx].item(),
                    max_abs_diff=max_diff,
                )
        else:
            eq = got == want
            if not bool(np.all(eq)):
                bad_idx = tuple(int(i) for i in np.argwhere(~eq)[0])
                raise BackendMismatchError(
                    kernel_name=kernel_name,
                    reference_backend=ref_backend,
                    failing_backend=cand_backend,
                    output_name=oname,
                    index=bad_idx,
                    got=got[bad_idx].item(),
                    expected=want[bad_idx].item(),
                )


def _clone_args(
    inputs: Mapping[str, Any],
    initial_outputs: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in inputs.items():
        if k in initial_outputs:
            out[k] = initial_outputs[k].copy()
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v
    for k, v in initial_outputs.items():
        if k not in out:
            out[k] = v.copy()
    return out


def check_backends_agree(
    kernel_or_sched: Any,
    inputs: Mapping[str, Any],
    *,
    backends: Sequence[str] | None = None,
    sentinel_outputs: bool = True,
    ubsan: bool = False,
    include_asan: bool = True,
    rtol: float = 1e-6,
    atol: float = 1e-7,
    output_names: Sequence[str] | None = None,
    check_zero_sign: bool = False,
    cc: str | None = None,
) -> BackendAgreementReport:
    """Execute ``kernel_or_sched`` across multiple backends and assert agreement.

    Key invariants enforced by default:

    * **``sentinel_outputs=True``**: every output array that is all-zero (or
      all-False) is initialized with deterministic non-zero canary values via
      :func:`make_sentinel_array` (already non-zero caller buffers are kept
      verbatim so in-place ``+=`` tests can pass custom sentinels). Every
      backend starts from an identical copy of the sentinel-initialized buffers.
    * **``ubsan=True``**: compiles emitted C99 sources from the requested C
      backends with ``-fsanitize=undefined,address -fno-sanitize-recover=undefined``
      (falling back to ``-fsanitize=undefined`` when ASan runtime is absent, or
      skipping gracefully if no sanitizer runtime is installed) and verifies
      both zero sanitizer violations and bit/tolerance-exact output agreement.

    Raises:
        BackendMismatchError: If any backend disagrees with the reference.
        SanitizerViolationError: If ASan/UBSan reports UB or memory corruption.
    """
    from loopty.ir.contract import resolve_sizes
    from loopty.ir.interpret import interpret
    from loopty.ir.kernel import Kernel
    from loopty.schedule import Schedule

    if isinstance(kernel_or_sched, Kernel):
        knl: Any = kernel_or_sched
        sched = Schedule(kernel_or_sched)
    elif isinstance(kernel_or_sched, Schedule):
        sched = kernel_or_sched
        knl = getattr(sched, "_first_source", getattr(sched, "_source", None))
    else:
        sched = Schedule(kernel_or_sched)
        knl = getattr(sched, "_first_source", getattr(sched, "_source", None))

    term = sched.term
    kernel_name = term.name
    requested = _normalize_backends(backends)

    written_set = {stmt.assignee.array for stmt in term.stmts}
    if output_names is not None:
        out_names = tuple(output_names)
    else:
        out_names = tuple(
            pname for pname, _ptype in term.params if pname in written_set
        )
    if not out_names:
        raise ValueError(f"Kernel {kernel_name!r} has no identifiable output arrays")

    # Prepare deterministic initial output buffers (non-zero sentinels by default).
    initial_outputs: dict[str, np.ndarray] = {}
    sentinel_used: list[str] = []
    for idx, oname in enumerate(out_names):
        if oname not in inputs:
            raise KeyError(
                f"Output array {oname!r} for {kernel_name!r} must be provided in inputs"
            )
        raw_out = np.ascontiguousarray(inputs[oname])
        if sentinel_outputs and raw_out.size > 0 and not np.any(raw_out):
            initial_outputs[oname] = make_sentinel_array(
                raw_out.shape, raw_out.dtype, seed=idx
            )
            sentinel_used.append(oname)
        else:
            initial_outputs[oname] = raw_out.copy()
            if raw_out.size > 0 and np.any(raw_out):
                sentinel_used.append(oname)

    base_args = _clone_args(inputs, initial_outputs)
    resolved_sizes = resolve_sizes(dict(term.params), base_args)
    for sname in term.sizes:
        if sname in inputs and sname not in resolved_sizes:
            resolved_sizes[sname] = int(inputs[sname])

    results_by_backend: dict[str, dict[str, np.ndarray]] = {}
    c_sources_by_backend: dict[str, str] = {}

    for bname in requested:
        call_args = _clone_args(inputs, initial_outputs)
        if bname == "python":
            if knl is None or not callable(knl):
                continue
            knl(**call_args)
            results_by_backend[bname] = {k: call_args[k] for k in out_names}
        elif bname == "interpret":
            interpret(term, call_args)
            results_by_backend[bname] = {k: call_args[k] for k in out_names}
        elif bname == "loopy":
            compiled = sched.compile()
            compiled(**call_args)
            results_by_backend[bname] = {k: call_args[k] for k in out_names}
            if hasattr(compiled, "c_source"):
                c_sources_by_backend[bname] = compiled.c_source
        elif bname == "lir":
            compiled = sched.compile(backend="lir")
            compiled(**call_args)
            results_by_backend[bname] = {k: call_args[k] for k in out_names}
            if hasattr(compiled, "c_source"):
                c_sources_by_backend[bname] = compiled.c_source
        elif bname == "optimize_lir":
            compiled = sched.optimize_lir().compile()
            compiled(**call_args)
            results_by_backend[bname] = {k: call_args[k] for k in out_names}
            if hasattr(compiled, "c_source"):
                c_sources_by_backend[bname] = compiled.c_source
        elif bname == "aot_native":
            with tempfile.TemporaryDirectory(
                prefix=f"loopty_test_aot_{kernel_name}_"
            ) as td:
                artifact = sched.compile("aot_native", output_dir=Path(td))
                lib = artifact.load()
                lib[kernel_name](**call_args)
                results_by_backend[bname] = {k: call_args[k] for k in out_names}
                if artifact.source_path is not None and artifact.source_path.is_file():
                    with contextlib.suppress(OSError):
                        aot_src = artifact.source_path.read_text(encoding="utf-8")
                        if (
                            artifact.header_path is not None
                            and artifact.header_path.is_file()
                        ):
                            hdr_name = artifact.header_path.name
                            hdr_text = artifact.header_path.read_text(encoding="utf-8")
                            aot_src = aot_src.replace(
                                f'#include "{hdr_name}"', hdr_text, 1
                            )
                        c_sources_by_backend[bname] = aot_src

    if not results_by_backend:
        raise ValueError(
            f"No requested backend could execute {kernel_name!r}: {requested}"
        )

    checked_order = tuple(results_by_backend.keys())
    ref_backend = checked_order[0]
    ref_outputs = results_by_backend[ref_backend]

    for bname in checked_order[1:]:
        _compare_outputs(
            kernel_name=kernel_name,
            ref_backend=ref_backend,
            ref_outputs=ref_outputs,
            cand_backend=bname,
            cand_outputs=results_by_backend[bname],
            rtol=rtol,
            atol=atol,
            check_zero_sign=check_zero_sign,
        )

    ubsan_checked: list[str] = []
    ubsan_flags: tuple[str, ...] = ()
    ubsan_skipped: str | None = None

    if ubsan and c_sources_by_backend:
        probed = probe_sanitizer_support(cc, include_asan=include_asan)
        if probed is None:
            ubsan_skipped = "no working UBSan/ASan C99 compiler runtime on host"
        else:
            seen_hashes: set[str] = set()
            san_cases: list[SanitizerBatchCase] = []
            san_labels: list[str] = []
            for bname, c_src in c_sources_by_backend.items():
                # Skip the AOT arena/manifest wrapper when the underlying LIR
                # kernel C99 source is already queued for sanitizer execution.
                if bname == "aot_native" and (
                    "lir" in c_sources_by_backend
                    or "optimize_lir" in c_sources_by_backend
                ):
                    continue
                h = hashlib.sha256(c_src.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                # Ensure the entrypoint signature exists before queuing.
                try:
                    _parse_c_entry_params(c_src, kernel_name)
                except ValueError:
                    continue
                seen_hashes.add(h)
                san_cases.append(
                    SanitizerBatchCase(
                        label=f"{kernel_name}[{bname}+ubsan]",
                        c_source=c_src,
                        entry=kernel_name,
                        inputs={
                            k: v for k, v in inputs.items() if k not in initial_outputs
                        },
                        outputs={k: v.copy() for k, v in initial_outputs.items()},
                        sizes=resolved_sizes,
                    )
                )
                san_labels.append(f"{bname}+ubsan")

            if san_cases:
                san_outs, ubsan_flags = run_c_batch_under_sanitizer(
                    san_cases,
                    include_asan=include_asan,
                    cc=cc,
                )
                for lbl, out_map in zip(san_labels, san_outs, strict=True):
                    _compare_outputs(
                        kernel_name=kernel_name,
                        ref_backend=ref_backend,
                        ref_outputs=ref_outputs,
                        cand_backend=lbl,
                        cand_outputs=out_map,
                        rtol=rtol,
                        atol=atol,
                        check_zero_sign=check_zero_sign,
                    )
                    ubsan_checked.append(lbl)

    return BackendAgreementReport(
        kernel_name=kernel_name,
        reference_backend=ref_backend,
        backends_checked=checked_order,
        outputs=ref_outputs,
        sentinel_outputs_used=tuple(sentinel_used),
        ubsan_backends_checked=tuple(ubsan_checked),
        ubsan_flags=ubsan_flags,
        ubsan_skipped_reason=ubsan_skipped,
    )


def check_mpi_sentinel_agreement(
    kernel_or_sched: Any,
    inputs: Mapping[str, Any],
    outputs: Mapping[str, np.ndarray],
    *,
    comm_sizes: Sequence[int] = (1, 2, 3),
    axis: int = 0,
    distributed_inputs: Sequence[str] | None = None,
    distributed_outputs: Sequence[str] | None = None,
    reduce_op: str | None = None,
    halo: int | tuple[int, int] = (0, 0),
    periodic: bool = False,
    sentinel_outputs: bool = True,
    rtol: float = 1e-6,
    atol: float = 1e-7,
) -> dict[str, np.ndarray]:
    """Compare serial execution against multi-rank ``distribute_mpi`` loopback.

    Every output buffer starts from identical non-zero sentinel values so
    clobbered ``+=`` accumulations, uninitialized rank buffers, and untouched-
    element doubling under ``reduce_op`` are always caught.
    """
    from loopty.ir.kernel import Kernel
    from loopty.schedule import Schedule

    if isinstance(kernel_or_sched, Kernel):
        knl: Any = kernel_or_sched
        sched = Schedule(kernel_or_sched)
    else:
        sched = kernel_or_sched
        knl = getattr(sched, "_first_source", getattr(sched, "_source", None))

    kernel_name = sched.term.name
    init_outs: dict[str, np.ndarray] = {}
    for idx, (oname, arr) in enumerate(outputs.items()):
        raw = np.ascontiguousarray(arr)
        if sentinel_outputs and raw.size > 0 and not np.any(raw):
            init_outs[oname] = make_sentinel_array(raw.shape, raw.dtype, seed=idx)
        else:
            init_outs[oname] = raw.copy()

    # Serial reference run.
    serial_args = _clone_args(inputs, init_outs)
    if knl is not None and callable(knl):
        knl(**serial_args)
    else:
        sched.compile()(**serial_args)
    serial_outs = {k: serial_args[k] for k in init_outs}

    mpi_sched = sched.distribute_mpi(
        axis=axis,
        halo=halo,
        periodic=periodic,
        distributed_inputs=distributed_inputs,
        distributed_outputs=distributed_outputs,
        reduce_op=reduce_op,
    )

    for nr in comm_sizes:
        run_outs = {k: v.copy() for k, v in init_outs.items()}
        gathered, _stats = mpi_sched.run_global_loopback(
            int(nr),
            inputs=inputs,
            outputs=run_outs,
        )
        _compare_outputs(
            kernel_name=kernel_name,
            ref_backend="serial",
            ref_outputs=serial_outs,
            cand_backend=f"mpi_loopback(ranks={nr})",
            cand_outputs=gathered,
            rtol=rtol,
            atol=atol,
            check_zero_sign=False,
        )

    return serial_outs
