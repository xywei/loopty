"""Top-level migration verification orchestrator and legacy runner dispatch."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from loopty.migrate.types import (
    MigrationCertificate,
    MigrationDraft,
)

from .metrics import (
    _check_formal_obligations,
    _compare_outputs,
    _count_loc,
    _run_cost_gate,
    _RunnerFn,
    _source_loc,
)
from .runners import (
    _default_size_cases,
    _has_extreme_reduction,
    _make_inputs,
    _needs_positive_inputs,
    _prepare_callable_runner,
    _prepare_loopy_runner,
    _prepare_opencl_c_runner,
    _run_candidate_case,
    _try_compile_python_source,
    _try_get_opencl_queue,
    _try_prepare_julia_runner,
    _try_prepare_opencl_c_cpu_runner,
    _written_array_names,
)
from .symbolic import _check_symbolic_equivalence_loopy


def _resolve_candidate(candidate: Any) -> tuple[Any, Any, int, tuple[str, ...]]:
    from loopty.schedule import Schedule

    if isinstance(candidate, MigrationDraft):
        kern, sched = candidate.load()
        return kern, sched, _count_loc(candidate.full_source), candidate.warnings
    if isinstance(candidate, tuple) and len(candidate) == 2:
        kern, sched = candidate
        return kern, sched, _source_loc(kern.fn), ()
    if isinstance(candidate, Schedule):
        return candidate.source, candidate, _source_loc(candidate.source.fn), ()
    return candidate, None, _source_loc(candidate.fn), ()


def _detect_legacy_kind(legacy: Any, source_kind: str | None) -> tuple[str, int]:
    if isinstance(legacy, str):
        kind = source_kind
        if kind is None:
            if "__global__" in legacy:
                kind = "cuda"
            elif "__kernel" in legacy or "kernel void" in legacy:
                kind = "opencl"
            elif any(tok in legacy for tok in ("cdef ", "cpdef ", "cimport ")):
                kind = "cython"
            elif re.search(r"^\s*function\s+\w+!?\s*\(", legacy, re.M):
                kind = "julia"
            elif any(tok in legacy for tok in ("numba", "@njit", "@cuda.jit")):
                kind = "numba"
            elif "jax" in legacy or "jnp." in legacy:
                kind = "jax"
            elif "scipy" in legacy:
                kind = "scipy"
            elif "def " in legacy:
                kind = "numpy"
            else:
                kind = "opencl"
        comment = "//" if kind in ("opencl", "cuda") else "#"
        return kind, _count_loc(legacy, comment_prefix=comment)
    if callable(legacy) and not hasattr(legacy, "default_entrypoint"):
        return source_kind or "python", _source_loc(legacy)
    knl = getattr(legacy, "default_entrypoint", legacy)
    return source_kind or "loopy", _count_loc(str(knl))


def _resolve_legacy_runner(
    legacy: Any,
    *,
    kind: str,
    is_loopy_legacy: bool,
    kernel_name: str | None,
    resolved_name: str,
    reference: Callable[..., Any] | None,
    eff_queue: Any | None,
    warnings: list[str],
) -> _RunnerFn | None:
    if reference is not None:
        return _prepare_callable_runner(reference)
    if is_loopy_legacy:
        return _prepare_loopy_runner(legacy, kernel_name=kernel_name, queue=eff_queue)
    if isinstance(legacy, str) and kind == "opencl":
        if eff_queue is not None:
            return _prepare_opencl_c_runner(
                legacy, kernel_name=kernel_name, queue=eff_queue
            )
        runner = _try_prepare_opencl_c_cpu_runner(legacy, kernel_name=kernel_name)
        if runner is None:
            warnings.append(
                "PyOpenCL/OpenCL device unavailable; skipped live OpenCL C "
                "differential execution."
            )
        return runner
    if isinstance(legacy, str) and kind == "cuda":
        warnings.append(
            "Direct CUDA C execution unavailable on this host; pass "
            "reference=<callable> or legacy=<numpy_fn> for differential verification."
        )
        return None
    if isinstance(legacy, str) and kind == "julia":
        runner = _try_prepare_julia_runner(legacy, kernel_name=resolved_name)
        if runner is not None:
            return runner
        warnings.append(
            "Julia runtime not found on PATH; pass reference=<callable> for "
            "differential verification."
        )
        return None
    py_kinds = ("numpy", "scipy", "jax", "numba", "cython", "python")
    if isinstance(legacy, str) and kind in py_kinds:
        if (fn_ref := _try_compile_python_source(legacy, resolved_name)) is not None:
            return _prepare_callable_runner(fn_ref)
        warnings.append(
            f"Could not execute legacy {kind} source directly in this environment; "
            "pass reference=<callable> for differential verification."
        )
        return None
    return _prepare_callable_runner(legacy) if callable(legacy) else None


def verify_migration(
    legacy: Any,
    candidate: Any,
    *,
    source_kind: str | None = None,
    kernel_name: str | None = None,
    reference: Callable[..., Any] | None = None,
    test_sizes: Sequence[Mapping[str, int]] | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    queue: Any = None,
    device: str = "generic_gpu",
    benchmark: bool = False,
    seed: int = 0,
) -> MigrationCertificate:
    """Verify a migrated Loopty kernel/schedule against a legacy implementation."""
    from loopty.schedule import Schedule

    kern, sched, loopty_loc, draft_warnings = _resolve_candidate(candidate)
    kind, legacy_loc = _detect_legacy_kind(legacy, source_kind)
    resolved_name = kernel_name or getattr(kern, "__name__", kern.term.name)
    warnings = list(draft_warnings)

    obligations_summary = _check_formal_obligations(kern, sched)

    is_loopy_legacy = not isinstance(legacy, str) and (
        hasattr(legacy, "default_entrypoint") or hasattr(legacy, "instructions")
    )
    if is_loopy_legacy:
        try:
            sym_status, sym_detail = _check_symbolic_equivalence_loopy(
                legacy, kern, kernel_name=kernel_name
            )
        except Exception as exc:  # noqa: BLE001
            sym_status = "differential_only"
            sym_detail = (
                f"Symbolic equivalence check fell back to differential: "
                f"{type(exc).__name__}: {exc}"
            )
    else:
        sym_status = "differential_only"
        sym_detail = (
            f"Symbolic proof applies to Loopy IR; {kind} legacy source verified "
            "via formal obligations + differential testing."
        )

    written = _written_array_names(kern.term)
    differential_passed: bool | None = None
    cases_tested = 0
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    max_ulp_err: int | None = None
    failure_witness: str | None = None
    speedup: float | None = None

    need_cl = (isinstance(legacy, str) and kind == "opencl" and reference is None) or (
        sched is not None and sched.target == "opencl"
    )
    eff_queue = _try_get_opencl_queue(queue) if need_cl else queue
    legacy_runner = _resolve_legacy_runner(
        legacy,
        kind=kind,
        is_loopy_legacy=is_loopy_legacy,
        kernel_name=kernel_name,
        resolved_name=resolved_name,
        reference=reference,
        eff_queue=eff_queue,
        warnings=warnings,
    )

    if legacy_runner is not None and written:
        if sched is not None and sched.target == "opencl" and eff_queue is not None:
            exec_sched = sched
            cand_compiled = sched.compiled(eff_queue)
            cand_queue = eff_queue
        else:
            exec_sched = (
                sched
                if (sched is not None and sched.target == "c")
                else Schedule(kern, target="c")
            )
            cand_compiled, cand_queue = exec_sched.compiled(), None

        cases = (
            [dict(c) for c in test_sizes]
            if test_sizes is not None
            else _default_size_cases(
                kern.term.sizes, allow_zero=not _has_extreme_reduction(kern.term)
            )
        )
        rng = np.random.default_rng(seed)
        positive = _needs_positive_inputs(kern.term)

        overall_abs = overall_rel = 0.0
        overall_ulp = 0
        all_ok = True
        last_inputs: dict[str, Any] | None = None
        last_sizes: dict[str, int] | None = None

        def _run_cand(inp: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], float]:
            return _run_candidate_case(
                exec_sched,
                inp,
                written,
                compiled_runner=cand_compiled,
                queue=cand_queue,
            )

        for sizes in cases:
            inputs = _make_inputs(kern.term, sizes, rng, positive=positive)
            want_outs, _ = legacy_runner(inputs, sizes, written)
            got_outs, _ = _run_cand(inputs)
            cases_tested += 1
            ok, c_abs, c_rel, c_ulp, witness = _compare_outputs(
                got_outs, want_outs, sizes, rtol=rtol, atol=atol
            )
            overall_abs = max(overall_abs, c_abs) if math.isfinite(c_abs) else c_abs
            overall_rel = max(overall_rel, c_rel) if math.isfinite(c_rel) else c_rel
            overall_ulp = max(overall_ulp, c_ulp)
            if not ok:
                all_ok, failure_witness = False, witness
                break
            if all(v > 0 for v in sizes.values()):
                last_inputs, last_sizes = inputs, sizes

        differential_passed = all_ok
        max_abs_err, max_rel_err, max_ulp_err = overall_abs, overall_rel, overall_ulp

        if benchmark and all_ok and last_inputs is not None and last_sizes is not None:
            leg_times, cand_times = [], []
            for _ in range(5):
                _, lt = legacy_runner(last_inputs, last_sizes, written)
                _, ct = _run_cand(last_inputs)
                leg_times.append(lt)
                cand_times.append(ct)
            med_cand = float(np.median(cand_times))
            if med_cand > 0:
                speedup = float(np.median(leg_times)) / med_cand

    cost_report = _run_cost_gate(sched, device=device)
    passed = (
        obligations_summary["refuted"] == 0
        and sym_status != "failed"
        and (sym_status == "proved" or differential_passed is True)
        and (differential_passed is not False)
    )
    return MigrationCertificate(
        kernel_name=resolved_name,
        source_kind=kind,
        passed=passed,
        obligations_summary=obligations_summary,
        symbolic_equivalence=sym_status,
        symbolic_detail=sym_detail,
        differential_passed=differential_passed,
        cases_tested=cases_tested,
        max_abs_err=max_abs_err,
        max_rel_err=max_rel_err,
        max_ulp_err=max_ulp_err,
        failure_witness=failure_witness,
        cost_report=cost_report,
        legacy_loc=legacy_loc,
        loopty_loc=loopty_loc,
        speedup=speedup,
        warnings=tuple(warnings),
    )


