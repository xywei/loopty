"""Checked ``Schedule.precision(...)`` and ``Pipeline.precision(...)`` transforms.

Zero heavy top-level imports (preserves Loopty's lazy import boundary).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import is_dataclass, replace
from typing import Any, Literal

import numpy as np

from .higham import (
    _as_fraction,
    _fmt_frac,
    _make_exact_fact,
    check_precision_budget,
    dot_error_bound,
    dynamic_range_safe,
    gamma_n,
)
from .intervals import (
    PrecisionReport,
    StagePrecisionReport,
    _analyze_term_reductions,
    _interval_hull,
    _normalize_term_bounds,
    _propagate_term_bounds,
)
from .mixed import (
    MixedPrecisionSchedule,
    _compiled_param_dtype,
    _extract_param_rw,
    _is_floating_or_complex_param,
    _numpy_dtype_for_format,
    _resolve_accum_spec,
)
from .spec import (
    PRECISION_SPECS,
    PrecisionBudgetError,
    PrecisionPlan,
    PrecisionSpec,
    _check_pos_finite,
    _gamma_rms,
    _make_precision_budget_fact,
    get_precision_spec,
    recommend_precision,
)


def _resolve_array_specs(
    term: Any,
    spec: Any,
    accum: Any,
) -> tuple[dict[str, PrecisionSpec], PrecisionSpec, PrecisionSpec]:
    """Resolve uniform or per-array ``spec`` and ``accum`` into ``PrecisionSpec``s."""
    floating_names = [
        name
        for name, typ in (*term.params, *term.temporaries)
        if _is_floating_or_complex_param(typ)
    ]
    all_names = {name for name, _ in (*term.params, *term.temporaries)}

    if isinstance(spec, Mapping):
        default_raw = spec.get("*", spec.get("default"))
        explicit_specs: dict[str, PrecisionSpec] = {}
        for k, v in spec.items():
            if k in ("*", "default"):
                continue
            if k not in all_names:
                raise KeyError(
                    f"kernel {term.name!r} has no parameter or local array {k!r}; "
                    f"known names: {', '.join(sorted(all_names))}"
                )
            if k not in floating_names:
                raise TypeError(
                    f"cannot set floating precision for non-floating array/param "
                    f"{k!r} in {term.name!r}"
                )
            explicit_specs[k] = get_precision_spec(v)
        if default_raw is not None:
            fallback = get_precision_spec(default_raw)
        elif explicit_specs:
            # Default unmentioned floating arrays/locals to widest declared format
            fallback = max(
                explicit_specs.values(), key=lambda s: (s.storage_bits, s.mantissa_bits)
            )
        else:
            fallback = PRECISION_SPECS["fp32"]
        arr_specs = {
            name: explicit_specs.get(name, fallback) for name in floating_names
        }
        # Representative primary storage spec: narrowest input/storage format
        primary_spec = (
            min(arr_specs.values(), key=lambda s: (s.mantissa_bits, s.storage_bits))
            if arr_specs
            else fallback
        )
    else:
        primary_spec = get_precision_spec(spec)
        arr_specs = {name: primary_spec for name in floating_names}

    accum_spec = _resolve_accum_spec(primary_spec, accum)
    return arr_specs, primary_spec, accum_spec


def _verify_stage_precision(
    *,
    owner: str,
    term: Any,
    arr_specs: Mapping[str, PrecisionSpec],
    primary_spec: PrecisionSpec,
    accum_spec: PrecisionSpec,
    target: str,
    bounds: Any,
    tol: float | None,
    sizes: Mapping[str, int],
    reduction_len: int | None,
    cond_est: float,
    per_block_scale: bool,
    error_model: Literal["worst_case", "rms"],
) -> tuple[
    StagePrecisionReport,
    list[str],
    dict[str, tuple[float, float, float | None]],
]:
    """Discharge dynamic-range, accumulator-width, and Higham error-bound facts."""
    from lanky.ledger import Status

    _check_pos_finite(cond_est, "cond_est")
    if tol is not None:
        _check_pos_finite(tol, "tol")
    if error_model not in ("worst_case", "rms"):
        raise ValueError(
            f"unknown error_model {error_model!r}; expected 'worst_case' or 'rms'"
        )

    reads, _writes, _ptypes = _extract_param_rw(term)
    floating_names = list(arr_specs.keys())
    has_red, red_k = _analyze_term_reductions(
        term, sizes=sizes, reduction_len=reduction_len
    )
    init_bounds = _normalize_term_bounds(bounds, floating_names)
    prop_bounds = _propagate_term_bounds(
        term, init_bounds, sizes=sizes, reduction_len=reduction_len
    )

    facts: list[Any] = []
    violations: list[str] = []
    warnings_list: list[str] = []
    recs: list[str] = []

    # 1. Dynamic-range overflow / underflow verification per bounded floating array
    peak_dyn: float | None = None
    min_nz_overall: float | None = None
    for name in floating_names:
        iv = prop_bounds.get(name)
        if iv is None:
            continue
        lo, hi, min_nz = iv
        max_abs = max(abs(lo), abs(hi))
        peak_dyn = max_abs if peak_dyn is None else max(peak_dyn, max_abs)
        if min_nz is not None:
            min_nz_overall = (
                min_nz if min_nz_overall is None else min(min_nz_overall, min_nz)
            )
        fspec = arr_specs[name]
        if not math.isfinite(max_abs):
            fact = _make_exact_fact(
                kind="dynamic-range",
                owner=f"{owner}.{name}",
                detail=f"{fspec.name}:overflow-inf",
                statement=(
                    f"max|{name}| <= {_fmt_frac(fspec.exact_max_finite)} "
                    f"({fspec.name}.max_finite, computed max|{name}| = inf)"
                ),
                passed=False,
                provenance={
                    "trust_class": "decision-procedure",
                    "format": fspec.name,
                    "overflow": True,
                    "underflow": False,
                    "reason": f"interval overflow to infinity in {owner}.{name}",
                },
            )
            facts.append(fact)
            if not per_block_scale:
                violations.append(
                    f"dynamic-range overflow in {owner}.{name} for "
                    f"{fspec.storage_fmt}: computed bound is non-finite "
                    f"(max_finite={fspec.max_val:.1f})"
                )
                recs.append("promote_to_fp32")
            continue

        dr_fact = dynamic_range_safe(
            max_abs, min_nz, fspec, name=f"{owner}.{name}"
        )
        facts.append(dr_fact)
        if dr_fact.status is Status.REFUTED and not per_block_scale:
            reason = dr_fact.provenance.get("reason", dr_fact.statement)
            violations.append(
                f"dynamic-range check failed for {owner}.{name}: {reason}"
            )
            if fspec.exponent_bits <= 5:
                recs.append("per_block_scale=True")
            if fspec.storage_bits < 32:
                recs.append("promote_to_fp32")
            elif fspec.storage_fmt == "fp32":
                recs.append("promote_to_fp64")

    # 2. Reduction accumulator width verification
    u_acc_frac = accum_spec.exact_unit_roundoff
    eps_acc_frac = accum_spec.exact_machine_epsilon
    acc_diverged = has_red and (red_k * u_acc_frac >= 1)
    if has_red:
        k_eps_float = float(red_k * eps_acc_frac)
        acc_ok = not acc_diverged
        acc_reason = ""
        if acc_diverged:
            acc_reason = (
                f"reduction accumulator {accum_spec.storage_fmt} diverges over "
                f"K={red_k}: K * u_acc = {float(red_k * u_acc_frac):.3g} >= 1; "
                f"use accum='fp32'"
            )
            recs.append("accum='fp32'")
        elif tol is not None:
            acc_gamma = float(gamma_n(red_k, u_acc_frac))
            acc_err = cond_est * (
                _gamma_rms(red_k, accum_spec.unit_roundoff)
                if error_model == "rms"
                else acc_gamma
            )
            if acc_err > tol or (
                accum_spec.storage_bits < 32
                and error_model == "worst_case"
                and cond_est * k_eps_float > tol
            ):
                acc_ok = False
                suggest_acc = "fp32" if accum_spec.storage_bits < 32 else "fp64"
                acc_reason = (
                    f"reduction accumulator {accum_spec.storage_fmt} is too narrow "
                    f"for K={red_k} (K * eps_acc = {k_eps_float:.3e}, "
                    f"cond_est * gamma_K(u_acc) = {acc_err:.3e} > tol={tol:.3e}); "
                    f"use accum={suggest_acc!r}"
                )
                recs.append(f"accum='{suggest_acc}'")
        elif accum_spec.storage_bits < 32 and k_eps_float > 0.05:
            warnings_list.append(
                f"narrow {accum_spec.storage_fmt} accumulator over K={red_k} "
                f"(K * eps_acc = {k_eps_float:.3e}); recommend accum='fp32'"
            )
            recs.append("accum='fp32'")

        acc_fact = _make_exact_fact(
            kind="reduction-accum-width",
            owner=owner,
            detail=f"{accum_spec.storage_fmt}:K={red_k}:tol={tol}",
            statement=(
                f"reduction accumulator {accum_spec.storage_fmt} over K={red_k} "
                f"(K * eps_acc = {k_eps_float:.3e})"
                + (f" <= tol={tol:.3e}" if tol is not None else " is non-divergent")
            ),
            passed=acc_ok,
            provenance={
                "trust_class": "decision-procedure",
                "accum_fmt": accum_spec.storage_fmt,
                "reduction_len": red_k,
                "k_eps_acc": k_eps_float,
                "diverged": acc_diverged,
                "tol": tol,
                **({"reason": acc_reason} if acc_reason else {}),
            },
        )
        facts.append(acc_fact)
        if not acc_ok:
            violations.append(acc_reason)

    # 3. Certified Higham mixed-precision forward error bound vs tol
    input_specs = [arr_specs[n] for n in floating_names if n in reads] or list(
        arr_specs.values()
    )
    worst_in = (
        max(input_specs, key=lambda s: s.unit_roundoff)
        if input_specs
        else primary_spec
    )
    effective_spec = (
        replace(
            worst_in,
            name=(
                worst_in.name
                if worst_in.accum_fmt == accum_spec.storage_fmt
                else f"{worst_in.storage_fmt}_{accum_spec.storage_fmt}acc"
            ),
            accum_fmt=accum_spec.storage_fmt,
            accum_unit_roundoff=accum_spec.unit_roundoff,
            is_ieee=worst_in.is_ieee and accum_spec.is_ieee,
        )
    )
    if has_red:
        if acc_diverged:
            cert_err = math.inf
        elif error_model == "worst_case":
            cert_err = float(
                _as_fraction(cond_est, name="cond_est")
                * dot_error_bound(red_k, worst_in, accum_spec)
            )
        else:
            cert_err = effective_spec.error_bound(
                n=red_k, cond_est=cond_est, error_model="rms"
            )
    else:
        cert_err = float(cond_est * worst_in.unit_roundoff)

    if tol is not None and error_model == "worst_case" and has_red:
        budget_fact = check_precision_budget(
            tol,
            n=red_k,
            cond_est=cond_est,
            fmt_in=worst_in,
            fmt_acc=accum_spec,
            name=owner,
        )
        facts.append(budget_fact)
        if budget_fact.status is Status.REFUTED:
            rec = recommend_precision(
                tol, n=red_k, cond_est=cond_est, target=target, error_model=error_model
            )
            reason = budget_fact.provenance.get("reason", budget_fact.statement)
            violations.append(f"{reason}; recommended: {rec.name}")
            recs.append(f"use {rec.name}")
    else:
        budget_ok = (
            True
            if tol is None
            else (math.isfinite(cert_err) and cert_err <= tol)
        )
        budget_fact = _make_precision_budget_fact(
            owner=owner,
            spec=effective_spec,
            eps=tol,
            n=red_k,
            cond_est=cond_est,
            estimated_error=cert_err,
            per_box_scale=per_block_scale,
            target=target,
            passed=budget_ok,
            error_model=error_model,
            detail=f"precision:{effective_spec.name}:{target}:{error_model}",
        )
        facts.append(budget_fact)
        if not budget_ok:
            rec = recommend_precision(
                tol,  # type: ignore[arg-type]
                n=red_k,
                cond_est=cond_est,
                target=target,
                error_model=error_model,
            )
            violations.append(
                f"certified error bound {cert_err:.3e} exceeds tol={tol:.3e} "
                f"for {owner} ({effective_spec.name}, K={red_k}); "
                f"recommended: {rec.name}"
            )
            recs.append(f"use {rec.name}")

    # 4. Memory / bandwidth savings vs FP64 across floating arrays
    if arr_specs:
        avg_bpe = sum(s.bytes_per_elem for s in arr_specs.values()) / len(arr_specs)
    else:
        avg_bpe = primary_spec.bytes_per_elem
    mem_savings = 1.0 - (avg_bpe / 8.0)
    bw_ratio = 8.0 / avg_bpe if avg_bpe > 0 else 1.0

    unique_fmts = {s.storage_fmt for s in arr_specs.values()}
    storage_label = (
        next(iter(unique_fmts))
        if len(unique_fmts) == 1
        else ("mixed" if unique_fmts else primary_spec.storage_fmt)
    )
    passed = not violations
    stage_report = StagePrecisionReport(
        stage_name=owner,
        storage_fmt=storage_label,
        accum_fmt=accum_spec.storage_fmt,
        array_formats={k: v.storage_fmt for k, v in arr_specs.items()},
        reduction_length=red_k,
        has_reduction=has_red,
        peak_dynamic_range=peak_dyn,
        min_nonzero_abs=min_nz_overall,
        certified_error_bound=cert_err,
        tol=tol,
        cond_est=float(cond_est),
        error_model=error_model,
        passed=passed,
        per_block_scale=per_block_scale,
        memory_savings_vs_fp64=mem_savings,
        bandwidth_compression_ratio=bw_ratio,
        facts=tuple(facts),
        warnings=tuple(dict.fromkeys(warnings_list)),
        recommendations=tuple(dict.fromkeys(recs)),
    )
    return stage_report, violations, prop_bounds


def _select_auto_precision(
    *,
    owner: str,
    term: Any,
    target: str,
    bounds: Any,
    tol: float | None,
    accum: Any,
    sizes: Mapping[str, int],
    reduction_len: int | None,
    cond_est: float,
    per_block_scale: bool,
    error_model: Literal["worst_case", "rms"],
    allow_non_ieee: bool,
) -> tuple[PrecisionSpec, PrecisionSpec]:
    """Select the narrowest/fastest ``(storage, accum)`` passing all checks."""
    if tol is None:
        raise ValueError("precision='auto' requires an explicit tolerance tol=...")
    _check_pos_finite(tol, "tol")

    candidates: list[tuple[str, str]] = []
    if allow_non_ieee:
        candidates.extend([
            ("nvfp4_scaled", "fp32"),
            ("fp8_e4m3_scaled", "fp32"),
            ("bf16_fp32acc", "fp32"),
            ("tf32", "fp32"),
        ])
    candidates.extend([
        ("fp16_fp32acc", "fp32"),
        ("fp32", "fp32"),
        ("fp32", "fp64"),
        ("fp64", "fp64"),
    ])

    pinned_accum = get_precision_spec(accum) if accum is not None else None
    floating_names = [
        name
        for name, typ in (*term.params, *term.temporaries)
        if _is_floating_or_complex_param(typ)
    ]

    passing: list[tuple[PrecisionSpec, PrecisionSpec, float]] = []
    for s_name, a_name in candidates:
        s_spec = PRECISION_SPECS[s_name]
        a_spec = pinned_accum if pinned_accum is not None else PRECISION_SPECS[a_name]
        if a_spec.storage_bits < s_spec.storage_bits:
            continue
        arr_map = {n: s_spec for n in floating_names}
        st_rep, violations, _ = _verify_stage_precision(
            owner=owner,
            term=term,
            arr_specs=arr_map,
            primary_spec=s_spec,
            accum_spec=a_spec,
            target=target,
            bounds=bounds,
            tol=tol,
            sizes=sizes,
            reduction_len=reduction_len,
            cond_est=cond_est,
            per_block_scale=per_block_scale,
            error_model=error_model,
        )
        if not violations and st_rep.passed:
            passing.append((s_spec, a_spec, st_rep.certified_error_bound))

    if passing:
        # Prefer narrowest storage, then fastest target peak, then narrowest accum
        best_s, best_a, _ = min(
            passing,
            key=lambda item: (
                item[0].bytes_per_elem,
                -item[0].peak_multiplier(target),
                item[1].storage_bits,
            ),
        )
        return best_s, best_a

    # Fallback to fp64 so caller can raise PrecisionBudgetError or inspect report
    return PRECISION_SPECS["fp64"], (pinned_accum or PRECISION_SPECS["fp64"])


def _target_supports_native_fp16(target: str) -> bool:
    norm = target.strip().lower()
    return (
        norm == "opencl"
        or norm.startswith("opencl:")
        or norm == "cuda"
        or norm.startswith("cuda:")
    )


def transform_schedule_precision(
    schedule: Any,
    spec: Any = "fp32",
    *,
    accum: Any = None,
    bounds: Any = None,
    tol: float | None = None,
    reduction_len: int | None = None,
    cond_est: float = 1.0,
    per_block_scale: bool = False,
    strict: bool = True,
    error_model: Literal["worst_case", "rms"] = "worst_case",
    allow_non_ieee: bool = False,
) -> Any:
    """Checked ``Schedule.precision(...)`` transform with formal verification.

    Refines a ``Real`` / ``DType``-polymorphic or concrete ``Schedule`` into a
    checked precision-refined ``Schedule``, discharging dynamic-range,
    reduction-accumulator-width, and Higham error-bound obligations.
    """
    from loopty.schedule import Schedule
    from loopty.schedule.helpers import _replaying

    if not isinstance(schedule, Schedule):
        schedule = Schedule(schedule)

    source = schedule.source
    term = schedule.term
    target = schedule.target
    sizes = schedule.sizes
    owner = getattr(source, "__name__", getattr(source, "qualname", term.name))

    from loopty.verify.tolerance_claim import (
        bounds_of,
        check_tol,
        fitting_precision,
        has_claim,
        keep_within,
    )

    automatic = isinstance(spec, str) and spec.strip().lower() == "auto"
    stated = f"precision({getattr(spec, 'name', spec)!r})"
    check_tol(schedule, tol, f"{stated[:-1]}, tol={tol})")
    if bounds is None:
        bounds = bounds_of(schedule)
    if automatic and tol is None and has_claim(schedule):
        return fitting_precision(
            schedule,
            lambda each, width: transform_schedule_precision(
                schedule, each, accum=width if accum is None else accum,
                bounds=bounds, reduction_len=reduction_len, cond_est=cond_est,
                per_block_scale=per_block_scale, error_model=error_model,
            ),
        )
    if automatic:
        primary_spec, accum_spec = _select_auto_precision(
            owner=owner,
            term=term,
            target=target,
            bounds=bounds,
            tol=tol,
            accum=accum,
            sizes=sizes,
            reduction_len=reduction_len,
            cond_est=cond_est,
            per_block_scale=per_block_scale,
            error_model=error_model,
            allow_non_ieee=allow_non_ieee,
        )
        floating_names = [
            name
            for name, typ in (*term.params, *term.temporaries)
            if _is_floating_or_complex_param(typ)
        ]
        arr_specs = {name: primary_spec for name in floating_names}
    else:
        arr_specs, primary_spec, accum_spec = _resolve_array_specs(term, spec, accum)

    resolved_scale = bool(
        per_block_scale
        or primary_spec.is_block_scaled
        or (isinstance(spec, PrecisionPlan) and spec.per_box_scale)
    )
    stage_report, violations, _prop_bounds = _verify_stage_precision(
        owner=owner,
        term=term,
        arr_specs=arr_specs,
        primary_spec=primary_spec,
        accum_spec=accum_spec,
        target=target,
        bounds=bounds,
        tol=tol,
        sizes=sizes,
        reduction_len=reduction_len,
        cond_est=cond_est,
        per_block_scale=resolved_scale,
        error_model=error_model,
    )

    report = PrecisionReport(
        name=owner,
        target=target,
        stages=(stage_report,),
        tol=tol,
        passed=stage_report.passed,
        worst_error_bound=stage_report.certified_error_bound,
        peak_dynamic_range=stage_report.peak_dynamic_range,
        memory_savings_vs_fp64=stage_report.memory_savings_vs_fp64,
        bandwidth_compression_ratio=stage_report.bandwidth_compression_ratio,
        facts=stage_report.facts,
        warnings=stage_report.warnings,
        recommendations=stage_report.recommendations,
    )

    if violations and strict:
        primary_fact = stage_report.facts[-1] if stage_report.facts else None
        raise PrecisionBudgetError(
            "; ".join(violations),
            spec=primary_spec,
            estimated_error=stage_report.certified_error_bound,
            eps=tol,
            fact=primary_fact,
        )

    # Determine concrete compilation dtypes vs host-side quantization wrapper
    native_fp16 = _target_supports_native_fp16(target)
    compile_map: dict[str, type[np.generic]] = {}
    needs_runtime_quant = resolved_scale
    for name, fspec in arr_specs.items():
        sfmt = fspec.storage_fmt
        if sfmt == "fp64":
            compile_map[name] = np.float64
        elif sfmt == "fp32":
            compile_map[name] = np.float32
        elif sfmt == "fp16" and native_fp16:
            compile_map[name] = np.float16
        else:
            # Emulated narrow format on host C/Wasm (fp16/bf16/tf32/fp8/nvfp4):
            # compile compute/accum in accum_fmt and quantize storage at boundary.
            needs_runtime_quant = True
            compile_map[name] = _numpy_dtype_for_format(accum_spec.storage_fmt)

    compile_accum_dt: type[np.generic] | None = None
    if stage_report.has_reduction:
        acc_fmt = accum_spec.storage_fmt
        if acc_fmt == "fp64":
            compile_accum_dt = np.float64
        elif acc_fmt == "fp32":
            compile_accum_dt = np.float32
        elif acc_fmt == "fp16" and native_fp16:
            compile_accum_dt = np.float16
        else:
            compile_accum_dt = np.float32

    source = schedule._first_source  # the steps are taken again below
    if hasattr(source, "refine_precision"):
        unique_compile = set(compile_map.values())
        if len(unique_compile) == 1:
            refined_source = source.refine_precision(
                next(iter(unique_compile)), accum=compile_accum_dt
            )
        else:
            refined_source = source.refine_precision(
                compile_map, accum=compile_accum_dt
            )
    else:
        refined_source = source

    if refined_source is source:
        out = schedule._clone()
    else:
        out = Schedule(
            refined_source,
            target=schedule._raw_target,
            sizes=dict(schedule._sizes),
            _layouts=dict(schedule._layouts) if schedule._layouts else None,
        )
        out._made_at = schedule._made_at
        if schedule._steps:
            out = _replaying(out, schedule._steps, schedule._steps_at)
        if schedule._examples is not None:
            out = out.example(**schedule._examples)

    out._precision_report = report
    out._precision_facts = stage_report.facts
    given = _normalize_term_bounds(bounds, arr_specs)
    out._number_bounds = {
        **getattr(schedule, "_number_bounds", {}),
        **{name: given[name] for name, _ in term.params if name in given},
    }
    if "_derivation_facts" in schedule.__dict__:
        out._derivation_facts = schedule.__dict__["_derivation_facts"]
    if "_derivation_report" in schedule.__dict__:
        out._derivation_report = schedule.__dict__["_derivation_report"]
    out._c_bf16_lowering = None
    if target in ("c", "c-source") and not resolved_scale:
        from loopty.backends.c_isa_simd import detect_c_bf16_linear

        out._c_bf16_lowering = detect_c_bf16_linear(term, arr_specs, accum_spec)
    if needs_runtime_quant:
        mp_meta = MixedPrecisionSchedule(
            schedule=out,
            spec=replace(
                primary_spec,
                accum_fmt=accum_spec.storage_fmt,
                accum_unit_roundoff=accum_spec.unit_roundoff,
            ),
            storage_fmt=stage_report.storage_fmt,
            accum_fmt=accum_spec.storage_fmt,
            per_block_scale=resolved_scale,
            eps=tol,
            cond_est=float(cond_est),
            n=stage_report.reduction_length,
            estimated_error=stage_report.certified_error_bound,
            budget_ok=stage_report.passed,
            is_specialized=True,
            is_direct_compiled=False,
            complex_mode=False,
            fact=stage_report.facts[-1] if stage_report.facts else None,
            target=target,
            warnings=stage_report.warnings,
        )
        out._precision_runtime = (mp_meta, dict(arr_specs))
    else:
        out._precision_runtime = None
    return keep_within(out, schedule, stated) if strict else out


def schedule_precision_report(schedule: Any) -> PrecisionReport:
    """Return the :class:`PrecisionReport` for ``schedule`` (existing or inferred)."""
    existing = getattr(schedule, "_precision_report", None)
    if isinstance(existing, PrecisionReport):
        return existing

    from loopty.ir.term import Reduction

    term = schedule.term
    source = schedule.source
    owner = getattr(source, "__name__", getattr(source, "qualname", term.name))
    arr_specs: dict[str, PrecisionSpec] = {}
    for name, typ in (*term.params, *term.temporaries):
        if _is_floating_or_complex_param(typ):
            dt = _compiled_param_dtype(typ)
            arr_specs[name] = get_precision_spec(dt if dt is not None else np.float64)

    stored = getattr(schedule, "_storage_metas", ())
    for meta in stored:  # bfloat16 and int8 numbers are kept in an integer dtype
        arr_specs[meta.names[0]] = meta.spec

    primary_spec = (
        min(arr_specs.values(), key=lambda s: (s.mantissa_bits, s.storage_bits))
        if arr_specs
        else PRECISION_SPECS["fp64"]
    )
    # Inspect explicit Reduction.dtype if set on term
    explicit_acc: PrecisionSpec | None = None
    for stmt in term.stmts:
        stack: list[Any] = [stmt.expr]
        while stack:
            node = stack.pop()
            if isinstance(node, Reduction):
                if node.op == "sum" and node.dtype is not None:
                    explicit_acc = get_precision_spec(node.dtype)
                stack.append(node.body)
            elif isinstance(node, tuple | list):
                stack.extend(node)
            elif is_dataclass(node) or hasattr(node, "init_arg_names"):
                from loopty.ir.description import fast_init_args

                stack.extend(fast_init_args(node))
    accum_spec = explicit_acc or _resolve_accum_spec(primary_spec, None)
    stage_report, _violations, _ = _verify_stage_precision(
        owner=owner,
        term=term,
        arr_specs=arr_specs,
        primary_spec=primary_spec,
        accum_spec=accum_spec,
        target=schedule.target,
        bounds=None,
        tol=None,
        sizes=schedule.sizes,
        reduction_len=None,
        cond_est=1.0,
        per_block_scale=False,
        error_model="worst_case",
    )
    if stored:
        stage_report = replace(
            stage_report, facts=(*stage_report.facts, *(meta.fact for meta in stored))
        )
    return PrecisionReport(
        name=owner,
        target=schedule.target,
        stages=(stage_report,),
        tol=None,
        passed=stage_report.passed,
        worst_error_bound=stage_report.certified_error_bound,
        peak_dynamic_range=stage_report.peak_dynamic_range,
        memory_savings_vs_fp64=stage_report.memory_savings_vs_fp64,
        bandwidth_compression_ratio=stage_report.bandwidth_compression_ratio,
        facts=stage_report.facts,
        warnings=stage_report.warnings,
        recommendations=stage_report.recommendations,
    )


def _match_stage_precision_spec(
    stage_name: str, spec: Any
) -> Any:
    if not isinstance(spec, Mapping):
        return spec
    if stage_name in spec:
        return spec[stage_name]
    import fnmatch

    for pat, val in spec.items():
        if pat in ("*", "default"):
            continue
        if any(ch in pat for ch in "*?[") and fnmatch.fnmatchcase(stage_name, pat):
            return val
    if "*" in spec:
        return spec["*"]
    if "default" in spec:
        return spec["default"]
    return "fp32"


def transform_pipeline_precision(
    pipeline: Any,
    spec: Any = "fp32",
    *,
    accum: Any = None,
    bounds: Any = None,
    tol: float | None = None,
    reduction_len: int | None = None,
    cond_est: float = 1.0,
    sizes: Mapping[str, int] | None = None,
    per_block_scale: bool = False,
    strict: bool = True,
    error_model: Literal["worst_case", "rms"] = "worst_case",
    allow_non_ieee: bool = False,
) -> Any:
    """Checked ``Pipeline.precision(...)`` transform with stagewise bounds."""
    from loopty.pipeline.arena import (
        BufferSpec,
        LoopStage,
        Pipeline,
        Stage,
        _binding_target,
        _sizes_at,
    )
    from loopty.schedule import Schedule

    merged_sizes = {**getattr(pipeline, "size_hints", {}), **dict(sizes or {})}
    # Normalize pipeline-level buffer bounds
    all_bufs = (
        set(pipeline._buffer_dtypes)
        | set(pipeline._input_specs)
        | set(pipeline._output_specs)
        | set(pipeline._scratch_specs)
    )
    buf_bounds = _normalize_term_bounds(bounds, sorted(all_bufs))

    stage_reports: list[StagePrecisionReport] = []
    all_violations: list[str] = []
    stage_transforms: dict[int, Stage] = {}
    new_buf_dtypes: dict[str, Any] = {}

    for flat in pipeline._flat_stages:
        stage = flat.stage
        stage_name = stage.name or flat.term.name
        sched = (
            stage.schedule
            if isinstance(stage.schedule, Schedule)
            else Schedule(stage.schedule)
        )
        # Map pipeline buffer bounds -> stage parameter bounds
        stage_bounds: dict[str, tuple[float, float]] = {}
        stage_smap = pipeline._stage_size_maps.get(flat.index, {})
        stage_sizes = {**merged_sizes, **_sizes_at(stage_smap, merged_sizes)}

        for pname, _ptype in flat.term.params:
            target_buf, _off, lit = _binding_target(flat.resolved_args[pname])
            if (
                target_buf is None
                and lit is not None
                and isinstance(lit, int | float | np.number)
            ):
                v = float(lit)
                stage_bounds[pname] = (v, v)
            elif target_buf in buf_bounds:
                lo, hi, min_nz = buf_bounds[target_buf]
                if min_nz is not None:
                    stage_bounds[pname] = {  # type: ignore[assignment]
                        "lo": lo,
                        "hi": hi,
                        "min_nonzero_abs": min_nz,
                    }
                else:
                    stage_bounds[pname] = (lo, hi)

        stage_spec = _match_stage_precision_spec(stage_name, spec)
        sched_with_sizes = (
            Schedule(sched, sizes=stage_sizes)
            if stage_sizes and stage_sizes != sched.sizes
            else sched
        )
        try:
            new_sched = transform_schedule_precision(
                sched_with_sizes,
                stage_spec,
                accum=accum,
                bounds=stage_bounds or None,
                tol=tol,
                reduction_len=reduction_len,
                cond_est=cond_est,
                per_block_scale=per_block_scale,
                strict=False,
                error_model=error_model,
                allow_non_ieee=allow_non_ieee,
            )
        except Exception:
            raise

        st_rep = new_sched.precision_report().stages[0]
        st_rep = replace(st_rep, stage_name=stage_name)
        stage_reports.append(st_rep)
        if not st_rep.passed:
            for f in st_rep.facts:
                if getattr(getattr(f, "status", None), "name", None) == "REFUTED":
                    reason = f.provenance.get("reason", f.statement)
                    all_violations.append(f"stage {stage_name!r}: {reason}")

        # Propagate conservative output bounds back to pipeline buffer map
        prop = _propagate_term_bounds(
            flat.term,
            _normalize_term_bounds(stage_bounds, list(st_rep.array_formats)),
            sizes=stage_sizes,
            reduction_len=reduction_len,
        )
        for pname, ptype in flat.term.params:
            target_buf, _off, lit = _binding_target(flat.resolved_args[pname])
            if target_buf is None or lit is not None:
                continue
            if pname in prop:
                buf_bounds[target_buf] = _interval_hull(
                    buf_bounds.get(target_buf), prop[pname]
                ) or prop[pname]

        # Record compiled dtypes of the transformed stage's parameters
        for pname, ptype in new_sched.term.params:
            target_buf, _off, lit = _binding_target(flat.resolved_args[pname])
            if target_buf is None or lit is not None:
                continue
            dt = _compiled_param_dtype(ptype)
            if dt is not None:
                new_buf_dtypes[target_buf] = dt

        stage_transforms[id(stage)] = Stage(
            new_sched, args=dict(stage.args), name=stage.name
        )

    all_facts = tuple(f for st in stage_reports for f in st.facts)
    all_warnings = tuple(dict.fromkeys(w for st in stage_reports for w in st.warnings))
    all_recs = tuple(
        dict.fromkeys(r for st in stage_reports for r in st.recommendations)
    )
    passed = all(st.passed for st in stage_reports)
    worst_err = max((st.certified_error_bound for st in stage_reports), default=0.0)
    peaks = [
        st.peak_dynamic_range
        for st in stage_reports
        if st.peak_dynamic_range is not None
    ]
    peak_dyn = max(peaks) if peaks else None
    avg_mem = (
        sum(st.memory_savings_vs_fp64 for st in stage_reports) / len(stage_reports)
        if stage_reports
        else 0.0
    )
    avg_bw = 1.0 / (1.0 - avg_mem) if avg_mem < 1.0 else math.inf
    target = (
        getattr(pipeline._flat_stages[0].stage.schedule, "target", "c")
        if pipeline._flat_stages
        else "c"
    )
    report = PrecisionReport(
        name=pipeline.name,
        target=target,
        stages=tuple(stage_reports),
        tol=tol,
        passed=passed,
        worst_error_bound=worst_err,
        peak_dynamic_range=peak_dyn,
        memory_savings_vs_fp64=avg_mem,
        bandwidth_compression_ratio=avg_bw,
        facts=all_facts,
        warnings=all_warnings,
        recommendations=all_recs,
    )

    if not passed and strict:
        first_refuted = next(
            (
                f
                for f in all_facts
                if getattr(getattr(f, "status", None), "name", None) == "REFUTED"
            ),
            None,
        )
        raise PrecisionBudgetError(
            "; ".join(all_violations)
            or f"pipeline {pipeline.name!r} failed precision check",
            estimated_error=worst_err,
            eps=tol,
            fact=first_refuted,
        )

    def _rebuild_nodes(
        nodes: Sequence[Stage | LoopStage],
    ) -> list[Stage | LoopStage]:
        out_nodes: list[Stage | LoopStage] = []
        for node in nodes:
            if isinstance(node, LoopStage):
                out_nodes.append(
                    LoopStage(
                        node.var,
                        node.count,
                        _rebuild_nodes(node.stages),
                        name=node.name,
                    )
                )
            else:
                out_nodes.append(stage_transforms.get(id(node), node))
        return out_nodes

    def _retype_specs(spec_map: Mapping[str, BufferSpec]) -> dict[str, BufferSpec]:
        rebuilt: dict[str, BufferSpec] = {}
        for name, bspec in spec_map.items():
            new_dt = new_buf_dtypes.get(name, bspec.dtype)
            rebuilt[name] = replace(bspec, dtype=new_dt)
        return rebuilt

    new_pipe = Pipeline(
        pipeline.name,
        _rebuild_nodes(pipeline.stages),
        inputs=_retype_specs(pipeline._input_specs),
        outputs=_retype_specs(pipeline._output_specs),
        buffers=_retype_specs(pipeline._scratch_specs),
        alignment=pipeline.alignment,
        size_hints=merged_sizes or None,
    )
    new_pipe._precision_report = report
    return new_pipe


def pipeline_precision_report(pipeline: Any) -> PrecisionReport:
    """Return the :class:`PrecisionReport` for ``pipeline`` (existing or inferred)."""
    existing = getattr(pipeline, "_precision_report", None)
    if isinstance(existing, PrecisionReport):
        return existing

    from loopty.schedule import Schedule

    stage_reports: list[StagePrecisionReport] = []
    for flat in pipeline._flat_stages:
        stage = flat.stage
        stage_name = stage.name or flat.term.name
        sched = (
            stage.schedule
            if isinstance(stage.schedule, Schedule)
            else Schedule(stage.schedule)
        )
        st_rep = schedule_precision_report(sched).stages[0]
        stage_reports.append(replace(st_rep, stage_name=stage_name))

    all_facts = tuple(f for st in stage_reports for f in st.facts)
    all_warnings = tuple(dict.fromkeys(w for st in stage_reports for w in st.warnings))
    all_recs = tuple(
        dict.fromkeys(r for st in stage_reports for r in st.recommendations)
    )
    worst_err = max((st.certified_error_bound for st in stage_reports), default=0.0)
    peaks = [
        st.peak_dynamic_range
        for st in stage_reports
        if st.peak_dynamic_range is not None
    ]
    peak_dyn = max(peaks) if peaks else None
    avg_mem = (
        sum(st.memory_savings_vs_fp64 for st in stage_reports) / len(stage_reports)
        if stage_reports
        else 0.0
    )
    avg_bw = 1.0 / (1.0 - avg_mem) if avg_mem < 1.0 else math.inf
    target = (
        getattr(pipeline._flat_stages[0].stage.schedule, "target", "c")
        if pipeline._flat_stages
        else "c"
    )
    return PrecisionReport(
        name=pipeline.name,
        target=target,
        stages=tuple(stage_reports),
        tol=None,
        passed=all(st.passed for st in stage_reports),
        worst_error_bound=worst_err,
        peak_dynamic_range=peak_dyn,
        memory_savings_vs_fp64=avg_mem,
        bandwidth_compression_ratio=avg_bw,
        facts=all_facts,
        warnings=all_warnings,
        recommendations=all_recs,
    )
