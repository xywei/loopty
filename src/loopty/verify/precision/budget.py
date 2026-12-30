# SPDX-License-Identifier: MIT
"""End-to-end multi-stage precision-budget propagation for ``StageBundle`` & schedules.

Tracks each array's *effective* input/output rounding floor (``u_16``, ``u_32``,
``u_64``, etc.) across stage boundaries, amplified by declared condition factors
and wired to ``lanky`` certificates (``lanky.ErrorBudgetCert``,
``lanky.diagnose.CondBoundCert``, ``lanky.ledger.Fact``).

Prevents silent precision-floor violations where an upstream quantized array
(e.g. an ``fp16`` leaf density with ``u_16 ≈ 4.88e-4``) flows into downstream
``fp32`` stages whose local error looks smaller than ``target_tol`` (e.g.
``1e-5``).

Zero heavy top-level imports (preserves Loopty's lazy import boundary).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from .higham import (
    _as_fraction,
    _make_exact_fact,
    gamma_n,
)
from .intervals import (
    PrecisionReport,
    StagePrecisionReport,
    _analyze_term_reductions,
)
from .mixed import (
    _compiled_param_dtype,
    _extract_param_rw,
    _is_floating_or_complex_param,
    _resolve_accum_spec,
)
from .spec import (
    PRECISION_SPECS,
    PrecisionBudgetError,
    PrecisionSpec,
    _check_pos_finite,
    _fmt_num,
    _gamma_rms,
    _json_float,
    get_precision_spec,
    recommend_precision,
)

__all__ = [
    "ArrayPrecisionFloor",
    "PrecisionBudget",
    "PrecisionBudgetViolation",
    "propagate_precision_budget",
]


@dataclass(frozen=True)
class ArrayPrecisionFloor:
    """Effective rounding-error floor tracked for one logical array across stages."""

    name: str
    storage_fmt: str
    storage_unit_roundoff: float
    effective_floor: float
    origin_stage: str
    origin_array: str
    origin_fmt: str
    origin_unit_roundoff: float
    lineage: tuple[str, ...] = ()

    @property
    def floor_symbol(self) -> str:
        """Short human-readable unit-roundoff label (e.g. ``u_16``, ``u_32``)."""
        return _unit_symbol(self.origin_fmt)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "storage_fmt": self.storage_fmt,
            "storage_unit_roundoff": _json_float(self.storage_unit_roundoff),
            "effective_floor": _json_float(self.effective_floor),
            "origin_stage": self.origin_stage,
            "origin_array": self.origin_array,
            "origin_fmt": self.origin_fmt,
            "origin_unit_roundoff": _json_float(self.origin_unit_roundoff),
            "floor_symbol": self.floor_symbol,
            "lineage": list(self.lineage),
        }


@dataclass(frozen=True)
class PrecisionBudgetViolation:
    """Structured precision-budget violation naming array, stage, floor, and tol."""

    stage_name: str
    array_name: str
    origin_array: str
    origin_stage: str
    origin_fmt: str
    storage_fmt: str
    origin_unit_roundoff: float
    effective_floor: float
    target_tol: float
    cond_factor: float = 1.0
    cert_bound: float = 0.0
    lineage: tuple[str, ...] = ()
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "array_name": self.array_name,
            "origin_array": self.origin_array,
            "origin_stage": self.origin_stage,
            "origin_fmt": self.origin_fmt,
            "storage_fmt": self.storage_fmt,
            "origin_unit_roundoff": _json_float(self.origin_unit_roundoff),
            "effective_floor": _json_float(self.effective_floor),
            "target_tol": _json_float(self.target_tol),
            "cond_factor": _json_float(self.cond_factor),
            "cert_bound": _json_float(self.cert_bound),
            "lineage": list(self.lineage),
            "message": self.message,
        }


@dataclass(frozen=True)
class PrecisionBudget:
    """Declarative end-to-end precision budget for a :class:`StageBundle` or chain.

    Parameters
    ----------
    target_tol:
        Required end-to-end relative error tolerance (``> 0``). When ``None``,
        effective floors are still propagated and reported without refuting.
    input_formats:
        Optional format overrides keyed by logical buffer name, parameter name,
        ``"stage.param"``, or ``"*"`` (e.g. ``{"leaf_density": "fp16"}``).
    array_bindings:
        Optional mapping ``stage_name -> {param_name: logical_buffer_name}``
        linking stage parameters with different names across stage boundaries.
    flows:
        Optional explicit cross-stage dataflow edges ``("src.out", "dst.in")``
        or mapping ``{"dst.in": "src.out"}``. Same-named buffers already flow
        automatically in stage order.
    stage_order:
        Optional explicit execution order of stages (defaults to bundle order).
    cond_factors:
        Optional condition-number amplification per stage (or ``"*"`` default).
    certs:
        Optional ``lanky.ErrorBudgetCert``, ``lanky.diagnose.CondBoundCert``,
        or ``lanky.ledger.Fact`` attached globally or per stage
        (``Mapping[str, cert | Sequence[cert]]``).
    reduction_lengths:
        Optional per-stage reduction lengths ``K`` overriding static inference.
    sizes:
        Optional concrete symbolic dimension sizes used to infer reduction ``K``.
    error_model:
        ``"worst_case"`` (default, exact Higham ``gamma_K``) or ``"rms"``.
    strict:
        When ``True`` (default), exceeding ``target_tol`` raises
        :class:`PrecisionBudgetError`.
    """

    target_tol: float | None = None
    input_formats: Mapping[str, Any] = field(default_factory=dict)
    array_bindings: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    flows: Sequence[tuple[str, str]] | Mapping[str, str] = ()
    stage_order: tuple[str, ...] | None = None
    cond_factors: Mapping[str, float] = field(default_factory=dict)
    certs: Mapping[str, Any] | Sequence[Any] | Any = ()
    reduction_lengths: Mapping[str, int] = field(default_factory=dict)
    sizes: Mapping[str, int] = field(default_factory=dict)
    error_model: Literal["worst_case", "rms"] = "worst_case"
    strict: bool = True

    def __post_init__(self) -> None:
        if self.target_tol is not None:
            _check_pos_finite(float(self.target_tol), "target_tol")
            object.__setattr__(self, "target_tol", float(self.target_tol))
        if self.error_model not in ("worst_case", "rms"):
            raise ValueError(
                f"unknown error_model {self.error_model!r}; "
                "expected 'worst_case' or 'rms'"
            )
        for k, v in self.cond_factors.items():
            _check_pos_finite(float(v), f"cond_factors[{k!r}]")


def _unit_symbol(storage_fmt: str) -> str:
    norm = storage_fmt.strip().lower()
    if norm in ("fp16", "float16", "f16", "fp16_fp32acc"):
        return "u_16"
    if norm in ("bf16", "bfloat16", "bf16_fp32acc"):
        return "u_bf16"
    if norm in ("fp32", "float32", "f32"):
        return "u_32"
    if norm in ("fp64", "float64", "f64"):
        return "u_64"
    if norm.startswith("fp8"):
        return "u_8"
    if norm.startswith("nvfp4") or norm == "fp4":
        return "u_4"
    if norm == "tf32":
        return "u_tf32"
    return f"u_{norm}"


def _coerce_budget(
    budget: PrecisionBudget | float | None,
    *,
    target_tol: float | None = None,
    strict: bool | None = None,
) -> PrecisionBudget:
    if isinstance(budget, PrecisionBudget):
        out = budget
        if target_tol is not None:
            out = replace(out, target_tol=float(target_tol))
        if strict is not None:
            out = replace(out, strict=bool(strict))
        return out
    if isinstance(budget, int | float) and not isinstance(budget, bool):
        eff_tol = float(budget) if target_tol is None else float(target_tol)
        return PrecisionBudget(
            target_tol=eff_tol,
            strict=True if strict is None else bool(strict),
        )
    if budget is None:
        return PrecisionBudget(
            target_tol=float(target_tol) if target_tol is not None else None,
            strict=True if strict is None else bool(strict),
        )
    raise TypeError(
        f"precision_budget must be PrecisionBudget, float target_tol, or None; "
        f"got {type(budget).__name__}"
    )


def _normalize_cert_list(raw: Any) -> tuple[Any, ...]:
    if raw is None or raw == ():
        return ()
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
        return tuple(raw)
    return (raw,)


def _extract_stage_certs(
    certs: Any,
    stage_name: str,
    *,
    is_last: bool,
) -> tuple[Any, ...]:
    if certs is None or certs == ():
        return ()
    if isinstance(certs, Mapping):
        items: list[Any] = []
        if "*" in certs:
            items.extend(_normalize_cert_list(certs["*"]))
        if stage_name in certs:
            items.extend(_normalize_cert_list(certs[stage_name]))
        return tuple(items)
    # Unkeyed cert(s) apply once to the final output envelope.
    return _normalize_cert_list(certs) if is_last else ()


@dataclass(frozen=True)
class _ParsedCertEffect:
    cond_multiplier: float
    additive_bound: float
    lanky_certificates: tuple[Any, ...]
    facts: tuple[Any, ...]
    notes: tuple[str, ...]


def _parse_certs(
    stage_certs: Sequence[Any],
    *,
    stage_name: str,
    target_tol: float | None,
) -> _ParsedCertEffect:
    """Extract amplification, additive bounds, and ProofIR certs from ``lanky``."""
    cond_mult = 1.0
    add_bound = 0.0
    lanky_certs: list[Any] = []
    facts: list[Any] = []
    notes: list[str] = []

    for cert in stage_certs:
        cls_name = type(cert).__name__

        # 1. lanky.proof_ir.ErrorBudgetCert (and duck-typed equivalents)
        if cls_name == "ErrorBudgetCert" or (
            hasattr(cert, "bound") and hasattr(cert, "to_certificate")
        ):
            b_val = getattr(cert, "bound_float", None)
            if b_val is None:
                b_val = float(cert.bound)
            add_bound += float(b_val)
            model = getattr(cert, "model", "error_budget")
            notes.append(
                f"lanky.ErrorBudgetCert({model}, bound={_fmt_num(float(b_val))})"
            )
            try:
                p_cert = cert.to_certificate(tol=target_tol)
                lanky_certs.append(p_cert)
            except Exception:  # noqa: BLE001
                pass
            continue

        # 2. lanky.diagnose.CondBoundCert (interval-certified cancellation condition)
        if cls_name == "CondBoundCert" or (
            hasattr(cert, "max_cond_upper") and hasattr(cert, "cancellation_free")
        ):
            upper = getattr(cert, "max_cond_upper", None)
            if upper is None:
                cond_mult = math.inf
                notes.append("lanky.CondBoundCert(unbounded cancellation)")
            else:
                u_val = float(upper)
                if u_val > 1.0:
                    cond_mult *= u_val
                notes.append(f"lanky.CondBoundCert(max_cond={_fmt_num(u_val)})")
            inner_cert = getattr(cert, "certificate", None)
            if inner_cert is not None:
                lanky_certs.append(inner_cert)
            continue

        # 3. lanky.ledger.Fact
        if (
            cls_name == "Fact"
            and hasattr(cert, "status")
            and hasattr(cert, "provenance")
        ):
            facts.append(cert)
            prov = getattr(cert, "provenance", {}) or {}
            if "cond_est" in prov and prov["cond_est"] is not None:
                c_val = float(prov["cond_est"])
                if c_val > 1.0:
                    cond_mult *= c_val
            if "total_error_bound" in prov and prov["total_error_bound"] is not None:
                add_bound = max(add_bound, float(prov["total_error_bound"]))
            continue

        # 4. Generic duck-typed cert object
        for attr in (
            "cond_est",
            "condition_number",
            "amplification",
            "amplification_factor",
            "kappa",
        ):
            val = getattr(cert, attr, None)
            if val is not None and not isinstance(val, bool):
                fval = float(val)
                if fval > 0.0:
                    cond_mult *= max(1.0, fval)
                break
        for attr in (
            "bound_float",
            "bound",
            "error_bound",
            "additive_error",
            "error_floor",
        ):
            val = getattr(cert, attr, None)
            if val is not None and not isinstance(val, bool):
                add_bound += max(0.0, float(val))
                break
        inner_fact = getattr(cert, "fact", None)
        if inner_fact is not None:
            facts.append(inner_fact)

    return _ParsedCertEffect(
        cond_multiplier=cond_mult,
        additive_bound=add_bound,
        lanky_certificates=tuple(lanky_certs),
        facts=tuple(facts),
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class _StageIOInfo:
    name: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    param_specs: dict[str, PrecisionSpec]
    accum_spec: PrecisionSpec
    has_reduction: bool
    reduction_length: int
    existing_cond: float = 1.0
    target: str = "c"


def _spec_from_lir_dtype(lir_dtype: Any) -> PrecisionSpec | None:
    scalar = getattr(lir_dtype, "scalar", None)
    if scalar in ("f32", "complex64"):
        return PRECISION_SPECS["fp32"]
    if scalar in ("f64", "complex128"):
        return PRECISION_SPECS["fp64"]
    if scalar in ("f16", "fp16"):
        return PRECISION_SPECS["fp16_fp32acc"]
    if scalar in ("bf16",):
        return PRECISION_SPECS["bf16_fp32acc"]
    return None


def _spec_from_numpy_name(name: str) -> PrecisionSpec | None:
    norm = name.strip().lower()
    if norm in ("float16", "fp16", "f16", "half"):
        return PRECISION_SPECS["fp16_fp32acc"]
    if norm in ("bfloat16", "bf16"):
        return PRECISION_SPECS["bf16_fp32acc"]
    if norm in ("float32", "fp32", "f32", "float", "complex64", "c64"):
        return PRECISION_SPECS["fp32"]
    if norm in ("float64", "fp64", "f64", "double", "complex128", "c128"):
        return PRECISION_SPECS["fp64"]
    return None


def _extract_stage_io(
    stage_name: str,
    raw_obj: Any,
    *,
    prepared_entry: Any | None = None,
    sizes: Mapping[str, int] | None = None,
    reduction_len_override: int | None = None,
) -> _StageIOInfo:
    """Inspect a stage object (Schedule, Kernel, LIR, ForeignFunc, AOTExternalCFunc)."""
    size_map = dict(sizes or {})
    obj = (
        raw_obj.kernel
        if type(raw_obj).__name__ == "StageKernel" and hasattr(raw_obj, "kernel")
        else raw_obj
    )
    cls_name = type(obj).__name__

    # Case 1: Schedule (possibly precision-transformed!)
    if cls_name == "Schedule":
        term = getattr(obj, "_term", None) or getattr(obj, "term", None)
        target = str(getattr(obj, "target", "c"))
        merged_sizes = {**dict(getattr(obj, "_sizes", {}) or {}), **size_map}
        existing_rep = getattr(obj, "_precision_report", None)
        existing_stage = (
            existing_rep.stages[0]
            if isinstance(existing_rep, PrecisionReport) and existing_rep.stages
            else None
        )
        stored_metas = getattr(obj, "_storage_metas", ())

        if term is not None:
            reads_set, writes_set, _ = _extract_param_rw(term)
            param_specs: dict[str, PrecisionSpec] = {}
            for pname, ptyp in term.params:
                if _is_floating_or_complex_param(ptyp):
                    dt = _compiled_param_dtype(ptyp)
                    param_specs[pname] = get_precision_spec(
                        dt if dt is not None else "fp64"
                    )
            if existing_stage is not None:
                for pname, fmt in existing_stage.array_formats.items():
                    if pname in param_specs:
                        param_specs[pname] = get_precision_spec(fmt)
            for meta in stored_metas:
                if meta.names and meta.names[0] in param_specs:
                    param_specs[meta.names[0]] = meta.spec
            has_red, red_k = _analyze_term_reductions(
                term, sizes=merged_sizes, reduction_len=reduction_len_override
            )
            if (
                existing_stage is not None
                and reduction_len_override is None
                and not size_map
            ):
                has_red = has_red or existing_stage.has_reduction
                red_k = max(red_k, existing_stage.reduction_length)
            primary = (
                min(
                    param_specs.values(),
                    key=lambda s: (s.mantissa_bits, s.storage_bits),
                )
                if param_specs
                else PRECISION_SPECS["fp64"]
            )
            accum_spec = (
                get_precision_spec(existing_stage.accum_fmt)
                if existing_stage is not None
                else _resolve_accum_spec(primary, None)
            )
            reads = tuple(p for p in param_specs if p in reads_set)
            writes = tuple(p for p in param_specs if p in writes_set)
            return _StageIOInfo(
                name=stage_name,
                reads=reads,
                writes=writes,
                param_specs=param_specs,
                accum_spec=accum_spec,
                has_reduction=has_red,
                reduction_length=red_k if has_red else 1,
                existing_cond=existing_stage.cond_est if existing_stage else 1.0,
                target=target,
            )

    # Case 2: Kernel / DerivedKernel / TermKernel with .term
    if not getattr(obj, "non_polyhedral", False) and hasattr(obj, "term"):
        try:
            term = obj.term
        except Exception:  # noqa: BLE001
            term = None
        if term is not None and hasattr(term, "params") and hasattr(term, "stmts"):
            reads_set, writes_set, _ = _extract_param_rw(term)
            param_specs = {}
            for pname, ptyp in term.params:
                if _is_floating_or_complex_param(ptyp):
                    dt = _compiled_param_dtype(ptyp)
                    param_specs[pname] = get_precision_spec(
                        dt if dt is not None else "fp64"
                    )
            has_red, red_k = _analyze_term_reductions(
                term, sizes=size_map, reduction_len=reduction_len_override
            )
            primary = (
                min(
                    param_specs.values(),
                    key=lambda s: (s.mantissa_bits, s.storage_bits),
                )
                if param_specs
                else PRECISION_SPECS["fp64"]
            )
            return _StageIOInfo(
                name=stage_name,
                reads=tuple(p for p in param_specs if p in reads_set),
                writes=tuple(p for p in param_specs if p in writes_set),
                param_specs=param_specs,
                accum_spec=_resolve_accum_spec(primary, None),
                has_reduction=has_red,
                reduction_length=red_k if has_red else 1,
            )

    # Case 3: ForeignFunc
    foreign_spec = (
        getattr(prepared_entry, "foreign_spec", None)
        if prepared_entry is not None
        else None
    )
    if foreign_spec is None and cls_name == "ForeignFunc":
        foreign_spec = obj
    if foreign_spec is not None:
        param_specs = {}
        for p in getattr(foreign_spec, "params", ()):
            np_dt = getattr(p, "numpy_dtype", None)
            if isinstance(np_dt, str):
                sp = _spec_from_numpy_name(np_dt)
                if sp is not None:
                    param_specs[p.name] = sp
        reads_s = set(getattr(foreign_spec, "reads", ()))
        writes_s = set(getattr(foreign_spec, "writes", ()))
        reads = tuple(p for p in param_specs if p in reads_s or p not in writes_s)
        writes = tuple(p for p in param_specs if p in writes_s)
        primary = (
            min(param_specs.values(), key=lambda s: (s.mantissa_bits, s.storage_bits))
            if param_specs
            else PRECISION_SPECS["fp64"]
        )
        return _StageIOInfo(
            name=stage_name,
            reads=reads,
            writes=writes,
            param_specs=param_specs,
            accum_spec=_resolve_accum_spec(primary, None),
            has_reduction=False,
            reduction_length=reduction_len_override or 1,
        )

    # Case 4: AOTExternalCFunc
    ext_func = (
        getattr(prepared_entry, "ext_func", None)
        if prepared_entry is not None
        else None
    )
    if ext_func is None and cls_name == "AOTExternalCFunc":
        ext_func = obj
    if ext_func is not None:
        param_specs = {}
        reads_l: list[str] = []
        writes_l: list[str] = []
        for p in ext_func.to_param_specs():
            sp = _spec_from_numpy_name(p.numpy_dtype)
            if sp is not None:
                param_specs[p.name] = sp
                if p.readonly or not p.is_buffer:
                    reads_l.append(p.name)
                else:
                    writes_l.append(p.name)
        primary = (
            min(param_specs.values(), key=lambda s: (s.mantissa_bits, s.storage_bits))
            if param_specs
            else PRECISION_SPECS["fp64"]
        )
        return _StageIOInfo(
            name=stage_name,
            reads=tuple(reads_l),
            writes=tuple(writes_l),
            param_specs=param_specs,
            accum_spec=_resolve_accum_spec(primary, None),
            has_reduction=False,
            reduction_length=reduction_len_override or 1,
        )

    # Case 5: LIRKernel / LIRSchedule / prepared LIR entry
    lir_knl = (
        getattr(prepared_entry, "lir_kernel", None)
        if prepared_entry is not None
        else None
    )
    if lir_knl is None:
        if cls_name == "LIRKernel":
            lir_knl = obj
        elif cls_name == "LIRSchedule":
            lir_knl = getattr(obj, "kernel", None)
    if lir_knl is not None:
        param_specs = {}
        reads_l = []
        writes_l = []
        written_names = (
            set(getattr(prepared_entry, "written_names", ()))
            if prepared_entry is not None
            else set()
        )
        for p in lir_knl.params:
            sp = _spec_from_lir_dtype(p.dtype)
            if sp is not None:
                param_specs[p.name] = sp
                is_write = (p.is_buffer and not p.readonly) or (p.name in written_names)
                if is_write:
                    writes_l.append(p.name)
                if p.readonly or not p.is_buffer or not is_write:
                    reads_l.append(p.name)
        primary = (
            min(param_specs.values(), key=lambda s: (s.mantissa_bits, s.storage_bits))
            if param_specs
            else PRECISION_SPECS["fp64"]
        )
        return _StageIOInfo(
            name=stage_name,
            reads=tuple(reads_l),
            writes=tuple(writes_l),
            param_specs=param_specs,
            accum_spec=_resolve_accum_spec(primary, None),
            has_reduction=bool(reduction_len_override and reduction_len_override > 1),
            reduction_length=reduction_len_override or 1,
        )

    return _StageIOInfo(
        name=stage_name,
        reads=(),
        writes=(),
        param_specs={},
        accum_spec=PRECISION_SPECS["fp64"],
        has_reduction=False,
        reduction_length=1,
    )


def _normalize_flows(
    flows: Sequence[tuple[str, str]] | Mapping[str, str],
) -> dict[tuple[str, str], tuple[str, str]]:
    """Return ``(dst_stage, dst_param) -> (src_stage, src_param)``."""
    out: dict[tuple[str, str], tuple[str, str]] = {}

    def _split_ref(ref: str) -> tuple[str, str]:
        if "." not in ref:
            raise ValueError(
                f"flow endpoint {ref!r} must be qualified as 'stage.param'"
            )
        st, prm = ref.split(".", 1)
        return st.strip(), prm.strip()

    if isinstance(flows, Mapping):
        for dst, src in flows.items():
            out[_split_ref(dst)] = _split_ref(src)
    else:
        for src, dst in flows:
            out[_split_ref(dst)] = _split_ref(src)
    return out


def _resolve_input_override(
    input_formats: Mapping[str, Any],
    *,
    stage_name: str,
    param_name: str,
    logical_buf: str,
) -> PrecisionSpec | None:
    for key in (
        f"{stage_name}.{param_name}",
        logical_buf,
        param_name,
        "*",
        "default",
    ):
        if key in input_formats:
            return get_precision_spec(input_formats[key])
    return None


def propagate_precision_budget(
    stages: Any,
    budget: PrecisionBudget | float | None = None,
    *,
    target_tol: float | None = None,
    strict: bool | None = None,
    name: str | None = None,
    prepared_entries: Sequence[Any] | None = None,
) -> PrecisionReport:
    """Propagate effective array rounding floors across stages and check budget.

    Accepts a :class:`~loopty.backends.stage_bundle.StageBundle`, a
    ``Mapping[str, stage]``, or a ``Sequence[stage]`` of ``Schedule`` /
    ``Kernel`` / ``LIRSchedule`` / ``LIRKernel`` / ``ForeignFunc`` stages.

    Returns a composed :class:`PrecisionReport` whose ``array_floors`` maps
    every logical array (and qualified ``stage.param``) to its
    :class:`ArrayPrecisionFloor`. Raises :class:`PrecisionBudgetError` when
    ``budget.strict`` is ``True`` and any stage or propagated array floor
    exceeds ``target_tol``.
    """
    eff_budget = _coerce_budget(budget, target_tol=target_tol, strict=strict)
    tol = eff_budget.target_tol

    # Collect ordered (stage_name, raw_obj, prepared_entry) triples.
    stage_records: list[tuple[str, Any, Any | None]] = []
    bundle_name = name or "precision_budget"

    if type(stages).__name__ == "StageBundle":
        bundle_name = name or stages.name
        prep = (
            tuple(prepared_entries)
            if prepared_entries is not None
            else stages._prepare()
        )
        raw_by_name: dict[str, Any] = {}
        raw_items: Sequence[tuple[str | None, Any]] = getattr(
            stages, "_raw_items", ()
        )
        for idx, (explicit_nm, item) in enumerate(raw_items):
            if idx < len(prep):
                raw_by_name[prep[idx].export_name] = item
            if explicit_nm is not None:
                raw_by_name[explicit_nm] = item
        for entry in prep:
            raw_obj = raw_by_name.get(
                entry.export_name,
                entry.foreign_spec or entry.ext_func or entry.lir_kernel,
            )
            stage_records.append((entry.export_name, raw_obj, entry))
    elif isinstance(stages, Mapping):
        for k, v in stages.items():
            stage_records.append((str(k), v, None))
    elif isinstance(stages, Sequence) and not isinstance(stages, str | bytes):
        stage_seq: Sequence[Any] = stages
        for idx, item in enumerate(stage_seq):
            inferred = (
                getattr(item, "__name__", None)
                or getattr(getattr(item, "_term", None), "name", None)
                or getattr(getattr(item, "kernel", None), "name", None)
                or getattr(item, "name", None)
                or f"stage_{idx}"
            )
            stage_records.append((str(inferred), item, None))
    else:
        inferred = (
            getattr(stages, "__name__", None)
            or getattr(getattr(stages, "_term", None), "name", None)
            or getattr(stages, "name", None)
            or "stage_0"
        )
        stage_records.append((str(inferred), stages, None))

    if eff_budget.stage_order is not None:
        by_name = {nm: rec for nm, rec in ((r[0], r) for r in stage_records)}
        missing = [nm for nm in eff_budget.stage_order if nm not in by_name]
        if missing:
            raise KeyError(
                f"PrecisionBudget.stage_order references unknown stage(s) {missing!r}; "
                f"known stages: {sorted(by_name)}"
            )
        ordered_records = [by_name[nm] for nm in eff_budget.stage_order]
        order_set = set(eff_budget.stage_order)
        remaining = [r for r in stage_records if r[0] not in order_set]
        stage_records = [*ordered_records, *remaining]

    flow_map = _normalize_flows(eff_budget.flows)
    # State tables: logical buffer name -> ArrayPrecisionFloor
    # and qualified "stage.param" -> ArrayPrecisionFloor
    buf_floors: dict[str, ArrayPrecisionFloor] = {}
    stage_param_floors: dict[tuple[str, str], ArrayPrecisionFloor] = {}

    stage_reports: list[StagePrecisionReport] = []
    all_violations: list[PrecisionBudgetViolation] = []
    all_facts: list[Any] = []
    all_lanky_certs: list[Any] = []
    all_warnings: list[str] = []
    all_recs: list[str] = []
    target_name = "c"

    n_stages = len(stage_records)
    for idx, (st_name, raw_obj, prep_entry) in enumerate(stage_records):
        red_override = eff_budget.reduction_lengths.get(st_name)
        io = _extract_stage_io(
            st_name,
            raw_obj,
            prepared_entry=prep_entry,
            sizes=eff_budget.sizes,
            reduction_len_override=red_override,
        )
        if idx == 0:
            target_name = io.target

        stage_bindings = eff_budget.array_bindings.get(st_name, {})
        default_cond = float(eff_budget.cond_factors.get("*", 1.0))
        stage_cond = float(eff_budget.cond_factors.get(st_name, default_cond)) * float(
            io.existing_cond
        )
        stage_certs = _extract_stage_certs(
            eff_budget.certs, st_name, is_last=(idx == n_stages - 1)
        )
        cert_eff = _parse_certs(stage_certs, stage_name=st_name, target_tol=tol)
        eff_cond = stage_cond * cert_eff.cond_multiplier
        all_lanky_certs.extend(cert_eff.lanky_certificates)
        all_facts.extend(cert_eff.facts)

        # Resolve effective input floor for every floating read parameter.
        effective_param_specs: dict[str, PrecisionSpec] = dict(io.param_specs)
        input_states: list[tuple[str, ArrayPrecisionFloor]] = []
        for pname in io.reads:
            logical_buf = stage_bindings.get(pname, pname)
            declared_spec = io.param_specs.get(pname, PRECISION_SPECS["fp64"])
            override_spec = _resolve_input_override(
                eff_budget.input_formats,
                stage_name=st_name,
                param_name=pname,
                logical_buf=logical_buf,
            )
            eff_spec = override_spec if override_spec is not None else declared_spec
            effective_param_specs[pname] = eff_spec

            # Check explicit flow edge first, then shared logical buffer name.
            prev_state: ArrayPrecisionFloor | None = None
            if (st_name, pname) in flow_map:
                src_st, src_prm = flow_map[(st_name, pname)]
                prev_state = stage_param_floors.get((src_st, src_prm))
            if prev_state is None and logical_buf in buf_floors:
                prev_state = buf_floors[logical_buf]

            u_here = eff_spec.unit_roundoff
            if prev_state is not None and prev_state.effective_floor >= u_here:
                in_state = ArrayPrecisionFloor(
                    name=logical_buf,
                    storage_fmt=eff_spec.storage_fmt,
                    storage_unit_roundoff=u_here,
                    effective_floor=prev_state.effective_floor,
                    origin_stage=prev_state.origin_stage,
                    origin_array=prev_state.origin_array,
                    origin_fmt=prev_state.origin_fmt,
                    origin_unit_roundoff=prev_state.origin_unit_roundoff,
                    lineage=(
                        *prev_state.lineage,
                        f"{st_name}.{pname}[{eff_spec.storage_fmt}, "
                        f"in_floor={_fmt_num(prev_state.effective_floor)}]",
                    ),
                )
            else:
                # Fresh input or narrower re-quantization on entry to this stage.
                origin_stage = "input" if prev_state is None else st_name
                in_state = ArrayPrecisionFloor(
                    name=logical_buf,
                    storage_fmt=eff_spec.storage_fmt,
                    storage_unit_roundoff=u_here,
                    effective_floor=u_here,
                    origin_stage=origin_stage,
                    origin_array=logical_buf,
                    origin_fmt=eff_spec.storage_fmt,
                    origin_unit_roundoff=u_here,
                    lineage=(
                        f"{origin_stage}:{logical_buf}[{eff_spec.storage_fmt}, "
                        f"{_unit_symbol(eff_spec.storage_fmt)}={_fmt_num(u_here)}]",
                    ),
                )
                buf_floors.setdefault(logical_buf, in_state)
            stage_param_floors[(st_name, pname)] = in_state
            input_states.append((pname, in_state))

        # Determine dominant incoming floor and compute stage rounding + amplification.
        if input_states:
            dom_param, dom_in = max(
                input_states, key=lambda item: item[1].effective_floor
            )
            in_floor = dom_in.effective_floor
        else:
            # Stage with no floating inputs (e.g., generator/table init).
            out_specs = [
                _resolve_input_override(
                    eff_budget.input_formats,
                    stage_name=st_name,
                    param_name=w,
                    logical_buf=stage_bindings.get(w, w),
                )
                or io.param_specs.get(w, PRECISION_SPECS["fp64"])
                for w in io.writes
            ]
            worst_w = (
                max(out_specs, key=lambda s: s.unit_roundoff)
                if out_specs
                else PRECISION_SPECS["fp64"]
            )
            dom_param = io.writes[0] if io.writes else st_name
            in_floor = worst_w.unit_roundoff
            dom_in = ArrayPrecisionFloor(
                name=dom_param,
                storage_fmt=worst_w.storage_fmt,
                storage_unit_roundoff=in_floor,
                effective_floor=in_floor,
                origin_stage=st_name,
                origin_array=dom_param,
                origin_fmt=worst_w.storage_fmt,
                origin_unit_roundoff=in_floor,
                lineage=(
                    f"{st_name}.{dom_param}[{worst_w.storage_fmt}, "
                    f"{_unit_symbol(worst_w.storage_fmt)}={_fmt_num(in_floor)}]",
                ),
            )

        # Stage own reduction / accumulation contribution.
        accum_spec = io.accum_spec
        if io.has_reduction:
            u_acc_frac = accum_spec.exact_unit_roundoff
            if io.reduction_length * u_acc_frac >= 1:
                gamma_val = math.inf
            elif eff_budget.error_model == "rms":
                gamma_val = _gamma_rms(io.reduction_length, accum_spec.unit_roundoff)
            else:
                gamma_val = float(gamma_n(io.reduction_length, u_acc_frac))
        else:
            gamma_val = 0.0

        stage_composed_err = (
            math.inf
            if (not math.isfinite(eff_cond) or not math.isfinite(gamma_val))
            else eff_cond * (in_floor + gamma_val) + cert_eff.additive_bound
        )

        # Propagate output floors onto written buffers (incl. output storage fmt).
        stage_worst_err = stage_composed_err
        stage_worst_array = dom_in.name
        stage_worst_state = dom_in
        for wname in io.writes:
            logical_out = stage_bindings.get(wname, wname)
            decl_w = io.param_specs.get(wname, PRECISION_SPECS["fp64"])
            ovr_w = _resolve_input_override(
                eff_budget.input_formats,
                stage_name=st_name,
                param_name=wname,
                logical_buf=logical_out,
            )
            eff_w = ovr_w if ovr_w is not None else decl_w
            effective_param_specs[wname] = eff_w
            u_out = eff_w.unit_roundoff

            if u_out > stage_composed_err:
                out_floor = u_out
                out_state = ArrayPrecisionFloor(
                    name=logical_out,
                    storage_fmt=eff_w.storage_fmt,
                    storage_unit_roundoff=u_out,
                    effective_floor=out_floor,
                    origin_stage=st_name,
                    origin_array=logical_out,
                    origin_fmt=eff_w.storage_fmt,
                    origin_unit_roundoff=u_out,
                    lineage=(
                        *dom_in.lineage,
                        f"{st_name}.{wname}[quantized->{eff_w.storage_fmt}, "
                        f"{_unit_symbol(eff_w.storage_fmt)}={_fmt_num(u_out)}]",
                    ),
                )
            else:
                out_floor = stage_composed_err
                out_state = ArrayPrecisionFloor(
                    name=logical_out,
                    storage_fmt=eff_w.storage_fmt,
                    storage_unit_roundoff=u_out,
                    effective_floor=out_floor,
                    origin_stage=dom_in.origin_stage,
                    origin_array=dom_in.origin_array,
                    origin_fmt=dom_in.origin_fmt,
                    origin_unit_roundoff=dom_in.origin_unit_roundoff,
                    lineage=(
                        *dom_in.lineage,
                        f"{st_name}.{wname}[{eff_w.storage_fmt}, "
                        f"out_floor={_fmt_num(out_floor)}]",
                    ),
                )
            buf_floors[logical_out] = out_state
            stage_param_floors[(st_name, wname)] = out_state
            if out_floor >= stage_worst_err:
                stage_worst_err = out_floor
                stage_worst_array = logical_out
                stage_worst_state = out_state

        # Check stage against target_tol.
        stage_passed = tol is None or (
            math.isfinite(stage_worst_err) and stage_worst_err <= tol
        )
        stage_warnings: list[str] = []
        stage_recs: list[str] = []

        if (
            dom_in.origin_unit_roundoff > 0
            and effective_param_specs
            and any(
                s.unit_roundoff < dom_in.origin_unit_roundoff
                for s in effective_param_specs.values()
            )
        ):
            stage_warnings.append(
                f"stage {st_name!r} computes in higher precision than upstream "
                f"floor {_unit_symbol(dom_in.origin_fmt)}="
                f"{_fmt_num(dom_in.origin_unit_roundoff)} from "
                f"{dom_in.origin_array!r} ({dom_in.origin_fmt})"
            )

        if not stage_passed and tol is not None:
            u_sym = _unit_symbol(stage_worst_state.origin_fmt)
            origin_desc = (
                f"array {stage_worst_state.origin_array!r} "
                f"({stage_worst_state.origin_fmt}, {u_sym}="
                f"{stage_worst_state.origin_unit_roundoff:.3e})"
            )
            via_desc = (
                f" -> {stage_worst_array!r}"
                if stage_worst_array != stage_worst_state.origin_array
                else ""
            )
            cert_desc = (
                f" + cert_bound={cert_eff.additive_bound:.3e}"
                if cert_eff.additive_bound > 0.0
                else ""
            )
            cond_desc = (
                f", cond={eff_cond:.3g}" if eff_cond != 1.0 else ""
            )
            msg = (
                f"StageBundle {bundle_name!r} stage {st_name!r}: "
                f"{origin_desc}{via_desc} imposes effective rounding floor "
                f"{stage_worst_err:.3e}{cond_desc}{cert_desc} > "
                f"target_tol={tol:.3e}"
            )
            if stage_worst_state.lineage:
                msg += f" (lineage: {' -> '.join(stage_worst_state.lineage)})"
            all_violations.append(
                PrecisionBudgetViolation(
                    stage_name=st_name,
                    array_name=stage_worst_array,
                    origin_array=stage_worst_state.origin_array,
                    origin_stage=stage_worst_state.origin_stage,
                    origin_fmt=stage_worst_state.origin_fmt,
                    storage_fmt=stage_worst_state.storage_fmt,
                    origin_unit_roundoff=stage_worst_state.origin_unit_roundoff,
                    effective_floor=stage_worst_err,
                    target_tol=tol,
                    cond_factor=eff_cond,
                    cert_bound=cert_eff.additive_bound,
                    lineage=stage_worst_state.lineage,
                    message=msg,
                )
            )
            rec_cond = eff_cond if math.isfinite(eff_cond) else 1.0
            rec = recommend_precision(
                tol,
                n=io.reduction_length,
                cond_est=rec_cond,
                target=target_name,
                error_model=eff_budget.error_model,
            )
            stage_recs.append(
                f"promote {stage_worst_state.origin_array!r} to {rec.storage_fmt}"
            )

        # Build formal lanky.ledger.Fact for this stage.
        tol_text = f"{tol:.3e}" if tol is not None else "unconstrained"
        cmp_op = "<=" if stage_passed else ">"
        stage_fact = _make_exact_fact(
            kind="precision-budget",
            owner=f"{bundle_name}.{st_name}",
            detail=(
                f"propagated:{stage_worst_state.origin_fmt}:"
                f"accum={accum_spec.storage_fmt}:tol={tol_text}"
            ),
            statement=(
                f"stage {st_name!r} effective rounding floor {stage_worst_err:.3e} "
                f"(origin={stage_worst_state.origin_array!r}:"
                f"{stage_worst_state.origin_fmt}) "
                f"{cmp_op} target_tol={tol_text}"
            ),
            passed=stage_passed,
            provenance={
                "trust_class": "decision-procedure",
                "bundle": bundle_name,
                "stage": st_name,
                "array": stage_worst_array,
                "origin_array": stage_worst_state.origin_array,
                "origin_stage": stage_worst_state.origin_stage,
                "origin_fmt": stage_worst_state.origin_fmt,
                "origin_unit_roundoff": stage_worst_state.origin_unit_roundoff,
                "effective_floor": stage_worst_err,
                "cond_factor": eff_cond,
                "cert_bound": cert_eff.additive_bound,
                "reduction_length": io.reduction_length,
                "target_tol": tol,
                "lineage": stage_worst_state.lineage,
                "cert_notes": cert_eff.notes,
                **(
                    {"reason": all_violations[-1].message}
                    if not stage_passed and all_violations
                    else {}
                ),
            },
        )
        all_facts.append(stage_fact)

        # Compute stage memory/bandwidth stats.
        if effective_param_specs:
            avg_bpe = sum(
                s.bytes_per_elem for s in effective_param_specs.values()
            ) / len(effective_param_specs)
            unique_fmts = {s.storage_fmt for s in effective_param_specs.values()}
            storage_label = (
                next(iter(unique_fmts)) if len(unique_fmts) == 1 else "mixed"
            )
        else:
            avg_bpe = 8.0
            storage_label = "fp64"
        mem_savings = 1.0 - (avg_bpe / 8.0)
        bw_ratio = 8.0 / avg_bpe if avg_bpe > 0 else 1.0

        stage_reports.append(
            StagePrecisionReport(
                stage_name=st_name,
                storage_fmt=storage_label,
                accum_fmt=accum_spec.storage_fmt,
                array_formats={
                    k: v.storage_fmt for k, v in effective_param_specs.items()
                },
                reduction_length=io.reduction_length,
                has_reduction=io.has_reduction,
                peak_dynamic_range=None,
                min_nonzero_abs=None,
                certified_error_bound=stage_worst_err,
                tol=tol,
                cond_est=eff_cond,
                error_model=eff_budget.error_model,
                passed=stage_passed,
                per_block_scale=False,
                memory_savings_vs_fp64=mem_savings,
                bandwidth_compression_ratio=bw_ratio,
                facts=(stage_fact, *cert_eff.facts),
                warnings=tuple(dict.fromkeys(stage_warnings)),
                recommendations=tuple(dict.fromkeys(stage_recs)),
            )
        )
        all_warnings.extend(stage_warnings)
        all_recs.extend(stage_recs)

    passed = not all_violations
    worst_err = max((st.certified_error_bound for st in stage_reports), default=0.0)
    avg_mem = (
        sum(st.memory_savings_vs_fp64 for st in stage_reports) / len(stage_reports)
        if stage_reports
        else 0.0
    )
    avg_bw = 1.0 / (1.0 - avg_mem) if avg_mem < 1.0 else math.inf

    # Bundle-level summary Fact in lanky.ledger.
    tol_str = f"{tol:.3e}" if tol is not None else "unconstrained"
    bundle_fact = _make_exact_fact(
        kind="stage-bundle-precision-budget",
        owner=bundle_name,
        detail=f"stages={len(stage_reports)}:tol={tol_str}",
        statement=(
            f"StageBundle {bundle_name!r} composed precision floor "
            f"{worst_err:.3e} {'<=' if passed else '>'} target_tol={tol_str}"
        ),
        passed=passed,
        provenance={
            "trust_class": "decision-procedure",
            "bundle": bundle_name,
            "stage_count": len(stage_reports),
            "worst_error_bound": worst_err,
            "target_tol": tol,
            "violation_count": len(all_violations),
            **(
                {"exact_tol": _as_fraction(tol, name="target_tol")}
                if tol is not None
                else {}
            ),
        },
    )
    all_facts.append(bundle_fact)

    # Combine logical buffer floors and qualified stage.param floors cleanly.
    merged_floors: dict[str, ArrayPrecisionFloor] = dict(buf_floors)
    for (st_nm, prm), fl in stage_param_floors.items():
        merged_floors[f"{st_nm}.{prm}"] = fl

    report = PrecisionReport(
        name=bundle_name,
        target=target_name,
        stages=tuple(stage_reports),
        tol=tol,
        passed=passed,
        worst_error_bound=worst_err,
        peak_dynamic_range=None,
        memory_savings_vs_fp64=avg_mem,
        bandwidth_compression_ratio=avg_bw,
        facts=tuple(all_facts),
        warnings=tuple(dict.fromkeys(all_warnings)),
        recommendations=tuple(dict.fromkeys(all_recs)),
        array_floors=merged_floors,
        violations=tuple(all_violations),
        lanky_certificates=tuple(all_lanky_certs),
    )

    if not passed and eff_budget.strict:
        primary_v = all_violations[0]
        refuted_fact = next(
            (
                f
                for f in all_facts
                if getattr(getattr(f, "status", None), "name", None) == "REFUTED"
            ),
            bundle_fact,
        )
        raise PrecisionBudgetError(
            "; ".join(v.message for v in all_violations),
            spec=get_precision_spec(primary_v.origin_fmt),
            estimated_error=primary_v.effective_floor,
            eps=tol,
            fact=refuted_fact,
            array_name=primary_v.origin_array,
            stage_name=primary_v.stage_name,
            effective_floor=primary_v.effective_floor,
            target_tol=tol,
            report=report,
        )

    return report
