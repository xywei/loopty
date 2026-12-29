"""Workload suites and roofline comparison deltas for schedule evolution."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from loopty.schedule.guards import All, DispatchSchedule, Eq, Guard

_LOWER_IS_BETTER_TOKENS = (
    "latency",
    "time",
    "_ms",
    "_us",
    "_ns",
    "bytes",
    "reg",
    "spill",
    "cost",
    "error",
)


# {{{ WorkloadCase & WorkloadSuite


@dataclass(frozen=True)
class WorkloadCase:
    """One named shape/dtype workload point in a :class:`WorkloadSuite`."""

    name: str
    shapes: dict[str, int]
    weight: float = 1.0
    dtype: str = "float32"
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"WorkloadCase name must be non-empty, got {self.name!r}")
        norm_shapes: dict[str, int] = {}
        for k, v in dict(self.shapes).items():
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(
                    f"WorkloadCase {self.name!r} shape {k!r} must be an int, got {v!r}"
                )
            if v < 0:
                raise ValueError(
                    f"WorkloadCase {self.name!r} shape {k!r} must be >= 0, got {v}"
                )
            norm_shapes[str(k)] = int(v)
        object.__setattr__(self, "shapes", norm_shapes)
        w = float(self.weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"WorkloadCase weight must be finite and > 0, got {w!r}")
        object.__setattr__(self, "weight", w)
        if self.metadata is not None:
            object.__setattr__(self, "metadata", dict(self.metadata))

    def to_guard(self) -> Guard:
        """Build an exact Presburger :class:`Guard` matching ``self.shapes``."""
        if not self.shapes:
            return All()
        eqs = tuple(Eq(k, v) for k, v in sorted(self.shapes.items()))
        return eqs[0] if len(eqs) == 1 else All(*eqs)

    def make_inputs(self, kernel_or_sched: Any, *, seed: int = 0) -> dict[str, Any]:
        """Synthesize deterministic runtime inputs matching ``self.shapes``."""
        import numpy as np

        from loopty.ir.arr import Arr
        from loopty.ir.term import ArrType

        term = getattr(kernel_or_sched, "term", kernel_or_sched)
        if not hasattr(term, "params"):
            raise TypeError(
                "make_inputs expects a Kernel, Term, Schedule, or DispatchSchedule, "
                f"got {type(kernel_or_sched).__name__}"
            )

        rng = np.random.default_rng(seed)
        written = {stmt.assignee.array for stmt in getattr(term, "stmts", ())}
        read_names = _read_array_names(term)
        default_dt = np.dtype(self.dtype)
        inputs: dict[str, Any] = {}

        for pname, ptype in term.params:
            if isinstance(ptype, ArrType):
                shape = tuple(_eval_axis_extent(ax, self.shapes) for ax in ptype.axes)
                arr_dt = _resolve_param_dtype(ptype.dtype, default_dt)
                if pname in written and pname not in read_names:
                    raw = np.zeros(shape, dtype=arr_dt)
                elif np.issubdtype(arr_dt, np.floating):
                    raw = rng.uniform(-1.0, 1.0, size=shape).astype(arr_dt)
                elif np.issubdtype(arr_dt, np.integer):
                    raw = rng.integers(0, 8, size=shape, dtype=arr_dt)
                else:
                    raw = np.zeros(shape, dtype=arr_dt)
                inputs[pname] = Arr.from_numpy(raw)
            elif pname in self.shapes:
                inputs[pname] = int(self.shapes[pname])
            else:
                dt = _resolve_param_dtype(ptype, default_dt)
                val = (
                    1.25
                    if np.issubdtype(dt, np.floating)
                    else (1 if np.issubdtype(dt, np.integer) else 0)
                )
                inputs[pname] = dt.type(val)
        return inputs


def _eval_axis_extent(axis_expr: Any, shapes: Mapping[str, int]) -> int:
    """Evaluate a symbolic axis extent expression under ``shapes``."""
    if isinstance(axis_expr, int) and not isinstance(axis_expr, bool):
        return int(axis_expr)
    name = getattr(axis_expr, "name", None)
    if isinstance(name, str) and name in shapes:
        return int(shapes[name])
    try:
        from lanky.terms import evaluate

        return int(evaluate(axis_expr, dict(shapes)))
    except Exception:  # noqa: BLE001
        pass
    text = str(axis_expr)
    if text in shapes:
        return int(shapes[text])
    raise KeyError(
        f"cannot resolve axis extent {axis_expr!r} from shapes={dict(shapes)!r}"
    )


def _resolve_param_dtype(raw_dtype: Any, default_dt: Any) -> Any:
    import numpy as np

    if raw_dtype is None:
        return default_dt
    try:
        return np.dtype(raw_dtype)
    except (TypeError, ValueError):
        return default_dt


def _read_array_names(term: Any) -> set[str]:
    return {
        acc.array
        for stmt in getattr(term, "stmts", ())
        for acc in getattr(stmt, "reads", ())
        if isinstance(getattr(acc, "array", None), str)
    }


class WorkloadSuite:
    """Weighted collection of :class:`WorkloadCase` workload points."""

    def __init__(self, cases: Iterable[WorkloadCase]) -> None:
        items = tuple(cases)
        if not items:
            raise ValueError("WorkloadSuite requires at least one WorkloadCase")
        seen: set[str] = set()
        for c in items:
            if not isinstance(c, WorkloadCase):
                raise TypeError(
                    "WorkloadSuite expects WorkloadCase instances, "
                    f"got {type(c).__name__}"
                )
            if c.name in seen:
                raise ValueError(f"duplicate WorkloadCase name {c.name!r}")
            seen.add(c.name)
        self._cases = items
        self._by_name = {c.name: c for c in items}

    @property
    def cases(self) -> tuple[WorkloadCase, ...]:
        return self._cases

    @property
    def case_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self._cases)

    @property
    def total_weight(self) -> float:
        return float(sum(c.weight for c in self._cases))

    def __len__(self) -> int:
        return len(self._cases)

    def __iter__(self) -> Iterator[WorkloadCase]:
        return iter(self._cases)

    def __getitem__(self, key: int | str) -> WorkloadCase:
        return self._by_name[key] if isinstance(key, str) else self._cases[key]

    def weighted_score(self, per_case_scores: Mapping[str, float]) -> float:
        """Compute normalized weighted mean over ``per_case_scores``."""
        num = sum(
            c.weight * float(per_case_scores[c.name])
            for c in self._cases
            if c.name in per_case_scores
        )
        den = sum(c.weight for c in self._cases if c.name in per_case_scores)
        if den <= 0.0:
            raise ValueError("no matching WorkloadCase names in per_case_scores")
        return num / den

    def __repr__(self) -> str:
        return f"WorkloadSuite([{', '.join(repr(c.name) for c in self._cases)}])"


# }}}


# {{{ RooflineDelta & diff_roofline


def _normalize_profile_name(target: str, profile: Any) -> Any:
    if profile is not None:
        return profile
    t = str(target).strip().lower()
    if t in ("cpu", "c", "generic_cpu"):
        return "cpu"
    if t in ("cuda", "opencl", "gpu", "generic_gpu") or t.startswith("cuda:"):
        return "generic_gpu"
    if t in ("wasm", "wasm_simd128"):
        return "wasm_simd128"
    return t


def _cost_model_device_for(target: str, hw_profile: Any) -> str:
    cm = getattr(hw_profile, "cost_model_device", None)
    if isinstance(cm, str) and cm:
        return cm
    t = str(target).strip().lower()
    if t in ("cpu", "c", "generic_cpu"):
        return "generic_cpu"
    return "wasm_simd128" if t.startswith("wasm") else "generic_gpu"


def _has_spill_risk(cost_report: Any) -> bool:
    """Whether a thread needs more registers than it has, by the estimate.

    The same estimate and limits as :func:`loopty.verify.contracts.assert_zero_spills`.
    WebAssembly has an estimate of its own, in the cost model.
    """
    device = cost_report.device
    registers = cost_report.estimated_registers_per_item
    return (
        (device.kind == "gpu" and registers > device.max_registers_per_item)
        or cost_report.private_mem_bytes > device.private_spill_threshold_bytes
        or "V128_REGISTER_SPILL" in cost_report.warning_codes()
    )


@dataclass(frozen=True)
class RooflineDelta:
    """Structured comparison between two schedules (``sched_a`` -> ``sched_b``)."""

    target: str
    profile_name: str
    flops_a: float
    flops_b: float
    flops_delta: float
    bytes_a: float
    bytes_b: float
    bytes_delta: float
    ai_a: float
    ai_b: float
    ai_delta: float
    roofline_fraction_a: float
    roofline_fraction_b: float
    roofline_fraction_delta: float
    estimated_time_us_a: float
    estimated_time_us_b: float
    speedup_ratio: float
    bottleneck_a: str
    bottleneck_b: str
    bottleneck_transition: str
    est_regs_a: int
    est_regs_b: int
    est_regs_delta: int
    local_bytes_a: int
    local_bytes_b: int
    local_bytes_delta: int
    private_bytes_a: int
    private_bytes_b: int
    private_bytes_delta: int
    spill_risk_a: bool
    spill_risk_b: bool
    spill_risk_delta: str
    warnings_a: tuple[str, ...]
    warnings_b: tuple[str, ...]
    warnings_added: tuple[str, ...]
    warnings_removed: tuple[str, ...]
    warning_delta: int
    report_a: Any = None
    report_b: Any = None
    cost_a: Any = None
    cost_b: Any = None
    flop_mismatch_warning: str | None = None

    def summary(self) -> str:
        """Return a concise human-readable summary of all roofline & resource deltas."""
        lines = [
            f"RooflineDelta (target={self.target}, profile={self.profile_name})",
            f"  FLOPs: {self.flops_a:,.0f} -> {self.flops_b:,.0f} "
            f"({self.flops_delta:+,.0f})",
            f"  Global bytes: {self.bytes_a:,.0f} -> {self.bytes_b:,.0f} "
            f"({self.bytes_delta:+,.0f})",
            f"  AI (FLOP/B): {self.ai_a:.2f} -> {self.ai_b:.2f} ({self.ai_delta:+.2f})",
            f"  Roofline: {100.0 * self.roofline_fraction_a:.1f}% -> "
            f"{100.0 * self.roofline_fraction_b:.1f}% "
            f"({100.0 * self.roofline_fraction_delta:+.1f} pp) | "
            f"est. speedup: {self.speedup_ratio:.2f}x",
            f"  Bottleneck: {self.bottleneck_transition}",
            f"  Resources: est_regs {self.est_regs_a} -> {self.est_regs_b} "
            f"({self.est_regs_delta:+d}), local {self.local_bytes_a}B -> "
            f"{self.local_bytes_b}B ({self.local_bytes_delta:+d}B), private "
            f"{self.private_bytes_a}B -> {self.private_bytes_b}B "
            f"({self.private_bytes_delta:+d}B)",
            f"  Spill risk: {self.spill_risk_delta}",
            f"  Warnings: {len(self.warnings_a)} -> {len(self.warnings_b)} "
            f"(delta={self.warning_delta:+d}, added={list(self.warnings_added)}, "
            f"removed={list(self.warnings_removed)})",
        ]
        if self.flop_mismatch_warning is not None:
            lines.append(f"  WARNING (FLOP mismatch): {self.flop_mismatch_warning}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _unwrap_dispatch(sched: Any) -> Any:
    if not isinstance(sched, DispatchSchedule):
        return sched
    return sched.branches[0].schedule if sched.branches else sched.fallback


def diff_roofline(
    sched_a: Any,
    sched_b: Any,
    *,
    target: str = "cpu",
    profile: Any = None,
    shapes: Mapping[str, int] | None = None,
    shapes_a: Mapping[str, int] | None = None,
    shapes_b: Mapping[str, int] | None = None,
) -> RooflineDelta:
    """Compare ``sched_a`` vs ``sched_b`` via roofline and static cost models."""
    from loopty.perf.cost_model import analyze_schedule
    from loopty.perf.roofline import analyze_roofline

    sa, sb = _unwrap_dispatch(sched_a), _unwrap_dispatch(sched_b)
    eff_a = shapes_a if shapes_a is not None else shapes
    eff_b = shapes_b if shapes_b is not None else shapes

    prof_arg = _normalize_profile_name(target, profile)
    rep_a = analyze_roofline(sa, prof_arg, shapes=eff_a)
    rep_b = analyze_roofline(sb, prof_arg, shapes=eff_b)
    cm_dev = _cost_model_device_for(target, rep_a.profile)
    cost_a = analyze_schedule(sa, device=cm_dev, shape_hints=eff_a)
    cost_b = analyze_schedule(sb, device=cm_dev, shape_hints=eff_b)

    flops_a = float(rep_a.algorithmic_min.flops)
    flops_b = float(rep_b.algorithmic_min.flops)
    flop_rel_diff = abs(flops_b - flops_a) / max(flops_a, 1.0)
    flop_mismatch_warning = (
        f"FLOP count differs by {100.0 * flop_rel_diff:.1f}% "
        f"({flops_a:,.0f} -> {flops_b:,.0f}); if comparing schedules with "
        "different tile/grid parameters, pass matched shapes_a=... and "
        "shapes_b=... so both represent the same total work."
        if flop_rel_diff > 0.05
        else None
    )

    sc_a, sc_b = rep_a.scheduled_ceiling, rep_b.scheduled_ceiling
    bytes_a, bytes_b = (
        float(sc_a.scheduled_global_bytes),
        float(sc_b.scheduled_global_bytes),
    )
    ai_a, ai_b = (
        float(sc_a.scheduled_arithmetic_intensity),
        float(sc_b.scheduled_arithmetic_intensity),
    )
    rf_a, rf_b = float(sc_a.roofline_fraction), float(sc_b.roofline_fraction)
    t_a, t_b = float(sc_a.estimated_time_us), float(sc_b.estimated_time_us)
    bn_a, bn_b = str(sc_a.bottleneck), str(sc_b.bottleneck)

    regs_a, regs_b = (
        int(cost_a.estimated_registers_per_item),
        int(cost_b.estimated_registers_per_item),
    )
    loc_a, loc_b = int(cost_a.local_mem_bytes), int(cost_b.local_mem_bytes)
    priv_a, priv_b = int(cost_a.private_mem_bytes), int(cost_b.private_mem_bytes)
    spill_a, spill_b = _has_spill_risk(cost_a), _has_spill_risk(cost_b)
    if spill_a == spill_b:
        spill_delta = "unchanged (high)" if spill_a else "unchanged (low)"
    else:
        spill_delta = (
            "introduced (low -> high)" if spill_b else "resolved (high -> low)"
        )

    warns_a = tuple(sorted(cost_a.warning_codes()))
    warns_b = tuple(sorted(cost_b.warning_codes()))
    set_a, set_b = set(warns_a), set(warns_b)

    return RooflineDelta(
        target=str(target),
        profile_name=str(rep_a.profile.name),
        flops_a=flops_a,
        flops_b=flops_b,
        flops_delta=flops_b - flops_a,
        bytes_a=bytes_a,
        bytes_b=bytes_b,
        bytes_delta=bytes_b - bytes_a,
        ai_a=ai_a,
        ai_b=ai_b,
        ai_delta=ai_b - ai_a,
        roofline_fraction_a=rf_a,
        roofline_fraction_b=rf_b,
        roofline_fraction_delta=rf_b - rf_a,
        estimated_time_us_a=t_a,
        estimated_time_us_b=t_b,
        speedup_ratio=(t_a / t_b) if t_b > 0.0 else 1.0,
        bottleneck_a=bn_a,
        bottleneck_b=bn_b,
        bottleneck_transition=f"{bn_a} (unchanged)"
        if bn_a == bn_b
        else f"{bn_a} -> {bn_b}",
        est_regs_a=regs_a,
        est_regs_b=regs_b,
        est_regs_delta=regs_b - regs_a,
        local_bytes_a=loc_a,
        local_bytes_b=loc_b,
        local_bytes_delta=loc_b - loc_a,
        private_bytes_a=priv_a,
        private_bytes_b=priv_b,
        private_bytes_delta=priv_b - priv_a,
        spill_risk_a=spill_a,
        spill_risk_b=spill_b,
        spill_risk_delta=spill_delta,
        warnings_a=warns_a,
        warnings_b=warns_b,
        warnings_added=tuple(sorted(set_b - set_a)),
        warnings_removed=tuple(sorted(set_a - set_b)),
        warning_delta=len(warns_b) - len(warns_a),
        report_a=rep_a,
        report_b=rep_b,
        cost_a=cost_a,
        cost_b=cost_b,
        flop_mismatch_warning=flop_mismatch_warning,
    )
