"""Agent-evolution primitives: WorkloadSuite, diff_roofline, legal_moves, MAP-Elites.

Sits in core :mod:`loopty` with zero heavy top-level imports (no ``loopy``,
``islpy``, ``pyopencl``, ``lanky``, or ``numpy`` at import time).
"""

from __future__ import annotations

import copy
import math
import random
import statistics
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from loopty.schedule.guards import (
    All,
    Compare,
    DispatchBranch,
    DispatchSchedule,
    Divisible,
    Eq,
    Guard,
    LinearGuard,
    RangeBound,
    UnsoundSpecialization,
)

__all__ = [
    "EvolutionEntry",
    "EvolutionLedger",
    "EvolutionResult",
    "LegalMove",
    "ParityCheck",
    "RooflineDelta",
    "WorkloadCase",
    "WorkloadFitness",
    "WorkloadSuite",
    "crossover_dispatch",
    "diff_roofline",
    "evolve_fast_paths",
    "legal_moves",
    "mutate_dispatch",
    "score_dispatch_on_suite",
    "verify_parity",
]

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
    if cost_report is None:
        return False
    for w in getattr(cost_report, "warnings", ()):
        code = str(getattr(w, "code", "")).upper()
        if "SPILL" in code or "REGISTER" in code:
            return True
    dev = getattr(cost_report, "device", None)
    if dev is None:
        return False
    regs = int(getattr(cost_report, "estimated_registers_per_item", 0) or 0)
    priv = int(getattr(cost_report, "private_mem_bytes", 0) or 0)
    return regs > int(getattr(dev, "register_spill_threshold", 128)) or priv > int(
        getattr(dev, "private_spill_threshold_bytes", 256)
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


# }}}


# {{{ LegalMove & legal_moves


@dataclass(frozen=True)
class LegalMove:
    """One legality-verified candidate schedule transformation."""

    name: str
    description: str
    apply_fn: Callable[[Any], Any]
    category: str
    guard: Guard | None = None

    def apply(self, sched: Any) -> Any:
        """Apply this move to ``sched``."""
        return self.apply_fn(sched)


def _has_refuted_fact(facts: Iterable[Any]) -> bool:
    for fact in facts:
        status = getattr(fact, "status", None)
        if getattr(status, "value", str(status)) == "refuted":
            return True
    return False


def _schedule_is_legally_valid(result: Any) -> bool:
    if result is None:
        return False
    ok, _reason = getattr(result, "buildable", (True, ""))
    if not ok:
        return False
    facts_fn = getattr(result, "facts", None)
    return not (callable(facts_fn) and _has_refuted_fact(facts_fn()))


def _move_result_is_legally_valid(result: Any, base_sched: Any) -> bool:
    """Fast legality validation for a candidate move produced from ``base_sched``."""
    if result is None:
        return False
    ok, _reason = getattr(result, "buildable", (True, ""))
    if not ok:
        return False
    if isinstance(result, DispatchSchedule):
        return _schedule_is_legally_valid(result)

    res_dict = getattr(result, "__dict__", None)
    base_dict = getattr(base_sched, "__dict__", None)
    if res_dict is not None and base_dict is not None and "_facts" in res_dict:
        lazy_attrs = ("_rewrites", "_precomputes", "_tabulates", "_implementations")
        if all(
            len(res_dict.get(attr, ())) == len(base_dict.get(attr, ()))
            for attr in lazy_attrs
        ):
            return not _has_refuted_fact(res_dict["_facts"])
    return _schedule_is_legally_valid(result)


def _active_loop_handles(sched: Any) -> list[tuple[Any, tuple[str, ...]]]:
    """Return ``[(LoopHandle, iname_tuple), ...]`` for all currently active loops."""
    from loopty.ir.handles import Loop

    loops_map = getattr(sched, "_loops", {})
    handles = getattr(sched, "_handles", None)
    if handles is None or not loops_map:
        return []
    out: list[tuple[Any, tuple[str, ...]]] = []
    seen_inames: set[tuple[str, ...]] = set()
    for (binder, made, part), val in loops_map.items():
        if isinstance(val, tuple) and val and val not in seen_inames:
            seen_inames.add(val)
            out.append((Loop(handles, binder, part, made), val))
    return out


def _is_gpu_hw_tag(tag: Any) -> bool:
    if not tag:
        return False
    t = str(tag).strip().lower()
    return t in ("g", "l") or t.startswith(("g.", "l."))


def _iname_extent_and_params(
    entry: Any,
    iname: str,
    term_sizes: set[str],
) -> tuple[int | None, int | None, set[str]]:
    """Return ``(const_extent, max_extent, bound_size_params)`` for ``iname``.

    Unwraps ``namedisl`` objects via :func:`loopty.verify.named.as_isl` so both
    ``loopy 2025.2`` and ``loopy main`` work without falling back to unbounded.
    """
    try:
        import islpy as isl

        from loopty.verify.named import as_isl, as_isl_set

        size_pw = as_isl(entry.get_iname_bounds(iname).size)
        pieces = size_pw.get_pieces()
        if not pieces:
            return None, None, set()
        const_vals: list[int] = []
        all_const = True
        params: set[str] = set()
        for _dom_set, aff in pieces:
            if aff.is_cst():
                const_vals.append(int(aff.get_constant_val().to_python()))
            else:
                all_const = False
            for p in range(aff.dim(isl.dim_type.param)):
                if aff.involves_dims(isl.dim_type.param, p, 1):
                    pname = aff.get_dim_name(isl.dim_type.param, p)
                    if pname in term_sizes:
                        params.add(pname)
        if all_const and const_vals:
            c_ext = max(const_vals)
            return c_ext, c_ext, params
        # Non-constant piecewise extent (e.g. split inner tile bounded by 16):
        # check whether domain has a static constant upper bound.
        max_ext: int | None = None
        dom = as_isl_set(entry.get_inames_domain(iname))
        names = list(dom.get_var_names(isl.dim_type.set))
        if iname in names:
            d = names.index(iname)
            lo_v, hi_v = dom.dim_min_val(d), dom.dim_max_val(d)
            if lo_v.is_int() and hi_v.is_int():
                lo, hi = int(lo_v.to_python()), int(hi_v.to_python())
                if hi >= lo:
                    max_ext = hi - lo + 1
        return None, max_ext, params
    except Exception:  # noqa: BLE001
        return None, None, set(term_sizes)


def _linear_unit_stride_coeff(
    expr: Any, var_name: str, expr_vars: Callable[[Any], set[str]]
) -> bool:
    """Return True iff ``expr`` is affine in ``var_name`` with unit (+1) stride."""
    cls = type(expr).__name__
    if cls == "Variable":
        return expr.name == var_name
    if cls == "Sum":
        matches = [c for c in expr.children if var_name in expr_vars(c)]
        return len(matches) == 1 and _linear_unit_stride_coeff(
            matches[0], var_name, expr_vars
        )
    if cls == "Product":
        found = False
        for child in expr.children:
            if var_name in expr_vars(child):
                if found or not _linear_unit_stride_coeff(child, var_name, expr_vars):
                    return False
                found = True
            elif not (
                isinstance(child, int) and not isinstance(child, bool) and child == 1
            ):
                return False
        return found
    return False


def _is_unit_stride_gpu_loop(entry: Any, iname: str) -> bool:
    """Structural check: ``iname`` has contiguous unit-stride access on GPU."""
    from loopty.perf.roofline import _expr_vars_generic, _walk_expr

    saw_unit_stride = False
    for insn in getattr(entry, "instructions", ()):
        if iname not in getattr(insn, "within_inames", frozenset()):
            continue
        if iname in insn.reduction_inames():
            return False
        for root in (
            getattr(insn, "assignee", None),
            getattr(insn, "expression", None),
        ):
            for node in _walk_expr(root):
                cls = type(node).__name__
                if cls == "Reduction":
                    if iname in _expr_vars_generic(node.expr):
                        return False
                elif cls == "Subscript":
                    idx = node.index_tuple
                    if idx:
                        if any(iname in _expr_vars_generic(ax) for ax in idx[:-1]):
                            return False
                        if iname in _expr_vars_generic(idx[-1]):
                            if not _linear_unit_stride_coeff(
                                idx[-1], iname, _expr_vars_generic
                            ):
                                return False
                            saw_unit_stride = True
    return saw_unit_stride


def _array_read_reused_at(
    entry: Any, arr_name: str, at_inames: tuple[str, ...]
) -> bool:
    """Return True if ``arr_name`` is read by one insn in ``at_inames`` with reuse."""
    from loopty.perf.roofline import _collect_subscripts_generic, _expr_vars_generic

    at_set = set(at_inames)
    readers = [
        insn
        for insn in getattr(entry, "instructions", ())
        if at_set <= getattr(insn, "within_inames", frozenset())
        and arr_name in insn.read_dependency_names()
    ]
    if len(readers) != 1:
        return False
    insn = readers[0]
    other_loops = (set(insn.within_inames) | set(insn.reduction_inames())) - at_set
    if not other_loops:
        return False
    indexed_vars: set[str] = set()
    for sub_arr, idx_t in _collect_subscripts_generic(
        getattr(insn, "expression", None)
    ):
        if sub_arr == arr_name:
            for ax in idx_t:
                indexed_vars |= _expr_vars_generic(ax)
    return bool(other_loops - indexed_vars)


def legal_moves(
    sched: Any,
    *,
    target: str = "cpu",
    include_guarded: bool = True,
    max_moves: int | None = None,
    suite: WorkloadSuite | None = None,
    device: Any = None,
) -> list[LegalMove]:
    """Enumerate applicable, legality-checked candidate moves on ``sched``.

    Every returned :class:`LegalMove` is certified against Loopty's polyhedral
    cast/legality invariants (zero ``IllegalCast``, buildable, zero ``REFUTED``
    facts) so invoking ``move.apply_fn(sched)`` is guaranteed not to raise.
    """
    from loopty.schedule import IllegalCast, UnbuildableSchedule

    if max_moves is not None:
        if (
            isinstance(max_moves, bool)
            or not isinstance(max_moves, int)
            or max_moves < 0
        ):
            raise ValueError(
                f"max_moves must be a non-negative int or None, got {max_moves!r}"
            )
        if max_moves == 0:
            return []

    base_sched = sched.fallback if isinstance(sched, DispatchSchedule) else sched
    t_norm = str(target).strip().lower()
    is_gpu = t_norm in ("gpu", "opencl", "cuda") or t_norm.startswith(
        ("cuda:", "opencl:")
    )
    active = _active_loop_handles(base_sched)
    if not active:
        return []

    # Precompute structural loop and polyhedral metadata once.
    tags: dict[str, str] = dict(getattr(base_sched, "_tags", {}) or {})
    reductions: dict[str, str] = dict(getattr(base_sched, "_reductions", {}) or {})
    reduction_info: dict[str, tuple[str, str]] = dict(
        getattr(base_sched, "_reduction_info", {}) or {}
    )
    int_accs: frozenset[str] = getattr(
        base_sched.term, "integer_accumulations", frozenset()
    )
    term_sizes: set[str] = set(getattr(base_sched.term, "sizes", ()))
    entry = (
        base_sched._kernel.default_entrypoint
        if getattr(base_sched, "_kernel", None) is not None
        else None
    )
    has_any_local_item_tag = any(
        str(t).strip().lower() == "l" or str(t).strip().lower().startswith("l.")
        for t in tags.values()
    )

    all_insns: set[str] = set()
    g0_insns: set[str] = set()
    l0_insns: set[str] = set()
    iname_insns: dict[str, set[str]] = {}
    if entry is not None:
        for insn in getattr(entry, "instructions", ()):
            iid = insn.id
            all_insns.add(iid)
            for n in getattr(insn, "within_inames", frozenset()):
                iname_insns.setdefault(n, set()).add(iid)
                tl = str(tags.get(n, "")).strip().lower()
                if tl == "g.0":
                    g0_insns.add(iid)
                elif tl == "l.0":
                    l0_insns.add(iid)
            for n in insn.reduction_inames():
                iname_insns.setdefault(n, set()).add(iid)

    # Fast polyhedral legality certification preconditions (single O(1) check
    # replaces ~60 speculative Schedule._commit + _buildable_into builds).
    base_valid = _schedule_is_legally_valid(base_sched)
    sched_target = str(getattr(base_sched, "_target", "") or "").strip().lower()
    target_matches = (not is_gpu and sched_target in ("c", "wasm")) or (
        is_gpu and sched_target not in ("c", "wasm", "")
    )
    has_no_deps = (
        not getattr(base_sched, "_deps", ())
        and not getattr(base_sched, "_updates", ())
        and getattr(base_sched, "_deps_total", None) is None
    )
    has_ragged = any(
        any(getattr(t, "ragged", ())) for _, t in getattr(base_sched.term, "params", ())
    )
    has_device_zeros = bool(
        hasattr(base_sched, "_has_device_zeros") and base_sched._has_device_zeros()
    )
    has_complex_state = bool(
        getattr(base_sched, "_atomic", ())
        or getattr(base_sched, "_windows", {})
        or getattr(base_sched, "_parallel_reduce_temps", ())
        or getattr(base_sched.term, "scoped_temporaries", ())
    )
    single_stmt = len(getattr(base_sched.term, "stmts", ())) == 1
    fast_cert = bool(
        base_valid
        and entry is not None
        and target_matches
        and has_no_deps
        and single_stmt
        and not has_ragged
        and not has_device_zeros
        and not has_complex_state
    )
    order_set: set[str] = set(getattr(base_sched, "_order", ()))
    existing_inames: set[str] = (
        (set(entry.inames) if entry is not None else set())
        | order_set
        | set(reductions)
    )

    n_loops = len(active)
    lh_str = [str(lh) for lh, _ in active]
    loop_const_ext: list[int | None] = [None] * n_loops
    loop_max_ext: list[int | None] = [None] * n_loops
    loop_size_params: list[set[str]] = [set() for _ in range(n_loops)]
    loop_is_tagged = [False] * n_loops
    loop_is_hw_mapped = [False] * n_loops
    loop_is_reduction = [False] * n_loops
    loop_insns: list[set[str]] = [set() for _ in range(n_loops)]
    loop_single_order = [False] * n_loops
    loop_split_fast = [False] * n_loops
    loop_simd_fast = [False] * n_loops
    loop_red_exact = [False] * n_loops

    for idx, (lh, inames) in enumerate(active):
        loop_is_tagged[idx] = any(n in tags for n in inames)
        loop_is_hw_mapped[idx] = any(_is_gpu_hw_tag(tags.get(n)) for n in inames)
        loop_is_reduction[idx] = any(n in reductions for n in inames)
        for n in inames:
            loop_insns[idx].update(iname_insns.get(n, ()))

        if entry is not None:
            c_exts: list[int] = []
            m_exts: list[int] = []
            all_const = True
            all_bounded = True
            params: set[str] = set()
            for n in inames:
                ce, me, p = _iname_extent_and_params(entry, n, term_sizes)
                params.update(p)
                if ce is None:
                    all_const = False
                else:
                    c_exts.append(ce)
                if me is None:
                    all_bounded = False
                else:
                    m_exts.append(me)
            loop_const_ext[idx] = min(c_exts) if (all_const and c_exts) else None
            loop_max_ext[idx] = min(m_exts) if (all_bounded and m_exts) else None
            loop_size_params[idx] = params
        else:
            loop_size_params[idx] = set(term_sizes)

        is_sum_split = bool(getattr(lh, "sums", False) and not getattr(lh, "part", ()))
        if len(inames) == 1 and not is_sum_split:
            nm = inames[0]
            in_ord = nm in order_set
            in_red = nm in reductions
            loop_single_order[idx] = in_ord
            if in_red:
                rkey = reductions[nm]
                exact_red = (
                    rkey not in int_accs
                    and reduction_info.get(rkey, (None, "exact"))[1] == "exact"
                )
                loop_red_exact[idx] = exact_red
            else:
                exact_red = False
            names_free = (
                f"{nm}_outer" not in existing_inames
                and f"{nm}_inner" not in existing_inames
            )
            loop_split_fast[idx] = bool(
                fast_cert
                and not loop_is_tagged[idx]
                and names_free
                and (in_ord or in_red)
            )
            loop_simd_fast[idx] = bool(
                fast_cert
                and not is_gpu
                and not loop_is_tagged[idx]
                and (in_ord or (in_red and not exact_red))
            )

    candidates: list[LegalMove] = []

    def _reached_limit() -> bool:
        return max_moves is not None and len(candidates) >= max_moves

    def _add(
        name: str,
        desc: str,
        fn: Callable[[Any], Any],
        cat: str,
        guard: Guard | None = None,
        *,
        cert: bool = False,
    ) -> bool:
        if _reached_limit():
            return False
        if not cert:
            try:
                res = fn(base_sched)
            except (
                IllegalCast,
                UnbuildableSchedule,
                ValueError,
                TypeError,
                RuntimeError,
            ):
                return False
            if not _move_result_is_legally_valid(res, base_sched):
                return False
        candidates.append(LegalMove(name, desc, fn, cat, guard))
        return True

    # 0. Hardware-guided proposals from CalibratedDevice / HardwareProfile
    hw_split_factors: tuple[int, ...] = ()
    hw_tile_pairs: tuple[tuple[int, int], ...] = ()
    if device is not None and not _reached_limit():
        from loopty.perf.autotile import _infer_primary_dtype, derive_tile_plan

        hw_dtype = _infer_primary_dtype(base_sched)
        hw_target = (
            str(getattr(base_sched, "_target", "") or "").strip().lower()
            or ("opencl" if is_gpu else "c")
        )
        hw_plan = derive_tile_plan(device, dtype=hw_dtype, target=hw_target)

        # 0a. Full hardware-adaptive auto_tile(device) move
        _add(
            f"auto_tile_{hw_plan.mr}x{hw_plan.nr}_kc{hw_plan.kc}",
            f"Hardware-adaptive auto_tile({hw_plan.device_label}: "
            f"MRxNR={hw_plan.mr}x{hw_plan.nr}, MC={hw_plan.mc}, "
            f"KC={hw_plan.kc}, NC={hw_plan.nc})",
            lambda s, dev=device: s.auto_tile(dev),
            "autotile",
        )

        # 0b. Hardware-derived 2D micro-tile and cache-tile factors
        if not is_gpu:
            hw_tile_pairs = ((hw_plan.mr, hw_plan.nr),)
            hw_split_factors = tuple(
                dict.fromkeys(
                    f
                    for f in (hw_plan.simd_lanes, hw_plan.nr, hw_plan.mr, hw_plan.kc)
                    if f >= 2
                )
            )
        else:
            hw_tile_pairs = ((hw_plan.wg_m, hw_plan.wg_n),)
            hw_split_factors = tuple(
                dict.fromkeys(
                    f for f in (hw_plan.wg_m, hw_plan.kc) if f >= 2
                )
            )

        # 0c. Explicit 2D hardware-optimal micro-tile move on compatible outer loops
        if n_loops >= 2 and not _reached_limit():
            for ia in range(min(n_loops, 3)):
                if loop_is_tagged[ia] or loop_is_reduction[ia]:
                    continue
                for ib in range(ia + 1, min(n_loops, 3)):
                    if loop_is_tagged[ib] or loop_is_reduction[ib]:
                        continue
                    if entry is not None and not (loop_insns[ia] & loop_insns[ib]):
                        continue
                    la, lb = active[ia][0], active[ib][0]
                    sa, sb = lh_str[ia], lh_str[ib]
                    for tm_f, tn_f in hw_tile_pairs:
                        if _reached_limit():
                            return candidates
                        ext_a, ext_b = loop_max_ext[ia], loop_max_ext[ib]
                        if (ext_a is not None and ext_a <= tm_f) or (
                            ext_b is not None and ext_b <= tn_f
                        ):
                            continue
                        _add(
                            f"hw_tile_{sa}_{sb}_{tm_f}x{tn_f}",
                            f"Hardware-guided tile({sa}, {sb}, {tm_f}, {tn_f}) "
                            f"for {hw_plan.device_label}",
                            lambda s, a=la, b=lb, fm=tm_f, fn=tn_f: s.tile(
                                a, b, fm, fn
                            ),
                            "tiling",
                        )

    # 1. Tiling / splitting (skip tagged loops and oversized factors E <= k)
    base_splits = (4, 8, 16) if not is_gpu else (8, 16, 32)
    split_factors = tuple(dict.fromkeys((*hw_split_factors, *base_splits)))
    for idx, (lh, _inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx]:
            continue
        bound_ext, ls = loop_max_ext[idx], lh_str[idx]
        for factor in split_factors:
            if bound_ext is not None and bound_ext <= factor:
                continue
            ok = _add(
                f"split_{ls}_{factor}",
                f"Split loop {ls} by factor {factor}",
                lambda s, h=lh, f=factor: s.split(h, f),
                "tiling",
                cert=loop_split_fast[idx],
            )
            if not ok and not loop_split_fast[idx]:
                break
            if _reached_limit():
                return candidates

    # 2D tiling across pairs of compatible untagged outer loops
    if n_loops >= 2 and not _reached_limit():
        for ia in range(min(n_loops, 3)):
            if loop_is_tagged[ia]:
                continue
            ext_a = loop_max_ext[ia]
            for ib in range(ia + 1, min(n_loops, 3)):
                if loop_is_tagged[ib] or (
                    entry is not None and not (loop_insns[ia] & loop_insns[ib])
                ):
                    continue
                ext_b = loop_max_ext[ib]
                la, lb, sa, sb = active[ia][0], active[ib][0], lh_str[ia], lh_str[ib]
                p_cert = bool(
                    loop_split_fast[ia]
                    and loop_split_fast[ib]
                    and loop_single_order[ia]
                    and loop_single_order[ib]
                )
                for tf in (8, 16):
                    if (ext_a is not None and ext_a <= tf) or (
                        ext_b is not None and ext_b <= tf
                    ):
                        continue
                    ok = _add(
                        f"tile_{sa}_{sb}_{tf}",
                        f"Tile loops ({sa}, {sb}) by ({tf}, {tf})",
                        lambda s, a=la, b=lb, f=tf: s.tile(a, b, f, f),
                        "tiling",
                        cert=p_cert,
                    )
                    if not ok and not p_cert:
                        break
                    if _reached_limit():
                        return candidates

    # 2. Vectorization & unrolling
    for idx, (lh, inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx]:
            continue
        bound_ext, ls = loop_max_ext[idx], lh_str[idx]
        if not is_gpu:
            if not loop_red_exact[idx]:
                _add(
                    f"simd_{ls}",
                    f"Mark loop {ls} for SIMD vectorization",
                    lambda s, h=lh: s.simd(h),
                    "vectorization",
                    cert=loop_simd_fast[idx],
                )
                v_cert = loop_split_fast[idx] and loop_simd_fast[idx]
                for w in (4, 8):
                    if bound_ext is not None and bound_ext < w:
                        continue
                    ok = _add(
                        f"vectorize_{ls}_{w}",
                        f"Vectorize loop {ls} with width {w}",
                        lambda s, h=lh, ww=w: s.vectorize(h, ww),
                        "vectorization",
                        cert=v_cert,
                    )
                    if not ok and not v_cert:
                        break
        elif (
            not loop_is_reduction[idx]
            and entry is not None
            and all(_is_unit_stride_gpu_loop(entry, n) for n in inames)
        ):
            for w in (2, 4):
                if bound_ext is not None and (bound_ext < w or bound_ext % w != 0):
                    continue
                _add(
                    f"vectorize_{ls}_{w}",
                    f"Vectorize inner unit-stride loop {ls} (width {w})",
                    lambda s, h=lh, ww=w: s.vectorize(h, ww),
                    "vectorization",
                )
        for uf in (2, 4):
            if bound_ext is not None and bound_ext <= uf:
                continue
            ok = _add(
                f"unroll_{ls}_{uf}",
                f"Unroll loop {ls} by factor {uf}",
                lambda s, h=lh, f=uf: s.unroll(h, f),
                "unrolling",
                cert=loop_split_fast[idx],
            )
            if not ok and not loop_split_fast[idx]:
                break
            if _reached_limit():
                return candidates

    # 3. Parallelism (skip already-mapped loops and occupied GPU axes)
    for idx, (lh, _inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx] or loop_is_hw_mapped[idx]:
            continue
        ls = lh_str[idx]
        if not is_gpu:
            if not loop_is_reduction[idx]:
                _add(
                    f"parallel_{ls}",
                    f"Parallelize loop {ls} across host threads",
                    lambda s, h=lh: s.parallel(h),
                    "parallelism",
                    cert=fast_cert and loop_single_order[idx],
                )
        else:
            mi = loop_insns[idx]
            g_cert = bool(
                fast_cert and loop_single_order[idx] and not loop_is_reduction[idx]
            )
            if (
                not loop_is_reduction[idx]
                and not (mi & g0_insns)
                and (not all_insns or all_insns <= (mi | g0_insns))
            ):
                _add(
                    f"on_groups_{ls}",
                    f"Map loop {ls} to GPU work-groups",
                    lambda s, h=lh: s.on_groups(h),
                    "parallelism",
                    cert=g_cert,
                )
            if not (mi & l0_insns) and (not all_insns or all_insns <= (mi | l0_insns)):
                _add(
                    f"on_items_{ls}",
                    f"Map loop {ls} to GPU work-items",
                    lambda s, h=lh: s.on_items(h),
                    "parallelism",
                    cert=g_cert,
                )

    # 4. Local memory staging for read-reused arrays (+1 bank-conflict padding)
    if is_gpu and not has_any_local_item_tag and not _reached_limit():
        arr_handles = getattr(getattr(base_sched, "_source", None), "arrays", None)
        if arr_handles is not None:
            written = {s.assignee.array for s in getattr(base_sched.term, "stmts", ())}
            coords = getattr(getattr(base_sched, "_layout", None), "coords", {})
            outermost = {c[0] for c in coords.values() if c}
            elig = [
                (lh, inames)
                for i, (lh, inames) in enumerate(active)
                if not loop_is_reduction[i]
                and (not outermost or any(n in outermost for n in inames))
            ]
            grp = [
                (lh, inames)
                for lh, inames in elig
                if any(
                    str(tags.get(n, "")).strip().lower().startswith("g.")
                    for n in inames
                )
            ]
            at_cands = (grp or elig)[:2]
            for pname, ptype in base_sched.term.params:
                if _reached_limit():
                    return candidates
                if (
                    not hasattr(ptype, "axes")
                    or pname in written
                    or not hasattr(arr_handles, pname)
                ):
                    continue
                ah = getattr(arr_handles, pname)
                for lh, inames in at_cands:
                    if _reached_limit():
                        return candidates
                    if entry is not None and not _array_read_reused_at(
                        entry, pname, inames
                    ):
                        continue
                    pad_retry = False
                    try:
                        res_pad = base_sched.cache_local(ah, at=lh, pad=1)
                        if _move_result_is_legally_valid(res_pad, base_sched):
                            _add(
                                f"cache_local_{pname}_at_{lh}_pad1",
                                f"Stage read-reused array {pname} in local/shared "
                                f"memory at {lh} with +1 bank-conflict padding",
                                lambda s, a=ah, h=lh: s.cache_local(a, at=h, pad=1),
                                "memory",
                                cert=True,
                            )
                            continue
                        pad_retry = True
                    except (
                        IllegalCast,
                        UnbuildableSchedule,
                        ValueError,
                        TypeError,
                        RuntimeError,
                    ) as exc:
                        if "pad" in str(exc).lower():
                            pad_retry = True
                    if pad_retry and not _reached_limit():
                        _add(
                            f"cache_local_{pname}_at_{lh}",
                            f"Stage read-reused array {pname} in local/shared "
                            f"memory at {lh}",
                            lambda s, a=ah, h=lh: s.cache_local(a, at=h),
                            "memory",
                        )

    # 5. Timsort-style checked guarded specializations (divisible, exact small-N,
    #    accumulation unroll, and 2D tiled fast paths)
    if include_guarded and not _reached_limit():
        seen_gp: set[tuple[Any, ...]] = set()

        # Collect concrete shape frequencies from optional WorkloadSuite
        suite_param_weights: dict[str, dict[int, float]] = {}
        if suite is not None:
            for case in suite.cases:
                for p, v in case.shapes.items():
                    if v > 0:
                        bucket = suite_param_weights.setdefault(p, {})
                        bucket[v] = bucket.get(v, 0.0) + case.weight

        for idx, (lh, _inames) in enumerate(active):
            if _reached_limit():
                return candidates
            if loop_is_tagged[idx] or loop_max_ext[idx] is not None:
                continue
            mi = loop_insns[idx]
            if is_gpu and (
                loop_is_reduction[idx]
                or bool(mi & g0_insns)
                or bool(mi & l0_insns)
                or (
                    bool(all_insns)
                    and not (
                        all_insns <= (mi | g0_insns) and all_insns <= (mi | l0_insns)
                    )
                )
            ):
                continue
            if not is_gpu and loop_red_exact[idx]:
                continue
            s_cert = (
                loop_split_fast[idx] and loop_simd_fast[idx]
                if not is_gpu
                else (
                    loop_split_fast[idx]
                    and loop_single_order[idx]
                    and not loop_is_reduction[idx]
                )
            )
            ls = lh_str[idx]
            for pname in sorted(loop_size_params[idx]):
                observed = suite_param_weights.get(pname, {})
                # 5a. Workload-driven exact small-N / constant-bound full unroll
                if not is_gpu and observed:
                    small_vals = sorted(
                        (v for v in observed if 2 <= v <= 16),
                        key=lambda v: (-observed[v], v),
                    )[:3]
                    for sv in small_vals:
                        if _reached_limit():
                            return candidates
                        key_eq = ("eq_unroll", ls, pname, sv)
                        if key_eq in seen_gp:
                            continue
                        seen_gp.add(key_eq)
                        g_eq = Eq(pname, sv)
                        lbl_eq = f"{pname}_eq{sv}_unroll"

                        def _spec_eq(
                            s: Any,
                            h: Any = lh,
                            gd: Any = g_eq,
                            lb: str = lbl_eq,
                        ) -> Any:
                            return s.specialize_when(
                                gd, lambda br: br.unroll(h), label=lb
                            )

                        _add(
                            f"specialize_eq_{pname}_{sv}_unroll_{ls}",
                            f"Specialize when {pname} == {sv}: "
                            f"unroll({ls}) + fallback",
                            _spec_eq,
                            "guarded_specialization",
                            g_eq,
                        )

                # 5b. Divisible fast paths (default (8, 16) plus observed factors)
                div_factors: list[int] = [8, 16]
                if observed:
                    for extra_w in (4, 32):
                        if any(v >= extra_w and v % extra_w == 0 for v in observed):
                            div_factors.append(extra_w)

                for w in div_factors:
                    if _reached_limit():
                        return candidates
                    if (ls, pname, w) in seen_gp:
                        continue
                    seen_gp.add((ls, pname, w))
                    g, lbl = Divisible(pname, w), f"{pname}_div{w}"
                    if not is_gpu:

                        def _spec(
                            s: Any, h: Any = lh, f: int = w, gd: Any = g, lb: str = lbl
                        ) -> Any:
                            return s.specialize_when(
                                gd, lambda br: br.split(h, f).simd(h.inner), label=lb
                            )

                        desc = (
                            f"Specialize when {pname} % {w} == 0: "
                            f"split({ls}, {w}) + simd({ls}.inner) + fallback"
                        )
                    else:

                        def _spec(
                            s: Any, h: Any = lh, f: int = w, gd: Any = g, lb: str = lbl
                        ) -> Any:
                            return s.specialize_when(
                                gd,
                                lambda br: (
                                    br.split(h, f).on_groups(h.outer).on_items(h.inner)
                                ),
                                label=lb,
                            )

                        desc = (
                            f"Specialize when {pname} % {w} == 0: "
                            f"split({ls}, {w}) + GPU groups/items + fallback"
                        )
                    added_simd = _add(
                        f"specialize_div_{pname}_{w}_{ls}",
                        desc,
                        _spec,
                        "guarded_specialization",
                        g,
                        cert=s_cert and w in (8, 16),
                    )
                    # Also offer split + inner unroll on CPU (essential for
                    # carried-accumulation / reduction / integer-matrix loops
                    # where SIMD on the accumulation axis is illegal!)
                    if not is_gpu and (not added_simd or suite is not None) and w <= 16:
                        if _reached_limit():
                            return candidates
                        lbl_u = f"{pname}_div{w}_unroll"

                        def _spec_unroll(
                            s: Any,
                            h: Any = lh,
                            f: int = w,
                            gd: Any = g,
                            lb: str = lbl_u,
                        ) -> Any:
                            return s.specialize_when(
                                gd, lambda br: br.split(h, f).unroll(h.inner), label=lb
                            )

                        _add(
                            f"specialize_div_{pname}_{w}_unroll_{ls}",
                            f"Specialize when {pname} % {w} == 0: "
                            f"split({ls}, {w}) + unroll({ls}.inner) + fallback",
                            _spec_unroll,
                            "guarded_specialization",
                            g,
                        )

        # 5c. Workload-driven 2D tiled guarded fast paths when suite is supplied
        if suite is not None and not is_gpu and n_loops >= 2 and not _reached_limit():
            for ia in range(min(n_loops, 3)):
                if loop_is_tagged[ia] or loop_max_ext[ia] is not None:
                    continue
                for ib in range(ia + 1, min(n_loops, 3)):
                    if loop_is_tagged[ib] or loop_max_ext[ib] is not None:
                        continue
                    if entry is not None and not (loop_insns[ia] & loop_insns[ib]):
                        continue
                    la, lb = active[ia][0], active[ib][0]
                    sa, sb = lh_str[ia], lh_str[ib]
                    for pa in sorted(loop_size_params[ia]):
                        for pb in sorted(loop_size_params[ib]):
                            if pa == pb:
                                continue
                            obs_a = suite_param_weights.get(pa, {})
                            obs_b = suite_param_weights.get(pb, {})
                            for tf in (8, 16):
                                if _reached_limit():
                                    return candidates
                                if not (
                                    any(v >= tf and v % tf == 0 for v in obs_a)
                                    and any(v >= tf and v % tf == 0 for v in obs_b)
                                ):
                                    continue
                                g2d = All(Divisible(pa, tf), Divisible(pb, tf))
                                lbl2d = f"{pa}_{pb}_tile{tf}"

                                def _spec_2d(
                                    s: Any,
                                    ha: Any = la,
                                    hb: Any = lb,
                                    f: int = tf,
                                    gd: Any = g2d,
                                    lb2: str = lbl2d,
                                ) -> Any:
                                    return s.specialize_when(
                                        gd,
                                        lambda br: br.tile(ha, hb, f, f),
                                        label=lb2,
                                    )

                                _add(
                                    f"specialize_tile2d_{pa}_{pb}_{tf}_{sa}_{sb}",
                                    f"Specialize when {pa} % {tf} == 0 & "
                                    f"{pb} % {tf} == 0: tile({sa}, {sb}, {tf}, {tf})",
                                    _spec_2d,
                                    "guarded_specialization",
                                    g2d,
                                )

    return candidates


# }}}


# {{{ Parity verification & MAP-Elites EvolutionLedger


@dataclass(frozen=True)
class ParityCheck:
    """Result of numerical parity verification between candidate and reference."""

    passed: bool
    max_abs_error: float
    per_output_error: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def __bool__(self) -> bool:
        return self.passed


def _clone_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    import numpy as np

    from loopty.ir.arr import Arr

    cloned: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, Arr):
            cloned[k] = Arr.from_numpy(np.array(v.numpy(), copy=True))
        elif isinstance(v, np.ndarray):
            cloned[k] = np.array(v, copy=True)
        else:
            cloned[k] = copy.deepcopy(v)
    return cloned


def _as_numpy(val: Any) -> Any:
    import numpy as np

    return (
        np.asarray(val.numpy())
        if callable(getattr(val, "numpy", None))
        else np.asarray(val)
    )


def _resolve_callable(obj: Any, target: str | None, role: str) -> Callable[..., Any]:
    if isinstance(obj, DispatchSchedule):
        return obj.compiled(target=target) if target else obj.compiled()
    if callable(getattr(obj, "compiled", None)):
        sched = (
            obj.retarget(target)
            if target is not None and getattr(obj, "target", None) != target
            else obj
        )
        return sched.compiled()
    if callable(obj):
        return obj
    raise TypeError(f"unsupported {role} type {type(obj).__name__}")


def verify_parity(
    candidate: Any,
    reference: Any,
    inputs: Mapping[str, Any] | WorkloadCase,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    target: str | None = None,
    seed: int = 0,
) -> ParityCheck:
    """Verify numerical parity of ``candidate`` against ``reference`` on ``inputs``."""
    import numpy as np

    if isinstance(inputs, WorkloadCase):
        term_src = (
            candidate
            if hasattr(candidate, "term") or hasattr(candidate, "params")
            else reference
        )
        base_inputs = inputs.make_inputs(term_src, seed=seed)
    else:
        base_inputs = dict(inputs)

    cand_in, ref_in = _clone_inputs(base_inputs), _clone_inputs(base_inputs)
    cand_out = _resolve_callable(candidate, target, "candidate")(**cand_in)
    ref_out = _resolve_callable(reference, target, "reference")(**ref_in)

    term = getattr(candidate, "term", getattr(reference, "term", None))
    out_names: set[str] = set()
    for ret in (cand_out, ref_out):
        if isinstance(ret, Mapping):
            out_names.update(ret.keys())
    if not out_names and term is not None:
        out_names.update(stmt.assignee.array for stmt in getattr(term, "stmts", ()))
    if not out_names:
        out_names.update(
            k
            for k, v in cand_in.items()
            if hasattr(v, "numpy") or isinstance(v, np.ndarray)
        )

    per_output: dict[str, float] = {}
    max_err = 0.0
    all_ok = True
    failed: list[str] = []

    for name in sorted(out_names):
        c_val = (
            cand_out[name]
            if isinstance(cand_out, Mapping) and name in cand_out
            else cand_in[name]
        )
        r_val = (
            ref_out[name]
            if isinstance(ref_out, Mapping) and name in ref_out
            else ref_in[name]
        )
        c_arr, r_arr = _as_numpy(c_val), _as_numpy(r_val)
        if c_arr.shape != r_arr.shape:
            all_ok = False
            per_output[name] = float("inf")
            failed.append(f"{name} (shape {c_arr.shape} != {r_arr.shape})")
            continue
        if c_arr.size == 0:
            per_output[name] = 0.0
            continue
        err = float(np.max(np.abs(c_arr.astype(np.float64) - r_arr.astype(np.float64))))
        per_output[name] = err
        max_err = max(max_err, err)
        if not bool(np.allclose(c_arr, r_arr, rtol=rtol, atol=atol)):
            all_ok = False
            failed.append(f"{name} (max_abs_err={err:.3e})")

    return ParityCheck(
        passed=all_ok,
        max_abs_error=max_err,
        per_output_error=per_output,
        reason="" if all_ok else f"parity mismatch on {', '.join(failed)}",
    )


def _infer_higher_is_better(metric: str) -> bool:
    m = metric.strip().lower()
    return not any(tok in m for tok in _LOWER_IS_BETTER_TOKENS)


@dataclass(frozen=True)
class EvolutionEntry:
    """One verified candidate entry in a MAP-Elites :class:`EvolutionLedger`."""

    regime_key: str
    metric: str
    schedule: Any
    score: float
    higher_is_better: bool = True
    guard: Guard | None = None
    label: str = ""
    parity_verified: bool = False
    max_abs_error: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    recorded_at: float = field(default_factory=time.time)

    def beats(self, other: EvolutionEntry) -> bool:
        return (
            self.score > other.score
            if self.higher_is_better
            else self.score < other.score
        )


class EvolutionLedger:
    """MAP-Elites ledger for verified schedules across ``(regime, metric)`` cells."""

    def __init__(self, *, default_metric: str = "latency_ms") -> None:
        self._default_metric = default_metric
        self._cells: dict[tuple[str, str], EvolutionEntry] = {}
        self._history: list[EvolutionEntry] = []

    @property
    def default_metric(self) -> str:
        return self._default_metric

    @property
    def cells(self) -> dict[tuple[str, str], EvolutionEntry]:
        return dict(self._cells)

    @property
    def history(self) -> tuple[EvolutionEntry, ...]:
        return tuple(self._history)

    def __len__(self) -> int:
        return len(self._cells)

    def record(
        self,
        regime_key: str,
        schedule: Any,
        *,
        metric: str | None = None,
        score: float,
        higher_is_better: bool | None = None,
        guard: Guard | None = None,
        label: str = "",
        metrics: Mapping[str, float] | None = None,
        provenance: Mapping[str, Any] | None = None,
        verify_against: Any = None,
        verify_inputs: Mapping[str, Any] | WorkloadCase | None = None,
        rtol: float = 1e-4,
        atol: float = 1e-5,
        require_parity: bool = False,
    ) -> EvolutionEntry | None:
        """Record a candidate schedule into the ``(regime_key, metric)`` cell."""
        if not _schedule_is_legally_valid(schedule):
            return None

        eff_metric = metric or self._default_metric
        hib = (
            _infer_higher_is_better(eff_metric)
            if higher_is_better is None
            else bool(higher_is_better)
        )

        parity_ok = False
        max_err: float | None = None
        if verify_inputs is not None:
            ref = verify_against
            if ref is None:
                ref = getattr(schedule, "_source", None)
                if ref is None and isinstance(schedule, DispatchSchedule):
                    ref = getattr(schedule.fallback, "_source", schedule.fallback)
            if ref is None:
                raise ValueError(
                    "verify_inputs provided but no reference could be inferred; "
                    "pass verify_against=..."
                )
            chk = verify_parity(schedule, ref, verify_inputs, rtol=rtol, atol=atol)
            if not chk.passed:
                return None
            parity_ok, max_err = True, chk.max_abs_error
        elif require_parity:
            raise ValueError(
                "require_parity=True requires verify_inputs "
                "(and optionally verify_against)"
            )

        all_metrics = {str(k): float(v) for k, v in (metrics or {}).items()}
        all_metrics.setdefault(eff_metric, float(score))
        prov = dict(provenance or {})
        if hasattr(schedule, "history"):
            prov.setdefault("schedule_history", tuple(getattr(schedule, "history", ())))
        if hasattr(schedule, "target"):
            prov.setdefault("target", str(schedule.target))
        if guard is not None:
            prov.setdefault("guard", str(guard))

        entry = EvolutionEntry(
            regime_key=str(regime_key),
            metric=eff_metric,
            schedule=schedule,
            score=float(score),
            higher_is_better=hib,
            guard=guard,
            label=label or f"{regime_key}:{eff_metric}",
            parity_verified=parity_ok,
            max_abs_error=max_err,
            metrics=all_metrics,
            provenance=prov,
        )
        self._history.append(entry)
        cell_key = (entry.regime_key, entry.metric)
        existing = self._cells.get(cell_key)
        if existing is None or entry.beats(existing):
            self._cells[cell_key] = entry
        return entry

    def best_for(
        self,
        case: WorkloadCase | str,
        *,
        metric: str | None = None,
    ) -> EvolutionEntry | None:
        """Return the winning elite entry for ``case`` (by name or matching guard)."""
        key = case.name if isinstance(case, WorkloadCase) else str(case)
        eff_metric = metric or self._default_metric

        direct = self._cells.get((key, eff_metric))
        if direct is not None:
            return direct
        if metric is None:
            for (rk, _m), entry in self._cells.items():
                if rk == key:
                    return entry
        if isinstance(case, WorkloadCase):
            matching = [
                entry
                for (_rk, m), entry in self._cells.items()
                if (metric is None or m == metric)
                and entry.guard is not None
                and entry.guard.eval_runtime(case.shapes)
            ]
            if matching:
                best = matching[0]
                for cand in matching[1:]:
                    if cand.metric == best.metric and cand.beats(best):
                        best = cand
                return best
        return None

    def pareto_front(
        self,
        *,
        regime_key: str | None = None,
        objectives: Sequence[tuple[str, bool]] | Mapping[str, bool] | None = None,
    ) -> list[EvolutionEntry]:
        """Return the non-dominated Pareto front across recorded elite entries."""
        pool = [
            e
            for e in self._cells.values()
            if regime_key is None or e.regime_key == regime_key
        ]
        if not pool:
            return []

        if objectives is None:
            obj_map: dict[str, bool] = {}
            for e in pool:
                obj_map.setdefault(e.metric, e.higher_is_better)
                for mname in e.metrics:
                    obj_map.setdefault(mname, _infer_higher_is_better(mname))
            obj_list = list(obj_map.items())
        elif isinstance(objectives, Mapping):
            obj_list = [(str(k), bool(v)) for k, v in objectives.items()]
        else:
            obj_list = [(str(k), bool(v)) for k, v in objectives]

        if not obj_list:
            return list(pool)
        eligible = [e for e in pool if all(m in e.metrics for m, _ in obj_list)]

        def _dominates(a: EvolutionEntry, b: EvolutionEntry) -> bool:
            better = False
            for m, hib in obj_list:
                va, vb = a.metrics[m], b.metrics[m]
                if (va < vb) if hib else (va > vb):
                    return False
                if (va > vb) if hib else (va < vb):
                    better = True
            return better

        return [
            cand
            for i, cand in enumerate(eligible)
            if not any(
                _dominates(other, cand) for j, other in enumerate(eligible) if j != i
            )
        ]

    def compile_dispatcher(
        self,
        suite: WorkloadSuite,
        base_schedule: Any,
        *,
        metric: str | None = None,
        name: str | None = None,
        fallback_transform: Callable[[Any], Any] | None = None,
    ) -> DispatchSchedule:
        """Synthesize a verified :class:`DispatchSchedule` for ``suite``."""
        if not isinstance(suite, WorkloadSuite):
            raise TypeError(
                "compile_dispatcher expects a WorkloadSuite, "
                f"got {type(suite).__name__}"
            )
        fallback = (
            fallback_transform(base_schedule)
            if fallback_transform is not None
            else base_schedule
        )
        ordered_cases = sorted(
            enumerate(suite.cases), key=lambda item: (-item[1].weight, item[0])
        )
        branches: list[DispatchBranch] = []
        seen_guard_keys: set[str] = set()

        for _idx, case in ordered_cases:
            winner = self.best_for(case, metric=metric)
            if winner is None:
                continue
            win_sched = winner.schedule
            if isinstance(win_sched, DispatchSchedule):
                matched = next(
                    (
                        br
                        for br in win_sched.branches
                        if br.guard.eval_runtime(case.shapes)
                    ),
                    None,
                )
                if matched is not None:
                    guard, branch_sched, cert = (
                        matched.guard,
                        matched.schedule,
                        matched.certificate,
                    )
                else:
                    guard = (
                        winner.guard if winner.guard is not None else case.to_guard()
                    )
                    branch_sched, cert = win_sched.fallback, None
            else:
                guard = (
                    winner.guard
                    if winner.guard is not None
                    and winner.guard.eval_runtime(case.shapes)
                    else case.to_guard()
                )
                branch_sched = win_sched
                cert = {
                    "regime_key": winner.regime_key,
                    "metric": winner.metric,
                    "score": winner.score,
                    "parity_verified": winner.parity_verified,
                    "max_abs_error": winner.max_abs_error,
                }

            g_key = str(guard)
            if g_key in seen_guard_keys:
                continue
            seen_guard_keys.add(g_key)
            branches.append(
                DispatchBranch(
                    guard=guard,
                    schedule=branch_sched,
                    label=winner.label or case.name,
                    certificate=cert,
                )
            )

        return DispatchSchedule(
            branches=branches,
            fallback=fallback,
            name=name or f"{getattr(fallback.term, 'name', 'kernel')}_evolved_dispatch",
            base_schedule=base_schedule,
        )


# }}}


# {{{ Verified Fast-Path Evolutionary Search (Mutation, Crossover, Fitness)


def _guard_specificity_key(guard: Guard) -> tuple[int, int, str]:
    """Sort key placing narrower/more specific guards before broader ones."""
    if isinstance(guard, Eq):
        return (0, 0, str(guard))
    if isinstance(guard, All):
        has_eq = any(isinstance(g, Eq) for g in guard.guards)
        has_rt = any(not g.is_presburger for g in guard.guards)
        return (1 if (has_eq or has_rt) else 2, -len(guard.guards), str(guard))
    if isinstance(guard, Compare | LinearGuard):
        return (2, 0, str(guard))
    if isinstance(guard, RangeBound):
        span = (
            (guard.hi - (guard.lo or 0))
            if guard.hi is not None
            else 10**9
        )
        return (3, span, str(guard))
    if isinstance(guard, Divisible):
        return (4, -guard.factor, str(guard))
    return (5, 0, str(guard))


def _order_branches_by_specificity(
    branches: Sequence[DispatchBranch],
) -> tuple[DispatchBranch, ...]:
    """Deduplicate by guard string and sort narrower fast-path guards first."""
    dedup: dict[str, DispatchBranch] = {}
    for br in branches:
        key = str(br.guard)
        if key not in dedup:
            dedup[key] = br
    return tuple(
        sorted(dedup.values(), key=lambda b: _guard_specificity_key(b.guard))
    )


def _as_dispatch(sched_or_dispatch: Any) -> DispatchSchedule:
    if isinstance(sched_or_dispatch, DispatchSchedule):
        return sched_or_dispatch
    return DispatchSchedule(
        branches=(),
        fallback=sched_or_dispatch,
        base_schedule=sched_or_dispatch,
    )


def _dispatch_signature(disp: DispatchSchedule) -> tuple[Any, ...]:
    br_sig = tuple(
        (str(b.guard), tuple(getattr(b.schedule, "history", ())))
        for b in disp.branches
    )
    fb_sig = tuple(getattr(disp.fallback, "history", ()))
    return (br_sig, fb_sig)


def _active_branch_for_case(
    sched_or_dispatch: Any, case: WorkloadCase
) -> tuple[str, Any]:
    if not isinstance(sched_or_dispatch, DispatchSchedule):
        return "general", sched_or_dispatch
    for br in sched_or_dispatch.branches:
        if br.guard.eval_runtime(case.shapes):
            return br.label, br.schedule
    return "fallback", sched_or_dispatch.fallback


def mutate_dispatch(
    sched_or_dispatch: Any,
    *,
    suite: WorkloadSuite | None = None,
    target: str = "cpu",
    rng: random.Random | None = None,
    max_branches: int = 4,
    candidate_moves: Sequence[LegalMove] | None = None,
    device: Any = None,
) -> DispatchSchedule | None:
    """Apply one verified mutation operator to ``sched_or_dispatch``.

    Mutation operators (all guaranteed buildable, ISL-verified, 0 ``REFUTED``):
      1. ``add_branch``: attach a legal guarded fast-path branch from ``legal_moves``
      2. ``refine_branch``: apply a legal unguarded transform to an existing branch
      3. ``refine_fallback``: apply a legal unguarded transform to the fallback
      4. ``prune_branch``: drop one specialized branch to simplify dispatch
      5. ``swap_priority``: swap priority order of two specialized branches
    """
    from loopty.schedule import IllegalCast, UnbuildableSchedule

    gen = rng if rng is not None else random.Random()
    disp = _as_dispatch(sched_or_dispatch)
    base = disp._base_schedule

    moves = (
        list(candidate_moves)
        if candidate_moves is not None
        else legal_moves(
            base, target=target, include_guarded=True, suite=suite, device=device
        )
    )
    guarded_moves = [m for m in moves if m.category == "guarded_specialization"]
    existing_guards = {str(b.guard) for b in disp.branches}

    ops: list[str] = []
    if len(disp.branches) < max_branches and guarded_moves:
        ops.extend(["add_branch", "add_branch", "add_branch"])
    if disp.branches:
        ops.extend(["refine_branch", "refine_branch"])
    ops.append("refine_fallback")
    if len(disp.branches) >= 2:
        ops.extend(["prune_branch", "swap_priority"])
    gen.shuffle(ops)

    tried: set[str] = set()
    for op in ops:
        if op in tried:
            continue
        tried.add(op)
        try:
            if op == "add_branch":
                avail = [
                    m
                    for m in guarded_moves
                    if m.guard is not None and str(m.guard) not in existing_guards
                ]
                if not avail:
                    continue
                mv = gen.choice(avail)
                single_disp = mv.apply(base)
                if (
                    not isinstance(single_disp, DispatchSchedule)
                    or not single_disp.branches
                ):
                    continue
                merged_branches = _order_branches_by_specificity(
                    (*disp.branches, single_disp.branches[0])
                )[:max_branches]
                child = DispatchSchedule(
                    branches=merged_branches,
                    fallback=disp.fallback,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
            elif op == "refine_branch":
                b_idx = gen.randrange(len(disp.branches))
                br = disp.branches[b_idx]
                br_moves = legal_moves(
                    br.schedule,
                    target=target,
                    include_guarded=False,
                    max_moves=24,
                )
                if not br_moves:
                    continue
                # Prioritize high-leverage transforms (parallel, SIMD, unroll)
                hi_moves = [
                    m
                    for m in br_moves
                    if m.category in ("parallelism", "vectorization", "unrolling")
                ]
                use_hi = bool(hi_moves) and gen.random() < 0.75
                mv = gen.choice(hi_moves if use_hi else br_moves)
                new_sched = mv.apply(br.schedule)
                new_branches = list(disp.branches)
                new_branches[b_idx] = DispatchBranch(
                    guard=br.guard,
                    schedule=new_sched,
                    label=br.label,
                    certificate=br.certificate,
                )
                child = DispatchSchedule(
                    branches=new_branches,
                    fallback=disp.fallback,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
            elif op == "refine_fallback":
                fb_moves = legal_moves(
                    disp.fallback,
                    target=target,
                    include_guarded=False,
                    max_moves=12,
                )
                if not fb_moves:
                    continue
                mv = gen.choice(fb_moves)
                new_fb = mv.apply(disp.fallback)
                child = DispatchSchedule(
                    branches=disp.branches,
                    fallback=new_fb,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
            elif op == "prune_branch":
                drop_idx = gen.randrange(len(disp.branches))
                kept = tuple(
                    b for i, b in enumerate(disp.branches) if i != drop_idx
                )
                child = DispatchSchedule(
                    branches=kept,
                    fallback=disp.fallback,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
            else:  # swap_priority
                i, j = gen.sample(range(len(disp.branches)), 2)
                swapped = list(disp.branches)
                swapped[i], swapped[j] = swapped[j], swapped[i]
                child = DispatchSchedule(
                    branches=swapped,
                    fallback=disp.fallback,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
        except (
            IllegalCast,
            UnbuildableSchedule,
            UnsoundSpecialization,
            ValueError,
            TypeError,
            RuntimeError,
        ):
            continue

        if _schedule_is_legally_valid(child) and _dispatch_signature(
            child
        ) != _dispatch_signature(disp):
            return child
    return None


def crossover_dispatch(
    parent_a: DispatchSchedule,
    parent_b: DispatchSchedule,
    *,
    max_branches: int = 4,
    rng: random.Random | None = None,
) -> DispatchSchedule | None:
    """Combine specialized branches from two parent :class:`DispatchSchedule`s.

    Deduplicates matching guards, orders narrower fast paths first, and
    re-verifies ISL coverage + equivalence + ``0 REFUTED`` obligations.
    """
    from loopty.schedule import IllegalCast, UnbuildableSchedule

    gen = rng if rng is not None else random.Random()
    pa = _as_dispatch(parent_a)
    pb = _as_dispatch(parent_b)
    base = pa._base_schedule

    by_guard: dict[str, list[DispatchBranch]] = {}
    for br in (*pa.branches, *pb.branches):
        by_guard.setdefault(str(br.guard), []).append(br)

    chosen: list[DispatchBranch] = []
    for variants in by_guard.values():
        chosen.append(variants[0] if len(variants) == 1 else gen.choice(variants))

    ordered = _order_branches_by_specificity(chosen)[:max_branches]
    fallback = gen.choice((pa.fallback, pb.fallback))

    try:
        child = DispatchSchedule(
            branches=ordered,
            fallback=fallback,
            name=pa.name,
            base_schedule=base,
            verify_equivalence=True,
        )
    except (
        IllegalCast,
        UnbuildableSchedule,
        UnsoundSpecialization,
        ValueError,
        TypeError,
        RuntimeError,
    ):
        return None
    return child if _schedule_is_legally_valid(child) else None


@dataclass(frozen=True)
class WorkloadFitness:
    """Workload-profiled evaluation of a schedule or :class:`DispatchSchedule`."""

    weighted_score_us: float
    per_case_us: dict[str, float]
    per_case_branch: dict[str, str]
    parity_passed: bool
    max_abs_error: float
    zero_refuted: bool
    mode: str
    branch_hits: dict[str, int] = field(default_factory=dict)


def _check_outputs_against_reference(
    cand_out: Any,
    cand_in: Mapping[str, Any],
    ref_outputs: Mapping[str, Any],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> ParityCheck:
    """Compare candidate outputs against precomputed reference arrays."""
    import numpy as np

    per_output: dict[str, float] = {}
    max_err = 0.0
    all_ok = True
    failed: list[str] = []
    for name in sorted(ref_outputs):
        c_val = (
            cand_out[name]
            if isinstance(cand_out, Mapping) and name in cand_out
            else cand_in[name]
        )
        c_arr, r_arr = _as_numpy(c_val), _as_numpy(ref_outputs[name])
        if c_arr.shape != r_arr.shape:
            all_ok = False
            per_output[name] = float("inf")
            failed.append(f"{name} (shape {c_arr.shape} != {r_arr.shape})")
            continue
        if c_arr.size == 0:
            per_output[name] = 0.0
            continue
        err = float(
            np.max(np.abs(c_arr.astype(np.float64) - r_arr.astype(np.float64)))
        )
        per_output[name] = err
        max_err = max(max_err, err)
        if not bool(np.allclose(c_arr, r_arr, rtol=rtol, atol=atol)):
            all_ok = False
            failed.append(f"{name} (max_abs_err={err:.3e})")
    return ParityCheck(
        passed=all_ok,
        max_abs_error=max_err,
        per_output_error=per_output,
        reason="" if all_ok else f"parity mismatch on {', '.join(failed)}",
    )


def _capture_reference_outputs(
    reference: Any,
    base_inputs: Mapping[str, Any],
    term: Any = None,
    *,
    target: str | None = None,
) -> dict[str, Any]:
    """Run ``reference`` once on a copy of ``base_inputs`` and capture numpy outputs."""
    ref_in = _clone_inputs(base_inputs)
    ref_out = _resolve_callable(reference, target, "reference")(**ref_in)
    out_names: set[str] = set()
    if isinstance(ref_out, Mapping):
        out_names.update(ref_out.keys())
    if not out_names and term is not None:
        out_names.update(stmt.assignee.array for stmt in getattr(term, "stmts", ()))
    captured: dict[str, Any] = {}
    for name in sorted(out_names):
        val = (
            ref_out[name]
            if isinstance(ref_out, Mapping) and name in ref_out
            else ref_in[name]
        )
        captured[name] = _as_numpy(val).copy()
    return captured


def score_dispatch_on_suite(
    sched_or_dispatch: Any,
    suite: WorkloadSuite,
    *,
    target: str = "cpu",
    mode: str = "measured",
    repeats: int = 15,
    warmup: int = 3,
    reference: Any = None,
    verify_parity_check: bool = True,
    use_native_c: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    seed: int = 0,
    profile: Any = None,
    precomputed_inputs: Mapping[str, Mapping[str, Any]] | None = None,
    precomputed_refs: Mapping[str, Mapping[str, Any]] | None = None,
) -> WorkloadFitness:
    """Evaluate weighted latency (measured CPU or static roofline) + parity + proofs."""
    if mode not in ("measured", "roofline"):
        raise ValueError(f"mode must be 'measured' or 'roofline', got {mode!r}")

    zero_refuted = _schedule_is_legally_valid(sched_or_dispatch)
    if not zero_refuted:
        return WorkloadFitness(
            weighted_score_us=float("inf"),
            per_case_us={},
            per_case_branch={},
            parity_passed=False,
            max_abs_error=float("inf"),
            zero_refuted=False,
            mode=mode,
            branch_hits={},
        )

    per_case_branch: dict[str, str] = {}
    branch_hits: dict[str, int] = {}
    for case in suite.cases:
        blbl, _ = _active_branch_for_case(sched_or_dispatch, case)
        per_case_branch[case.name] = blbl
        branch_hits[blbl] = branch_hits.get(blbl, 0) + 1

    if mode == "roofline":
        from loopty.perf.roofline import analyze_roofline

        prof_arg = _normalize_profile_name(target, profile)
        per_case_us: dict[str, float] = {}
        for case in suite.cases:
            _blbl, active_sched = _active_branch_for_case(sched_or_dispatch, case)
            rep = analyze_roofline(active_sched, prof_arg, shapes=case.shapes)
            per_case_us[case.name] = float(rep.scheduled_ceiling.estimated_time_us)
        return WorkloadFitness(
            weighted_score_us=suite.weighted_score(per_case_us),
            per_case_us=per_case_us,
            per_case_branch=per_case_branch,
            parity_passed=True,
            max_abs_error=0.0,
            zero_refuted=True,
            mode=mode,
            branch_hits=branch_hits,
        )

    # Measured execution mode on CPU ("c")
    eff_target = "c" if str(target).strip().lower() in ("cpu", "c") else target
    runner: Callable[..., Any]
    if isinstance(sched_or_dispatch, DispatchSchedule):
        all_c_expr = all(
            br.guard.to_c_expr() is not None for br in sched_or_dispatch.branches
        )
        if use_native_c and eff_target == "c" and all_c_expr:
            runner = sched_or_dispatch.compile_c()
        else:
            runner = sched_or_dispatch.compiled(target=eff_target)
    else:
        s_t = (
            sched_or_dispatch
            if getattr(sched_or_dispatch, "target", None) == eff_target
            else sched_or_dispatch.retarget(eff_target)
        )
        if use_native_c and eff_target == "c":
            runner = _as_dispatch(s_t).compile_c()
        else:
            runner = s_t.compiled()

    ref = reference
    if ref is None:
        if isinstance(sched_or_dispatch, DispatchSchedule):
            ref = getattr(
                sched_or_dispatch.fallback, "_source", sched_or_dispatch.fallback
            )
        else:
            ref = getattr(sched_or_dispatch, "_source", sched_or_dispatch)

    max_err = 0.0
    parity_ok = True
    per_case_us = {}

    for idx, case in enumerate(suite.cases):
        if precomputed_inputs is not None and case.name in precomputed_inputs:
            base_in = precomputed_inputs[case.name]
        else:
            base_in = case.make_inputs(sched_or_dispatch, seed=seed + idx)
        if verify_parity_check:
            if precomputed_refs is not None and case.name in precomputed_refs:
                cand_in = _clone_inputs(base_in)
                cand_out = runner(**cand_in)
                chk = _check_outputs_against_reference(
                    cand_out,
                    cand_in,
                    precomputed_refs[case.name],
                    rtol=rtol,
                    atol=atol,
                )
            else:
                chk = verify_parity(
                    runner, ref, base_in, rtol=rtol, atol=atol, seed=seed + idx
                )
            max_err = max(max_err, chk.max_abs_error)
            if not chk.passed:
                parity_ok = False
                return WorkloadFitness(
                    weighted_score_us=float("inf"),
                    per_case_us=per_case_us,
                    per_case_branch=per_case_branch,
                    parity_passed=False,
                    max_abs_error=max_err,
                    zero_refuted=True,
                    mode=mode,
                    branch_hits=branch_hits,
                )

        # Warm up then measure median wall-clock time per invocation
        timing_in = _clone_inputs(base_in)
        for _ in range(max(1, warmup)):
            runner(**timing_in)
        samples_us: list[float] = []
        n_rep = max(1, repeats)
        for _ in range(n_rep):
            t0 = time.perf_counter()
            runner(**timing_in)
            samples_us.append((time.perf_counter() - t0) * 1e6)
        per_case_us[case.name] = float(statistics.median(samples_us))

    return WorkloadFitness(
        weighted_score_us=suite.weighted_score(per_case_us),
        per_case_us=per_case_us,
        per_case_branch=per_case_branch,
        parity_passed=parity_ok,
        max_abs_error=max_err,
        zero_refuted=True,
        mode=mode,
        branch_hits=branch_hits,
    )


@dataclass(frozen=True)
class EvolutionResult:
    """Summary of an evolutionary fast-path specialization search run."""

    best_dispatch: DispatchSchedule
    baseline_fitness: WorkloadFitness
    best_fitness: WorkloadFitness
    speedup: float
    ledger: EvolutionLedger
    generation_history: tuple[dict[str, Any], ...]
    candidates_evaluated: int
    candidates_rejected: int
    proof_summary: dict[str, Any]


def _summarize_dispatch_proofs(disp: DispatchSchedule) -> dict[str, Any]:
    facts = disp.facts()
    refuted = sum(
        1
        for f in facts
        if getattr(getattr(f, "status", None), "value", str(getattr(f, "status", "")))
        == "refuted"
    )
    return {
        "total_facts": len(facts),
        "refuted_facts": refuted,
        "coverage_decided_by": getattr(disp.coverage_fact, "decided_by", "unknown"),
        "equivalence_facts": len(disp.equivalence_facts),
        "branch_count": len(disp.branches),
        "branch_guards": tuple((b.label, str(b.guard)) for b in disp.branches),
    }


def evolve_fast_paths(
    base_schedule: Any,
    suite: WorkloadSuite,
    *,
    generations: int = 4,
    population_size: int = 6,
    max_branches: int = 4,
    target: str = "cpu",
    mode: str = "measured",
    repeats: int = 15,
    warmup: int = 3,
    seed: int = 0,
    reference: Any = None,
    use_native_c: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    name: str | None = None,
    device: Any = None,
) -> EvolutionResult:
    """Discover verified guarded fast paths over ``suite`` via evolutionary search.

    Combines workload-informed ``legal_moves`` seeding, verified mutation
    (:func:`mutate_dispatch`), verified crossover (:func:`crossover_dispatch`),
    workload-weighted fitness scoring, and strict ``0 REFUTED`` + parity gates.
    """
    if generations < 0:
        raise ValueError(f"generations must be >= 0, got {generations}")
    if population_size < 2:
        raise ValueError(f"population_size must be >= 2, got {population_size}")

    rng = random.Random(seed)
    base_disp = _as_dispatch(base_schedule)
    if name is not None:
        base_disp = DispatchSchedule(
            branches=base_disp.branches,
            fallback=base_disp.fallback,
            name=name,
            base_schedule=base_disp._base_schedule,
            verify_equivalence=True,
        )

    ledger = EvolutionLedger(default_metric="weighted_us")
    evaluated_sigs: set[tuple[Any, ...]] = set()
    candidates_evaluated = 0
    candidates_rejected = 0

    # Precompute deterministic case inputs and reference outputs ONCE so
    # multi-generation evolutionary search never re-runs slow native Python loops.
    pre_inputs: dict[str, dict[str, Any]] | None = None
    pre_refs: dict[str, dict[str, Any]] | None = None
    if mode == "measured":
        eff_ref = (
            reference
            if reference is not None
            else (
                base_disp.fallback
                if getattr(base_disp.fallback, "compiled", None) is not None
                else getattr(base_disp.fallback, "_source", base_disp.fallback)
            )
        )
        eff_target = "c" if str(target).strip().lower() in ("cpu", "c") else target
        pre_inputs = {}
        pre_refs = {}
        for idx, case in enumerate(suite.cases):
            cin = case.make_inputs(base_disp, seed=seed + idx)
            pre_inputs[case.name] = cin
            pre_refs[case.name] = _capture_reference_outputs(
                eff_ref,
                cin,
                term=base_disp.term,
                target=eff_target if hasattr(eff_ref, "compiled") else None,
            )

    def _eval(
        cand: DispatchSchedule,
    ) -> tuple[DispatchSchedule, WorkloadFitness] | None:
        nonlocal candidates_evaluated, candidates_rejected
        sig = _dispatch_signature(cand)
        if sig in evaluated_sigs:
            return None
        evaluated_sigs.add(sig)
        candidates_evaluated += 1
        fit = score_dispatch_on_suite(
            cand,
            suite,
            target=target,
            mode=mode,
            repeats=repeats,
            warmup=warmup,
            reference=reference,
            verify_parity_check=True,
            use_native_c=use_native_c,
            rtol=rtol,
            atol=atol,
            seed=seed,
            precomputed_inputs=pre_inputs,
            precomputed_refs=pre_refs,
        )
        if not (
            fit.zero_refuted
            and fit.parity_passed
            and math.isfinite(fit.weighted_score_us)
        ):
            candidates_rejected += 1
            return None
        ledger.record(
            "suite_weighted",
            cand,
            metric="weighted_us",
            score=fit.weighted_score_us,
            higher_is_better=False,
            label=f"branches={len(cand.branches)}",
            metrics={"weighted_us": fit.weighted_score_us, **fit.per_case_us},
            provenance={"branch_guards": tuple(str(b.guard) for b in cand.branches)},
        )
        return cand, fit

    # Evaluate baseline
    base_res = _eval(base_disp)
    assert base_res is not None, "baseline schedule failed verification or parity"
    _, baseline_fitness = base_res
    population: list[tuple[DispatchSchedule, WorkloadFitness]] = [base_res]

    # Seed Gen 0 with workload-informed guarded specializations from legal_moves
    all_moves = legal_moves(
        base_disp._base_schedule,
        target=target,
        include_guarded=True,
        suite=suite,
        device=device,
    )
    guarded_moves = [m for m in all_moves if m.category == "guarded_specialization"]

    # Prefer distinct guards in initial seeding, round-robin across parameters
    # and prioritizing narrow exact/small-N guards so no loop dimension is starved.
    by_param: dict[str, list[LegalMove]] = {}
    for mv in guarded_moves:
        if mv.guard is None:
            continue
        p_key = ",".join(sorted(mv.guard.referenced_params())) or "_other"
        by_param.setdefault(p_key, []).append(mv)
    for bucket in by_param.values():
        bucket.sort(
            key=lambda m: _guard_specificity_key(m.guard) if m.guard else (9, 0, "")
        )

    interleaved: list[LegalMove] = []
    param_keys = sorted(by_param.keys())
    max_bucket = max((len(v) for v in by_param.values()), default=0)
    for r in range(max_bucket):
        for pk in param_keys:
            if r < len(by_param[pk]):
                interleaved.append(by_param[pk][r])

    seen_seed_guards: set[str] = set()
    seed_dispatches: list[DispatchSchedule] = []
    seed_cap = max(population_size * 2, 8)
    for mv in interleaved:
        if mv.guard is None:
            continue
        gk = str(mv.guard)
        if gk in seen_seed_guards:
            continue
        seen_seed_guards.add(gk)
        try:
            d = mv.apply(base_disp._base_schedule)
            if isinstance(d, DispatchSchedule) and _schedule_is_legally_valid(d):
                seed_dispatches.append(d)
        except Exception:  # noqa: BLE001
            continue
        if len(seed_dispatches) >= seed_cap:
            break

    # Evaluate individual seeds and also synthesize a combined multi-branch
    # candidate from the best per-case specialized branches!
    evaluated_seeds: list[tuple[DispatchSchedule, WorkloadFitness]] = []
    for sd in seed_dispatches:
        ev = _eval(sd)
        if ev is not None:
            evaluated_seeds.append(ev)
            population.append(ev)

    # Greedy per-case best-branch synthesis (Timsort multi-branch composition)
    per_case_best_branches: list[DispatchBranch] = []
    for case in suite.cases:
        best_case_us = baseline_fitness.per_case_us.get(case.name, float("inf"))
        best_case_br: DispatchBranch | None = None
        for sd, sfit in evaluated_seeds:
            if not sd.branches:
                continue
            br = sd.branches[0]
            if br.guard.eval_runtime(case.shapes):
                cus = sfit.per_case_us.get(case.name, float("inf"))
                if cus < best_case_us * 0.98:
                    best_case_us = cus
                    best_case_br = br
        if best_case_br is not None:
            per_case_best_branches.append(best_case_br)

    if len(per_case_best_branches) >= 2:
        merged_seed = _order_branches_by_specificity(per_case_best_branches)[
            :max_branches
        ]
        try:
            combo = DispatchSchedule(
                branches=merged_seed,
                fallback=base_disp.fallback,
                name=base_disp.name,
                base_schedule=base_disp._base_schedule,
                verify_equivalence=True,
            )
            ev_combo = _eval(combo)
            if ev_combo is not None:
                population.append(ev_combo)
        except Exception:  # noqa: BLE001
            pass

    population.sort(key=lambda item: item[1].weighted_score_us)
    population = population[:population_size]

    gen_history: list[dict[str, Any]] = [
        {
            "generation": 0,
            "best_us": population[0][1].weighted_score_us,
            "speedup": (
                baseline_fitness.weighted_score_us / population[0][1].weighted_score_us
                if population[0][1].weighted_score_us > 0.0
                else 1.0
            ),
            "branches": tuple(
                (b.label, str(b.guard)) for b in population[0][0].branches
            ),
        }
    ]

    for gen_idx in range(1, generations + 1):
        elites = population[: min(2, len(population))]
        offspring: list[DispatchSchedule] = []

        # Verified crossover across top parents
        if len(population) >= 2:
            for i in range(min(2, len(population))):
                for j in range(i + 1, min(4, len(population))):
                    child = crossover_dispatch(
                        population[i][0],
                        population[j][0],
                        max_branches=max_branches,
                        rng=rng,
                    )
                    if child is not None:
                        offspring.append(child)

        # Verified mutation from elites and population
        attempts = 0
        while len(offspring) < population_size and attempts < population_size * 3:
            attempts += 1
            parent = rng.choice(population[: min(4, len(population))])[0]
            mutated = mutate_dispatch(
                parent,
                suite=suite,
                target=target,
                rng=rng,
                max_branches=max_branches,
                candidate_moves=all_moves,
            )
            if mutated is not None:
                offspring.append(mutated)

        new_pop = list(elites)
        for child in offspring:
            ev = _eval(child)
            if ev is not None:
                new_pop.append(ev)
        # Keep existing population members if fewer new candidates survived
        for item in population:
            if item not in new_pop:
                new_pop.append(item)
        new_pop.sort(key=lambda item: item[1].weighted_score_us)
        population = new_pop[:population_size]

        best_d, best_f = population[0]
        gen_history.append(
            {
                "generation": gen_idx,
                "best_us": best_f.weighted_score_us,
                "speedup": (
                    baseline_fitness.weighted_score_us / best_f.weighted_score_us
                    if best_f.weighted_score_us > 0.0
                    else 1.0
                ),
                "branches": tuple((b.label, str(b.guard)) for b in best_d.branches),
            }
        )

    best_dispatch, best_fitness = population[0]
    speedup = (
        baseline_fitness.weighted_score_us / best_fitness.weighted_score_us
        if best_fitness.weighted_score_us > 0.0
        else 1.0
    )

    # Also record per-case winning branch entries in the ledger
    for case in suite.cases:
        blbl, bsched = _active_branch_for_case(best_dispatch, case)
        matched_guard = next(
            (b.guard for b in best_dispatch.branches if b.label == blbl),
            None,
        )
        ledger.record(
            case.name,
            bsched,
            metric="latency_us",
            score=best_fitness.per_case_us[case.name],
            higher_is_better=False,
            guard=matched_guard,
            label=blbl,
        )

    return EvolutionResult(
        best_dispatch=best_dispatch,
        baseline_fitness=baseline_fitness,
        best_fitness=best_fitness,
        speedup=speedup,
        ledger=ledger,
        generation_history=tuple(gen_history),
        candidates_evaluated=candidates_evaluated,
        candidates_rejected=candidates_rejected,
        proof_summary=_summarize_dispatch_proofs(best_dispatch),
    )


# }}}
