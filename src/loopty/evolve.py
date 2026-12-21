"""Agent-evolution primitives: WorkloadSuite, diff_roofline, legal_moves, MAP-Elites.

Sits in core :mod:`loopty` with zero heavy top-level imports (no ``loopy``,
``islpy``, ``pyopencl``, ``lanky``, or ``numpy`` at import time).
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from loopty.guards import All, DispatchBranch, DispatchSchedule, Divisible, Eq, Guard

__all__ = [
    "EvolutionEntry",
    "EvolutionLedger",
    "LegalMove",
    "ParityCheck",
    "RooflineDelta",
    "WorkloadCase",
    "WorkloadSuite",
    "diff_roofline",
    "legal_moves",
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

        from loopty.arr import Arr
        from loopty.term import ArrType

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
    from loopty.cost_model import analyze_schedule
    from loopty.roofline import analyze_roofline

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
    from loopty.handles import Loop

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

    Unwraps ``namedisl`` objects via :func:`loopty.named.as_isl` so both
    ``loopy 2025.2`` and ``loopy main`` work without falling back to unbounded.
    """
    try:
        import islpy as isl

        from loopty.named import as_isl, as_isl_set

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
    from loopty.roofline import _expr_vars_generic, _walk_expr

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
    from loopty.roofline import _collect_subscripts_generic, _expr_vars_generic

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

    # 1. Tiling / splitting (skip tagged loops and oversized factors E <= k)
    split_factors = (4, 8, 16) if not is_gpu else (8, 16, 32)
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

    # 5. Timsort-style checked guarded specializations (divisible tiles)
    if include_guarded and not _reached_limit():
        seen_gp: set[tuple[str, str, int]] = set()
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
                for w in (8, 16):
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
                    _add(
                        f"specialize_div_{pname}_{w}_{ls}",
                        desc,
                        _spec,
                        "guarded_specialization",
                        g,
                        cert=s_cert,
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

    from loopty.arr import Arr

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
