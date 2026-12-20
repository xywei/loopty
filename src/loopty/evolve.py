"""Agent-evolution primitives: WorkloadSuite, diff_roofline, legal_moves, MAP-Elites.

This module sits in core :mod:`loopty` with **zero heavy top-level imports**
(no ``loopy``, ``islpy``, ``pyopencl``, ``lanky``, or ``numpy`` at import time),
preserving fast lazy ``import loopty``.

Provides:
- :class:`WorkloadCase` and :class:`WorkloadSuite`: weighted multi-shape
  workload specifications with deterministic input synthesis and guard lowering.
- :class:`RooflineDelta` and :func:`diff_roofline`: structured analytical
  before/after schedule comparison via :func:`loopty.roofline.analyze_roofline`
  and :func:`loopty.cost_model.analyze_schedule` (FLOPs, bytes, AI, bottleneck
  transition, estimated registers, local/private bytes, spill risk, warnings).
- :class:`LegalMove` and :func:`legal_moves`: legality-checked enumeration of
  applicable schedule transforms (tiling, vectorization, unrolling, memory
  caching, parallelism, and Timsort-style guarded specializations).
- :class:`ParityCheck`, :func:`verify_parity`, :class:`EvolutionEntry`, and
  MAP-Elites :class:`EvolutionLedger`: tracks best verified schedules across
  ``(regime_key, metric)`` cells with full provenance/parity verification,
  Pareto-front extraction, and :meth:`EvolutionLedger.compile_dispatcher` to
  synthesize a verified :class:`~loopty.guards.DispatchSchedule` with a
  guaranteed general fallback.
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

    def make_inputs(
        self,
        kernel_or_sched: Any,
        *,
        seed: int = 0,
    ) -> dict[str, Any]:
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
        default_dt = np.dtype(self.dtype)
        inputs: dict[str, Any] = {}

        for pname, ptype in term.params:
            if isinstance(ptype, ArrType):
                extents: list[int] = []
                for ax in ptype.axes:
                    extents.append(_eval_axis_extent(ax, self.shapes))
                arr_dt = _resolve_param_dtype(ptype.dtype, default_dt)
                shape = tuple(extents)
                if pname in written and pname not in _read_array_names(term):
                    raw = np.zeros(shape, dtype=arr_dt)
                elif np.issubdtype(arr_dt, np.floating):
                    raw = rng.uniform(-1.0, 1.0, size=shape).astype(arr_dt)
                elif np.issubdtype(arr_dt, np.integer):
                    raw = rng.integers(0, 8, size=shape, dtype=arr_dt)
                else:
                    raw = np.zeros(shape, dtype=arr_dt)
                inputs[pname] = Arr.from_numpy(raw)
            else:
                if pname in self.shapes:
                    inputs[pname] = int(self.shapes[pname])
                else:
                    dt = _resolve_param_dtype(ptype, default_dt)
                    if np.issubdtype(dt, np.floating):
                        inputs[pname] = dt.type(1.25)
                    elif np.issubdtype(dt, np.integer):
                        inputs[pname] = dt.type(1)
                    else:
                        inputs[pname] = dt.type(0)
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

        val = evaluate(axis_expr, dict(shapes))
        return int(val)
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
    names: set[str] = set()
    for stmt in getattr(term, "stmts", ()):
        for acc in getattr(stmt, "reads", ()):
            arr = getattr(acc, "array", None)
            if isinstance(arr, str):
                names.add(arr)
    return names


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
        """Tuple of all cases in order."""
        return self._cases

    @property
    def case_names(self) -> tuple[str, ...]:
        """Names of all cases in order."""
        return tuple(c.name for c in self._cases)

    @property
    def total_weight(self) -> float:
        """Sum of weights across all cases."""
        return float(sum(c.weight for c in self._cases))

    def __len__(self) -> int:
        return len(self._cases)

    def __iter__(self) -> Iterator[WorkloadCase]:
        return iter(self._cases)

    def __getitem__(self, key: int | str) -> WorkloadCase:
        if isinstance(key, str):
            return self._by_name[key]
        return self._cases[key]

    def weighted_score(self, per_case_scores: Mapping[str, float]) -> float:
        """Compute normalized weighted mean over ``per_case_scores``."""
        num = 0.0
        den = 0.0
        for c in self._cases:
            if c.name in per_case_scores:
                num += c.weight * float(per_case_scores[c.name])
                den += c.weight
        if den <= 0.0:
            raise ValueError("no matching WorkloadCase names in per_case_scores")
        return num / den

    def __repr__(self) -> str:
        names = ", ".join(repr(c.name) for c in self._cases)
        return f"WorkloadSuite([{names}])"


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
    if t.startswith("wasm"):
        return "wasm_simd128"
    return "generic_gpu"


def _has_spill_risk(cost_report: Any) -> bool:
    if cost_report is None:
        return False
    for w in getattr(cost_report, "warnings", ()):
        code = str(getattr(w, "code", "")).upper()
        if "SPILL" in code or "REGISTER" in code:
            return True
    dev = getattr(cost_report, "device", None)
    if dev is not None:
        regs = int(getattr(cost_report, "estimated_registers_per_item", 0) or 0)
        priv = int(getattr(cost_report, "private_mem_bytes", 0) or 0)
        if regs > int(getattr(dev, "register_spill_threshold", 128)):
            return True
        if priv > int(getattr(dev, "private_spill_threshold_bytes", 256)):
            return True
    return False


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
            f"({self.est_regs_delta:+d}), "
            f"local {self.local_bytes_a}B -> {self.local_bytes_b}B "
            f"({self.local_bytes_delta:+d}B), "
            f"private {self.private_bytes_a}B -> {self.private_bytes_b}B "
            f"({self.private_bytes_delta:+d}B)",
            f"  Spill risk: {self.spill_risk_delta}",
            f"  Warnings: {len(self.warnings_a)} -> {len(self.warnings_b)} "
            f"(delta={self.warning_delta:+d}, "
            f"added={list(self.warnings_added)}, "
            f"removed={list(self.warnings_removed)})",
        ]
        if self.flop_mismatch_warning is not None:
            lines.append(f"  WARNING (FLOP mismatch): {self.flop_mismatch_warning}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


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
    """Compare ``sched_a`` vs ``sched_b`` via roofline and static cost models.

    Parameters
    ----------
    shapes:
        Shared concrete symbolic size mapping applied to both schedules unless
        overridden by ``shapes_a`` or ``shapes_b``.
    shapes_a, shapes_b:
        Optional per-schedule concrete size mappings for comparing tile-size
        mutations whose grid parameter changes (e.g., ``n_g = n_boxes // tile_b``
        for ``tile_b=24`` vs ``tile_b=16``) at matched total work.
    """
    from loopty.cost_model import analyze_schedule
    from loopty.roofline import analyze_roofline

    # Unwrap DispatchSchedule to its primary branch (or fallback) if supplied.
    sa = (
        sched_a.branches[0].schedule
        if isinstance(sched_a, DispatchSchedule) and sched_a.branches
        else (sched_a.fallback if isinstance(sched_a, DispatchSchedule) else sched_a)
    )
    sb = (
        sched_b.branches[0].schedule
        if isinstance(sched_b, DispatchSchedule) and sched_b.branches
        else (sched_b.fallback if isinstance(sched_b, DispatchSchedule) else sched_b)
    )

    eff_shapes_a = shapes_a if shapes_a is not None else shapes
    eff_shapes_b = shapes_b if shapes_b is not None else shapes

    prof_arg = _normalize_profile_name(target, profile)
    rep_a = analyze_roofline(sa, prof_arg, shapes=eff_shapes_a)
    rep_b = analyze_roofline(sb, prof_arg, shapes=eff_shapes_b)

    cm_dev = _cost_model_device_for(target, rep_a.profile)
    cost_a = analyze_schedule(sa, device=cm_dev, shape_hints=eff_shapes_a)
    cost_b = analyze_schedule(sb, device=cm_dev, shape_hints=eff_shapes_b)

    flops_a = float(rep_a.algorithmic_min.flops)
    flops_b = float(rep_b.algorithmic_min.flops)
    flop_rel_diff = abs(flops_b - flops_a) / max(flops_a, 1.0)
    flop_mismatch_warning: str | None = None
    if flop_rel_diff > 0.05:
        flop_mismatch_warning = (
            f"FLOP count differs by {100.0 * flop_rel_diff:.1f}% "
            f"({flops_a:,.0f} -> {flops_b:,.0f}); if comparing schedules with "
            "different tile/grid parameters, pass matched shapes_a=... and "
            "shapes_b=... so both represent the same total work."
        )
    bytes_a = float(rep_a.scheduled_ceiling.scheduled_global_bytes)
    bytes_b = float(rep_b.scheduled_ceiling.scheduled_global_bytes)
    ai_a = float(rep_a.scheduled_ceiling.scheduled_arithmetic_intensity)
    ai_b = float(rep_b.scheduled_ceiling.scheduled_arithmetic_intensity)
    rf_a = float(rep_a.scheduled_ceiling.roofline_fraction)
    rf_b = float(rep_b.scheduled_ceiling.roofline_fraction)
    t_a = float(rep_a.scheduled_ceiling.estimated_time_us)
    t_b = float(rep_b.scheduled_ceiling.estimated_time_us)
    speedup = (t_a / t_b) if t_b > 0.0 else 1.0

    bn_a = str(rep_a.scheduled_ceiling.bottleneck)
    bn_b = str(rep_b.scheduled_ceiling.bottleneck)
    bn_trans = f"{bn_a} (unchanged)" if bn_a == bn_b else f"{bn_a} -> {bn_b}"

    regs_a = int(cost_a.estimated_registers_per_item)
    regs_b = int(cost_b.estimated_registers_per_item)
    loc_a = int(cost_a.local_mem_bytes)
    loc_b = int(cost_b.local_mem_bytes)
    priv_a = int(cost_a.private_mem_bytes)
    priv_b = int(cost_b.private_mem_bytes)

    spill_a = _has_spill_risk(cost_a)
    spill_b = _has_spill_risk(cost_b)
    if spill_a == spill_b:
        spill_delta = "unchanged (high)" if spill_a else "unchanged (low)"
    elif spill_b:
        spill_delta = "introduced (low -> high)"
    else:
        spill_delta = "resolved (high -> low)"

    warns_a = tuple(sorted(cost_a.warning_codes()))
    warns_b = tuple(sorted(cost_b.warning_codes()))
    set_a = set(warns_a)
    set_b = set(warns_b)
    added = tuple(sorted(set_b - set_a))
    removed = tuple(sorted(set_a - set_b))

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
        speedup_ratio=speedup,
        bottleneck_a=bn_a,
        bottleneck_b=bn_b,
        bottleneck_transition=bn_trans,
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
        warnings_added=added,
        warnings_removed=removed,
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


def _schedule_is_legally_valid(result: Any) -> bool:
    if result is None:
        return False
    ok, _reason = getattr(result, "buildable", (True, ""))
    if not ok:
        return False
    facts_fn = getattr(result, "facts", None)
    if callable(facts_fn):
        for fact in facts_fn():
            status = getattr(fact, "status", None)
            val = getattr(status, "value", str(status))
            if val == "refuted":
                return False
    return True


def _move_result_is_legally_valid(result: Any, base_sched: Any) -> bool:
    """Fast legality validation for a candidate move produced from ``base_sched``.

    Checks ``buildable`` first, then avoids re-evaluating unchanged lazy
    ``_rewrites`` / ``_precomputes`` / ``_tabulates`` / ``_implementations``
    when the move only appended cast/buildable facts to ``result._facts``.
    """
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
        unchanged_lazy = all(
            len(res_dict.get(attr, ())) == len(base_dict.get(attr, ()))
            for attr in lazy_attrs
        )
        if unchanged_lazy:
            for fact in res_dict["_facts"]:
                status = getattr(fact, "status", None)
                val = getattr(status, "value", str(status))
                if val == "refuted":
                    return False
            return True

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
    """Return True when ``tag`` maps a loop onto a GPU group or item axis."""
    if not tag:
        return False
    t = str(tag).strip().lower()
    return t in ("g", "l") or t.startswith(("g.", "l."))


def _iname_extent_and_params(
    entry: Any,
    iname: str,
    term_sizes: set[str],
) -> tuple[int | None, set[str]]:
    """Return ``(const_extent_or_None, bound_size_params)`` for ``iname``.

    Inspects ISL ``pw_aff`` pieces of ``entry.get_iname_bounds(iname).size`` so
    parameters declared in the ISL space header that do not actually bound
    ``iname`` are ignored.
    """
    try:
        import islpy as isl

        bounds = entry.get_iname_bounds(iname)
        size_pw = bounds.size
        pieces = size_pw.get_pieces()
        if not pieces:
            return None, set()
        const_vals: list[int] = []
        all_const = True
        params: set[str] = set()
        for _dom_set, aff in pieces:
            if aff.is_cst():
                const_vals.append(int(aff.get_constant_val().to_python()))
            else:
                all_const = False
            n_param = aff.dim(isl.dim_type.param)
            for p in range(n_param):
                if aff.involves_dims(isl.dim_type.param, p, 1):
                    pname = aff.get_dim_name(isl.dim_type.param, p)
                    if pname in term_sizes:
                        params.add(pname)
        if all_const and const_vals:
            return max(const_vals), params
        return None, params
    except Exception:  # noqa: BLE001
        return None, set(term_sizes)


def _loop_size_params(sched: Any, inames: tuple[str, ...]) -> set[str]:
    """Return symbolic size parameter names genuinely constraining ``inames``."""
    term_sizes = set(getattr(sched.term, "sizes", ()))
    if not term_sizes:
        return set()
    try:
        entry = sched._kernel.default_entrypoint
        params: set[str] = set()
        for iname in inames:
            _ext, p = _iname_extent_and_params(entry, iname, term_sizes)
            params.update(p)
        return params
    except Exception:  # noqa: BLE001
        return set(term_sizes)


def _expr_contains_var(expr: Any, var_name: str) -> bool:
    if expr is None or isinstance(expr, int | float | bool | str):
        return False
    cls_name = type(expr).__name__
    if cls_name == "Variable":
        return expr.name == var_name
    if cls_name in ("Sum", "Product"):
        return any(_expr_contains_var(c, var_name) for c in expr.children)
    if cls_name == "Subscript":
        return _expr_contains_var(expr.aggregate, var_name) or any(
            _expr_contains_var(c, var_name) for c in expr.index_tuple
        )
    if cls_name == "Reduction":
        return _expr_contains_var(expr.expr, var_name)
    if hasattr(expr, "numerator") and hasattr(expr, "denominator"):
        return _expr_contains_var(expr.numerator, var_name) or _expr_contains_var(
            expr.denominator, var_name
        )
    if hasattr(expr, "base") and hasattr(expr, "exponent"):
        return _expr_contains_var(expr.base, var_name) or _expr_contains_var(
            expr.exponent, var_name
        )
    if hasattr(expr, "children"):
        return any(_expr_contains_var(c, var_name) for c in expr.children)
    if hasattr(expr, "child"):
        return _expr_contains_var(expr.child, var_name)
    if hasattr(expr, "parameters"):
        return any(_expr_contains_var(c, var_name) for c in expr.parameters)
    if hasattr(expr, "condition") and hasattr(expr, "then") and hasattr(expr, "else_"):
        return (
            _expr_contains_var(expr.condition, var_name)
            or _expr_contains_var(expr.then, var_name)
            or _expr_contains_var(expr.else_, var_name)
        )
    return False


def _linear_unit_stride_coeff(expr: Any, var_name: str) -> bool:
    """Return True iff ``expr`` is affine in ``var_name`` with unit (+1) stride."""
    cls_name = type(expr).__name__
    if cls_name == "Variable":
        return expr.name == var_name
    if cls_name == "Sum":
        found = False
        for child in expr.children:
            if _expr_contains_var(child, var_name):
                if found or not _linear_unit_stride_coeff(child, var_name):
                    return False
                found = True
        return found
    if cls_name == "Product":
        found = False
        for child in expr.children:
            if _expr_contains_var(child, var_name):
                if found or not _linear_unit_stride_coeff(child, var_name):
                    return False
                found = True
            elif isinstance(child, int) and not isinstance(child, bool):
                if child != 1:
                    return False
            else:
                return False
        return found
    return False


def _is_unit_stride_gpu_loop(entry: Any, iname: str) -> bool:
    """Structural check: ``iname`` has contiguous unit-stride access on GPU.

    Returns ``False`` if ``iname`` appears inside a reduction summand, in any
    non-innermost array axis, with non-unit stride, or in no array subscript.
    """
    saw_unit_stride = False

    def _walk(node: Any) -> bool:
        nonlocal saw_unit_stride
        if node is None or isinstance(node, int | float | bool | str):
            return True
        cls_name = type(node).__name__
        if cls_name == "Reduction":
            if _expr_contains_var(node.expr, iname):
                return False
            return True
        if cls_name == "Subscript":
            idx = node.index_tuple
            if idx:
                for outer_ax in idx[:-1]:
                    if _expr_contains_var(outer_ax, iname):
                        return False
                if _expr_contains_var(idx[-1], iname):
                    if not _linear_unit_stride_coeff(idx[-1], iname):
                        return False
                    saw_unit_stride = True
            return True
        if cls_name in ("Sum", "Product"):
            return all(_walk(c) for c in node.children)
        if hasattr(node, "numerator") and hasattr(node, "denominator"):
            return _walk(node.numerator) and _walk(node.denominator)
        if hasattr(node, "base") and hasattr(node, "exponent"):
            return _walk(node.base) and _walk(node.exponent)
        if hasattr(node, "children"):
            return all(_walk(c) for c in node.children)
        if hasattr(node, "child"):
            return _walk(node.child)
        if hasattr(node, "parameters"):
            return all(_walk(c) for c in node.parameters)
        if (
            hasattr(node, "condition")
            and hasattr(node, "then")
            and hasattr(node, "else_")
        ):
            return _walk(node.condition) and _walk(node.then) and _walk(node.else_)
        if hasattr(node, "left") and hasattr(node, "right"):
            return _walk(node.left) and _walk(node.right)
        return True

    for insn in getattr(entry, "instructions", ()):
        within = getattr(insn, "within_inames", frozenset())
        if iname not in within:
            continue
        if iname in insn.reduction_inames():
            return False
        if not _walk(getattr(insn, "assignee", None)):
            return False
        if not _walk(getattr(insn, "expression", None)):
            return False
    return saw_unit_stride


def _collect_subscript_vars_for_array(node: Any, arr_name: str, out: set[str]) -> None:
    """Collect variable names appearing in subscript indices of ``arr_name``."""
    if node is None or isinstance(node, int | float | bool | str):
        return
    cls_name = type(node).__name__
    if cls_name == "Subscript":
        agg = getattr(node, "aggregate", None)
        if getattr(agg, "name", None) == arr_name:
            for ax in node.index_tuple:
                _collect_all_var_names(ax, out)
        for ax in node.index_tuple:
            _collect_subscript_vars_for_array(ax, arr_name, out)
        return
    if cls_name == "Reduction":
        _collect_subscript_vars_for_array(node.expr, arr_name, out)
        return
    if hasattr(node, "children"):
        for c in node.children:
            _collect_subscript_vars_for_array(c, arr_name, out)
    elif hasattr(node, "child"):
        _collect_subscript_vars_for_array(node.child, arr_name, out)
    elif hasattr(node, "parameters"):
        for c in node.parameters:
            _collect_subscript_vars_for_array(c, arr_name, out)
    elif hasattr(node, "numerator") and hasattr(node, "denominator"):
        _collect_subscript_vars_for_array(node.numerator, arr_name, out)
        _collect_subscript_vars_for_array(node.denominator, arr_name, out)
    elif hasattr(node, "base") and hasattr(node, "exponent"):
        _collect_subscript_vars_for_array(node.base, arr_name, out)
        _collect_subscript_vars_for_array(node.exponent, arr_name, out)
    elif (
        hasattr(node, "condition")
        and hasattr(node, "then")
        and hasattr(node, "else_")
    ):
        _collect_subscript_vars_for_array(node.condition, arr_name, out)
        _collect_subscript_vars_for_array(node.then, arr_name, out)
        _collect_subscript_vars_for_array(node.else_, arr_name, out)
    elif hasattr(node, "left") and hasattr(node, "right"):
        _collect_subscript_vars_for_array(node.left, arr_name, out)
        _collect_subscript_vars_for_array(node.right, arr_name, out)


def _collect_all_var_names(node: Any, out: set[str]) -> None:
    if node is None or isinstance(node, int | float | bool | str):
        return
    cls_name = type(node).__name__
    if cls_name == "Variable":
        out.add(node.name)
        return
    if cls_name == "Subscript":
        for ax in node.index_tuple:
            _collect_all_var_names(ax, out)
        return
    if hasattr(node, "children"):
        for c in node.children:
            _collect_all_var_names(c, out)
    elif hasattr(node, "child"):
        _collect_all_var_names(node.child, out)
    elif hasattr(node, "numerator") and hasattr(node, "denominator"):
        _collect_all_var_names(node.numerator, out)
        _collect_all_var_names(node.denominator, out)
    elif hasattr(node, "base") and hasattr(node, "exponent"):
        _collect_all_var_names(node.base, out)
        _collect_all_var_names(node.exponent, out)
    elif hasattr(node, "parameters"):
        for c in node.parameters:
            _collect_all_var_names(c, out)


def _array_read_reused_at(
    entry: Any,
    arr_name: str,
    at_inames: tuple[str, ...],
) -> bool:
    """Return True iff ``arr_name`` is read by a single instruction inside
    ``at_inames`` and is reused across at least one inner/sibling loop.
    """
    at_set = set(at_inames)
    readers: list[Any] = []
    for insn in getattr(entry, "instructions", ()):
        within = getattr(insn, "within_inames", frozenset())
        if not at_set <= within:
            continue
        if arr_name in insn.read_dependency_names():
            readers.append(insn)
    if len(readers) != 1:
        return False
    insn = readers[0]
    all_loops = set(insn.within_inames) | set(insn.reduction_inames())
    other_loops = all_loops - at_set
    if not other_loops:
        return False
    indexed_vars: set[str] = set()
    _collect_subscript_vars_for_array(
        getattr(insn, "expression", None), arr_name, indexed_vars
    )
    return bool(other_loops - indexed_vars)


def legal_moves(
    sched: Any,
    *,
    target: str = "cpu",
    include_guarded: bool = True,
    max_moves: int | None = None,
) -> list[LegalMove]:
    """Enumerate applicable, legality-checked candidate moves on ``sched``.

    Every returned :class:`LegalMove` has been validated against Loopty's own
    polyhedral cast/legality checker (zero ``IllegalCast``, buildable, zero
    ``REFUTED`` facts) so invoking ``move.apply_fn(sched)`` is guaranteed not
    to raise.

    Structural pre-filters skip already-mapped loops, oversized split/tile
    factors (constant extent ``E <= k``), non-unit-stride GPU vectorization,
    non-reused ``cache_local`` arrays, and unrelated size-parameter guards
    before invoking full schedule transforms.

    Parameters
    ----------
    sched:
        A :class:`~loopty.schedule.Schedule` or
        :class:`~loopty.guards.DispatchSchedule`.
    target:
        Target backend (``"cpu"``, ``"c"``, ``"opencl"``, ``"cuda"``, etc.).
    include_guarded:
        Whether to include Timsort-style ``specialize_when`` guarded moves.
    max_moves:
        Optional upper cap on returned legal moves; stops early once reached.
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
    is_gpu = (
        t_norm in ("gpu", "opencl", "cuda")
        or t_norm.startswith(("cuda:", "opencl:"))
    )
    active = _active_loop_handles(base_sched)
    if not active:
        return []

    # Precompute structural loop metadata once (O(loops) instead of per-move).
    tags: dict[str, str] = dict(getattr(base_sched, "_tags", {}) or {})
    reductions: set[str] = set(getattr(base_sched, "_reductions", ()) or ())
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

    # Instruction membership for fast axis-occupancy and pair-compatibility checks.
    all_insns: set[str] = set()
    g0_insns: set[str] = set()
    l0_insns: set[str] = set()
    iname_insns: dict[str, set[str]] = {}
    if entry is not None:
        for insn in getattr(entry, "instructions", ()):
            iid = insn.id
            all_insns.add(iid)
            within = getattr(insn, "within_inames", frozenset())
            reds = insn.reduction_inames()
            for n in within:
                iname_insns.setdefault(n, set()).add(iid)
                t = str(tags.get(n, "")).strip().lower()
                if t == "g.0":
                    g0_insns.add(iid)
                elif t == "l.0":
                    l0_insns.add(iid)
            for n in reds:
                iname_insns.setdefault(n, set()).add(iid)

    loop_const_extent: dict[int, int | None] = {}
    loop_size_params: dict[int, set[str]] = {}
    loop_is_tagged: dict[int, bool] = {}
    loop_is_hw_mapped: dict[int, bool] = {}
    loop_is_reduction: dict[int, bool] = {}
    loop_insns: dict[int, set[str]] = {}

    for idx, (_lh, inames) in enumerate(active):
        loop_is_tagged[idx] = any(n in tags for n in inames)
        loop_is_hw_mapped[idx] = any(_is_gpu_hw_tag(tags.get(n)) for n in inames)
        loop_is_reduction[idx] = any(n in reductions for n in inames)
        ins_set: set[str] = set()
        for n in inames:
            ins_set.update(iname_insns.get(n, ()))
        loop_insns[idx] = ins_set

        if entry is not None:
            exts: list[int] = []
            all_const = True
            params: set[str] = set()
            for n in inames:
                ext, p = _iname_extent_and_params(entry, n, term_sizes)
                params.update(p)
                if ext is None:
                    all_const = False
                else:
                    exts.append(ext)
            loop_const_extent[idx] = min(exts) if (all_const and exts) else None
            loop_size_params[idx] = params
        else:
            loop_const_extent[idx] = None
            loop_size_params[idx] = set(term_sizes)

    candidates: list[LegalMove] = []

    def _reached_limit() -> bool:
        return max_moves is not None and len(candidates) >= max_moves

    def _try_add(
        name: str,
        description: str,
        apply_fn: Callable[[Any], Any],
        category: str,
        guard: Guard | None = None,
    ) -> bool:
        if _reached_limit():
            return False
        try:
            res = apply_fn(base_sched)
        except (IllegalCast, UnbuildableSchedule, ValueError, TypeError, RuntimeError):
            return False
        if _move_result_is_legally_valid(res, base_sched):
            candidates.append(
                LegalMove(
                    name=name,
                    description=description,
                    apply_fn=apply_fn,
                    category=category,
                    guard=guard,
                )
            )
            return True
        return False

    # 1. Tiling / splitting (skip tagged loops and oversized factors E <= k)
    split_factors = (4, 8, 16) if not is_gpu else (8, 16, 32)
    for idx, (lh, _inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx]:
            continue
        const_ext = loop_const_extent[idx]
        for factor in split_factors:
            if const_ext is not None and const_ext <= factor:
                continue
            _try_add(
                name=f"split_{lh}_{factor}",
                description=f"Split loop {lh} by factor {factor}",
                apply_fn=lambda s, h=lh, f=factor: s.split(h, f),
                category="tiling",
            )
            if _reached_limit():
                return candidates

    # 2D tiling across pairs of compatible untagged outer loops
    if len(active) >= 2 and not _reached_limit():
        for idx_a in range(min(len(active), 3)):
            if loop_is_tagged[idx_a]:
                continue
            ext_a = loop_const_extent[idx_a]
            for idx_b in range(idx_a + 1, min(len(active), 3)):
                if loop_is_tagged[idx_b]:
                    continue
                if entry is not None and not (loop_insns[idx_a] & loop_insns[idx_b]):
                    continue
                ext_b = loop_const_extent[idx_b]
                la = active[idx_a][0]
                lb = active[idx_b][0]
                for tf in (8, 16):
                    if (ext_a is not None and ext_a <= tf) or (
                        ext_b is not None and ext_b <= tf
                    ):
                        continue
                    _try_add(
                        name=f"tile_{la}_{lb}_{tf}",
                        description=f"Tile loops ({la}, {lb}) by ({tf}, {tf})",
                        apply_fn=lambda s, a=la, b=lb, f=tf: s.tile(a, b, f, f),
                        category="tiling",
                    )
                    if _reached_limit():
                        return candidates

    # 2. Vectorization & unrolling
    for idx, (lh, inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx]:
            continue
        const_ext = loop_const_extent[idx]
        if not is_gpu:
            _try_add(
                name=f"simd_{lh}",
                description=f"Mark loop {lh} for SIMD vectorization",
                apply_fn=lambda s, h=lh: s.simd(h),
                category="vectorization",
            )
            for width in (4, 8):
                if const_ext is not None and const_ext < width:
                    continue
                _try_add(
                    name=f"vectorize_{lh}_{width}",
                    description=f"Vectorize loop {lh} with width {width}",
                    apply_fn=lambda s, h=lh, w=width: s.vectorize(h, w),
                    category="vectorization",
                )
        else:
            # GPU vectorize (float4 / double2) on inner unit-stride non-reduction loops
            if (
                not loop_is_reduction[idx]
                and entry is not None
                and all(_is_unit_stride_gpu_loop(entry, n) for n in inames)
            ):
                for width in (2, 4):
                    if const_ext is not None and (
                        const_ext < width or const_ext % width != 0
                    ):
                        continue
                    _try_add(
                        name=f"vectorize_{lh}_{width}",
                        description=(
                            f"Vectorize inner unit-stride loop {lh} with width {width}"
                        ),
                        apply_fn=lambda s, h=lh, w=width: s.vectorize(h, w),
                        category="vectorization",
                    )
        for uf in (2, 4):
            if const_ext is not None and const_ext <= uf:
                continue
            _try_add(
                name=f"unroll_{lh}_{uf}",
                description=f"Unroll loop {lh} by factor {uf}",
                apply_fn=lambda s, h=lh, f=uf: s.unroll(h, f),
                category="unrolling",
            )
            if _reached_limit():
                return candidates

    # 3. Parallelism (skip already-mapped loops and already-occupied axes)
    for idx, (lh, _inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx] or loop_is_hw_mapped[idx]:
            continue
        if not is_gpu:
            if loop_is_reduction[idx]:
                continue
            _try_add(
                name=f"parallel_{lh}",
                description=f"Parallelize loop {lh} across host threads",
                apply_fn=lambda s, h=lh: s.parallel(h),
                category="parallelism",
            )
        else:
            my_insns = loop_insns[idx]
            if (
                not loop_is_reduction[idx]
                and not (my_insns & g0_insns)
                and (not all_insns or all_insns <= (my_insns | g0_insns))
            ):
                _try_add(
                    name=f"on_groups_{lh}",
                    description=f"Map loop {lh} to GPU work-groups",
                    apply_fn=lambda s, h=lh: s.on_groups(h),
                    category="parallelism",
                )
            if not (my_insns & l0_insns) and (
                not all_insns or all_insns <= (my_insns | l0_insns)
            ):
                _try_add(
                    name=f"on_items_{lh}",
                    description=f"Map loop {lh} to GPU work-items",
                    apply_fn=lambda s, h=lh: s.on_items(h),
                    category="parallelism",
                )

    # 4. Local memory staging for read-reused arrays (+1 bank-conflict padding)
    if is_gpu and not has_any_local_item_tag and not _reached_limit():
        arr_handles = getattr(getattr(base_sched, "_source", None), "arrays", None)
        if arr_handles is not None:
            written_arrays = {
                stmt.assignee.array for stmt in getattr(base_sched.term, "stmts", ())
            }
            layout_coords = getattr(getattr(base_sched, "_layout", None), "coords", {})
            outermost_inames = {
                coords[0] for coords in layout_coords.values() if coords
            }
            # Prefer already group-mapped outermost loops as staging scopes;
            # otherwise outermost non-reduction loops (required by cache_local).
            group_scoped = [
                (lh, inames)
                for idx, (lh, inames) in enumerate(active)
                if any(
                    str(tags.get(n, "")).strip().lower().startswith("g.")
                    for n in inames
                )
                and (not outermost_inames or any(n in outermost_inames for n in inames))
                and not loop_is_reduction[idx]
            ]
            if group_scoped:
                at_candidates = group_scoped[:2]
            else:
                at_candidates = [
                    (lh, inames)
                    for idx, (lh, inames) in enumerate(active)
                    if not loop_is_reduction[idx]
                    and (
                        not outermost_inames
                        or any(n in outermost_inames for n in inames)
                    )
                ][:2]

            for pname, ptype in base_sched.term.params:
                if _reached_limit():
                    return candidates
                if not hasattr(ptype, "axes"):
                    continue
                if pname in written_arrays:
                    continue
                if not hasattr(arr_handles, pname):
                    continue
                ah = getattr(arr_handles, pname)
                for lh, inames in at_candidates:
                    if _reached_limit():
                        return candidates
                    if entry is not None and not _array_read_reused_at(
                        entry, pname, inames
                    ):
                        continue
                    pad_retry_fallback = False
                    try:
                        res_pad = base_sched.cache_local(ah, at=lh, pad=1)
                        if _move_result_is_legally_valid(res_pad, base_sched):
                            candidates.append(
                                LegalMove(
                                    name=f"cache_local_{pname}_at_{lh}_pad1",
                                    description=(
                                        f"Stage read-reused array {pname} in "
                                        f"local/shared memory at {lh} with +1 "
                                        "bank-conflict padding"
                                    ),
                                    apply_fn=lambda s, a=ah, h=lh: s.cache_local(
                                        a, at=h, pad=1
                                    ),
                                    category="memory",
                                )
                            )
                            continue
                        pad_retry_fallback = True
                    except (
                        IllegalCast,
                        UnbuildableSchedule,
                        ValueError,
                        TypeError,
                        RuntimeError,
                    ) as exc:
                        if "pad" in str(exc).lower():
                            pad_retry_fallback = True
                    if pad_retry_fallback and not _reached_limit():
                        _try_add(
                            name=f"cache_local_{pname}_at_{lh}",
                            description=(
                                f"Stage read-reused array {pname} in local/shared "
                                f"memory at {lh}"
                            ),
                            apply_fn=lambda s, a=ah, h=lh: s.cache_local(a, at=h),
                            category="memory",
                        )

    # 5. Timsort-style checked guarded specializations (divisible tiles)
    if include_guarded and not _reached_limit():
        guard_widths = (8, 16)
        seen_guard_pairs: set[tuple[str, str, int]] = set()
        for idx, (lh, _inames) in enumerate(active):
            if _reached_limit():
                return candidates
            if loop_is_tagged[idx] or loop_const_extent[idx] is not None:
                continue
            if is_gpu and (
                loop_is_reduction[idx]
                or bool(loop_insns[idx] & g0_insns)
                or bool(loop_insns[idx] & l0_insns)
                or (
                    bool(all_insns)
                    and not (
                        all_insns <= (loop_insns[idx] | g0_insns)
                        and all_insns <= (loop_insns[idx] | l0_insns)
                    )
                )
            ):
                continue
            size_params = sorted(loop_size_params[idx])
            for pname in size_params:
                for w in guard_widths:
                    if _reached_limit():
                        return candidates
                    key = (str(lh), pname, w)
                    if key in seen_guard_pairs:
                        continue
                    seen_guard_pairs.add(key)
                    guard = Divisible(pname, w)
                    if not is_gpu:

                        def _make_cpu_spec(
                            h: Any = lh,
                            factor: int = w,
                            g: Guard = guard,
                            lbl: str = f"{pname}_div{w}",
                        ) -> Callable[[Any], Any]:
                            return lambda s: s.specialize_when(
                                g,
                                lambda br: br.split(h, factor).simd(h.inner),
                                label=lbl,
                            )

                        _try_add(
                            name=f"specialize_div_{pname}_{w}_{lh}",
                            description=(
                                f"Specialize when {pname} % {w} == 0: "
                                f"split({lh}, {w}) + simd({lh}.inner) + fallback"
                            ),
                            apply_fn=_make_cpu_spec(),
                            category="guarded_specialization",
                            guard=guard,
                        )
                    else:

                        def _make_gpu_spec(
                            h: Any = lh,
                            factor: int = w,
                            g: Guard = guard,
                            lbl: str = f"{pname}_div{w}",
                        ) -> Callable[[Any], Any]:
                            return lambda s: s.specialize_when(
                                g,
                                lambda br: (
                                    br.split(h, factor)
                                    .on_groups(h.outer)
                                    .on_items(h.inner)
                                ),
                                label=lbl,
                            )

                        _try_add(
                            name=f"specialize_div_{pname}_{w}_{lh}",
                            description=(
                                f"Specialize when {pname} % {w} == 0: "
                                f"split({lh}, {w}) + GPU groups/items + fallback"
                            ),
                            apply_fn=_make_gpu_spec(),
                            category="guarded_specialization",
                            guard=guard,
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

    if hasattr(val, "numpy") and callable(val.numpy):
        return np.asarray(val.numpy())
    return np.asarray(val)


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
    """Verify numerical parity of ``candidate`` against ``reference`` on ``inputs``.

    Parameters
    ----------
    candidate:
        A :class:`~loopty.schedule.Schedule`, :class:`~loopty.guards.DispatchSchedule`,
        or compiled callable.
    reference:
        A baseline ``@kernel``, :class:`~loopty.schedule.Schedule`, or callable
        producing reference outputs in-place.
    inputs:
        Mapping of kernel arguments or a :class:`WorkloadCase` (from which
        deterministic inputs are synthesized automatically).
    """
    import numpy as np

    if isinstance(inputs, WorkloadCase):
        term_source = (
            candidate
            if hasattr(candidate, "term") or hasattr(candidate, "params")
            else reference
        )
        base_inputs = inputs.make_inputs(term_source, seed=seed)
    else:
        base_inputs = dict(inputs)

    cand_in = _clone_inputs(base_inputs)
    ref_in = _clone_inputs(base_inputs)

    # Compile/run candidate
    if isinstance(candidate, DispatchSchedule):
        cand_fn = candidate.compiled(target=target) if target else candidate.compiled()
    elif hasattr(candidate, "compiled") and callable(candidate.compiled):
        sched = (
            candidate.retarget(target)
            if target is not None and getattr(candidate, "target", None) != target
            else candidate
        )
        cand_fn = sched.compiled()
    elif callable(candidate):
        cand_fn = candidate
    else:
        raise TypeError(f"unsupported candidate type {type(candidate).__name__}")

    # Compile/run reference
    if isinstance(reference, DispatchSchedule):
        ref_fn = reference.compiled(target=target) if target else reference.compiled()
    elif hasattr(reference, "compiled") and callable(reference.compiled):
        rsched = (
            reference.retarget(target)
            if target is not None and getattr(reference, "target", None) != target
            else reference
        )
        ref_fn = rsched.compiled()
    elif callable(reference):
        ref_fn = reference
    else:
        raise TypeError(f"unsupported reference type {type(reference).__name__}")

    cand_out = cand_fn(**cand_in)
    ref_out = ref_fn(**ref_in)

    # Identify output array names from term statements or returned dict keys.
    term = getattr(candidate, "term", getattr(reference, "term", None))
    out_names: set[str] = set()
    if isinstance(cand_out, Mapping):
        out_names.update(cand_out.keys())
    if isinstance(ref_out, Mapping):
        out_names.update(ref_out.keys())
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
    failed_names: list[str] = []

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
        c_arr = _as_numpy(c_val)
        r_arr = _as_numpy(r_val)
        if c_arr.shape != r_arr.shape:
            all_ok = False
            per_output[name] = float("inf")
            failed_names.append(f"{name} (shape {c_arr.shape} != {r_arr.shape})")
            continue
        if c_arr.size == 0:
            per_output[name] = 0.0
            continue
        err = float(np.max(np.abs(c_arr.astype(np.float64) - r_arr.astype(np.float64))))
        per_output[name] = err
        max_err = max(max_err, err)
        if not bool(np.allclose(c_arr, r_arr, rtol=rtol, atol=atol)):
            all_ok = False
            failed_names.append(f"{name} (max_abs_err={err:.3e})")

    reason = "" if all_ok else f"parity mismatch on {', '.join(failed_names)}"
    return ParityCheck(
        passed=all_ok,
        max_abs_error=max_err,
        per_output_error=per_output,
        reason=reason,
    )


def _infer_higher_is_better(metric: str) -> bool:
    m = metric.strip().lower()
    lower_tokens = (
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
    if any(tok in m for tok in lower_tokens):
        return False
    return True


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
        """Return ``True`` if this entry strictly improves on ``other``."""
        if self.higher_is_better:
            return self.score > other.score
        return self.score < other.score


class EvolutionLedger:
    """MAP-Elites ledger for verified schedules across ``(regime_key, metric)`` cells.

    Maintains the best legal, parity-verified schedule per ``(regime_key, metric)``
    cell, supports multi-objective Pareto-front queries (:meth:`pareto_front`),
    per-case lookup (:meth:`best_for`), and synthesis of a verified
    :class:`~loopty.guards.DispatchSchedule` (:meth:`compile_dispatcher`).
    """

    def __init__(self, *, default_metric: str = "latency_ms") -> None:
        self._default_metric = default_metric
        self._cells: dict[tuple[str, str], EvolutionEntry] = {}
        self._history: list[EvolutionEntry] = []

    @property
    def default_metric(self) -> str:
        return self._default_metric

    @property
    def cells(self) -> dict[tuple[str, str], EvolutionEntry]:
        """Snapshot of the current MAP-Elites ``(regime_key, metric) -> entry`` grid."""
        return dict(self._cells)

    @property
    def history(self) -> tuple[EvolutionEntry, ...]:
        """Chronological log of all accepted recorded entries."""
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
        """Record a candidate schedule into the ``(regime_key, metric)`` cell.

        Rejects unbuildable or refuted schedules, and rejects candidates that
        fail numerical parity when ``verify_inputs`` is supplied (or when
        ``require_parity=True`` without passing parity).
        """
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
            chk = verify_parity(
                schedule,
                ref,
                verify_inputs,
                rtol=rtol,
                atol=atol,
            )
            if not chk.passed:
                return None
            parity_ok = True
            max_err = chk.max_abs_error
        elif require_parity:
            raise ValueError(
                "require_parity=True requires verify_inputs "
                "(and optionally verify_against)"
            )

        all_metrics = {str(k): float(v) for k, v in (metrics or {}).items()}
        all_metrics.setdefault(eff_metric, float(score))

        prov = dict(provenance or {})
        if hasattr(schedule, "history") and "schedule_history" not in prov:
            prov["schedule_history"] = tuple(getattr(schedule, "history", ()))
        if hasattr(schedule, "target") and "target" not in prov:
            prov["target"] = str(schedule.target)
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

        # 1. Exact cell hit on (key, eff_metric)
        direct = self._cells.get((key, eff_metric))
        if direct is not None:
            return direct

        # 2. If metric was not explicitly requested, check any metric recorded for key
        if metric is None:
            for (rk, _m), entry in self._cells.items():
                if rk == key:
                    return entry

        # 3. Guard-based regime match when given a WorkloadCase
        if isinstance(case, WorkloadCase):
            matching: list[EvolutionEntry] = []
            for (_rk, m), entry in self._cells.items():
                if metric is not None and m != metric:
                    continue
                if entry.guard is not None and entry.guard.eval_runtime(case.shapes):
                    matching.append(entry)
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
        """Return the non-dominated Pareto front across recorded elite entries.

        Parameters
        ----------
        regime_key:
            Optional regime filter; when ``None``, evaluates across all cells.
        objectives:
            Sequence of ``(metric_name, higher_is_better)`` pairs or mapping
            ``{metric_name: higher_is_better}``. When omitted, inferred from
            the metrics present on the candidate entries.
        """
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

        # Keep only entries that have values for all requested objectives.
        eligible = [e for e in pool if all(m in e.metrics for m, _hib in obj_list)]
        if not eligible:
            return []

        def _dominates(a: EvolutionEntry, b: EvolutionEntry) -> bool:
            strictly_better = False
            for m, hib in obj_list:
                va = a.metrics[m]
                vb = b.metrics[m]
                if hib:
                    if va < vb:
                        return False
                    if va > vb:
                        strictly_better = True
                else:
                    if va > vb:
                        return False
                    if va < vb:
                        strictly_better = True
            return strictly_better

        front: list[EvolutionEntry] = []
        for idx, cand in enumerate(eligible):
            if not any(
                _dominates(other, cand) for j, other in enumerate(eligible) if j != idx
            ):
                front.append(cand)
        return front

    def compile_dispatcher(
        self,
        suite: WorkloadSuite,
        base_schedule: Any,
        *,
        metric: str | None = None,
        name: str | None = None,
        fallback_transform: Callable[[Any], Any] | None = None,
    ) -> DispatchSchedule:
        """Synthesize a verified :class:`~loopty.guards.DispatchSchedule` for ``suite``.

        Routes each workload regime in ``suite`` to its winning specialized
        schedule from the ledger while guaranteeing ``base_schedule`` (or
        ``fallback_transform(base_schedule)``) as an unconditional general
        fallback covering 100% of the domain.
        """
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

        # Order cases by weight descending (ties broken by suite order) so
        # higher-priority workload regimes are checked first.
        ordered_cases = sorted(
            enumerate(suite.cases),
            key=lambda item: (-item[1].weight, item[0]),
        )

        branches: list[DispatchBranch] = []
        seen_guard_keys: set[str] = set()

        for _idx, case in ordered_cases:
            winner = self.best_for(case, metric=metric)
            if winner is None:
                continue
            win_sched = winner.schedule
            if isinstance(win_sched, DispatchSchedule):
                # If the winning entry is already a DispatchSchedule, hoist its
                # matching specialized branch (if any) cleanly.
                matched_branch: DispatchBranch | None = None
                for br in win_sched.branches:
                    if br.guard.eval_runtime(case.shapes):
                        matched_branch = br
                        break
                if matched_branch is not None:
                    guard = matched_branch.guard
                    branch_sched = matched_branch.schedule
                    cert = matched_branch.certificate
                else:
                    guard = (
                        winner.guard if winner.guard is not None else case.to_guard()
                    )
                    branch_sched = win_sched.fallback
                    cert = None
            else:
                if winner.guard is not None and winner.guard.eval_runtime(case.shapes):
                    guard = winner.guard
                else:
                    guard = case.to_guard()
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
            name=name
            or f"{getattr(fallback.term, 'name', 'kernel')}_evolved_dispatch",
            base_schedule=base_schedule,
        )


# }}}
