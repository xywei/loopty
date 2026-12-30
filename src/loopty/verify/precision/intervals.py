"""Term reduction analysis, interval range propagation, and precision report types.

Zero heavy top-level imports (preserves Loopty's lazy import boundary).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from .mixed import _is_floating_or_complex_param
from .spec import (
    _fact_meta,
    _fmt_num,
    _json_float,
)


@dataclass(frozen=True)
class StagePrecisionReport:
    """Certified precision, dynamic-range, and error-budget report for one stage."""

    stage_name: str
    storage_fmt: str
    accum_fmt: str
    array_formats: dict[str, str]
    reduction_length: int
    has_reduction: bool
    peak_dynamic_range: float | None
    min_nonzero_abs: float | None
    certified_error_bound: float
    tol: float | None
    cond_est: float
    error_model: Literal["worst_case", "rms"]
    passed: bool
    per_block_scale: bool
    memory_savings_vs_fp64: float
    bandwidth_compression_ratio: float
    facts: tuple[Any, ...] = ()
    warnings: tuple[str, ...] = ()
    recommendations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "storage_fmt": self.storage_fmt,
            "accum_fmt": self.accum_fmt,
            "array_formats": dict(self.array_formats),
            "reduction_length": self.reduction_length,
            "has_reduction": self.has_reduction,
            "peak_dynamic_range": (
                _json_float(self.peak_dynamic_range)
                if self.peak_dynamic_range is not None
                else None
            ),
            "min_nonzero_abs": (
                _json_float(self.min_nonzero_abs)
                if self.min_nonzero_abs is not None
                else None
            ),
            "certified_error_bound": _json_float(self.certified_error_bound),
            "tol": _json_float(self.tol) if self.tol is not None else None,
            "cond_est": _json_float(self.cond_est),
            "error_model": self.error_model,
            "passed": self.passed,
            "per_block_scale": self.per_block_scale,
            "memory_savings_vs_fp64": _json_float(self.memory_savings_vs_fp64),
            "bandwidth_compression_ratio": _json_float(
                self.bandwidth_compression_ratio
            ),
            "facts": [_fact_meta(f) for f in self.facts],
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
        }


@dataclass(frozen=True)
class PrecisionReport:
    """Structured precision & error-budget report for a Schedule or Pipeline."""

    name: str
    target: str
    stages: tuple[StagePrecisionReport, ...]
    tol: float | None
    passed: bool
    worst_error_bound: float
    peak_dynamic_range: float | None
    memory_savings_vs_fp64: float
    bandwidth_compression_ratio: float
    facts: tuple[Any, ...] = ()
    warnings: tuple[str, ...] = ()
    recommendations: tuple[str, ...] = ()
    array_floors: Mapping[str, Any] = field(default_factory=dict)
    violations: tuple[Any, ...] = ()
    lanky_certificates: tuple[Any, ...] = ()

    @property
    def effective_floor(self) -> float:
        """Worst composed effective rounding floor across all stages and arrays."""
        return self.worst_error_bound

    @property
    def storage_fmt(self) -> str:
        if not self.stages:
            return "fp64"
        fmts = {st.storage_fmt for st in self.stages}
        return next(iter(fmts)) if len(fmts) == 1 else "mixed"

    @property
    def accum_fmt(self) -> str:
        if not self.stages:
            return "fp64"
        fmts = {st.accum_fmt for st in self.stages}
        return next(iter(fmts)) if len(fmts) == 1 else "mixed"

    def stage_map(self) -> dict[str, StagePrecisionReport]:
        return {st.stage_name: st for st in self.stages}

    def summary(self) -> str:
        """Render a Markdown precision attribution table and formal verdict."""
        verdict = "VERIFIED" if self.passed else "REFUTED"
        tol_str = f"`{self.tol:.2e}`" if self.tol is not None else "`unconstrained`"
        lines = [
            f"## Precision Report: `{self.name}` (target=`{self.target}`, "
            f"tol={tol_str}) — **{verdict}**",
            "",
            "| Stage | Storage | Accum | Red Len | Peak |x| | Certified Err | "
            "Tol | Mem Savings vs FP64 | Status |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for st in self.stages:
            peak = (
                _fmt_num(st.peak_dynamic_range)
                if st.peak_dynamic_range is not None
                else "-"
            )
            st_tol = _fmt_num(st.tol) if st.tol is not None else "-"
            status_str = "PASS" if st.passed else "FAIL"
            lines.append(
                f"| {st.stage_name} | `{st.storage_fmt}` | `{st.accum_fmt}` | "
                f"{st.reduction_length} | {peak} | "
                f"{_fmt_num(st.certified_error_bound)} | {st_tol} | "
                f"{st.memory_savings_vs_fp64 * 100.0:.1f}% "
                f"({st.bandwidth_compression_ratio:.2f}x) | {status_str} |"
            )
        lines.append("")
        lines.append(
            f"**Summary:** worst certified error = "
            f"`{_fmt_num(self.worst_error_bound)}`, "
            f"avg memory/bandwidth savings vs FP64 = "
            f"`{self.memory_savings_vs_fp64 * 100.0:.1f}%` "
            f"(`{self.bandwidth_compression_ratio:.2f}x`), "
            f"discharged facts = `{len(self.facts)}`."
        )
        if self.warnings:
            lines.append("**Warnings:** " + "; ".join(self.warnings))
        if self.recommendations:
            lines.append(
                "**Recommendations:** "
                + ", ".join(f"`{r}`" for r in self.recommendations)
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "storage_fmt": self.storage_fmt,
            "accum_fmt": self.accum_fmt,
            "tol": _json_float(self.tol) if self.tol is not None else None,
            "passed": self.passed,
            "worst_error_bound": _json_float(self.worst_error_bound),
            "peak_dynamic_range": (
                _json_float(self.peak_dynamic_range)
                if self.peak_dynamic_range is not None
                else None
            ),
            "memory_savings_vs_fp64": _json_float(self.memory_savings_vs_fp64),
            "bandwidth_compression_ratio": _json_float(
                self.bandwidth_compression_ratio
            ),
            "stages": [st.to_dict() for st in self.stages],
            "facts": [_fact_meta(f) for f in self.facts],
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
            **(
                {
                    "array_floors": {
                        k: v.to_dict() if hasattr(v, "to_dict") else v
                        for k, v in self.array_floors.items()
                    }
                }
                if self.array_floors
                else {}
            ),
            **(
                {
                    "violations": [
                        v.to_dict() if hasattr(v, "to_dict") else v
                        for v in self.violations
                    ]
                }
                if self.violations
                else {}
            ),
        }


def _parse_bound_entry(
    val: Any, *, label: str = "bounds"
) -> tuple[float, float, float | None]:
    """Normalize a bound spec into ``(lo, hi, min_nonzero_abs)``."""
    if isinstance(val, bool):
        raise TypeError(f"{label} cannot be bool")
    if isinstance(val, int | float | Fraction | np.number):
        m = float(val)
        if not math.isfinite(m) or m < 0.0:
            raise ValueError(f"{label} scalar magnitude must be finite >= 0, got {val}")
        return -m, m, None
    if isinstance(val, tuple | list) and len(val) == 2:
        lo, hi = float(val[0]), float(val[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(
                f"{label} interval (lo, hi) must satisfy lo <= hi, got {val}"
            )
        min_nz: float | None = None
        if lo > 0.0:
            min_nz = lo
        elif hi < 0.0:
            min_nz = abs(hi)
        return lo, hi, min_nz
    if isinstance(val, Mapping):
        if "lo" in val and "hi" in val:
            lo, hi = float(val["lo"]), float(val["hi"])
            if lo > hi:
                raise ValueError(f"{label}: lo ({lo}) > hi ({hi})")
            min_nz = (
                float(val["min_nonzero_abs"])
                if val.get("min_nonzero_abs") is not None
                else (lo if lo > 0 else (abs(hi) if hi < 0 else None))
            )
            return lo, hi, min_nz
        if "max_abs" in val:
            m = float(val["max_abs"])
            if not math.isfinite(m) or m < 0.0:
                raise ValueError(f"{label}.max_abs must be finite >= 0, got {m}")
            min_nz = (
                float(val["min_nonzero_abs"])
                if val.get("min_nonzero_abs") is not None
                else None
            )
            return -m, m, min_nz
    raise TypeError(
        f"unsupported {label} specification {val!r}; expected float max_abs, "
        "(lo, hi) interval, or dict with max_abs/lo/hi"
    )


def _normalize_term_bounds(
    bounds: Any,
    floating_names: Sequence[str],
) -> dict[str, tuple[float, float, float | None]]:
    """Map floating parameter names to normalized ``(lo, hi, min_nonzero_abs)``."""
    if bounds is None:
        return {}
    if isinstance(bounds, Mapping) and not (
        {"max_abs", "lo", "hi", "min_nonzero_abs"} & set(bounds)
    ):
        out: dict[str, tuple[float, float, float | None]] = {}
        default_entry = (
            _parse_bound_entry(bounds["*"], label="bounds['*']")
            if "*" in bounds
            else (
                _parse_bound_entry(bounds["default"], label="bounds['default']")
                if "default" in bounds
                else None
            )
        )
        for name in floating_names:
            if name in bounds:
                out[name] = _parse_bound_entry(bounds[name], label=f"bounds[{name!r}]")
            elif default_entry is not None:
                out[name] = default_entry
        for k, v in bounds.items():
            if k not in ("*", "default") and k not in out:
                out[k] = _parse_bound_entry(v, label=f"bounds[{k!r}]")
        return out
    entry = _parse_bound_entry(bounds)
    return {name: entry for name in floating_names}


def _isl_reduction_trip_count(
    red: Any, sizes: Mapping[str, int]
) -> int | None:
    """Compute concrete reduction trip count from ``red.domain`` + ``sizes``."""
    try:
        import islpy as isl
    except ImportError:
        return None
    dom = red.domain
    if dom is None:
        return None
    try:
        n_params = dom.dim(isl.dim_type.param)
        for i in range(n_params):
            pname = dom.get_dim_name(isl.dim_type.param, i)
            if pname in sizes:
                val = isl.Val.int_from_si(dom.get_ctx(), int(sizes[pname]))
                dom = dom.fix_val(isl.dim_type.param, i, val)
        red_inames = set(getattr(red, "inames", ()))
        n_set = dom.dim(isl.dim_type.set)
        total = 1
        found_any = False
        for d in range(n_set):
            dname = dom.get_dim_name(isl.dim_type.set, d)
            if red_inames and dname not in red_inames:
                continue
            found_any = True
            # Project to dim d to get constant bounds
            proj = dom
            if d + 1 < n_set:
                proj = proj.project_out(isl.dim_type.set, d + 1, n_set - (d + 1))
            if d > 0:
                proj = proj.project_out(isl.dim_type.set, 0, d)
            lo_pw = proj.dim_min(0)
            hi_pw = proj.dim_max(0)
            pieces_lo: list[int] = []
            pieces_hi: list[int] = []
            lo_pw.foreach_piece(
                lambda _s, aff: pieces_lo.append(
                    int(aff.get_constant_val().to_python())
                )
                if aff.is_cst()
                else None
            )
            hi_pw.foreach_piece(
                lambda _s, aff: pieces_hi.append(
                    int(aff.get_constant_val().to_python())
                )
                if aff.is_cst()
                else None
            )
            if not pieces_lo or not pieces_hi:
                return None
            span = max(0, max(pieces_hi) - min(pieces_lo) + 1)
            total *= span
        if not found_any:
            return None
        return max(1, total) if total > 0 else 1
    except Exception:  # noqa: BLE001
        return None


def _analyze_term_reductions(
    term: Any,
    *,
    sizes: Mapping[str, int] | None = None,
    reduction_len: int | None = None,
) -> tuple[bool, int]:
    """Return ``(has_floating_sum_reduction, max_reduction_length)`` for ``term``."""
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Access, ArrType, Reduction

    arr_types = {
        n: t for n, t in (*term.params, *term.temporaries) if isinstance(t, ArrType)
    }
    size_map = dict(sizes or {})
    has_red = False
    max_k = 1

    def _is_float_arr(name: str) -> bool:
        typ = arr_types.get(name)
        if typ is None:
            return False
        return _is_floating_or_complex_param(typ)

    for stmt in term.stmts:
        assignee_fp = _is_float_arr(stmt.assignee.array)
        stack: list[Any] = [stmt.expr]
        while stack:
            node = stack.pop()
            if isinstance(node, Reduction):
                if node.op == "sum" and assignee_fp:
                    has_red = True
                    if reduction_len is not None:
                        k_val = int(reduction_len)
                    else:
                        inferred = _isl_reduction_trip_count(node, size_map)
                        k_val = inferred if inferred is not None else 64
                    max_k = max(max_k, k_val)
                stack.append(node.body)
            elif isinstance(node, Access):
                continue
            elif isinstance(node, tuple | list):
                stack.extend(node)
            elif isinstance(node, EXPR_NODE_TYPES):
                from loopty.ir.description import fast_init_args

                stack.extend(fast_init_args(node))
        if stmt.kind == "accumulate" and assignee_fp:
            has_red = True
            if reduction_len is not None:
                max_k = max(max_k, int(reduction_len))
            else:
                max_k = max(max_k, 64)

    return has_red, (max_k if has_red else 1)


def _interval_hull(
    a: tuple[float, float, float | None] | None,
    b: tuple[float, float, float | None] | None,
) -> tuple[float, float, float | None] | None:
    if a is None:
        return b
    if b is None:
        return a
    lo = min(a[0], b[0])
    hi = max(a[1], b[1])
    if a[2] is not None and b[2] is not None:
        mnz: float | None = min(a[2], b[2])
    else:
        mnz = lo if lo > 0.0 else (abs(hi) if hi < 0.0 else None)
    return lo, hi, mnz


def _expr_array_name(expr: Any) -> str | None:
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access

    if isinstance(expr, Access):
        return expr.array
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        return expr.aggregate.name
    return None


def _is_negated_array(expr: Any) -> str | None:
    from loopty.ir.expr import PRODUCT_TYPES

    if isinstance(expr, PRODUCT_TYPES) and len(expr.children) == 2:
        c0, c1 = expr.children
        if isinstance(c0, int | float | np.number) and float(c0) == -1.0:
            return _expr_array_name(c1)
        if isinstance(c1, int | float | np.number) and float(c1) == -1.0:
            return _expr_array_name(c0)
    return None


def _eval_interval(
    expr: Any,
    env: Mapping[str, tuple[float, float, float | None]],
    *,
    sizes: Mapping[str, int],
    reduction_len: int | None,
    max_of: Mapping[str, str] | None = None,
    unit_peak_arrays: frozenset[str] = frozenset(),
) -> tuple[float, float, float | None] | None:
    """Conservative interval arithmetic evaluator over Loopty ``Term`` expressions."""
    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        IF_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, Reduction

    if isinstance(expr, bool | np.bool_):
        return None
    if isinstance(expr, int | float | np.number):
        v = float(expr)
        return (v, v, abs(v) if v != 0.0 else None)
    if isinstance(expr, Access):
        return env.get(expr.array)
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        return env.get(expr.aggregate.name)
    if isinstance(expr, VAR_TYPES):
        return env.get(expr.name)
    if isinstance(expr, Reduction):
        inner = _eval_interval(
            expr.body,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        if inner is None:
            return None
        lo, hi, _mnz = inner
        if expr.op in ("max", "min"):
            return inner
        if expr.op == "sum":
            k_val = (
                int(reduction_len)
                if reduction_len is not None
                else (_isl_reduction_trip_count(expr, sizes) or 64)
            )
            body_arr = _expr_array_name(expr.body)
            lo_sum = lo * k_val
            if body_arr is not None and body_arr in unit_peak_arrays:
                # Shifted softmax exp(x - max(x)) achieves 1.0 at the argmax
                lo_sum = max(lo_sum, 1.0)
            mnz = lo_sum if lo_sum > 0.0 else None
            return (lo_sum, hi * k_val, mnz)
        return None
    if isinstance(expr, ADD_TYPES):
        lo_s = hi_s = 0.0
        for child in expr.children:
            iv = _eval_interval(
                child,
                env,
                sizes=sizes,
                reduction_len=reduction_len,
                max_of=max_of,
                unit_peak_arrays=unit_peak_arrays,
            )
            if iv is None:
                return None
            lo_s += iv[0]
            hi_s += iv[1]
        # Exact identity: x - reduce_max(x) <= 0 (shifted softmax / log-sum-exp)
        if max_of and len(expr.children) == 2:
            a0 = _expr_array_name(expr.children[0])
            b1 = _is_negated_array(expr.children[1])
            a1 = _expr_array_name(expr.children[1])
            b0 = _is_negated_array(expr.children[0])
            if (a0 and b1 and max_of.get(b1) == a0) or (
                a1 and b0 and max_of.get(b0) == a1
            ):
                hi_s = min(hi_s, 0.0)
        mnz = lo_s if lo_s > 0.0 else (abs(hi_s) if hi_s < 0.0 else None)
        return (lo_s, hi_s, mnz)
    if isinstance(expr, PRODUCT_TYPES):
        lo_p = hi_p = 1.0
        for child in expr.children:
            iv = _eval_interval(
                child,
                env,
                sizes=sizes,
                reduction_len=reduction_len,
                max_of=max_of,
                unit_peak_arrays=unit_peak_arrays,
            )
            if iv is None:
                return None
            cands = (lo_p * iv[0], lo_p * iv[1], hi_p * iv[0], hi_p * iv[1])
            lo_p, hi_p = min(cands), max(cands)
        mnz = lo_p if lo_p > 0.0 else (abs(hi_p) if hi_p < 0.0 else None)
        return (lo_p, hi_p, mnz)
    if isinstance(expr, QUOTIENT_TYPES):
        num = _eval_interval(
            expr.numerator,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        den = _eval_interval(
            expr.denominator,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        if num is None or den is None:
            return None
        if den[0] <= 0.0 <= den[1]:
            return None
        cands = (
            num[0] / den[0], num[0] / den[1], num[1] / den[0], num[1] / den[1]
        )
        lo_q, hi_q = min(cands), max(cands)
        mnz = lo_q if lo_q > 0.0 else (abs(hi_q) if hi_q < 0.0 else None)
        return (lo_q, hi_q, mnz)
    if isinstance(expr, IF_TYPES):
        t_iv = _eval_interval(
            expr.then,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        e_iv = _eval_interval(
            expr.else_,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        return _interval_hull(t_iv, e_iv)
    if isinstance(expr, CALL_TYPES) and isinstance(expr.function, VAR_TYPES):
        fname = expr.function.name
        if not expr.parameters:
            return None
        a0 = _eval_interval(
            expr.parameters[0],
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        if a0 is None:
            return None
        if fname == "exp":
            lo_e = math.exp(max(a0[0], -700.0))
            hi_e = math.inf if a0[1] > 709.0 else math.exp(a0[1])
            return (lo_e, hi_e, None)
        if fname == "tanh":
            return (math.tanh(a0[0]), math.tanh(a0[1]), None)
        if fname == "sqrt":
            lo_r = math.sqrt(max(0.0, a0[0]))
            hi_r = math.sqrt(max(0.0, a0[1]))
            return (lo_r, hi_r, lo_r if lo_r > 0.0 else None)
        if fname in ("abs", "fabs"):
            lo_a = 0.0 if (a0[0] <= 0.0 <= a0[1]) else min(abs(a0[0]), abs(a0[1]))
            hi_a = max(abs(a0[0]), abs(a0[1]))
            return (lo_a, hi_a, lo_a if lo_a > 0.0 else None)
        if fname in ("fmax", "fmin") and len(expr.parameters) == 2:
            a1 = _eval_interval(
                expr.parameters[1],
                env,
                sizes=sizes,
                reduction_len=reduction_len,
                max_of=max_of,
                unit_peak_arrays=unit_peak_arrays,
            )
            if a1 is None:
                return None
            if fname == "fmax":
                lo_m, hi_m = max(a0[0], a1[0]), max(a0[1], a1[1])
            else:
                lo_m, hi_m = min(a0[0], a1[0]), min(a0[1], a1[1])
            mnz = lo_m if lo_m > 0.0 else (abs(hi_m) if hi_m < 0.0 else None)
            return (lo_m, hi_m, mnz)
    if type(expr).__name__ == "Abs":
        op = getattr(expr, "operand", getattr(expr, "child", None))
        a0 = _eval_interval(
            op,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        if a0 is None:
            return None
        lo_a = 0.0 if (a0[0] <= 0.0 <= a0[1]) else min(abs(a0[0]), abs(a0[1]))
        hi_a = max(abs(a0[0]), abs(a0[1]))
        return (lo_a, hi_a, lo_a if lo_a > 0.0 else None)
    return None


def _propagate_term_bounds(
    term: Any,
    init_bounds: Mapping[str, tuple[float, float, float | None]],
    *,
    sizes: Mapping[str, int],
    reduction_len: int | None,
) -> dict[str, tuple[float, float, float | None]]:
    """Propagate conservative value intervals through statements of ``term``."""
    from loopty.ir.expr import (
        CALL_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    env = dict(init_bounds)
    if not env:
        return env
    max_of: dict[str, str] = {}
    unit_peak: set[str] = set()
    for stmt in term.stmts:
        arr = stmt.assignee.array
        if isinstance(stmt.expr, Reduction) and stmt.expr.op == "max":
            src = _expr_array_name(stmt.expr.body)
            if src is not None:
                max_of[arr] = src
        iv = _eval_interval(
            stmt.expr,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=frozenset(unit_peak),
        )
        if (
            isinstance(stmt.expr, CALL_TYPES)
            and isinstance(stmt.expr.function, VAR_TYPES)
            and stmt.expr.function.name == "exp"
            and iv is not None
            and iv[1] == 1.0
        ):
            unit_peak.add(arr)
        if iv is not None:
            if arr in init_bounds:
                env[arr] = _interval_hull(env[arr], iv) or iv
            else:
                env[arr] = _interval_hull(env.get(arr), iv) or iv
    return env
