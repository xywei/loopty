"""Unified AST, expression FLOP counting, and lazy ISL cardinality helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import numpy as np

_NAMED_DTYPE_INFO: dict[str, tuple[int, str]] = {
    "Real": (8, "f"),
    "Float64": (8, "f"),
    "float64": (8, "f"),
    "Float32": (4, "f"),
    "float32": (4, "f"),
    "Float16": (2, "f"),
    "float16": (2, "f"),
    "BFloat16": (2, "f"),
    "bfloat16": (2, "f"),
    "Complex": (16, "c"),
    "complex128": (16, "c"),
    "complex64": (8, "c"),
    "Int": (4, "i"),
    "Nat": (4, "i"),
    "Int32": (4, "i"),
    "int32": (4, "i"),
    "Int64": (8, "i"),
    "int64": (8, "i"),
    "Int8": (1, "i"),
    "int8": (1, "i"),
    "UInt8": (1, "i"),
    "uint8": (1, "i"),
    "Bool": (1, "b"),
    "bool": (1, "b"),
}


def _dtype_itemsize_and_kind(dtype_obj: Any) -> tuple[int, str]:
    """Return ``(itemsize_bytes, kind)`` where kind is 'f', 'c', 'i', 'u', or 'b'."""
    if dtype_obj is None:
        return 8, "f"
    if hasattr(dtype_obj, "bits"):
        return max(1, int(dtype_obj.bits) // 8), "i"
    name = str(getattr(dtype_obj, "name", "") or "").strip()
    if name in _NAMED_DTYPE_INFO:
        return _NAMED_DTYPE_INFO[name]
    try:
        dt = np.dtype(getattr(dtype_obj, "numpy_dtype", dtype_obj))
        return int(dt.itemsize), str(dt.kind)
    except Exception:  # noqa: BLE001
        return 8, "f"


def _eval_symbolic_int(expr: Any, shape_map: Mapping[str, int]) -> int | None:
    """Evaluate a pymbolic or lanky integer expression using ``shape_map``."""
    if isinstance(expr, bool):
        return int(expr)
    if isinstance(expr, int | np.integer):
        return int(expr)
    if isinstance(expr, str):
        if expr in shape_map:
            return int(shape_map[expr])
        try:
            return int(expr)
        except ValueError:
            return None
    cls = type(expr).__name__
    if cls in ("Var", "Variable"):
        val = shape_map.get(expr.name)
        return int(val) if val is not None else None
    if cls in ("Sum", "Add", "Product", "Min", "Max", "Difference"):
        vals = [_eval_symbolic_int(c, shape_map) for c in expr.children]
        if any(v is None for v in vals):
            return None
        ivs = [v for v in vals if v is not None]
        if cls == "Product":
            return math.prod(ivs)
        if cls == "Min":
            return min(ivs)
        if cls == "Max":
            return max(ivs)
        return sum(ivs)
    if cls in ("FloorDiv", "Quotient", "Remainder"):
        n = _eval_symbolic_int(expr.numerator, shape_map)
        d = _eval_symbolic_int(expr.denominator, shape_map)
        if n is None or d is None or d == 0:
            return None
        if cls == "Remainder":
            return n % d
        if cls == "FloorDiv":
            return n // d
        return n // d if n % d == 0 else int(n / d)
    if cls == "Power":
        b, e = (
            _eval_symbolic_int(expr.base, shape_map),
            _eval_symbolic_int(expr.exponent, shape_map),
        )
        return None if (b is None or e is None or e < 0) else int(b**e)
    if cls in ("LeftShift", "RightShift"):
        a, b = (
            _eval_symbolic_int(expr.shiftee, shape_map),
            _eval_symbolic_int(expr.shift, shape_map),
        )
        if a is None or b is None or b < 0:
            return None
        return (a << b) if cls == "LeftShift" else (a >> b)
    return None


def _default_for_param(name: str) -> int:
    low = name.lower()
    if any(tok in low for tok in ("rem", "tail", "pad")):
        return 8
    if any(tok in low for tok in ("head", "tile", "blk", "block", "chunk")):
        return 32
    return 1 if low in ("b", "bs", "batch") else 64


def _eval_dim_with_defaults(
    expr: Any, shape_map: dict[str, int], defaulted: set[str], *, fallback: int = 64
) -> int:
    val = _eval_symbolic_int(expr, shape_map)
    if val is None:
        for vn in sorted(_expr_vars_generic(expr)):
            if vn not in shape_map:
                shape_map[vn] = _default_for_param(vn)
                defaulted.add(vn)
        val = _eval_symbolic_int(expr, shape_map)
    return int(val) if (val is not None and val > 0) else fallback


def _fix_isl_set(
    dom: Any,
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    assumptions: Any = None,
) -> Any:
    """Substitute all parameters of ``dom`` into a parameter-free concrete isl.Set."""
    import islpy as isl

    from loopty.verify.named import as_isl_set

    s = as_isl_set(dom)
    if assumptions is not None:
        try:
            a_set = as_isl_set(assumptions)
            if a_set.get_space().is_params():
                s = s.intersect_params(a_set)
        except Exception:  # noqa: BLE001
            pass

    ctx = s.get_ctx()
    for p_idx, pname in enumerate(list(s.get_var_names(isl.dim_type.param))):
        if pname in shape_map:
            val = int(shape_map[pname])
        else:
            inferred: int | None = None
            try:
                p_proj = s.params()
                p_dim = p_proj.find_dim_by_name(isl.dim_type.param, pname)
                if p_dim >= 0:
                    lo, hi = p_proj.dim_min_val(p_dim), p_proj.dim_max_val(p_dim)
                    if hi.is_int() and int(hi.to_python()) > 0:
                        inferred = int(hi.to_python())
                    elif lo.is_int() and int(lo.to_python()) > 0:
                        inferred = max(int(lo.to_python()), _default_for_param(pname))
            except Exception:  # noqa: BLE001
                inferred = None
            val = inferred if inferred is not None else _default_for_param(pname)
            shape_map[pname] = val
            defaulted.add(pname)
        s = s.fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, val))

    if s.dim(isl.dim_type.param) > 0:
        s = s.project_out(isl.dim_type.param, 0, s.dim(isl.dim_type.param))
    return s


def _isl_set_cardinality(concrete_set: Any) -> int:
    """Exact integer cardinality of a parameter-free bounded ``isl.Set``."""
    import islpy as isl

    if concrete_set.is_empty():
        return 0
    ndims = concrete_set.dim(isl.dim_type.set)
    if ndims == 0:
        return 1
    ctx = concrete_set.get_ctx()
    lows: list[int] = []
    highs: list[int] = []
    box = isl.Set.universe(concrete_set.get_space())
    for d in range(ndims):
        lo_v, hi_v = concrete_set.dim_min_val(d), concrete_set.dim_max_val(d)
        if not (lo_v.is_int() and hi_v.is_int()):
            return 0
        lo, hi = int(lo_v.to_python()), int(hi_v.to_python())
        if hi < lo:
            return 0
        lows.append(lo)
        highs.append(hi)
        box = box.lower_bound_val(isl.dim_type.set, d, isl.Val.int_from_si(ctx, lo))
        box = box.upper_bound_val(isl.dim_type.set, d, isl.Val.int_from_si(ctx, hi))
    box_vol = math.prod(hi - lo + 1 for lo, hi in zip(lows, highs, strict=True))
    if concrete_set.is_equal(box):
        return box_vol
    try:
        cv = concrete_set.count_val()
        if cv.is_int():
            return int(cv.to_python())
    except Exception:  # noqa: BLE001
        pass
    return box_vol


def _isl_dim_extents(
    isl_set: Any, hints: Mapping[str, int] | None = None
) -> dict[str, int]:
    """Per-dimension ``hi - lo + 1`` extents of an ``isl.Set`` (fixing ``hints``)."""
    import islpy as isl

    s = isl_set
    if hints:
        ctx = s.get_ctx()
        for idx, pname in enumerate(s.get_var_names(isl.dim_type.param)):
            if pname in hints:
                s = s.fix_val(
                    isl.dim_type.param, idx, isl.Val.int_from_si(ctx, int(hints[pname]))
                )
    out: dict[str, int] = {}
    if s.is_empty():
        return out
    for d, name in enumerate(s.get_var_names(isl.dim_type.set)):
        lo_v, hi_v = s.dim_min_val(d), s.dim_max_val(d)
        if lo_v.is_int() and hi_v.is_int():
            lo, hi = int(lo_v.to_python()), int(hi_v.to_python())
            if hi >= lo:
                out[name] = hi - lo + 1
    return out


_EXPR_SEQ_ATTRS = ("children", "parameters", "args")


_EXPR_CHILD_ATTRS = (
    "numerator",
    "denominator",
    "base",
    "exponent",
    "left",
    "right",
    "condition",
    "then",
    "else_",
    "child",
    "expr",
    "body",
    "shiftee",
    "shift",
)


def _walk_expr(
    expr: Any, *, include_aggregate: bool = True, descend_subscripts: bool = True
) -> Iterator[Any]:
    """Iterate over all AST nodes in a lanky or pymbolic expression."""
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | bool | str | np.number):
            continue
        if isinstance(cur, tuple | list):
            stack.extend(cur)
            continue
        yield cur
        cls = type(cur).__name__
        if cls == "Subscript":
            if descend_subscripts:
                if include_aggregate:
                    stack.append(cur.aggregate)
                idx = cur.index
                stack.extend(idx if isinstance(idx, tuple) else (idx,))
            continue
        if cls == "Reduction" or (hasattr(cur, "inames") and hasattr(cur, "expr")):
            inner = getattr(cur, "body", getattr(cur, "expr", None))
            if inner is not None:
                stack.append(inner)
            continue
        for attr in _EXPR_SEQ_ATTRS:
            vals = getattr(cur, attr, None)
            if isinstance(vals, tuple | list):
                stack.extend(vals)
        for attr in _EXPR_CHILD_ATTRS:
            val = getattr(cur, attr, None)
            if val is not None:
                stack.append(val)


def _expr_vars_generic(expr: Any) -> set[str]:
    return {n.name for n in _walk_expr(expr) if type(n).__name__ in ("Var", "Variable")}


def _collect_subscripts_generic(expr: Any) -> list[tuple[str, tuple[Any, ...]]]:
    out: list[tuple[str, tuple[Any, ...]]] = []
    for node in _walk_expr(expr, include_aggregate=False):
        if type(node).__name__ == "Subscript":
            agg_name = getattr(node.aggregate, "name", None)
            if isinstance(agg_name, str):
                idx = node.index
                out.append((agg_name, idx if isinstance(idx, tuple) else (idx,)))
    return out


def _collect_reductions_generic(expr: Any) -> list[Any]:
    return [node for node in _walk_expr(expr) if type(node).__name__ == "Reduction"]


_TRANSCENDENTALS = frozenset(
    {
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "erf",
        "erfc",
        "pow",
        "hypot",
    }
)


def _count_expr_flops_generic(
    expr: Any,
    *,
    outer_card: int = 1,
    reduction_trip: Callable[[Any], int | None] | None = None,
    count_floor_div: bool = True,
) -> float | None:
    """Count FLOPs in a lanky or pymbolic expression with pluggable reduction trips."""

    def _sum_subs(nodes: Iterable[Any], scale: int) -> float | None:
        total = 0.0
        for c in nodes:
            sub = _rec(c, scale)
            if sub is None:
                return None
            total += sub
        return total

    def _rec(node: Any, scale: int) -> float | None:
        if node is None or isinstance(node, int | float | bool | str | np.number):
            return 0.0
        cls = type(node).__name__
        if cls in ("Var", "Variable", "Subscript"):
            return 0.0
        is_red = (
            cls == "Reduction"
            or (hasattr(node, "domain") and hasattr(node, "body"))
            or (hasattr(node, "inames") and hasattr(node, "expr"))
        )
        if is_red and reduction_trip is not None:
            trip = reduction_trip(node)
            if trip is None:
                return None
            inner = _rec(getattr(node, "body", getattr(node, "expr", None)), 1)
            return None if inner is None else float(trip) * (inner + 1.0)
        if cls in ("Add", "Sum", "Product", "ExplicitProduct", "Difference"):
            sub = _sum_subs(node.children, scale)
            return (
                None
                if sub is None
                else float(max(0, len(node.children) - 1)) * float(scale) + sub
            )
        if cls == "Quotient" or (count_floor_div and cls == "FloorDiv"):
            sub = _sum_subs((node.numerator, node.denominator), scale)
            return None if sub is None else float(scale) + sub
        if cls == "Power":
            sub = _sum_subs((node.base, node.exponent), scale)
            if sub is None:
                return None
            cost = 1.0 if isinstance(node.exponent, int | np.integer) else 4.0
            return cost * float(scale) + sub
        if cls in ("Call", "Elementary", "OpaqueCall"):
            fn_obj = getattr(node, "function", getattr(node, "name", ""))
            fn_name = str(getattr(fn_obj, "name", fn_obj) or "").lower()
            base = (
                8.0
                if fn_name in _TRANSCENDENTALS
                else (2.0 if fn_name in ("sqrt", "rsqrt", "fma", "mad") else 1.0)
            )
            sub = _sum_subs(
                getattr(node, "parameters", getattr(node, "args", ())) or (), scale
            )
            return None if sub is None else base * float(scale) + sub
        if cls in ("If", "Select", "Masked", "Chosen", "FiberSelector") or (
            hasattr(node, "then") and hasattr(node, "else_")
        ):
            t_ops, e_ops = _rec(node.then, scale), _rec(node.else_, scale)
            return None if (t_ops is None or e_ops is None) else max(t_ops, e_ops)
        if cls == "Abs":
            sub = _rec(getattr(node, "child", getattr(node, "expr", None)), scale)
            return None if sub is None else float(scale) + sub
        if hasattr(node, "child") or hasattr(node, "expr"):
            inner = getattr(node, "child", getattr(node, "expr", None))
            if inner is not None and inner is not node:
                return _rec(inner, scale)
        return 0.0

    return _rec(expr, outer_card)


def _count_term_expr_flops(
    expr: Any,
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    assumptions: Any = None,
    outer_card: int = 1,
) -> float:
    res = _count_expr_flops_generic(
        expr,
        outer_card=outer_card,
        reduction_trip=lambda node: _isl_set_cardinality(
            _fix_isl_set(node.domain, shape_map, defaulted, assumptions=assumptions)
        ),
        count_floor_div=True,
    )
    return float(res or 0.0)
