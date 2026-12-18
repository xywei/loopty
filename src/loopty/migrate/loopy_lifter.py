"""Tier 1 deterministic lifter: legacy Loopy ``TranslationUnit`` -> Loopty.

Inspects a :class:`loopy.TranslationUnit` (or :class:`loopy.LoopKernel`),
strips hardware/scheduling tags into a reconstructed :class:`loopty.Schedule`,
and emits clean idiomatic Python ``@kernel`` + ``schedule()`` source code.

All ``loopy``, ``islpy``, and ``pymbolic`` imports are kept strictly inside
functions so importing this module has zero eager dependency cost.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from loopty.migrate.types import MigrationDraft

__all__ = ["from_loopy"]


# {{{ Dtype formatting helpers

_LOOPTY_MATH_FUNCS: dict[str, str] = {
    "abs": "abs",
    "fabs": "abs",
    "fabsf": "abs",
    "sqrt": "sqrt",
    "sqrtf": "sqrt",
    "sin": "sin",
    "sinf": "sin",
    "cos": "cos",
    "cosf": "cos",
    "tan": "tan",
    "tanf": "tan",
    "asin": "arcsin",
    "asinf": "arcsin",
    "arcsin": "arcsin",
    "acos": "arccos",
    "acosf": "arccos",
    "arccos": "arccos",
    "atan": "arctan",
    "atanf": "arctan",
    "arctan": "arctan",
    "atan2": "arctan2",
    "atan2f": "arctan2",
    "arctan2": "arctan2",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "asinh": "asinh",
    "exp": "exp",
    "expf": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "logf": "log",
    "log2": "log2",
    "log10": "log10",
    "log1p": "log1p",
    "floor": "floor",
    "floorf": "floor",
    "ceil": "ceil",
    "ceilf": "ceil",
    "rint": "rint",
    "erf": "erf",
    "erfc": "erfc",
    "hypot": "hypot",
    "fmax": "fmax",
    "fmaxf": "fmax",
    "max": "fmax",
    "fmin": "fmin",
    "fminf": "fmin",
    "min": "fmin",
    "pow": "pow",
    "powf": "pow",
    "real": "real",
    "imag": "imag",
    "conj": "conj",
    "isfinite": "isfinite",
}


def _dtype_to_loopty(
    dtype: Any,
    *,
    need_numpy: set[bool],
    loopty_imports: set[str],
) -> str:
    """Map a Loopy / NumPy dtype to a clean Loopty annotation string."""
    if dtype is None:
        loopty_imports.add("Real")
        return "Real"
    # Loopy wraps numpy dtypes in NumpyType(np.dtype(...))
    np_dt = getattr(dtype, "numpy_dtype", None)
    if np_dt is None:
        try:
            np_dt = np.dtype(dtype)
        except Exception:  # noqa: BLE001
            loopty_imports.add("Real")
            return "Real"
    np_dt = np.dtype(np_dt)
    if np_dt == np.dtype(np.float64):
        loopty_imports.add("Real")
        return "Real"
    if np_dt == np.dtype(np.float32):
        need_numpy.add(True)
        return "np.float32"
    if np_dt == np.dtype(np.float16):
        need_numpy.add(True)
        return "np.float16"
    if np_dt == np.dtype(np.complex128):
        loopty_imports.add("Complex")
        return "Complex"
    if np_dt == np.dtype(np.complex64):
        need_numpy.add(True)
        return "np.complex64"
    if np_dt == np.dtype(np.int64):
        loopty_imports.add("Int")
        return "Int"
    if np_dt == np.dtype(np.int32):
        need_numpy.add(True)
        return "np.int32"
    if np_dt == np.dtype(np.int16):
        need_numpy.add(True)
        return "np.int16"
    if np_dt == np.dtype(np.int8):
        need_numpy.add(True)
        return "np.int8"
    if np_dt == np.dtype(np.uint64):
        need_numpy.add(True)
        return "np.uint64"
    if np_dt == np.dtype(np.uint32):
        need_numpy.add(True)
        return "np.uint32"
    if np_dt == np.dtype(np.bool_):
        loopty_imports.add("Bool")
        return "Bool"
    need_numpy.add(True)
    return f"np.{np_dt.name}"


def _is_integer_dtype(dtype: Any) -> bool:
    if dtype is None:
        return True
    np_dt = getattr(dtype, "numpy_dtype", None)
    if np_dt is None:
        try:
            np_dt = np.dtype(dtype)
        except Exception:  # noqa: BLE001
            return False
    return np.dtype(np_dt).kind in ("i", "u")


def _safe_ident(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not clean or clean[0].isdigit() or keyword.iskeyword(clean):
        clean = f"k_{clean}"
    return clean


# }}}


# {{{ Split-iname detection and ISL domain analysis


@dataclass(frozen=True)
class _SplitInfo:
    base: str
    outer: str
    inner: str
    factor: int


@dataclass(frozen=True)
class _InameBound:
    name: str
    lower: Any  # int or pymbolic expr
    upper: Any  # exclusive upper bound: int or pymbolic expr (iname < upper)
    is_simple_zero_based: bool
    extra_guards: tuple[str, ...] = ()


def _expr_vars(expr: Any) -> set[str]:
    import pymbolic.primitives as prim
    from pymbolic.mapper import WalkMapper

    found: set[str] = set()

    class _VarCollector(WalkMapper):
        def map_variable(self, node: prim.Variable) -> None:
            found.add(node.name)

        def map_reduction(self, node: Any) -> None:
            self.rec(node.expr)

    if isinstance(expr, prim.ExpressionNode):
        _VarCollector()(expr)
    return found


def _const_int(expr: Any) -> int | None:
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int | np.integer):
        return int(expr)
    return None


def _pw_aff_to_pymbolic(pw_aff: Any) -> Any:
    """Convert an islpy ``PwAff`` to a pymbolic expression when single-piece affine."""
    import islpy as isl
    import pymbolic.primitives as prim

    pieces: list[tuple[Any, Any]] = []
    pw_aff.foreach_piece(lambda s, a: pieces.append((s, a)))
    if len(pieces) != 1:
        return None
    _dom, aff = pieces[0]
    den = aff.get_denominator_val().to_python()
    const_val = aff.get_constant_val().to_python()
    terms: list[Any] = []
    if const_val != 0:
        terms.append(const_val)

    for dt in (isl.dim_type.param, isl.dim_type.in_):
        for idx in range(aff.dim(dt)):
            coeff = aff.get_coefficient_val(dt, idx).to_python()
            if coeff == 0:
                continue
            dname = aff.get_dim_name(dt, idx)
            if not dname:
                return None
            var = prim.Variable(dname)
            if coeff == 1:
                terms.append(var)
            elif coeff == -1:
                terms.append(prim.Product((-1, var)))
            else:
                terms.append(prim.Product((coeff, var)))

    if not terms:
        expr: Any = 0
    elif len(terms) == 1:
        expr = terms[0]
    else:
        expr = prim.Sum(tuple(terms))

    if den != 1:
        return prim.FloorDiv(expr, den)
    return expr


def _extract_iname_bounds_from_isl(
    domains: Sequence[Any],
    inames: Sequence[str],
) -> dict[str, _InameBound]:
    """Extract lower/upper bounds for every iname from ISL domains."""
    import islpy as isl
    import pymbolic.primitives as prim

    bounds: dict[str, _InameBound] = {}
    for dom in domains:
        dset = dom
        if isinstance(dset, isl.BasicSet):
            dset = isl.Set.from_basic_set(dset)
        n_set = dset.dim(isl.dim_type.set)
        dim_names = [dset.get_dim_name(isl.dim_type.set, i) for i in range(n_set)]
        for idx, name in enumerate(dim_names):
            if not name or name in bounds:
                continue
            if inames and name not in inames:
                continue
            # Project onto [name] keeping params so we get clean box bounds.
            proj = dset
            if n_set > 1:
                # Move target dim to position 0 or project out all others in reverse
                for other in range(n_set - 1, -1, -1):
                    if other != idx:
                        proj = proj.project_out(isl.dim_type.set, other, 1)
            if proj.is_empty():
                bounds[name] = _InameBound(name, 0, 0, True)
                continue
            try:
                lo_pw = proj.dim_min(0)
                hi_pw = proj.dim_max(0)
                lo_expr = _pw_aff_to_pymbolic(lo_pw)
                hi_expr = _pw_aff_to_pymbolic(hi_pw)
            except Exception:  # noqa: BLE001
                lo_expr = None
                hi_expr = None

            if lo_expr is None or hi_expr is None:
                continue
            # hi_expr is inclusive max; exclusive upper bound is hi_expr + 1
            if isinstance(hi_expr, int):
                upper: Any = hi_expr + 1
            elif isinstance(hi_expr, prim.Sum):
                # Simplify (n - 1) + 1 -> n
                new_children: list[Any] = []
                const_acc = 1
                for ch in hi_expr.children:
                    ci = _const_int(ch)
                    if ci is not None:
                        const_acc += ci
                    else:
                        new_children.append(ch)
                if const_acc != 0:
                    new_children.append(const_acc)
                if not new_children:
                    upper = 0
                elif len(new_children) == 1:
                    upper = new_children[0]
                else:
                    upper = prim.Sum(tuple(new_children))
            else:
                upper = prim.Sum((hi_expr, 1))

            is_zero = lo_expr == 0
            bounds[name] = _InameBound(name, lo_expr, upper, is_zero)
    return bounds


def _extract_constant_upper(dom: Any, dim_idx: int) -> int | None:
    """Return constant exclusive upper bound ``C`` if ``dim <= C - 1`` in ``dom``."""
    import islpy as isl

    dset = isl.Set.from_basic_set(dom) if isinstance(dom, isl.BasicSet) else dom
    n_set = dset.dim(isl.dim_type.set)
    proj = dset
    for other in range(n_set - 1, -1, -1):
        if other != dim_idx:
            proj = proj.project_out(isl.dim_type.set, other, 1)
    if proj.is_empty():
        return None
    hi_pw = proj.dim_max(0)
    pieces: list[tuple[Any, Any]] = []
    hi_pw.foreach_piece(lambda s, a: pieces.append((s, a)))
    const_max: int | None = None
    for _s, aff in pieces:
        if aff.is_cst():
            val = aff.get_constant_val().to_python()
            if const_max is None or val > const_max:
                const_max = int(val)
    return (const_max + 1) if const_max is not None else None


def _detect_splits(
    knl: Any,
    domains: list[Any],
    raw_bounds: Mapping[str, _InameBound],
) -> tuple[list[_SplitInfo], list[Any]]:
    """Detect ``lp.split_iname`` pairs ``(outer, inner)`` and un-split domains.

    Returns ``(splits, unsplit_domains)``.
    """
    import islpy as isl

    inames = set(knl.inames)
    splits: list[_SplitInfo] = []
    used: set[str] = set()

    for name in sorted(inames):
        if not name.endswith("_inner"):
            continue
        base = name[:-6]
        outer = f"{base}_outer"
        if outer not in inames or base in inames:
            continue
        if outer in used or name in used:
            continue
        factor: int | None = None
        inner_b = raw_bounds.get(name)
        if inner_b is not None and inner_b.is_simple_zero_based:
            factor = _const_int(inner_b.upper)
        if factor is None:
            for dom in domains:
                dset = (
                    isl.Set.from_basic_set(dom)
                    if isinstance(dom, isl.BasicSet)
                    else dom
                )
                n_set = dset.dim(isl.dim_type.set)
                dim_names = [
                    dset.get_dim_name(isl.dim_type.set, i) for i in range(n_set)
                ]
                if name in dim_names and outer in dim_names:
                    factor = _extract_constant_upper(dset, dim_names.index(name))
                    if factor is not None:
                        break
        if factor is None or factor <= 1:
            continue
        splits.append(_SplitInfo(base=base, outer=outer, inner=name, factor=factor))
        used.add(outer)
        used.add(name)

    if not splits:
        return [], list(domains)

    # Reconstruct ISL domains with base = factor * outer + inner
    new_domains: list[Any] = []
    for dom in domains:
        dset = dom
        if isinstance(dset, isl.BasicSet):
            dset = isl.Set.from_basic_set(dset)
        for sp in splits:
            n_set = dset.dim(isl.dim_type.set)
            dim_names = [dset.get_dim_name(isl.dim_type.set, i) for i in range(n_set)]
            if sp.outer not in dim_names or sp.inner not in dim_names:
                continue
            # Project via ISL map: [..., outer, inner, ...] -> [..., base, ...]
            p_names = [
                dset.get_dim_name(isl.dim_type.param, i)
                for i in range(dset.dim(isl.dim_type.param))
            ]
            p_prefix = f"[{', '.join(p_names)}] -> " if p_names else ""
            src_dims = ", ".join(dim_names)
            kept = [d for d in dim_names if d not in (sp.outer, sp.inner)]
            dst_dims = ", ".join([*kept, sp.base])
            proj_map = isl.Map.read_from_str(
                isl.DEFAULT_CONTEXT,
                f"{p_prefix}{{ [{src_dims}] -> [{dst_dims}] : "
                f"{sp.base} = {sp.factor} * {sp.outer} + {sp.inner} }}",
            )
            dset = dset.apply(proj_map).coalesce()
        new_domains.append(dset)
    return splits, new_domains


def _unsplit_expr(expr: Any, splits: Sequence[_SplitInfo]) -> Any:
    """Rewrite ``inner + factor * outer`` back to ``Variable(base)`` in pymbolic."""
    if not splits:
        return expr

    import pymbolic.primitives as prim
    from pymbolic.mapper import IdentityMapper

    split_by_inner = {sp.inner: sp for sp in splits}

    def _extract_scaled_var(node: Any) -> tuple[str, int] | None:
        if isinstance(node, prim.Variable):
            return node.name, 1
        if isinstance(node, prim.Product) and len(node.children) == 2:
            a, b = node.children
            ca = _const_int(a)
            cb = _const_int(b)
            if ca is not None and isinstance(b, prim.Variable):
                return b.name, ca
            if cb is not None and isinstance(a, prim.Variable):
                return a.name, cb
        return None

    class _UnsplitMapper(IdentityMapper):
        def map_sum(self, node: prim.Sum) -> Any:
            children = [self.rec(c) for c in node.children]
            # Look for (Variable(inner), factor * Variable(outer)) pairs
            changed = True
            while changed:
                changed = False
                for i, ch in enumerate(children):
                    if isinstance(ch, prim.Variable) and ch.name in split_by_inner:
                        sp = split_by_inner[ch.name]
                        for j, other in enumerate(children):
                            if i == j:
                                continue
                            sv = _extract_scaled_var(other)
                            if sv == (sp.outer, sp.factor):
                                hi_idx, lo_idx = max(i, j), min(i, j)
                                children.pop(hi_idx)
                                children.pop(lo_idx)
                                children.insert(lo_idx, prim.Variable(sp.base))
                                changed = True
                                break
                        if changed:
                            break
            if len(children) == 1:
                return children[0]
            return prim.Sum(tuple(children))

    return _UnsplitMapper()(expr)


# }}}


# {{{ Pymbolic -> Python expression emitter


def _emit_py_expr(
    expr: Any,
    *,
    math_imports: set[str],
    reduction_dom_fn: Any,
    warnings: list[str],
    prec: int = 0,
) -> str:
    """Render a pymbolic / Loopy expression as clean Python source."""
    import loopy as lp
    import pymbolic.primitives as prim

    if isinstance(expr, bool):
        return "True" if expr else "False"
    if isinstance(expr, int | np.integer):
        return str(int(expr))
    if isinstance(expr, float | np.floating):
        return repr(float(expr))
    if isinstance(expr, complex | np.complexfloating):
        return repr(complex(expr))
    if isinstance(expr, prim.Variable):
        return expr.name
    if isinstance(expr, prim.Subscript):
        agg = _emit_py_expr(
            expr.aggregate,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=100,
        )
        idx = expr.index
        if isinstance(idx, tuple):
            idx_s = ", ".join(
                _emit_py_expr(
                    item,
                    math_imports=math_imports,
                    reduction_dom_fn=reduction_dom_fn,
                    warnings=warnings,
                    prec=0,
                )
                for item in idx
            )
        else:
            idx_s = _emit_py_expr(
                idx,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=0,
            )
        return f"{agg}[{idx_s}]"

    if isinstance(expr, prim.Sum):
        parts: list[str] = []
        for idx, ch in enumerate(expr.children):
            # Pretty unary minus for Product((-1, x))
            if (
                idx > 0
                and isinstance(ch, prim.Product)
                and len(ch.children) >= 2
                and _const_int(ch.children[0]) == -1
            ):
                rest = (
                    ch.children[1]
                    if len(ch.children) == 2
                    else prim.Product(ch.children[1:])
                )
                s = _emit_py_expr(
                    rest,
                    math_imports=math_imports,
                    reduction_dom_fn=reduction_dom_fn,
                    warnings=warnings,
                    prec=30,
                )
                parts.append(f" - {s}")
            elif idx > 0 and isinstance(ch, int | float) and ch < 0:
                parts.append(f" - {repr(-ch) if isinstance(ch, float) else int(-ch)}")
            else:
                s = _emit_py_expr(
                    ch,
                    math_imports=math_imports,
                    reduction_dom_fn=reduction_dom_fn,
                    warnings=warnings,
                    prec=20,
                )
                parts.append(s if idx == 0 else f" + {s}")
        out = "".join(parts)
        return f"({out})" if prec > 20 else out

    if isinstance(expr, prim.Product):
        # Handle leading -1 cleanly
        if len(expr.children) >= 2 and _const_int(expr.children[0]) == -1:
            rest = (
                expr.children[1]
                if len(expr.children) == 2
                else prim.Product(expr.children[1:])
            )
            inner = _emit_py_expr(
                rest,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=40,
            )
            out = f"-{inner}"
            return f"({out})" if prec > 40 else out
        parts = [
            _emit_py_expr(
                ch,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=30,
            )
            for ch in expr.children
        ]
        out = " * ".join(parts)
        return f"({out})" if prec > 30 else out

    if isinstance(expr, prim.Quotient):
        num = _emit_py_expr(
            expr.numerator,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=30,
        )
        den = _emit_py_expr(
            expr.denominator,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=35,
        )
        out = f"{num} / {den}"
        return f"({out})" if prec > 30 else out

    if isinstance(expr, prim.FloorDiv):
        num = _emit_py_expr(
            expr.numerator,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=30,
        )
        den = _emit_py_expr(
            expr.denominator,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=35,
        )
        out = f"{num} // {den}"
        return f"({out})" if prec > 30 else out

    if isinstance(expr, prim.Remainder):
        num = _emit_py_expr(
            expr.numerator,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=30,
        )
        den = _emit_py_expr(
            expr.denominator,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=35,
        )
        out = f"{num} % {den}"
        return f"({out})" if prec > 30 else out

    if isinstance(expr, prim.Power):
        base = _emit_py_expr(
            expr.base,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=50,
        )
        exp = _emit_py_expr(
            expr.exponent,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=50,
        )
        out = f"{base} ** {exp}"
        return f"({out})" if prec > 50 else out

    if isinstance(expr, prim.Comparison):
        left = _emit_py_expr(
            expr.left,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=10,
        )
        right = _emit_py_expr(
            expr.right,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=10,
        )
        out = f"{left} {expr.operator} {right}"
        return f"({out})" if prec > 10 else out

    if isinstance(expr, prim.LogicalAnd):
        parts = [
            _emit_py_expr(
                c,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=5,
            )
            for c in expr.children
        ]
        out = " and ".join(parts)
        return f"({out})" if prec > 5 else out

    if isinstance(expr, prim.LogicalOr):
        parts = [
            _emit_py_expr(
                c,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=3,
            )
            for c in expr.children
        ]
        out = " or ".join(parts)
        return f"({out})" if prec > 3 else out

    if isinstance(expr, prim.LogicalNot):
        inner = _emit_py_expr(
            expr.child,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=8,
        )
        out = f"not {inner}"
        return f"({out})" if prec > 8 else out

    if isinstance(expr, prim.If):
        math_imports.add("where")
        cond = _emit_py_expr(
            expr.condition,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=0,
        )
        then = _emit_py_expr(
            expr.then,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=0,
        )
        else_ = _emit_py_expr(
            expr.else_,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=0,
        )
        return f"where({cond}, {then}, {else_})"

    if isinstance(expr, lp.Reduction):
        op_name = type(expr.operation).__name__.lower()
        op_map = {
            "sumreductionoperation": "reduce_sum",
            "maxreductionoperation": "reduce_max",
            "minreductionoperation": "reduce_min",
        }
        red_fn = op_map.get(op_name)
        if red_fn is None:
            warnings.append(
                f"Unsupported Loopy reduction operation "
                f"{type(expr.operation).__name__}; "
                "lifted using reduce_sum placeholder — manual review required."
            )
            red_fn = "reduce_sum"
        body = _emit_py_expr(
            expr.expr,
            math_imports=math_imports,
            reduction_dom_fn=reduction_dom_fn,
            warnings=warnings,
            prec=0,
        )
        clauses: list[str] = []
        for red_iname in expr.inames:
            dom_s = reduction_dom_fn(red_iname)
            clauses.append(f"for {red_iname} in {dom_s}")
        return f"{red_fn}({body} {' '.join(clauses)})"

    if isinstance(expr, prim.Call):
        fn_name = (
            expr.function.name
            if isinstance(expr.function, prim.Variable)
            else str(expr.function)
        )
        mapped = _LOOPTY_MATH_FUNCS.get(fn_name)
        if mapped is not None:
            if mapped != "abs":
                math_imports.add(mapped)
            emit_name = mapped
        else:
            warnings.append(
                f"Call to non-standard function {fn_name!r} preserved verbatim; "
                "verify Loopty math/library support."
            )
            emit_name = fn_name
        args_s = ", ".join(
            _emit_py_expr(
                a,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=0,
            )
            for a in expr.parameters
        )
        return f"{emit_name}({args_s})"

    if isinstance(expr, prim.BitwiseAnd):
        math_imports.add("bit_and")
        args_s = ", ".join(
            _emit_py_expr(
                c,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=0,
            )
            for c in expr.children
        )
        return f"bit_and({args_s})"

    if isinstance(expr, prim.BitwiseOr):
        math_imports.add("bit_or")
        args_s = ", ".join(
            _emit_py_expr(
                c,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=0,
            )
            for c in expr.children
        )
        return f"bit_or({args_s})"

    if isinstance(expr, prim.BitwiseXor):
        math_imports.add("bit_xor")
        args_s = ", ".join(
            _emit_py_expr(
                c,
                math_imports=math_imports,
                reduction_dom_fn=reduction_dom_fn,
                warnings=warnings,
                prec=0,
            )
            for c in expr.children
        )
        return f"bit_xor({args_s})"

    warnings.append(
        f"Fallback stringification used for expression node "
        f"{type(expr).__name__}: {expr!r}"
    )
    return str(expr)


# }}}


# {{{ Hardware tag extraction and Schedule reconstruction


def _classify_tag(tag: Any) -> tuple[str, Any] | None:
    """Classify a Loopy iname tag into ``(kind, detail)``."""
    import loopy.kernel.data as lp_data

    if isinstance(tag, lp_data.GroupInameTag):
        return ("group", int(tag.axis))
    if isinstance(tag, lp_data.LocalInameTag):
        return ("local", int(tag.axis))
    if isinstance(tag, lp_data.UnrollTag):
        return ("unroll", None)
    if isinstance(tag, lp_data.VectorizeTag):
        return ("vec", None)
    if isinstance(tag, lp_data.ForceSequentialTag):
        return ("seq", None)
    name = type(tag).__name__
    if "Unroll" in name:
        return ("unroll", None)
    if "Vectorize" in name:
        return ("vec", None)
    return None


def _toposort_instructions(instructions: Sequence[Any]) -> list[Any]:
    """Stable topological sort of Loopy instructions respecting ``depends_on``."""
    by_id = {ins.id: ins for ins in instructions}
    order_index = {ins.id: idx for idx, ins in enumerate(instructions)}
    in_deg = {ins.id: 0 for ins in instructions}
    dependents: dict[str, list[str]] = {ins.id: [] for ins in instructions}

    for ins in instructions:
        for dep in getattr(ins, "depends_on", ()):
            if dep in by_id and dep != ins.id:
                in_deg[ins.id] += 1
                dependents[dep].append(ins.id)

    ready = sorted(
        [iid for iid, d in in_deg.items() if d == 0], key=order_index.__getitem__
    )
    result: list[Any] = []
    while ready:
        cur = ready.pop(0)
        result.append(by_id[cur])
        for nxt in dependents[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=order_index.__getitem__)

    if len(result) < len(instructions):
        seen = {ins.id for ins in result}
        for ins in instructions:
            if ins.id not in seen:
                result.append(ins)
    return result


def _choose_domain_expr(
    bound: _InameBound | None,
    *,
    array_shapes: Mapping[str, tuple[Any, ...]],
    written_arrays: set[str],
    in_scope_bounds: Mapping[str, Any],
    scalar_params: set[str],
    warnings: list[str],
    iname: str,
) -> tuple[str, str | None]:
    """Return ``(iterable_source, extra_lower_guard)`` for a loop over ``iname``.

    Prefers ``arr.dom`` / ``arr.dom[outer, ...]`` so the emitted ``@kernel``
    runs natively on NumPy without requiring explicit size parameters.
    """
    if bound is None:
        warnings.append(
            f"Could not statically infer ISL bounds for iname {iname!r}; "
            "using Fin[n] placeholder."
        )
        return "Fin[n]", None

    upper = bound.upper
    lower = bound.lower
    extra_guard: str | None = None
    if not bound.is_simple_zero_based:
        extra_guard = f"{iname} >= {lower}"

    # Prefer written arrays first, then read arrays, to get clean idiomatic loops.
    ordered_arrays = sorted(
        array_shapes.items(),
        key=lambda kv: (0 if kv[0] in written_arrays else 1, kv[0]),
    )

    # 1. Exact match on axis 0 of any array: `arr.dom`
    for arr_name, shape in ordered_arrays:
        if len(shape) >= 1 and shape[0] == upper:
            return f"{arr_name}.dom", extra_guard

    # 2. Exact match on axis d > 0 where preceding axes match in-scope inames
    for arr_name, shape in ordered_arrays:
        for axis in range(1, len(shape)):
            if shape[axis] != upper:
                continue
            prefix_indices: list[str] = []
            ok = True
            for prev_axis in range(axis):
                prev_ext = shape[prev_axis]
                matched_var = None
                for var_name, var_ext in in_scope_bounds.items():
                    if var_ext == prev_ext:
                        matched_var = var_name
                        break
                if matched_var is None:
                    ok = False
                    break
                prefix_indices.append(matched_var)
            if ok:
                idx_s = ", ".join(prefix_indices)
                return f"{arr_name}.dom[{idx_s}]", extra_guard

    # 3. Literal positive integer bound -> Fin[C]
    ci = _const_int(upper)
    if ci is not None and ci >= 0:
        return f"Fin[{ci}]", extra_guard

    # 4. Scalar parameter bound -> Fin[p]
    import pymbolic.primitives as prim

    if isinstance(upper, prim.Variable) and upper.name in scalar_params:
        return f"Fin[{upper.name}]", extra_guard

    # 5. Match on axis d > 0 with fallback indexing `arr.dom[0, ...]`
    for arr_name, shape in ordered_arrays:
        for axis in range(1, len(shape)):
            if shape[axis] == upper:
                zeros = ", ".join(["0"] * axis)
                return f"{arr_name}.dom[{zeros}]", extra_guard

    warnings.append(
        f"Loop bound {upper!r} for iname {iname!r} did not match any array axis; "
        f"using Fin[{upper}] directly."
    )
    return f"Fin[{upper}]", extra_guard


def _format_shape_dim(dim: Any) -> str:
    import pymbolic.primitives as prim

    if isinstance(dim, int | np.integer):
        return str(int(dim))
    if isinstance(dim, prim.Variable):
        return dim.name
    return str(dim)


def from_loopy(
    tunit: Any,
    *,
    kernel_name: str | None = None,
    target: str | None = None,
) -> MigrationDraft:
    """Deterministically lift a Loopy ``TranslationUnit`` into a ``MigrationDraft``.

    Parameters
    ----------
    tunit:
        A :class:`loopy.TranslationUnit` or :class:`loopy.LoopKernel`.
    kernel_name:
        Optional entrypoint kernel name inside ``tunit`` (defaults to
        ``tunit.default_entrypoint``).
    target:
        Target string for the generated ``Schedule`` (``"c"`` or ``"opencl"``).
        When ``None``, inferred from hardware iname tags and ``tunit``'s target.
    """
    import loopy as lp
    import pymbolic.primitives as prim

    from loopty.named import domains_of

    if isinstance(tunit, lp.TranslationUnit):
        knl = tunit[kernel_name] if kernel_name else tunit.default_entrypoint
    elif isinstance(tunit, lp.LoopKernel):
        knl = tunit
    else:
        raise TypeError(
            f"from_loopy() expected a loopy.TranslationUnit or LoopKernel, "
            f"got {type(tunit).__name__}"
        )

    kname = _safe_ident(kernel_name or knl.name)
    warnings: list[str] = []
    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()

    # 1. Inspect ISL domains and detect split inames
    raw_domains = list(domains_of(knl))
    raw_bounds = _extract_iname_bounds_from_isl(raw_domains, list(knl.inames))
    splits, unsplit_domains = _detect_splits(knl, raw_domains, raw_bounds)
    split_by_outer = {sp.outer: sp for sp in splits}
    split_by_inner = {sp.inner: sp for sp in splits}
    bounds = _extract_iname_bounds_from_isl(unsplit_domains, [])

    # 2. Collect arguments, shapes, and sizes
    array_args: list[Any] = []
    value_args: list[Any] = []
    shape_size_names: set[str] = set()
    array_shapes: dict[str, tuple[Any, ...]] = {}

    for arg in knl.args:
        if isinstance(arg, lp.ArrayArg):
            array_args.append(arg)
            raw_shape = getattr(arg, "shape", None)
            if raw_shape is None or raw_shape is lp.auto:
                warnings.append(
                    f"Array argument {arg.name!r} has unknown/auto shape; "
                    "inferred 1D shape (n,) — please review."
                )
                shape_tuple: tuple[Any, ...] = (prim.Variable("n"),)
            elif isinstance(raw_shape, tuple):
                shape_tuple = raw_shape
            else:
                shape_tuple = (raw_shape,)
            array_shapes[arg.name] = shape_tuple
            for dim in shape_tuple:
                shape_size_names.update(_expr_vars(dim))
        elif isinstance(arg, lp.ValueArg):
            value_args.append(arg)
        else:
            warnings.append(
                f"Unrecognized Loopy argument {arg.name!r} "
                f"({type(arg).__name__}); skipped."
            )

    # Identify reduction inames across all instructions
    reduction_inames: set[str] = set()
    written_arrays: set[str] = set()

    def _scan_expr(expr: Any) -> None:
        if isinstance(expr, lp.Reduction):
            reduction_inames.update(expr.inames)
            _scan_expr(expr.expr)
        elif hasattr(expr, "children"):
            for ch in expr.children:
                _scan_expr(ch)
        elif isinstance(expr, prim.Subscript):
            _scan_expr(expr.aggregate)
            if isinstance(expr.index, tuple):
                for item in expr.index:
                    _scan_expr(item)
            else:
                _scan_expr(expr.index)
        elif isinstance(expr, prim.Call):
            for p in expr.parameters:
                _scan_expr(p)
        elif isinstance(expr, prim.If):
            _scan_expr(expr.condition)
            _scan_expr(expr.then)
            _scan_expr(expr.else_)
        elif isinstance(expr, prim.Quotient | prim.FloorDiv | prim.Remainder):
            _scan_expr(expr.numerator)
            _scan_expr(expr.denominator)
        elif isinstance(expr, prim.Power):
            _scan_expr(expr.base)
            _scan_expr(expr.exponent)
        elif isinstance(expr, prim.Comparison):
            _scan_expr(expr.left)
            _scan_expr(expr.right)

    # Check domain parameter names
    domain_params: set[str] = set()
    for d in unsplit_domains:
        import islpy as isl

        for p_idx in range(d.dim(isl.dim_type.param)):
            pname = d.get_dim_name(isl.dim_type.param, p_idx)
            if pname:
                domain_params.add(pname)

    # Classify ValueArgs: extracted size vs explicit scalar parameter
    extracted_sizes: list[str] = []
    scalar_args: list[Any] = []
    scalar_param_names: set[str] = set()
    for varg in value_args:
        if varg.name in shape_size_names and _is_integer_dtype(varg.dtype):
            extracted_sizes.append(varg.name)
        else:
            scalar_args.append(varg)
            scalar_param_names.add(varg.name)
    for sname in sorted(shape_size_names):
        if sname not in extracted_sizes:
            extracted_sizes.append(sname)

    # 3. Analyze instructions (topologically sorted)
    sorted_insns = _toposort_instructions(knl.instructions)
    processed_insns: list[Any] = []
    for ins in sorted_insns:
        if isinstance(ins, lp.Assignment):
            if getattr(ins, "atomicity", ()):
                warnings.append(
                    f"Instruction {ins.id!r} uses atomic operations ({ins.atomicity}); "
                    "lifted as standard assignment — verify Loopty atomic_* usage."
                )
            assignee = _unsplit_expr(ins.assignee, splits)
            expr = _unsplit_expr(ins.expression, splits)
            _scan_expr(expr)
            if isinstance(assignee, prim.Subscript) and isinstance(
                assignee.aggregate, prim.Variable
            ):
                written_arrays.add(assignee.aggregate.name)
            elif isinstance(assignee, prim.Variable):
                written_arrays.add(assignee.name)
            processed_insns.append((ins, assignee, expr))
        elif isinstance(ins, lp.BarrierInstruction):
            warnings.append(
                f"Explicit barrier instruction {ins.id!r} omitted from @kernel spec; "
                "Loopty inserts barriers automatically for local memory schedules."
            )
        elif isinstance(ins, lp.NoOpInstruction):
            continue
        else:
            warnings.append(
                f"Unsupported Loopy instruction {ins.id!r} ({type(ins).__name__}); "
                "cannot lift automatically — manual review required."
            )
            processed_insns.append((ins, None, None))

    # 4. Inspect TemporaryVariables (array scratch vs scalar local)
    temp_arrays: dict[str, Any] = {}
    temp_scalars: set[str] = set()
    temp_memory: dict[str, str] = {}
    for tname, tv in knl.temporary_variables.items():
        tshape = getattr(tv, "shape", None)
        if tshape and tshape is not lp.auto and len(tshape) > 0:
            temp_arrays[tname] = tv
            array_shapes[tname] = tuple(tshape)
            addr = getattr(tv, "address_space", None)
            if addr == lp.AddressSpace.LOCAL:
                temp_memory[tname] = "local"
            elif addr == lp.AddressSpace.PRIVATE:
                temp_memory[tname] = "private"
            loopty_imports.add("scratch")
        else:
            temp_scalars.add(tname)

    # 5. Build @kernel signature
    param_lines: list[str] = []
    extracted_args: list[str] = []
    for arg in array_args:
        extracted_args.append(arg.name)
        shape = array_shapes[arg.name]
        axes_s = ", ".join(f"Fin[{_format_shape_dim(d)}]" for d in shape)
        dt_s = _dtype_to_loopty(
            arg.dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
        )
        param_lines.append(f"    {arg.name}: Arr[{axes_s}, {dt_s}],")

    for varg in scalar_args:
        extracted_args.append(varg.name)
        if varg.name in domain_params and _is_integer_dtype(varg.dtype):
            loopty_imports.add("Nat")
            dt_s = "Nat"
        else:
            dt_s = _dtype_to_loopty(
                varg.dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
            )
        param_lines.append(f"    {varg.name}: {dt_s},")

    # Determine canonical loop order for an instruction's within_inames
    def _unsplit_inames(raw_inames: Iterable[str]) -> list[str]:
        mapped: list[str] = []
        for iname in raw_inames:
            if iname in split_by_outer:
                b = split_by_outer[iname].base
            elif iname in split_by_inner:
                b = split_by_inner[iname].base
            else:
                b = iname
            if b not in mapped and b not in reduction_inames:
                mapped.append(b)
        return mapped

    def _order_inames_for_insn(
        inames_list: list[str],
        assignee: Any,
    ) -> list[str]:
        """Order enclosing inames to match assignee indexing order when natural."""
        ordered: list[str] = []
        if isinstance(assignee, prim.Subscript):
            idx = assignee.index
            idx_tuple = idx if isinstance(idx, tuple) else (idx,)
            for item in idx_tuple:
                for v in sorted(_expr_vars(item)):
                    if v in inames_list and v not in ordered:
                        ordered.append(v)
        for name in sorted(inames_list):
            if name not in ordered:
                ordered.append(name)
        return ordered

    # Determine scratch scopes (enclosing loops shared by all reads/writes of temp)
    temp_enclosing: dict[str, tuple[str, ...]] = {}
    for tname in temp_arrays:
        scopes: list[set[str]] = []
        for ins, assignee, expr in processed_insns:
            if assignee is None:
                continue
            touched = _expr_vars(assignee) | _expr_vars(expr)
            if tname in touched:
                scopes.append(set(_unsplit_inames(ins.within_inames)))
        if scopes:
            common = set.intersection(*scopes)
            # Exclude inames that index the temp itself
            temp_idx_vars: set[str] = set()
            for ins, assignee, expr in processed_insns:
                if (
                    isinstance(assignee, prim.Subscript)
                    and isinstance(assignee.aggregate, prim.Variable)
                    and assignee.aggregate.name == tname
                ):
                    idx = (
                        assignee.index
                        if isinstance(assignee.index, tuple)
                        else (assignee.index,)
                    )
                    for it in idx:
                        temp_idx_vars.update(_expr_vars(it))
            scope_inames = sorted(common - temp_idx_vars)
            temp_enclosing[tname] = tuple(scope_inames)
        else:
            temp_enclosing[tname] = ()

    # 6. Emit @kernel body
    body_lines: list[str] = []
    declared_temps: set[str] = set()

    def _emit_scratch_decl(
        tname: str, indent: str, in_scope_bounds: Mapping[str, Any]
    ) -> None:
        if tname in declared_temps:
            return
        declared_temps.add(tname)
        tv = temp_arrays[tname]
        dt_s = _dtype_to_loopty(
            tv.dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
        )
        tshape = tuple(tv.shape)
        if len(tshape) == 1:
            dim = tshape[0]
            ci = _const_int(dim)
            if ci is not None:
                shape_arg = f"({ci},)"
            else:
                # Match an array dom for symbolic scratch extent
                dom_s, _ = _choose_domain_expr(
                    _InameBound("_t", 0, dim, True),
                    array_shapes={
                        k: v for k, v in array_shapes.items() if k not in temp_arrays
                    },
                    written_arrays=written_arrays,
                    in_scope_bounds=in_scope_bounds,
                    scalar_params=scalar_param_names,
                    warnings=warnings,
                    iname=tname,
                )
                shape_arg = dom_s
        else:
            dims_s = ", ".join(_format_shape_dim(d) for d in tshape)
            shape_arg = f"({dims_s})"
        body_lines.append(f"{indent}{tname} = scratch({shape_arg}, dtype={dt_s})")

    # Emit top-level scratch declarations
    for tname, scope in temp_enclosing.items():
        if not scope:
            _emit_scratch_decl(tname, "    ", {})

    # Group consecutive instructions that share the exact same ordered loop nest
    groups: list[tuple[tuple[str, ...], list[tuple[Any, Any, Any]]]] = []
    for ins, assignee, expr in processed_insns:
        if assignee is None:
            groups.append(((), [(ins, None, None)]))
            continue
        ordered = tuple(
            _order_inames_for_insn(_unsplit_inames(ins.within_inames), assignee)
        )
        # Ensure any temp's enclosing scope prefixes the loop nest
        for tname, scope in temp_enclosing.items():
            if scope and tname in (_expr_vars(assignee) | _expr_vars(expr)):
                prefix = tuple(s for s in scope if s in ordered)
                rest = tuple(s for s in ordered if s not in prefix)
                ordered = prefix + rest
        if groups and groups[-1][0] == ordered and groups[-1][1][0][1] is not None:
            groups[-1][1].append((ins, assignee, expr))
        else:
            groups.append((ordered, [(ins, assignee, expr)]))

    # Check if we need reduce_sum / reduce_max / reduce_min imports
    def _scan_red_imports(code_str: str) -> None:
        for fn in ("reduce_sum", "reduce_max", "reduce_min"):
            if f"{fn}(" in code_str:
                loopty_imports.add(fn)

    for loop_nest, insn_group in groups:
        if insn_group[0][1] is None:
            ins = insn_group[0][0]
            body_lines.append(
                f"    # TODO: unsupported Loopy instruction {ins.id!r} "
                f"({type(ins).__name__})"
            )
            continue

        in_scope_bounds: dict[str, Any] = {}
        guards: list[str] = []
        indent_level = 1

        for iname in loop_nest:
            b = bounds.get(iname)
            dom_s, extra_guard = _choose_domain_expr(
                b,
                array_shapes=array_shapes,
                written_arrays=written_arrays,
                in_scope_bounds=in_scope_bounds,
                scalar_params=scalar_param_names,
                warnings=warnings,
                iname=iname,
            )
            body_lines.append(f"{'    ' * indent_level}for {iname} in {dom_s}:")
            if b is not None:
                in_scope_bounds[iname] = b.upper
            if extra_guard:
                guards.append(extra_guard)
            indent_level += 1
            # Emit any scratch arrays scoped to the prefix so far
            cur_prefix = tuple(in_scope_bounds.keys())
            for tname, scope in temp_enclosing.items():
                if scope and set(scope) == set(cur_prefix):
                    _emit_scratch_decl(tname, "    " * indent_level, in_scope_bounds)

        if guards:
            body_lines.append(f"{'    ' * indent_level}if {' and '.join(guards)}:")
            indent_level += 1

        def _red_dom(
            red_iname: str, _scope: Mapping[str, Any] = in_scope_bounds
        ) -> str:
            rb = bounds.get(red_iname)
            dom_s, _ = _choose_domain_expr(
                rb,
                array_shapes=array_shapes,
                written_arrays=written_arrays,
                in_scope_bounds=_scope,
                scalar_params=scalar_param_names,
                warnings=warnings,
                iname=red_iname,
            )
            return dom_s

        def _collect_extreme_doms(e: Any) -> list[str]:
            found: list[str] = []
            if isinstance(e, lp.Reduction):
                op_name = type(e.operation).__name__.lower()
                if op_name in ("maxreductionoperation", "minreductionoperation"):
                    for ri in e.inames:
                        dom_s = _red_dom(ri)
                        if not dom_s.startswith("Fin["):
                            found.append(f"{dom_s}.size > 0")
                        else:
                            inner = dom_s[4:-1]
                            if not (inner.isdigit() and int(inner) > 0):
                                found.append(f"{inner} > 0")
                found.extend(_collect_extreme_doms(e.expr))
            elif hasattr(e, "children"):
                for ch in e.children:
                    found.extend(_collect_extreme_doms(ch))
            elif isinstance(e, prim.Call):
                for p in e.parameters:
                    found.extend(_collect_extreme_doms(p))
            return found

        for ins, assignee, expr in insn_group:
            stmt_indent = "    " * indent_level
            preds = getattr(ins, "predicates", frozenset())
            guard_parts: list[str] = [
                _emit_py_expr(
                    _unsplit_expr(p, splits),
                    math_imports=math_imports,
                    reduction_dom_fn=_red_dom,
                    warnings=warnings,
                )
                for p in sorted(preds, key=str)
            ]
            for ext_guard in _collect_extreme_doms(expr):
                if ext_guard not in guard_parts:
                    guard_parts.append(ext_guard)
            if guard_parts:
                body_lines.append(f"{stmt_indent}if {' and '.join(guard_parts)}:")
                stmt_indent += "    "

            lhs = _emit_py_expr(
                assignee,
                math_imports=math_imports,
                reduction_dom_fn=_red_dom,
                warnings=warnings,
            )
            rhs = _emit_py_expr(
                expr,
                math_imports=math_imports,
                reduction_dom_fn=_red_dom,
                warnings=warnings,
            )
            _scan_red_imports(rhs)
            body_lines.append(f"{stmt_indent}{lhs} = {rhs}")

    if not body_lines:
        body_lines.append("    pass")

    kernel_lines = [
        "@kernel",
        f"def {kname}(",
        *param_lines,
        "):",
        *body_lines,
    ]
    kernel_source = "\n".join(kernel_lines)

    # 7. Reconstruct Schedule from Loopy hardware tags & memory spaces
    has_gpu_tags = False
    tag_actions: list[tuple[str, str, Any]] = []  # (kind, handle_expr, detail)
    split_handled_vec: set[str] = set()

    # Emit `.vectorize(k.base, width=factor)` if a split's inner iname is vectorized
    for sp in splits:
        inner_tags = knl.inames[sp.inner].tags
        for tag in inner_tags:
            cls_tag = _classify_tag(tag)
            if cls_tag and cls_tag[0] == "vec" and sp.factor in (2, 4, 8, 16):
                split_handled_vec.add(sp.base)

    for iname, iname_obj in knl.inames.items():
        for tag in iname_obj.tags:
            cls_tag = _classify_tag(tag)
            if cls_tag is None:
                continue
            kind, detail = cls_tag
            if kind in ("group", "local"):
                has_gpu_tags = True
            if iname in split_by_outer:
                sp = split_by_outer[iname]
                handle = f"{kname}.{sp.base}.outer"
            elif iname in split_by_inner:
                sp = split_by_inner[iname]
                if sp.base in split_handled_vec and kind == "vec":
                    continue
                handle = f"{kname}.{sp.base}.inner"
            elif iname in reduction_inames:
                # Reduction inames are tagged via loop handle only when exposed
                if kind == "unroll":
                    warnings.append(
                        f"Unroll tag on reduction iname {iname!r} noted; "
                        "apply via Schedule.split_reduce / unroll if desired."
                    )
                continue
            else:
                handle = f"{kname}.{iname}"
            tag_actions.append((kind, handle, detail))

    if target is None:
        knl_target_name = type(knl.target).__name__.lower()
        if has_gpu_tags or "local" in temp_memory.values() or "cuda" in knl_target_name:
            resolved_target = "opencl"
        else:
            resolved_target = "c"
    else:
        resolved_target = target

    sched_lines = [
        "def schedule() -> Schedule:",
        f"    sched = Schedule({kname}, target={resolved_target!r})",
    ]
    for sp in splits:
        if sp.base in split_handled_vec:
            sched_lines.append(
                f"    sched = sched.vectorize({kname}.{sp.base}, width={sp.factor})"
            )
        else:
            sched_lines.append(
                f"    sched = sched.split({kname}.{sp.base}, {sp.factor})"
            )

    # Apply tags in deterministic order (groups -> items -> unroll -> vec)
    priority = {"group": 0, "local": 1, "unroll": 2, "vec": 3, "seq": 4}
    tag_actions.sort(key=lambda item: (priority.get(item[0], 9), item[1], str(item[2])))

    for kind, handle, detail in tag_actions:
        if kind == "group":
            if detail == 0:
                sched_lines.append(f"    sched = sched.on_groups({handle})")
            else:
                sched_lines.append(
                    f"    sched = sched.on_groups({handle}, axis={detail})"
                )
        elif kind == "local":
            if detail == 0:
                sched_lines.append(f"    sched = sched.on_items({handle})")
            else:
                sched_lines.append(
                    f"    sched = sched.on_items({handle}, axis={detail})"
                )
        elif kind == "unroll":
            sched_lines.append(f"    sched = sched.unroll({handle})")
        elif kind == "vec":
            sched_lines.append(f"    sched = sched.vectorize({handle})")

    for tname, mem in sorted(temp_memory.items()):
        sched_lines.append(f"    sched = sched.set_memory({kname}.{tname}, {mem!r})")

    sched_lines.append("    return sched")
    schedule_source = "\n".join(sched_lines)

    # 8. Assemble full runnable Python module
    header_lines = ["from __future__ import annotations", ""]
    if need_numpy:
        header_lines.append("import numpy as np")
    sorted_loopty = sorted(loopty_imports)
    header_lines.append(f"from loopty import {', '.join(sorted_loopty)}")
    if math_imports:
        header_lines.append(
            f"from loopty.math import {', '.join(sorted(math_imports))}"
        )
    full_source = (
        "\n".join(header_lines)
        + "\n\n\n"
        + kernel_source
        + "\n\n\n"
        + schedule_source
        + "\n"
    )

    return MigrationDraft(
        kernel_name=kname,
        source_kind="loopy",
        kernel_source=kernel_source,
        schedule_source=schedule_source,
        full_source=full_source,
        warnings=tuple(warnings),
        extracted_args=tuple(extracted_args),
        extracted_sizes=tuple(extracted_sizes),
    )


# }}}
