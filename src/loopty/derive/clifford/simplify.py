"""Symbolic polynomial simplification, monomial cancellation, CSE, and rendering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .scalars import _is_exact_neg_one, _is_exact_zero, _is_numeric

# ---------------------------------------------------------------------------
# 4. Symbolic polynomial simplification, cancellation, and CSE
# ---------------------------------------------------------------------------


def _expr_key(expr: Any) -> str:
    """Canonical structural key for sorting commutative product factors."""
    return repr(expr)


def _float_or_int(val: float) -> int | float:
    if val == 0.0:
        return 0
    if val.is_integer() and abs(val) < 1e15:
        return int(val)
    return val


def _as_poly(
    expr: Any,
    atoms: dict[str, Any],
) -> dict[tuple[str, ...], float] | None:
    """Convert a polynomial subexpression to ``{sorted_atom_keys: coeff}``.

    Keys are canonical strings (stored alongside ``atoms[key] = node``) so
    polynomial normalization never calls ``hash()`` or ``==`` on ``lanky.terms``
    nodes (avoiding both ``SymbolicBoolError`` and ``pymbolic`` deprecations).
    Non-polynomial nodes (``Quotient``, ``Call``, etc.) are treated as atomic
    leaves, while ``Quotient(num, den)`` with a polynomial numerator distributes
    ``1 / den`` so common denominators combine cleanly.
    """
    import pymbolic.primitives as p

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        VAR_TYPES,
    )

    max_terms = 512

    if _is_numeric(expr):
        v = float(expr)
        return {} if v == 0.0 else {(): v}

    if isinstance(expr, ADD_TYPES):
        acc: dict[tuple[str, ...], float] = {}
        for child in expr.children:
            sub = _as_poly(child, atoms)
            if sub is None:
                return None
            for mon, coeff in sub.items():
                nv = acc.get(mon, 0.0) + coeff
                if nv == 0.0:
                    acc.pop(mon, None)
                else:
                    acc[mon] = nv
            if len(acc) > max_terms:
                return None
        return acc

    if isinstance(expr, PRODUCT_TYPES):
        acc = {(): 1.0}
        for child in expr.children:
            sub = _as_poly(child, atoms)
            if sub is None:
                return None
            if not sub:
                return {}
            nxt: dict[tuple[str, ...], float] = {}
            for m1, c1 in acc.items():
                for m2, c2 in sub.items():
                    merged = tuple(sorted(m1 + m2))
                    nv = nxt.get(merged, 0.0) + c1 * c2
                    if nv == 0.0:
                        nxt.pop(merged, None)
                    else:
                        nxt[merged] = nv
                if len(nxt) > max_terms:
                    return None
            acc = nxt
        return acc

    if isinstance(expr, QUOTIENT_TYPES):
        num = _simplify_expr(expr.numerator)
        den = _simplify_expr(expr.denominator)
        if _is_exact_zero(num):
            return {}
        if _is_numeric(den):
            inv_d = 1.0 / float(den)
            sub = _as_poly(num, atoms)
            if sub is not None:
                return {m: c * inv_d for m, c in sub.items()}
        # Factor out common denominator `1 / den` as an atomic leaf when
        # numerator is polynomial so `a/d + b/d` combines!
        inv_leaf = p.Quotient(1.0, den)
        inv_key = _expr_key(inv_leaf)
        atoms[inv_key] = inv_leaf
        sub_num = _as_poly(num, atoms)
        if sub_num is not None:
            out: dict[tuple[str, ...], float] = {}
            for m, c in sub_num.items():
                merged = tuple(sorted((*m, inv_key)))
                nv = out.get(merged, 0.0) + c
                if nv == 0.0:
                    out.pop(merged, None)
                else:
                    out[merged] = nv
            return out
        q_node = p.Quotient(num, den)
        q_key = _expr_key(q_node)
        atoms[q_key] = q_node
        return {(q_key,): 1.0}

    if isinstance(expr, CALL_TYPES):
        new_params = tuple(_simplify_expr(arg) for arg in expr.parameters)
        fn = (
            p.Variable(expr.function.name)
            if isinstance(expr.function, VAR_TYPES)
            else expr.function
        )
        rebuilt = p.Call(fn, new_params)
        key = _expr_key(rebuilt)
        atoms[key] = rebuilt
        return {(key,): 1.0}

    if isinstance(expr, VAR_TYPES):
        node = p.Variable(expr.name)
        key = _expr_key(node)
        atoms[key] = node
        return {(key,): 1.0}

    key = _expr_key(expr)
    atoms[key] = expr
    return {(key,): 1.0}


def _poly_to_expr(
    poly: dict[tuple[str, ...], float],
    atoms: Mapping[str, Any],
) -> Any:
    """Rebuild a minimal pymbolic expression from canonical monomial map."""
    import pymbolic.primitives as p

    if not poly:
        return 0

    terms: list[Any] = []
    for mon in sorted(poly, key=lambda m: (len(m), m)):
        coeff = _float_or_int(poly[mon])
        if coeff == 0:
            continue
        if not mon:
            terms.append(coeff)
            continue
        factors: list[Any] = []
        if coeff != 1:
            factors.append(coeff)
        factors.extend(atoms[k] for k in mon)
        if len(factors) == 1:
            terms.append(factors[0])
        else:
            terms.append(p.Product(tuple(factors)))

    if not terms:
        return 0
    if len(terms) == 1:
        return terms[0]
    return p.Sum(tuple(terms))


def _simplify_expr(expr: Any) -> Any:
    """Simplify a scalar expression via polynomial normalization & cancellation."""
    if _is_numeric(expr):
        return _float_or_int(float(expr))
    atoms: dict[str, Any] = {}
    poly = _as_poly(expr, atoms)
    if poly is None:
        return expr
    return _poly_to_expr(poly, atoms)


def _count_ops(expr: Any) -> tuple[int, int]:
    """Return ``(scalar_muls, scalar_adds)`` in an expression tree."""
    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if _is_numeric(expr) or isinstance(expr, VAR_TYPES | SUBSCRIPT_TYPES):
        return (0, 0)
    if isinstance(expr, ADD_TYPES):
        muls = 0
        adds = max(0, len(expr.children) - 1)
        for ch in expr.children:
            cm, ca = _count_ops(ch)
            muls += cm
            adds += ca
        return (muls, adds)
    if isinstance(expr, PRODUCT_TYPES):
        # Don't count unary negation `(-1) * x` as a multiply.
        non_neg_one = [ch for ch in expr.children if not _is_exact_neg_one(ch)]
        muls = max(0, len(non_neg_one) - 1)
        adds = 0
        for ch in expr.children:
            cm, ca = _count_ops(ch)
            muls += cm
            adds += ca
        return (muls, adds)
    if isinstance(expr, QUOTIENT_TYPES):
        m1, a1 = _count_ops(expr.numerator)
        m2, a2 = _count_ops(expr.denominator)
        return (m1 + m2 + 1, a1 + a2)
    if isinstance(expr, CALL_TYPES):
        muls, adds = 0, 0
        for arg in expr.parameters:
            cm, ca = _count_ops(arg)
            muls += cm
            adds += ca
        return (muls, adds)
    return (0, 0)


def _extract_cse(
    exprs: Mapping[int, Any],
) -> tuple[tuple[tuple[str, Any], ...], dict[int, Any]]:
    """Hoist repeated non-trivial subexpressions (``Call``, ``Quotient``,
    multi-term ``Sum`` / ``Product``) into ordered ``let`` bindings.
    """
    import pymbolic.primitives as p

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    counts: dict[str, int] = {}
    nodes_by_key: dict[str, Any] = {}
    order: list[str] = []

    def _is_hoistable(node: Any) -> bool:
        if isinstance(node, CALL_TYPES | QUOTIENT_TYPES):
            return True
        if isinstance(node, ADD_TYPES) and len(node.children) >= 2:
            return True
        if isinstance(node, PRODUCT_TYPES):
            real_factors = [c for c in node.children if not _is_exact_neg_one(c)]
            return len(real_factors) >= 2
        return False

    def _visit(node: Any) -> None:
        if _is_numeric(node) or isinstance(node, VAR_TYPES | SUBSCRIPT_TYPES):
            return
        if isinstance(node, ADD_TYPES | PRODUCT_TYPES):
            for ch in node.children:
                _visit(ch)
        elif isinstance(node, QUOTIENT_TYPES):
            _visit(node.numerator)
            _visit(node.denominator)
        elif isinstance(node, CALL_TYPES):
            for arg in node.parameters:
                _visit(arg)
        if _is_hoistable(node):
            key = repr(node)
            if key not in counts:
                counts[key] = 1
                nodes_by_key[key] = node
                order.append(key)
            else:
                counts[key] += 1

    for expr in exprs.values():
        _visit(expr)

    # Hoist subexpressions used >= 2 times (and expensive Call/Quotient >= 2).
    hoist_keys = [k for k in order if counts[k] >= 2]
    if not hoist_keys:
        return (), dict(exprs)

    key_to_var: dict[str, Any] = {}
    bindings: list[tuple[str, Any]] = []

    def _subst(node: Any, *, skip_key: str | None = None) -> Any:
        key = repr(node)
        if key != skip_key and key in key_to_var:
            return key_to_var[key]
        if isinstance(node, ADD_TYPES):
            return p.Sum(tuple(_subst(ch) for ch in node.children))
        if isinstance(node, PRODUCT_TYPES):
            return p.Product(tuple(_subst(ch) for ch in node.children))
        if isinstance(node, QUOTIENT_TYPES):
            return p.Quotient(_subst(node.numerator), _subst(node.denominator))
        if isinstance(node, CALL_TYPES):
            return p.Call(
                node.function, tuple(_subst(arg) for arg in node.parameters)
            )
        return node

    for idx, key in enumerate(hoist_keys):
        tname = f"_cse_{idx}"
        rhs = _subst(nodes_by_key[key], skip_key=key)
        bindings.append((tname, rhs))
        key_to_var[key] = p.Variable(tname)

    rewritten = {m: _subst(e) for m, e in exprs.items()}
    return tuple(bindings), rewritten


def _render_python_expr(
    expr: Any,
    var_map: Mapping[str, str],
) -> tuple[str, set[str]]:
    """Render a pymbolic/lanky expression into Python source for ``@kernel``.

    Returns ``(code_str, math_fns_used)``.
    """
    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        VAR_TYPES,
    )

    used_math: set[str] = set()

    def _rec(node: Any) -> str:
        if _is_numeric(node):
            val = float(node)
            if val == 0.0:
                return "0.0"
            return repr(val)
        if isinstance(node, VAR_TYPES):
            return var_map.get(node.name, node.name)
        if isinstance(node, ADD_TYPES):
            parts = [_rec(ch) for ch in node.children]
            return "(" + " + ".join(parts) + ")"
        if isinstance(node, PRODUCT_TYPES):
            ch = node.children
            if len(ch) == 2 and _is_exact_neg_one(ch[0]):
                return f"(-{_rec(ch[1])})"
            parts = [_rec(c) for c in ch]
            return "(" + " * ".join(parts) + ")"
        if isinstance(node, QUOTIENT_TYPES):
            return f"({_rec(node.numerator)} / {_rec(node.denominator)})"
        if isinstance(node, CALL_TYPES):
            fn_name = (
                node.function.name
                if isinstance(node.function, VAR_TYPES)
                else str(node.function)
            )
            used_math.add(fn_name)
            args = ", ".join(_rec(a) for a in node.parameters)
            return f"{fn_name}({args})"
        raise TypeError(f"unsupported expression node in Clifford lowering: {node!r}")

    return _rec(expr), used_math

