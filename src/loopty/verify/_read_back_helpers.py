"""Pure helper functions for :mod:`loopty.verify.read_back`."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import islpy as isl

from loopty.verify import c_reader as c

_REAL = ("float32", "float64")


def _parts(node: c.Expr) -> tuple[c.Expr, ...]:
    if isinstance(node, c.Op | c.Call):
        return node.args
    if isinstance(node, c.Cast):
        return (node.arg,)
    if isinstance(node, c.Choice):
        return node.test, node.then, node.other
    if isinstance(node, c.Read) and node.index is not None:
        return (node.index,)
    return ()


def _inside(node: c.Expr) -> Iterator[c.Expr]:
    yield node
    for part in _parts(node):
        yield from _inside(part)


def _iter_function_exprs(function: c.Function) -> Iterator[c.Expr]:
    """Yield every top-level expression appearing in ``function``."""

    def _visit_stmts(stmts: Sequence[c.Stmt]) -> Iterator[c.Expr]:
        for st in stmts:
            if isinstance(st, c.Assign):
                yield st.target
                yield st.value
            elif isinstance(st, c.If):
                yield st.test
                yield from _visit_stmts(st.body)
            elif isinstance(st, c.Loop):
                yield st.low
                yield st.high
                yield from _visit_stmts(st.body)

    for loc in function.locals:
        if loc.size is not None:
            yield loc.size
    yield from _visit_stmts(function.body)


def _used_names_in_function(function: c.Function) -> set[str]:
    """Return every identifier referenced in ``function``'s locals and body."""
    names: set[str] = set()
    for expr in _iter_function_exprs(function):
        for part in _inside(expr):
            if isinstance(part, c.Var | c.Read):
                names.add(part.name)
    return names


def _function_uses_float(function: c.Function) -> bool:
    """Return True if ``function`` declares or computes any non-integer value.

    C99 ``FP_CONTRACT`` only governs floating-point multiply-add contraction; a
    function whose parameters, tables, locals, and expressions are all strictly
    integer/boolean types has exact arithmetic with zero rounding.
    """
    for decl in (*function.params, *function.tables, *function.locals):
        if decl.type not in c.RANGES:
            return True
    for expr in _iter_function_exprs(function):
        for part in _inside(expr):
            if part.type not in c.RANGES:
                return True
    return False


def _one_value(a: Any, b: Any) -> bool:
    """Whether two literals are one value: ``-0.0`` is not ``0.0``."""
    return (
        repr(a) == repr(b)
        if isinstance(a, float) and isinstance(b, float)
        else (a == b)
    )


def _narrows(node: c.Expr) -> bool:
    """Whether the kernel itself asks for an integer type that may cut a value."""
    if not isinstance(node, c.Cast) or node.type not in c.RANGES:
        return False
    least, most = c.RANGES.get(node.arg.type, (-1 << 64, 1 << 64))
    return least < c.RANGES[node.type][0] or most > c.RANGES[node.type][1]


def _negated(node: c.Expr) -> c.Expr:
    """Normalize exact IEEE-754/signed-int negation and subtraction forms."""
    if isinstance(node, c.Cast):
        inside = _negated(node.arg)
        return c.convert(inside, node.type) if isinstance(inside, c.Num) else node
    signed = node.type in _REAL or node.type in ("int32", "int64")
    if not (isinstance(node, c.Op) and signed):
        return node
    if node.op == "*":
        one, other = node.args
        if isinstance(one, c.Num) and one.value == -1:
            return _negated(c.Op(node.type, "neg", (other,)))
    elif node.op == "neg":
        arg = _negated(node.args[0])
        if isinstance(arg, c.Num):
            return c.Num(node.type, -arg.value)
        if isinstance(arg, c.Op) and arg.op == "neg":
            return arg.args[0]
        if isinstance(arg, c.Op) and arg.op == "*":
            u, v = arg.args
            if isinstance(u, c.Num) and u.value != 0 and u.value == u.value:
                return _negated(
                    c.Op(node.type, "*", (c.Num(node.type, -u.value), v))
                )
        return c.Op(node.type, "neg", (arg,))
    elif node.op == "-":
        lhs, rhs = node.args
        return c.Op(node.type, "+", (lhs, _negated(c.Op(node.type, "neg", (rhs,)))))
    return node


def _typed(node: c.Expr) -> str:
    text = c.show(node)
    return f"{text if len(text) < 200 else text[:200] + '...'} ({node.type})"


def _example(points: isl.Set) -> str:
    """One point of a set, with the sizes."""
    point = points.sample_point()
    space = point.get_space()
    return ", ".join(
        f"{space.get_dim_name(kind, k)} = {point.get_coordinate_val(kind, k)}"
        for kind in (isl.dim_type.param, isl.dim_type.set)
        for k in range(space.dim(kind))
    ) or "its one point"
