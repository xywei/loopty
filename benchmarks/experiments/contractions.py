"""Recognize a rectangular A U Bᵀ and propose a retained U Bᵀ pass.

This graph describes a single two-axis contraction. Its only rule can fire
once. Extract both forms and leave their cost comparison to search. The
graph never supplies code or proof evidence to the compiler.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.schedule import Schedule


def propose_contraction(base: Schedule, target: Any) -> Schedule | None:
    """Try a single unguarded Real matrix output with two reduction axes.

    Return an ordinary rewrite with a fresh intermediate, or None if the
    graph finds no alternative or the named claim cannot reproduce it.
    As with other proposals, check its ledger and floating accuracy before use.
    """
    from lanky.prelude import Real
    from lanky.terms import Product, Subscript, Sum, Var, structurally_equal

    from loopty.ir.description import Unstatable
    from loopty.ir.term import ArrType, Reduction
    from loopty.verify.rewriting import (
        IllegalRewrite,
        _fresh_name,
        _stated_statement,
        _taken,
    )

    term = base.term
    name = base._array(target, "contraction search")
    if len(term.stmts) != 1:
        return None
    (stmt,) = term.stmts
    total = stmt.expr
    output = term.array_types[name]
    if (
        stmt.assignee.array != name
        or stmt.kind != "assign"
        or stmt.guard is not None
        or output.dtype != Real
        or output.domain is not None
        or any(output.ragged)
        or output.ndim != 2
        or len(stmt.inames) != 2
        or not structurally_equal(stmt.assignee.indices, tuple(map(Var, stmt.inames)))
        or not isinstance(total, Reduction)
        or total.op != "sum"
        or total.exactness != "approx"
        or total.loop_domain is not None
        or total.unnarrowed
        or len(total.inames) != 2
    ):
        return None

    try:
        from egglog import EGraph, Expr, String, expr_parts, rewrite, var
        from lanky.known import two_passes
    except ImportError as exc:
        raise ImportError(
            "contraction search needs egglog 14 and lanky.known.two_passes"
        ) from exc

    class Tensor(Expr):
        def __init__(self, array: String, row: String, col: String) -> None: ...
        def __mul__(self, other: Tensor) -> Tensor: ...

        @classmethod
        def summed(cls, axes: String, body: Tensor) -> Tensor: ...

    class Unsupported(Exception):
        pass

    # Canonicalize by binder position, independently of the kernel's spelling.
    # Each read has to cover precisely the rectangular axes it indexes.
    inputs = dict(term.params)
    roles = dict(zip(stmt.inames, "ij", strict=True))
    extents = dict(zip("ij", output.axes, strict=True))

    def encode(e, scope, axes):
        if type(e) is Sum and e.guard is None and 0 < len(e.binders) <= len(axes):
            bound = axes[: len(e.binders)]
            inner = dict(scope)
            for axis, (binder, sort) in zip(bound, e.binders, strict=True):
                if binder.name in inner or type(sort.bound) is not Var:
                    raise Unsupported
                inner[binder.name] = axis
                if not structurally_equal(
                    extents.setdefault(axis, sort.bound), sort.bound
                ):
                    raise Unsupported
            return Tensor.summed(bound, encode(e.body, inner, axes[len(bound) :]))
        if type(e) is Product and len(e.children) == 2:
            a, b = e.children
            return encode(a, scope, axes) * encode(b, scope, axes)
        if type(e) is Subscript and type(e.aggregate) is Var:
            array = e.aggregate.name
            typ = inputs.get(array)
            if (
                array != name
                and isinstance(typ, ArrType)
                and typ.dtype == Real
                and typ.domain is None
                and not any(typ.ragged)
                and typ.ndim == len(e.index_tuple) == 2
                and all(type(i) is Var and i.name in scope for i in e.index_tuple)
            ):
                read = tuple(scope[i.name] for i in e.index_tuple)
                if structurally_equal(typ.axes, tuple(extents[i] for i in read)):
                    return Tensor(array, *read)
        raise Unsupported

    try:
        source = encode(_stated_statement(stmt, term), roles, "rs")
    except (Unsupported, Unstatable):
        return None
    a = Tensor(var("A", String), "i", "r")
    b = Tensor(var("B", String), "j", "s")
    u = Tensor(var("U", String), "r", "s")
    direct = Tensor.summed("rs", a * b * u)
    staged = Tensor.summed("r", a * Tensor.summed("s", b * u))
    graph = EGraph()
    graph.register(source, rewrite(direct).to(staged))
    graph.run(1)
    alternatives = [
        expr_parts(e)
        for e in graph.extract_multiple(source, 2)
        if expr_parts(e) != expr_parts(source)
    ]
    if not alternatives:
        return None

    temporary = _fresh_name("V", _taken(term))
    try:
        result = base.rewrite(target, by=two_passes, keep=(temporary,))
        # Compare the mathematical rewrite before keep splits it into passes.
        (step,) = result.rewrites[-1].steps
        nested = _stated_statement(step.after.stmt(stmt.id), step.after)
        replayed = encode(nested, roles, "rs")
    except (IllegalRewrite, Unsupported, Unstatable):
        return None
    return result if expr_parts(replayed) in alternatives else None
