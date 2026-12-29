# SPDX-License-Identifier: MIT
"""TermArena <-> E-graph bridges and dialect expression lowering."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from loopty.ir.arena import (
    NodeId,
    OpTag,
    TermArena,
)

from .fallback import (
    FallbackEGraph,
    FallbackENode,
    FallbackExpr,
    _get_lanky_egraph,
)


def _make_expr_node(
    eg_mod: Any | None, op: str, children: tuple[Any, ...], value: Any = None
) -> Any:
    if eg_mod is not None:
        return eg_mod.Expr(op, children, value)
    return FallbackExpr(op, children, value)


def _fold_binary_expr(eg_mod: Any | None, op: str, items: Sequence[Any]) -> Any:
    acc = items[0]
    for item in items[1:]:
        acc = _make_expr_node(eg_mod, op, (acc, item))
    return acc


def _fold_binary_egraph(
    egraph: Any, enode_cls: Any, op: str, cids: Sequence[int]
) -> int:
    acc = cids[0]
    for cid in cids[1:]:
        acc = egraph.add(enode_cls(op, (acc, cid)))
    return acc


def arena_node_to_egraph_expr(arena: TermArena, root_id: NodeId) -> Any:
    """Convert ``root_id`` in ``arena`` to a standalone E-graph ``Expr``."""
    eg_mod = _get_lanky_egraph()
    order = arena.topological_order(root_id)
    memo: dict[NodeId, Any] = {}

    for nid in order:
        op = arena.op_tags[nid]
        kids = tuple(memo[c] for c in arena.children[nid])
        lit = arena.literals[nid]

        if op is OpTag.CONST:
            node_op = "bool" if isinstance(lit, bool) else "const"
            expr = _make_expr_node(eg_mod, node_op, (), lit)
        elif op is OpTag.VAR:
            expr = _make_expr_node(eg_mod, "var", (), str(lit))
        elif op is OpTag.ADD:
            expr = _fold_binary_expr(eg_mod, "add", kids)
        elif op is OpTag.MUL:
            expr = _fold_binary_expr(eg_mod, "mul", kids)
        elif op is OpTag.SUB:
            expr = _make_expr_node(eg_mod, "sub", (kids[0], kids[1]))
        elif op is OpTag.DIV:
            expr = _make_expr_node(eg_mod, "div", (kids[0], kids[1]))
        elif op is OpTag.FLOORDIV:
            expr = _make_expr_node(eg_mod, "floordiv", (kids[0], kids[1]))
        elif op is OpTag.MOD:
            expr = _make_expr_node(eg_mod, "mod", (kids[0], kids[1]))
        elif op is OpTag.POW:
            expr = _make_expr_node(eg_mod, "pow", (kids[0], kids[1]))
        elif op is OpTag.NEG:
            expr = _make_expr_node(eg_mod, "neg", (kids[0],))
        elif op is OpTag.MIN:
            expr = _fold_binary_expr(eg_mod, "min", kids)
        elif op is OpTag.MAX:
            expr = _fold_binary_expr(eg_mod, "max", kids)
        elif op is OpTag.AND:
            expr = _fold_binary_expr(eg_mod, "and", kids)
        elif op is OpTag.OR:
            expr = _fold_binary_expr(eg_mod, "or", kids)
        elif op is OpTag.NOT:
            expr = _make_expr_node(eg_mod, "not", (kids[0],))
        elif op is OpTag.CMP:
            expr = _make_expr_node(eg_mod, "cmp", (kids[0], kids[1]), str(lit))
        elif op is OpTag.SELECT:
            expr = _make_expr_node(eg_mod, "select", (kids[0], kids[1], kids[2]))
        elif op is OpTag.LOAD:
            agg = _make_expr_node(eg_mod, "var", (), str(lit))
            expr = _make_expr_node(eg_mod, "subscript", (agg, *kids))
        elif op is OpTag.CALL:
            fn_name = str(lit)
            if fn_name == "fma" and len(kids) == 3:
                expr = _make_expr_node(eg_mod, "fma", kids)
            elif fn_name == "abs" and len(kids) == 1:
                expr = _make_expr_node(eg_mod, "abs", kids)
            else:
                expr = _make_expr_node(eg_mod, "call", kids, fn_name)
        elif op is OpTag.LET:
            expr = _make_expr_node(eg_mod, "let", (kids[0], kids[1]), str(lit))
        elif op is OpTag.REDUCE:
            expr = _make_expr_node(eg_mod, "reduce", kids, lit)
        else:
            raise TypeError(f"Unsupported TermArena OpTag for E-graph bridge: {op!r}")

        memo[nid] = expr

    return memo[root_id]


def arena_to_egraph(
    arena: TermArena,
    root_id: NodeId,
    *,
    egraph: Any | None = None,
) -> tuple[Any, int]:
    """Translate ``root_id`` in ``arena`` into an E-graph using topological DAG sharing.

    Returns ``(egraph, root_eclass_id)``. Creates a :class:`lanky.egraph.EGraph`
    when :mod:`lanky.egraph` is available, or a :class:`FallbackEGraph` otherwise.
    """
    eg_mod = _get_lanky_egraph()
    if egraph is None:
        if eg_mod is not None:
            egraph = eg_mod.EGraph()
            enode_cls = eg_mod.ENode
        else:
            egraph = FallbackEGraph()
            enode_cls = FallbackENode
    else:
        enode_cls = (
            FallbackENode if isinstance(egraph, FallbackEGraph) else eg_mod.ENode
        )

    order = arena.topological_order(root_id)
    memo: dict[NodeId, int] = {}

    for nid in order:
        op = arena.op_tags[nid]
        kids = tuple(memo[c] for c in arena.children[nid])
        lit = arena.literals[nid]

        if op is OpTag.CONST:
            node_op = "bool" if isinstance(lit, bool) else "const"
            cid = egraph.add(enode_cls(node_op, (), lit))
        elif op is OpTag.VAR:
            cid = egraph.add(enode_cls("var", (), str(lit)))
        elif op is OpTag.ADD:
            cid = _fold_binary_egraph(egraph, enode_cls, "add", kids)
        elif op is OpTag.MUL:
            cid = _fold_binary_egraph(egraph, enode_cls, "mul", kids)
        elif op is OpTag.SUB:
            cid = egraph.add(enode_cls("sub", (kids[0], kids[1])))
        elif op is OpTag.DIV:
            cid = egraph.add(enode_cls("div", (kids[0], kids[1])))
        elif op is OpTag.FLOORDIV:
            cid = egraph.add(enode_cls("floordiv", (kids[0], kids[1])))
        elif op is OpTag.MOD:
            cid = egraph.add(enode_cls("mod", (kids[0], kids[1])))
        elif op is OpTag.POW:
            cid = egraph.add(enode_cls("pow", (kids[0], kids[1])))
        elif op is OpTag.NEG:
            cid = egraph.add(enode_cls("neg", (kids[0],)))
        elif op is OpTag.MIN:
            cid = _fold_binary_egraph(egraph, enode_cls, "min", kids)
        elif op is OpTag.MAX:
            cid = _fold_binary_egraph(egraph, enode_cls, "max", kids)
        elif op is OpTag.AND:
            cid = _fold_binary_egraph(egraph, enode_cls, "and", kids)
        elif op is OpTag.OR:
            cid = _fold_binary_egraph(egraph, enode_cls, "or", kids)
        elif op is OpTag.NOT:
            cid = egraph.add(enode_cls("not", (kids[0],)))
        elif op is OpTag.CMP:
            cid = egraph.add(enode_cls("cmp", (kids[0], kids[1]), str(lit)))
        elif op is OpTag.SELECT:
            cid = egraph.add(enode_cls("select", (kids[0], kids[1], kids[2])))
        elif op is OpTag.LOAD:
            agg_cid = egraph.add(enode_cls("var", (), str(lit)))
            cid = egraph.add(enode_cls("subscript", (agg_cid, *kids)))
        elif op is OpTag.CALL:
            fn_name = str(lit)
            if fn_name == "fma" and len(kids) == 3:
                cid = egraph.add(enode_cls("fma", kids))
            elif fn_name == "abs" and len(kids) == 1:
                cid = egraph.add(enode_cls("abs", kids))
            else:
                cid = egraph.add(enode_cls("call", kids, fn_name))
        elif op is OpTag.LET:
            cid = egraph.add(enode_cls("let", (kids[0], kids[1]), str(lit)))
        elif op is OpTag.REDUCE:
            cid = egraph.add(enode_cls("reduce", kids, lit))
        else:
            raise TypeError(f"Unsupported TermArena OpTag for E-graph bridge: {op!r}")

        memo[nid] = cid

    return egraph, memo[root_id]


def egraph_to_arena(expr: Any, arena: TermArena) -> NodeId:
    """Intern an E-graph ``Expr`` into ``arena`` and return its :data:`NodeId`."""
    op = expr.op
    kids = expr.children
    val = expr.value

    if op == "bool":
        return arena.const(bool(val))
    if op == "const":
        if isinstance(val, Fraction):
            if val.denominator == 1:
                return arena.const(int(val.numerator))
            return arena.const(float(val))
        return arena.const(val)
    if op == "var":
        return arena.var(str(val))
    if op == "add":
        return arena.add(*(egraph_to_arena(c, arena) for c in kids))
    if op == "sub":
        return arena.sub(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "mul":
        return arena.mul(*(egraph_to_arena(c, arena) for c in kids))
    if op == "div":
        return arena.div(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "floordiv":
        return arena.floordiv(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "mod":
        return arena.mod(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "pow":
        return arena.pow(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "neg":
        return arena.neg(egraph_to_arena(kids[0], arena))
    if op == "fma":
        return arena.call(
            "fma",
            egraph_to_arena(kids[0], arena),
            egraph_to_arena(kids[1], arena),
            egraph_to_arena(kids[2], arena),
        )
    if op == "min":
        return arena.min_(*(egraph_to_arena(c, arena) for c in kids))
    if op == "max":
        return arena.max_(*(egraph_to_arena(c, arena) for c in kids))
    if op == "and":
        return arena.logical_and(*(egraph_to_arena(c, arena) for c in kids))
    if op == "or":
        return arena.logical_or(*(egraph_to_arena(c, arena) for c in kids))
    if op == "not":
        return arena.logical_not(egraph_to_arena(kids[0], arena))
    if op == "cmp":
        return arena.cmp(
            str(val),
            egraph_to_arena(kids[0], arena),
            egraph_to_arena(kids[1], arena),
        )
    if op == "select":
        return arena.select(
            egraph_to_arena(kids[0], arena),
            egraph_to_arena(kids[1], arena),
            egraph_to_arena(kids[2], arena),
        )
    if op == "subscript":
        if not kids or kids[0].op != "var":
            got = kids[0] if kids else None
            raise TypeError(f"subscript aggregate must be a var node, got {got!r}")
        array_name = str(kids[0].value)
        idx_ids = tuple(egraph_to_arena(c, arena) for c in kids[1:])
        return arena.load(array_name, *idx_ids)
    if op == "abs":
        return arena.call("abs", egraph_to_arena(kids[0], arena))
    if op in ("call", "elementary"):
        return arena.call(str(val), *(egraph_to_arena(c, arena) for c in kids))
    if op == "let":
        return arena.let(
            str(val),
            egraph_to_arena(kids[0], arena),
            egraph_to_arena(kids[1], arena),
        )
    if op == "reduce":
        reduce_op, binders = val
        body_id = egraph_to_arena(kids[0], arena)
        bound_ids = tuple(egraph_to_arena(c, arena) for c in kids[1:])
        bounds = tuple(
            (bound_ids[2 * k], bound_ids[2 * k + 1]) for k in range(len(bound_ids) // 2)
        )
        return arena.reduce(reduce_op, binders, body_id, bounds)

    raise TypeError(f"Unsupported E-graph op for TermArena conversion: {op!r}")


def _egraph_expr_to_dialect(
    expr: Any, *, dialect: str = "lanky", expand_fma: bool = False
) -> Any:
    """Convert an E-graph ``Expr`` to ``lanky.terms`` or ``pymbolic``."""
    if dialect not in ("lanky", "pymbolic"):
        raise ValueError(f"dialect must be 'lanky' or 'pymbolic', got {dialect!r}")

    import lanky.terms as lt
    import pymbolic.primitives as prim

    use_lanky = dialect == "lanky"

    def _conv(node: Any) -> Any:
        op = node.op
        kids = node.children
        val = node.value

        if op == "bool":
            return bool(val)
        if op == "const":
            if isinstance(val, Fraction):
                return int(val.numerator) if val.denominator == 1 else float(val)
            return val
        if op == "var":
            return lt.Var(str(val)) if use_lanky else prim.Variable(str(val))
        if op == "add":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Add((a, b)) if use_lanky else prim.Sum((a, b))
        if op == "sub":
            a, b = _conv(kids[0]), _conv(kids[1])
            neg_b = lt.Product((-1, b)) if use_lanky else prim.Product((-1, b))
            return lt.Add((a, neg_b)) if use_lanky else prim.Sum((a, neg_b))
        if op == "mul":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Product((a, b)) if use_lanky else prim.Product((a, b))
        if op == "neg":
            a = _conv(kids[0])
            return lt.Product((-1, a)) if use_lanky else prim.Product((-1, a))
        if op == "div":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Quotient(a, b) if use_lanky else prim.Quotient(a, b)
        if op == "floordiv":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.FloorDiv(a, b) if use_lanky else prim.FloorDiv(a, b)
        if op == "mod":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Remainder(a, b) if use_lanky else prim.Remainder(a, b)
        if op == "pow":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Power(a, b) if use_lanky else prim.Power(a, b)
        if op == "fma":
            a, b, c = _conv(kids[0]), _conv(kids[1]), _conv(kids[2])
            if expand_fma:
                prod = lt.Product((a, b)) if use_lanky else prim.Product((a, b))
                return lt.Add((prod, c)) if use_lanky else prim.Sum((prod, c))
            fn = lt.Var("fma") if use_lanky else prim.Variable("fma")
            return lt.Call(fn, (a, b, c)) if use_lanky else prim.Call(fn, (a, b, c))
        if op == "min":
            args = tuple(_conv(c) for c in kids)
            if use_lanky:
                return lt.Extremum("min", args)
            return prim.Call(prim.Variable("min"), args)
        if op == "max":
            args = tuple(_conv(c) for c in kids)
            if use_lanky:
                return lt.Extremum("max", args)
            return prim.Call(prim.Variable("max"), args)
        if op == "and":
            args = tuple(_conv(c) for c in kids)
            return lt.LogicalAnd(args) if use_lanky else prim.LogicalAnd(args)
        if op == "or":
            args = tuple(_conv(c) for c in kids)
            return lt.LogicalOr(args) if use_lanky else prim.LogicalOr(args)
        if op == "not":
            a = _conv(kids[0])
            return lt.LogicalNot(a) if use_lanky else prim.LogicalNot(a)
        if op == "cmp":
            a, b = _conv(kids[0]), _conv(kids[1])
            return (
                lt.Comparison(a, str(val), b)
                if use_lanky
                else prim.Comparison(a, str(val), b)
            )
        if op == "select":
            if use_lanky:
                from loopty.ir.expr import Select

                return Select(_conv(kids[0]), _conv(kids[1]), _conv(kids[2]))
            return prim.If(_conv(kids[0]), _conv(kids[1]), _conv(kids[2]))
        if op == "subscript":
            agg = _conv(kids[0])
            idx_items = tuple(_conv(c) for c in kids[1:])
            idx = idx_items[0] if len(idx_items) == 1 else idx_items
            return lt.Subscript(agg, idx) if use_lanky else prim.Subscript(agg, idx)
        if op == "abs":
            a = _conv(kids[0])
            if use_lanky:
                return lt.Abs(a)
            return prim.Call(prim.Variable("abs"), (a,))
        if op in ("call", "elementary"):
            fn_name = str(val)
            args = tuple(_conv(c) for c in kids)
            if use_lanky and fn_name in lt.ELEMENTARY_FUNCTIONS and len(args) == 1:
                return lt.Elementary(fn_name, args[0])
            fn = lt.Var(fn_name) if use_lanky else prim.Variable(fn_name)
            return lt.Call(fn, args) if use_lanky else prim.Call(fn, args)
        if op == "let":
            fn = lt.Var("let") if use_lanky else prim.Variable("let")
            v = lt.Var(str(val)) if use_lanky else prim.Variable(str(val))
            args = (v, _conv(kids[0]), _conv(kids[1]))
            return lt.Call(fn, args) if use_lanky else prim.Call(fn, args)
        if op == "reduce":
            reduce_op, binders = val
            fn_name = f"reduce_{reduce_op}"
            fn = lt.Var(fn_name) if use_lanky else prim.Variable(fn_name)
            bvars = tuple(lt.Var(b) if use_lanky else prim.Variable(b) for b in binders)
            args = (*bvars, *(_conv(c) for c in kids))
            return lt.Call(fn, args) if use_lanky else prim.Call(fn, args)

        raise TypeError(f"Unsupported E-graph op for dialect {dialect!r}: {op!r}")

    return _conv(expr)
