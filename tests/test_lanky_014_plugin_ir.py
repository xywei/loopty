"""Native lanky>=0.14.0 zero-pymbolic TermIR plugin & interop tests.

Verifies that Loopty's custom expression nodes (``Select``, ``Masked``,
``Chosen``, ``FiberSelector``, ``Cast``, ``BitwiseAnd``, ``BitwiseOr``,
``BitwiseNot``, ``Access``, ``Reduction``, ``Difference``,
``ExplicitProduct``, ``TypedSum``, ``Extreme``) implement the first-class
``lanky.ir`` plugin contract (``ExprTerm``, ``OpTrait``, ``children()``,
``with_children()``, ``structural_key()``, ``render_term()``) so
``TermVisitor``, ``TermRewriter``, ``TermKey``, ``structurally_equal``,
``render``, ``lanky.egraph``, and the Loopy ``pymbolic`` lowering boundary
work natively with zero ``StringifyMapper`` or ``SymbolicBoolError`` crashes.
"""

from __future__ import annotations

import islpy as isl
import numpy as np
import pytest
from lanky.egraph import EGraph, from_term, to_term
from lanky.ir import (
    Add,
    Comparison,
    ExprTerm,
    Product,
    Subscript,
    TermKey,
    Var,
    render,
    structurally_equal,
)
from lanky.traits import OpTrait, has_trait, op_traits
from lanky.visitor import (
    TermRewriter,
    TermVisitor,
    children,
    free_vars,
    rebuild,
    substitute_term,
)

from loopty.ir.expr import (
    BitwiseAnd,
    BitwiseNot,
    BitwiseOr,
    Cast,
    Chosen,
    Masked,
    Select,
    eval_expr,
    loopty_from_pymbolic,
    loopty_to_pymbolic,
    node_kind,
    render_expr,
)
from loopty.ir.reduction import ArgMax, ArgMin, Maximum, Minimum, TypedSum
from loopty.ir.term import (
    Access,
    Difference,
    ExplicitProduct,
    FiberSelector,
    Reduction,
)


def _sample_domain() -> isl.Set:
    return isl.Set("[n] -> { [k] : 0 <= k < n }")


def test_plugin_nodes_inherit_lanky_expr_term_and_not_pymbolic() -> None:
    import pymbolic.primitives as prim

    x, y, cond = Var("x"), Var("y"), Comparison(Var("i"), "<", Var("n"))
    nodes = [
        Select(cond, x, y),
        Masked(cond, x, 0.0),
        Chosen(cond, x, y),
        FiberSelector(cond, x, y),
        Cast(np.dtype("float64"), x),
        BitwiseAnd((x, y)),
        BitwiseOr((x, y)),
        BitwiseNot(x),
        Access("A", (Var("i"), Var("j"))),
        Reduction(
            "sum", ("k",), _sample_domain(), Subscript(Var("A"), Var("k")), "exact"
        ),
        Difference((x, Product((-1, y)))),
        ExplicitProduct((x, y)),
        TypedSum(((Var("k"), "Int"),), x),
        Maximum(((Var("k"), "Int"),), x),
        Minimum(((Var("k"), "Int"),), x),
        ArgMin(((Var("k"), "Int"),), x),
        ArgMax(((Var("k"), "Int"),), x),
    ]

    for node in nodes:
        assert isinstance(node, ExprTerm), f"{type(node)} is not an ExprTerm"
        assert not isinstance(node, prim.ExpressionNode), (
            f"{type(node)} unexpectedly subclasses pymbolic.primitives.ExpressionNode"
        )
        # structural_key, TermKey, structurally_equal, and render work cleanly
        key = TermKey(node)
        assert key == TermKey(node)
        assert structurally_equal(node, node)
        rendered = render(node)
        assert isinstance(rendered, str) and len(rendered) > 0
        assert render_expr(node) == rendered


def test_plugin_op_traits_registered() -> None:
    x, y = Var("x"), Var("y")
    cond = Comparison(x, "<", y)

    assert has_trait(Select(cond, x, y), OpTrait.PURE)
    assert has_trait(Cast(np.dtype("float32"), x), OpTrait.PURE)
    assert has_trait(BitwiseAnd((x, y)), OpTrait.PURE)
    assert has_trait(BitwiseAnd((x, y)), OpTrait.COMMUTATIVE)
    assert has_trait(BitwiseAnd((x, y)), OpTrait.ASSOCIATIVE)
    assert has_trait(BitwiseOr((x, y)), OpTrait.COMMUTATIVE)
    assert has_trait(BitwiseNot(x), OpTrait.PURE)
    assert has_trait(Access("A", (x,)), OpTrait.PURE)
    assert has_trait(
        Reduction("sum", ("k",), _sample_domain(), x, "exact"),
        OpTrait.PURE,
    )
    assert OpTrait.PURE in op_traits(Difference((x, y)))
    assert OpTrait.PURE in op_traits(ExplicitProduct((x, y)))


def test_lanky_visitor_rewriter_and_substitute_on_plugin_nodes() -> None:
    x, y, z = Var("x"), Var("y"), Var("z")
    cond = Comparison(x, "<", y)
    expr = Add(
        (
            Select(cond, Cast(np.dtype("float64"), x), BitwiseOr((BitwiseNot(y), z))),
            Access("buf", (BitwiseAnd((x, 3)),)),
        )
    )

    assert free_vars(expr) == frozenset({"x", "y", "z"})

    class _VarCounter(TermVisitor):
        def __init__(self) -> None:
            self.seen: list[str] = []

        def visit_Var(self, term: Var) -> None:
            self.seen.append(term.name)

    counter = _VarCounter()
    counter.visit(expr)
    assert counter.seen == ["x", "y", "x", "y", "z", "x"]

    class _RenameX(TermRewriter):
        def visit_Var(self, term: Var) -> ExprTerm:
            return Var("w") if term.name == "x" else term

    renamed = _RenameX().visit(expr)
    assert free_vars(renamed) == frozenset({"w", "y", "z"})

    subbed = substitute_term(expr, {"y": Var("q")})
    assert free_vars(subbed) == frozenset({"x", "q", "z"})

    # children() / rebuild() round-trip on every custom node
    for node in (
        Select(cond, x, y),
        Masked(cond, x, y),
        Chosen(cond, x, y),
        FiberSelector(cond, x, y),
        Cast(np.dtype("float32"), x),
        BitwiseAnd((x, y)),
        BitwiseOr((x, y)),
        BitwiseNot(x),
        Access("buf", (x, y)),
        Reduction("sum", ("k",), _sample_domain(), Add((x, Var("k"))), "exact"),
    ):
        kids = children(node)
        rebuilt = rebuild(node, kids)
        assert structurally_equal(rebuilt, node)


def test_lanky_egraph_roundtrip_on_plugin_nodes() -> None:
    x, y, c = Var("x"), Var("y"), Var("c")

    for node in (
        Select(c, x, y),
        Cast(np.dtype("float64"), x),
        BitwiseAnd((x, y)),
        BitwiseOr((x, y)),
        BitwiseNot(x),
        Access("A", (x, y)),
    ):
        eg_expr = from_term(node)
        eg = EGraph()
        eid = eg.add_expr(eg_expr)
        extracted_expr, _cost, _proof = eg.extract(eid)
        extracted = to_term(extracted_expr)
        assert structurally_equal(extracted, node)


def test_pymbolic_interop_roundtrip_at_loopy_boundary() -> None:
    import pymbolic.primitives as prim

    x, y = Var("x"), Var("y")
    cond = Comparison(x, "<", y)
    expr = Add(
        (
            Select(cond, x, y),
            BitwiseAnd((BitwiseOr((x, y)), BitwiseNot(x))),
        )
    )

    pym = loopty_to_pymbolic(expr)
    assert isinstance(pym, prim.Sum)
    back = loopty_from_pymbolic(pym)
    assert structurally_equal(back, expr)

    # Zero StringifyMapper crash on mixed/plugin rendering and evaluation
    assert eval_expr(Select(Comparison(x, "<", y), x, y), {"x": 2, "y": 5}) == 2
    assert eval_expr(BitwiseAnd((x, y)), {"x": 6, "y": 3}) == 2
    assert eval_expr(BitwiseOr((x, y)), {"x": 4, "y": 1}) == 5
    assert eval_expr(BitwiseNot(x), {"x": 5}) == ~5
    assert eval_expr(Cast(np.dtype("int32"), x), {"x": 3.7}) == np.int32(3)

    # node_kind helper works without pymbolic's mapper_method attribute
    assert node_kind(Add((x, y))) == "add"
    assert node_kind(Select(cond, x, y)) == "if"
    assert node_kind(BitwiseAnd((x, y))) == "bitwise_and"


def test_access_and_reduction_equality_returns_bool() -> None:
    a1 = Access("A", (Var("i"), Var("j")))
    a2 = Access("A", (Var("i"), Var("j")))
    a3 = Access("B", (Var("i"), Var("j")))
    assert (a1 == a2) is True
    assert (a1 == a3) is False
    assert hash(a1) == hash(a2)

    r1 = Reduction(
        "sum", ("k",), _sample_domain(), Subscript(Var("A"), Var("k")), "exact"
    )
    r2 = Reduction(
        "sum", ("k",), _sample_domain(), Subscript(Var("A"), Var("k")), "exact"
    )
    r3 = Reduction(
        "max", ("k",), _sample_domain(), Subscript(Var("A"), Var("k")), "exact"
    )
    assert (r1 == r2) is True
    assert (r1 == r3) is False
    assert hash(r1) == hash(r2)
    assert isinstance(r1 != r3, bool) and (r1 != r3) is True


def test_boolean_in_if_raises_symbolic_bool_error_not_crash() -> None:
    from lanky.ir import SymbolicBoolError

    with pytest.raises(SymbolicBoolError):
        bool(Comparison(Var("x"), "<", Var("y")))
