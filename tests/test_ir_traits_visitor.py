"""Tests for OpTrait registry, canonical IR visitors, and dogfooded walkers."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

import islpy as isl
import lanky.terms as lt
import numpy as np
import pymbolic.primitives as prim
import pytest

from loopty import Arr, Fin, Real, dims, kernel
from loopty.ir.layout import _map_term_expr, _rewrite_subscript_for_layout
from loopty.ir.reduction import ArgMax, ArgMin, Maximum, Minimum, TypedSum
from loopty.ir.subgroup import subgroup_ballot, subgroup_lane_id, uses_subgroup
from loopty.ir.term import (
    Access,
    Argument,
    Difference,
    ExplicitProduct,
    FiberSelector,
    Reduction,
    ScopedTemp,
    Stmt,
)
from loopty.ir.term import Call as KernelCall
from loopty.ir.traits import (
    OpTrait,
    commutativity_family,
    has_trait,
    op_traits,
    ops_commute,
    register_commutativity_family,
    register_op_traits,
)
from loopty.ir.validate import _integral, _variables, validate
from loopty.ir.visitor import (
    ExprFolder,
    ExprRewriter,
    ExprVisitor,
    TermRewriter,
    TermVisitor,
    expr_vars,
    substitute_expr,
    walk_expr,
)

# {{{ Zero eager loopy/islpy import checks


def test_traits_and_visitor_have_zero_eager_loopy_or_islpy_imports() -> None:
    """Importing ir.traits/ir.visitor must not pull in loopy, islpy, or higher pkgs."""
    probe = """
import sys
import loopty.ir.traits
import loopty.ir.visitor
forbidden = (
    "loopy",
    "islpy",
    "loopty.backends",
    "loopty.schedule",
    "loopty.perf",
    "loopty.pipeline",
    "loopty.verify",
    "loopty.derive",
    "loopty.migrate",
    "loopty.stdlib",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Unexpectedly imported: {loaded}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_subgroup_has_no_eager_loopy_or_backends_import() -> None:
    """Dogfooding ir.visitor in ir.subgroup removed eager loopy and backends imports."""
    probe = """
import sys
import loopty.ir.subgroup
forbidden = ("loopy", "loopty.backends")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Unexpectedly imported: {loaded}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ OpTrait tests


def test_op_trait_flag_members() -> None:
    expected = {
        "NONE",
        "PURE",
        "COMMUTATIVE",
        "ASSOCIATIVE",
        "IDEMPOTENT",
        "DISTRIBUTIVE",
        "AFFINE",
        "REDUCTION",
        "MEMORY_READ",
        "MEMORY_WRITE",
        "CONTROL_FLOW",
        "COLLECTIVE",
        "SIDE_EFFECTING",
    }
    assert expected.issubset(set(OpTrait.__members__))
    assert OpTrait.NONE.value == 0


def test_pymbolic_and_lanky_expression_traits() -> None:
    x, y = lt.Var("x"), lt.Var("y")
    px, py = prim.Variable("x"), prim.Variable("y")

    # Scalars & variables
    assert has_trait(42, OpTrait.PURE | OpTrait.AFFINE)
    assert has_trait(np.int64(7), OpTrait.PURE | OpTrait.AFFINE)
    assert has_trait(3.5, OpTrait.PURE)
    assert not has_trait(3.5, OpTrait.AFFINE)
    assert has_trait(x, OpTrait.PURE | OpTrait.AFFINE)
    assert has_trait(px, OpTrait.PURE | OpTrait.AFFINE)
    assert has_trait(lt.BuiltinName("len"), OpTrait.PURE | OpTrait.AFFINE)

    # Sums & differences
    assert has_trait(
        lt.Add((x, y)),
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.AFFINE,
    )
    assert has_trait(
        prim.Sum((px, py)),
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.AFFINE,
    )
    diff = Difference((x, y))
    assert has_trait(diff, OpTrait.PURE | OpTrait.AFFINE)
    assert not has_trait(diff, OpTrait.COMMUTATIVE)
    assert not has_trait(diff, OpTrait.ASSOCIATIVE)

    # Products: constant-scaled is affine; bilinear x*y is not affine
    scaled = lt.Product((2, x))
    bilinear = lt.Product((x, y))
    assert has_trait(
        scaled,
        OpTrait.PURE
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.DISTRIBUTIVE
        | OpTrait.AFFINE,
    )
    assert has_trait(
        bilinear,
        OpTrait.PURE
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.DISTRIBUTIVE,
    )
    assert not has_trait(bilinear, OpTrait.AFFINE)
    assert has_trait(ExplicitProduct((-1, x)), OpTrait.PURE | OpTrait.AFFINE)

    # Division / remainder / power
    assert op_traits(lt.Quotient(x, y)) == OpTrait.PURE
    assert has_trait(lt.FloorDiv(x, 4), OpTrait.PURE | OpTrait.AFFINE)
    assert not has_trait(lt.FloorDiv(x, y), OpTrait.AFFINE)
    assert has_trait(lt.Remainder(x, 8), OpTrait.PURE | OpTrait.AFFINE)
    assert not has_trait(lt.Remainder(x, y), OpTrait.AFFINE)
    assert op_traits(lt.Power(x, 2)) == OpTrait.PURE

    # Comparisons
    assert has_trait(lt.Comparison(x, "==", y), OpTrait.PURE | OpTrait.COMMUTATIVE)
    assert has_trait(lt.Comparison(x, "!=", y), OpTrait.PURE | OpTrait.COMMUTATIVE)
    assert op_traits(lt.Comparison(x, "<", y)) == OpTrait.PURE
    assert not has_trait(lt.Comparison(x, "<", y), OpTrait.COMMUTATIVE)

    # Boolean / bitwise / extrema / abs / if
    c1 = lt.Comparison(x, "<", y)
    c2 = lt.Comparison(y, "<", 10)
    assert has_trait(
        lt.LogicalAnd((c1, c2)),
        OpTrait.PURE
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT
        | OpTrait.DISTRIBUTIVE,
    )
    assert has_trait(lt.LogicalOr((c1, c2)), OpTrait.IDEMPOTENT | OpTrait.COMMUTATIVE)
    assert op_traits(lt.LogicalNot(c1)) == OpTrait.PURE
    assert has_trait(
        prim.BitwiseOr((px, py)),
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.IDEMPOTENT,
    )
    assert has_trait(
        lt.BitwiseXor((x, y)),
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE,
    )
    assert not has_trait(lt.BitwiseXor((x, y)), OpTrait.IDEMPOTENT)
    assert op_traits(lt.LeftShift(x, 2)) == OpTrait.PURE
    assert op_traits(lt.RightShift(x, 2)) == OpTrait.PURE
    assert has_trait(
        prim.Max((px, py)),
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.IDEMPOTENT,
    )
    assert has_trait(
        lt.Extremum("min", (x, y)),
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.IDEMPOTENT,
    )
    assert has_trait(lt.Abs(x), OpTrait.PURE | OpTrait.IDEMPOTENT)
    assert op_traits(lt.Elementary("sin", x)) == OpTrait.PURE
    assert has_trait(prim.If(c1, x, y), OpTrait.PURE | OpTrait.CONTROL_FLOW)
    assert has_trait(FiberSelector.at(x, y), OpTrait.PURE | OpTrait.CONTROL_FLOW)

    # Subscripts & calls
    assert op_traits(lt.Subscript(lt.Var("A"), (x,))) == OpTrait.MEMORY_READ
    assert not has_trait(lt.Subscript(lt.Var("A"), (x,)), OpTrait.PURE)
    assert op_traits(lt.Call(lt.Var("sin"), (x,))) == OpTrait.PURE
    assert has_trait(
        lt.Call(lt.Var("max"), (x, y)),
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.IDEMPOTENT,
    )
    assert has_trait(
        lt.Call(lt.Var("subgroup_ballot"), (c1,)),
        OpTrait.COLLECTIVE | OpTrait.SIDE_EFFECTING,
    )
    assert op_traits(lt.Call(lt.Var("subgroup_lane_id"), ())) == OpTrait.COLLECTIVE
    assert has_trait(
        lt.Call(lt.Var("unknown_extern_fn"), (x,)),
        OpTrait.SIDE_EFFECTING,
    )
    assert not has_trait(lt.Call(lt.Var("unknown_extern_fn"), (x,)), OpTrait.PURE)


def test_term_ir_node_traits() -> None:
    dom = isl.Set("[n] -> { [i] : 0 <= i < n }")
    acc = Access("y", (prim.Variable("i"),))
    assert op_traits(acc) == OpTrait.MEMORY_READ
    assert op_traits(Access) == OpTrait.MEMORY_READ

    red_sum = Reduction("sum", ("i",), dom, prim.Variable("i"), "approx")
    red_max = Reduction("max", ("i",), dom, prim.Variable("i"), "exact")
    red_argmin = Reduction("argmin", ("i",), dom, prim.Variable("i"), "exact")
    assert has_trait(
        red_sum,
        OpTrait.PURE | OpTrait.REDUCTION | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE,
    )
    assert has_trait(
        red_max,
        OpTrait.PURE
        | OpTrait.REDUCTION
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT,
    )
    assert has_trait(red_argmin, OpTrait.PURE | OpTrait.REDUCTION)
    assert not has_trait(red_argmin, OpTrait.COMMUTATIVE)

    # Frontend reduction classes
    assert has_trait(TypedSum, OpTrait.PURE | OpTrait.REDUCTION | OpTrait.COMMUTATIVE)
    assert has_trait(Maximum, OpTrait.REDUCTION | OpTrait.IDEMPOTENT)
    assert has_trait(Minimum, OpTrait.REDUCTION | OpTrait.IDEMPOTENT)
    assert not has_trait(ArgMin, OpTrait.COMMUTATIVE)
    assert not has_trait(ArgMax, OpTrait.COMMUTATIVE)

    # Stmt variants
    s_assign = Stmt("s0", ("i",), dom, acc, prim.Variable("i"), "assign", None, "")
    s_guarded = Stmt(
        "s1",
        ("i",),
        dom,
        acc,
        prim.Variable("i"),
        "assign",
        prim.Comparison(prim.Variable("i"), ">", 0),
        "",
    )
    s_add = Stmt(
        "s2",
        ("i",),
        dom,
        acc,
        prim.Sum((prim.Subscript(prim.Variable("y"), prim.Variable("i")), 1)),
        "accumulate",
        None,
        "",
        exactness="approx",
    )
    s_max = Stmt(
        "s3",
        ("i",),
        dom,
        acc,
        lt.Extremum("max", (prim.Subscript(prim.Variable("y"), prim.Variable("i")), 1)),
        "accumulate",
        None,
        "",
        exactness="exact",
    )
    s_eval = Stmt("s4", ("i",), dom, acc, prim.Variable("i"), "evaluate", None, "")

    assert op_traits(s_assign) == OpTrait.MEMORY_WRITE
    assert op_traits(s_guarded) == (OpTrait.MEMORY_WRITE | OpTrait.CONTROL_FLOW)
    assert has_trait(
        s_add,
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.REDUCTION
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE,
    )
    assert has_trait(s_max, OpTrait.IDEMPOTENT | OpTrait.COMMUTATIVE)
    assert op_traits(s_eval) == (OpTrait.MEMORY_READ | OpTrait.CONTROL_FLOW)

    # Inlined KernelCall & ScopedTemp
    kcall_ro = KernelCall(
        callee="f",
        definition="f",
        label="c0",
        where="",
        inames=("i",),
        domain=dom,
        arguments=(Argument("x", "array", "x", array="x", written=False),),
        returns=False,
    )
    kcall_rw = KernelCall(
        callee="g",
        definition="g",
        label="c1",
        where="",
        inames=("i",),
        domain=dom,
        arguments=(Argument("y", "array", "y", array="y", written=True),),
        returns=False,
    )
    assert not has_trait(kcall_ro, OpTrait.MEMORY_WRITE)
    assert has_trait(kcall_rw, OpTrait.MEMORY_WRITE | OpTrait.SIDE_EFFECTING)
    assert op_traits(ScopedTemp) == (OpTrait.MEMORY_READ | OpTrait.MEMORY_WRITE)


def test_has_trait_none_and_custom_registration() -> None:
    class _UnknownOp:
        pass

    assert op_traits(_UnknownOp()) == OpTrait.NONE
    assert has_trait(_UnknownOp(), OpTrait.NONE)
    assert not has_trait(prim.Variable("x"), OpTrait.NONE)

    @dataclass(frozen=True)
    class _CustomFusedOp:
        tag: str

    register_op_traits(_CustomFusedOp, OpTrait.PURE | OpTrait.COMMUTATIVE)
    register_commutativity_family(_CustomFusedOp, "custom_monoid")

    op = _CustomFusedOp("a")
    assert has_trait(op, OpTrait.PURE | OpTrait.COMMUTATIVE)
    assert ops_commute(op, _CustomFusedOp("b"))
    assert not ops_commute(op, "+=")


# }}}


# {{{ Pairwise commutativity tests


@pytest.mark.parametrize(
    ("op_a", "op_b", "expected"),
    [
        # Self-commutativity within same algebraic family
        ("+=", "+=", True),
        ("-=", "-=", True),
        ("+=", "-=", True),
        ("atomic_add", "+=", True),
        ("atomic_add", "atomic_sub", True),
        ("atomic_max", "atomic_max", True),
        ("max", "atomic_max", True),
        ("atomic_min", "atomic_min", True),
        ("|=", "|=", True),
        ("|=", "atomic_or", True),
        ("&=", "&=", True),
        ("^=", "^=", True),
        ("*=", "*=", True),
        # Cross-family MUST NOT commute!
        ("+=", "atomic_max", False),
        ("atomic_max", "+=", False),
        ("+=", "atomic_min", False),
        ("atomic_min", "atomic_max", False),
        ("+=", "*=", False),
        ("|=", "&=", False),
        ("|=", "^=", False),
        ("atomic_add", "atomic_max", False),
        # Non-commutative ops never commute (not even with themselves)
        ("=", "=", False),
        ("assign", "assign", False),
        ("assign", "+=", False),
        ("atomic_cas", "atomic_cas", False),
        ("atomic_xchg", "atomic_xchg", False),
        ("argmin", "argmin", False),
        ("argmax", "argmax", False),
        ("/", "/", False),
    ],
)
def test_ops_commute_strings(op_a: str, op_b: str, expected: bool) -> None:
    assert ops_commute(op_a, op_b) is expected


def test_ops_commute_ast_and_stmt_nodes() -> None:
    x, y = lt.Var("x"), lt.Var("y")
    dom = isl.Set("[n] -> { [i] : 0 <= i < n }")
    acc = Access("y", (prim.Variable("i"),))

    assert ops_commute(prim.Sum, lt.Add)
    assert ops_commute(prim.Sum((x, y)), "+=")
    assert not ops_commute(prim.Sum((x, y)), prim.Product((x, y)))
    assert not ops_commute(prim.Max((x, y)), prim.Min((x, y)))
    assert not ops_commute(Difference((x, y)), prim.Sum((x, y)))
    assert not ops_commute(prim.Quotient(x, y), prim.Quotient(x, y))
    assert commutativity_family(prim.Call(prim.Variable("atomic_max"), (x, y))) == "max"
    assert ops_commute(
        prim.Call(prim.Variable("atomic_max"), (x, y)),
        "atomic_max",
    )
    assert not ops_commute(
        prim.Call(prim.Variable("atomic_add"), (x, y)),
        prim.Call(prim.Variable("atomic_max"), (x, y)),
    )

    # Reductions
    r_sum1 = Reduction("sum", ("i",), dom, x, "approx")
    r_sum2 = Reduction("sum", ("j",), dom, y, "reassoc")
    r_max = Reduction("max", ("i",), dom, x, "exact")
    r_argmin = Reduction("argmin", ("i",), dom, x, "exact")
    assert ops_commute(r_sum1, r_sum2)
    assert not ops_commute(r_sum1, r_max)
    assert not ops_commute(r_argmin, r_argmin)

    # Statements
    sub = prim.Subscript(prim.Variable("y"), prim.Variable("i"))
    s_add1 = Stmt(
        "s0", ("i",), dom, acc, prim.Sum((sub, x)), "accumulate", None, "",
        exactness="approx",
    )
    s_add2 = Stmt(
        "s1", ("i",), dom, acc, prim.Sum((sub, y)), "accumulate", None, "",
        exactness="reassoc",
    )
    s_max1 = Stmt(
        "s2", ("i",), dom, acc, lt.Extremum("max", (sub, x)), "accumulate", None, "",
        exactness="exact",
    )
    s_max2 = Stmt(
        "s3", ("i",), dom, acc, prim.Max((sub, y)), "accumulate", None, "",
        exactness="exact",
    )
    s_assign = Stmt("s4", ("i",), dom, acc, x, "assign", None, "")
    s_exact_sum = Stmt(
        "s5", ("i",), dom, acc, prim.Sum((sub, x)), "accumulate", None, "",
        exactness="exact",
    )

    assert ops_commute(s_add1, s_add2)
    assert ops_commute(s_max1, s_max2)
    assert not ops_commute(s_add1, s_max1)
    assert not ops_commute(s_assign, s_assign)
    assert not ops_commute(s_assign, s_add1)
    # Conservative on exact FP sum without integer proof
    assert not ops_commute(s_exact_sum, s_exact_sum)


# }}}


# {{{ ExprVisitor, ExprRewriter, ExprFolder, TermVisitor, TermRewriter tests


def test_expr_visitor_single_dispatch_and_mro() -> None:
    seen: list[tuple[str, str]] = []

    class _Tracker(ExprVisitor):
        def visit_Sum(self, node: prim.Sum) -> None:
            seen.append(("Sum", type(node).__name__))
            self.generic_visit(node)

        def visit_Variable(self, node: prim.Variable) -> None:
            seen.append(("Var", node.name))

    x, y = lt.Var("x"), lt.Var("y")
    expr = Difference((lt.Add((x, 1)), y))
    _Tracker().visit(expr)
    # Difference -> Add -> Sum MRO dispatch, and Add -> Sum MRO dispatch
    assert seen == [("Sum", "Difference"), ("Sum", "Add"), ("Var", "x"), ("Var", "y")]


def test_expr_rewriter_structural_sharing_all_node_types() -> None:
    dom = isl.Set("[n] -> { [i] : 0 <= i < n }")
    x, y = lt.Var("x"), lt.Var("y")
    c = lt.Comparison(x, "<", y)
    nodes = [
        x,
        42,
        lt.Add((x, y)),
        Difference((x, y)),
        lt.Product((2, x)),
        ExplicitProduct((-1, x)),
        lt.Quotient(x, y),
        lt.FloorDiv(x, 4),
        lt.Remainder(x, 4),
        lt.Power(x, 2),
        c,
        lt.LogicalAnd((c, lt.Comparison(y, "<", 10))),
        lt.LogicalOr((c, lt.Comparison(y, "<", 10))),
        lt.LogicalNot(c),
        prim.BitwiseAnd((prim.Variable("x"), prim.Variable("y"))),
        prim.BitwiseOr((prim.Variable("x"), prim.Variable("y"))),
        lt.BitwiseXor((x, y)),
        prim.BitwiseNot(prim.Variable("x")),
        lt.LeftShift(x, 1),
        lt.RightShift(x, 1),
        prim.Min((prim.Variable("x"), prim.Variable("y"))),
        prim.Max((prim.Variable("x"), prim.Variable("y"))),
        lt.Extremum("max", (x, y)),
        lt.Abs(x),
        lt.Elementary("sin", x),
        prim.If(c, x, y),
        FiberSelector.at(x, y),
        lt.Subscript(lt.Var("A"), (x, y)),
        lt.Subscript(lt.Var("A"), x),
        lt.Call(lt.Var("sin"), (x,)),
        prim.CommonSubexpression(prim.Variable("x"), "t"),
        prim.Lookup(prim.Variable("s"), "f"),
        prim.Slice((prim.Variable("x"), prim.Variable("y"), None)),
        Access("A", (x, y)),
        Reduction("sum", ("i",), dom, lt.Add((x, y)), "approx", clause=c),
    ]
    id_rewriter = ExprRewriter()
    for node in nodes:
        assert id_rewriter.visit(node) is node, (
            f"Lost structural sharing on {type(node)}"
        )


def test_expr_rewriter_partial_rewrite_preserves_untouched_subtrees() -> None:
    x, y, z = lt.Var("x"), lt.Var("y"), lt.Var("z")
    left = lt.Product((2, x))
    right = lt.Product((3, y))
    tree = lt.Add((left, right))

    rewritten = substitute_expr(tree, {"x": z})
    assert rewritten is not tree
    assert rewritten.children[0] is not left
    # Untouched right branch is shared by exact object identity!
    assert rewritten.children[1] is right
    assert lt.structurally_equal(rewritten.children[0], lt.Product((2, z)))

    # No-op substitution preserves root object identity!
    assert substitute_expr(tree, {"missing": z}) is tree
    assert substitute_expr(tree, {}) is tree


def test_expr_folder_size_and_constant_folding() -> None:
    x = prim.Variable("x")
    expr = prim.Sum((prim.Product((2, 3)), prim.Product((x, 4))))

    size_folder = ExprFolder(
        leaf=lambda _n: 1,
        combine=lambda _n, kids: 1 + sum(kids),
    )
    # Root Sum (1) + Product(2,3) (3) + Product(x,4) (3) = 7
    assert size_folder.fold(expr) == 7

    class _ConstEval(ExprFolder):
        def visit_Sum(self, node: prim.Sum) -> object:
            vals = [self.fold(c) for c in node.children]
            if all(isinstance(v, int | float) for v in vals):
                return sum(vals)
            return prim.Sum(tuple(vals))

        def visit_Product(self, node: prim.Product) -> object:
            vals = [self.fold(c) for c in node.children]
            if all(isinstance(v, int | float) for v in vals):
                out = 1
                for v in vals:
                    out *= v
                return out
            return prim.Product(tuple(vals))

    folded = _ConstEval().fold(expr)
    assert folded == prim.Sum((6, prim.Product((x, 4))))


def test_term_visitor_and_term_rewriter_on_traced_kernel() -> None:
    (n,) = dims("n")

    @kernel
    def saxpy_plus(
        a: Real,
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ):
        for i in Fin[n]:
            out[i] = a * x[i] + y[i]

    term = saxpy_plus.term

    # TermVisitor walks statements, accesses, expressions
    visited_stmts: list[str] = []
    visited_accesses: list[str] = []

    class _SummaryVisitor(TermVisitor):
        def visit_Stmt(self, node: Stmt) -> None:
            visited_stmts.append(node.id)
            super().visit_Stmt(node)

        def visit_Access(self, node: Access) -> None:
            visited_accesses.append(node.array)
            super().visit_Access(node)

    _SummaryVisitor().visit(term)
    assert visited_stmts == [s.id for s in term.stmts]
    assert "out" in visited_accesses

    # TermRewriter identity preserves exact Term identity
    assert TermRewriter().visit(term) is term

    # TermRewriter rewriting one variable updates only touched parts
    class _RenameScalar(TermRewriter):
        def visit_Variable(self, node: prim.Variable) -> prim.Variable:
            if node.name == "a":
                return type(node)("alpha")
            return node

    rewritten = _RenameScalar().visit(term)
    assert rewritten is not term
    assert "alpha" in expr_vars(rewritten.stmts[0].expr)
    assert "a" not in expr_vars(rewritten.stmts[0].expr)

    # Disambiguate prim.Call (visit_Call) vs term.Call (visit_KernelCall)
    dom = isl.Set("[n] -> { [i] : 0 <= i < n }")
    kcall = KernelCall(
        callee="helper",
        definition="helper",
        label="c0",
        where="",
        inames=("i",),
        domain=dom,
        arguments=(
            Argument(
                "v",
                "scalar",
                "v",
                value=prim.Call(prim.Variable("sin"), (prim.Variable("a"),)),
            ),
        ),
    )
    events: list[str] = []

    class _CallDisambig(TermVisitor):
        def visit_KernelCall(self, node: KernelCall) -> None:
            events.append(f"kernel:{node.callee}")
            super().visit_KernelCall(node)

        def visit_Call(self, node: prim.Call) -> None:
            events.append(f"expr:{node.function.name}")
            self.generic_visit(node)

    _CallDisambig().visit(kcall)
    assert events == ["kernel:helper", "expr:sin"]


def test_walk_expr_and_expr_vars() -> None:
    x, y = lt.Var("x"), lt.Var("y")
    expr = lt.Add((lt.Call(lt.Var("sin"), (x,)), Access("A", (y,))))
    nodes = list(walk_expr(expr))
    assert any(n is expr for n in nodes)
    assert any(n is x for n in nodes)
    assert any(n is y for n in nodes)
    assert expr_vars(expr, include_call_targets=True) == frozenset(
        {"sin", "x", "A", "y"}
    )
    assert expr_vars(expr, include_call_targets=False) == frozenset({"x", "A", "y"})


# }}}


# {{{ Dogfooded modules tests (layout.py, validate.py, subgroup.py)


def test_dogfooded_layout_map_term_expr_and_structural_sharing() -> None:
    dom = isl.Set("[n] -> { [k] : 0 <= k < n }")
    r, k = prim.Variable("r"), prim.Variable("k")
    a_rk = prim.Subscript(prim.Variable("A"), (r, k))
    b_k = prim.Subscript(prim.Variable("B"), k)
    expr = prim.If(
        prim.Comparison(r, ">=", 0),
        Reduction("sum", ("k",), dom, prim.Product((a_rk, b_k)), "approx"),
        0,
    )

    remapped = _rewrite_subscript_for_layout(
        expr,
        "A",
        lambda idx: prim.Subscript(
            prim.Variable("A"),
            (prim.FloorDiv(idx[0], 4), prim.Remainder(idx[0], 4), idx[1]),
        ),
    )
    assert remapped is not expr
    assert isinstance(remapped, prim.If)
    assert isinstance(remapped.then, Reduction)
    prod = remapped.then.body
    assert isinstance(prod, prim.Product)
    # A[r, k] rewritten to 3D packed subscript; B[k] preserved unchanged
    assert prod.children[0].index == (prim.FloorDiv(r, 4), prim.Remainder(r, 4), k)
    assert prod.children[1] is b_k

    # Structural sharing when no subscript matches target array name
    unchanged = _map_term_expr(
        expr,
        lambda m, node: node,
    )
    assert unchanged is expr


def test_dogfooded_validate_helpers() -> None:
    x, i = prim.Variable("x"), prim.Variable("i")
    expr = prim.Sum((prim.Call(prim.Variable("sin"), (x,)), Access("A", (i,))))
    assert list(_variables(expr)) == ["x", "A", "i"]
    assert _integral(prim.Sum((i, 1)), {}, {})
    assert not _integral(prim.Quotient(i, 2), {}, {})
    assert not _integral(1.5, {}, {})
    assert _integral(prim.If(prim.Comparison(i, ">", 0), i, 0), {}, {})
    assert not _integral(prim.If(prim.Comparison(i, ">", 0), i, 0.5), {}, {})

    (n,) = dims("n")

    @kernel
    def add_one(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for j in Fin[n]:
            y[j] = x[j] + 1.0

    validate(add_one.term)


def test_dogfooded_subgroup_uses_subgroup() -> None:
    @kernel
    def with_ballot(flags: Arr[Fin[32], np.int32], out: Arr[Fin[32], np.uint32]):
        for lane in Fin.loop(32):
            out[lane] = subgroup_ballot(flags[lane] != 0) + subgroup_lane_id()

    @kernel
    def plain_copy(x: Arr[Fin[32], np.int32], y: Arr[Fin[32], np.int32]):
        for lane in Fin.loop(32):
            y[lane] = x[lane]

    assert uses_subgroup(with_ballot.term) is True
    assert uses_subgroup(plain_copy.term) is False


# }}}
