"""Rules every term keeps (:mod:`loopty.ir.validate`), each broken once."""

from __future__ import annotations

from dataclasses import replace

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
import pytest
from lanky.terms import Var

import hand_terms
from loopty import Arr, Fin, Schedule, kernel, let, program, reduce_sum, scratch, table
from loopty.derive import derive
from loopty.ir.interpret import interpret
from loopty.ir.term import Access, ArrType, ScopedTemp, sequenced
from loopty.ir.trace import TraceError
from loopty.ir.validate import RULES, IllFormed, validate

V = prim.Variable
STEPS = table([1.0, 2.0, 4.0])


@kernel
def rows(
    a: Arr[Fin[n], Fin[m], np.float64],  # noqa: F821
    x: Arr[Fin[m], np.float64],  # noqa: F821
    y: Arr[Fin[n], np.float64],  # noqa: F821
):
    """A scratch array inside a loop, two loops over it, a sum and a table."""
    for i in a.dom:
        t = scratch(x.dom.size, np.float64)
        for j in a.dom[i]:
            t[j] = a[i, j] * x[j]
        y[i] = STEPS[1] * reduce_sum(t[k] for k in x.dom)


def term():
    return rows.trace()


def with_stmt(base, position, **changes):
    """``base`` with one statement changed."""
    stmts = list(base.stmts)
    stmts[position] = replace(stmts[position], **changes)
    return replace(base, stmts=tuple(stmts))


def broken_terms():
    """Each rule, a term that breaks it, and what the refusal says."""
    base = term()
    _zeros, fill, add = base.stmts
    loop = fill.domain
    made = base.temporaries[0][0]
    sized = ArrType((V("m"),), np.float64, (False,))
    alone = isl.Set("[n, w] -> { [i] : 0 <= i < n and i < w }")
    return [
        ("names", replace(base, sizes=(*base.sizes, "not a name")), "no.*identifier"),
        ("names", replace(base, sizes=(*base.sizes, "x")), "x is a parameter and a"),
        (
            "names",
            with_stmt(
                base, 1, inames=("i", "x"),
                domain=loop.set_dim_name(isl.dim_type.set, 1, "x"),
            ),
            "the loop variable x is a parameter too",
        ),
        ("ids", with_stmt(base, 2, id=fill.id), "two statements have the id"),
        ("ids", with_stmt(base, 2, id=""), "has no id"),
        ("order", with_stmt(base, 1, order=(0, 0, 0, 1)), "has 4 numbers, not 3"),
        ("order", with_stmt(base, 1, order=(0, 0)), "has 2 numbers, not 3"),
        ("order", with_stmt(base, 2, order=(0, 1)), "puts a statement at .0, 1."),
        (
            "order",
            replace(base, stmts=(fill, replace(fill, id="again"), add)),
            "puts a statement at .0, 1, 0.",
        ),
        ("loops", with_stmt(base, 2, expr=V("j")), "j is used where nothing binds"),
        ("loops", with_stmt(base, 2, guard=V("nobody")), "nobody is used where"),
        (
            "loops",
            with_stmt(base, 2, expr=replace(fill_sum(add), inames=("i",))),
            "a sum binds i, which is bound around it",
        ),
        ("domain", with_stmt(base, 2, domain=loop), r"has the loops \(i, j\)"),
        ("domain", with_stmt(base, 2, domain=alone), "depends on w"),
        ("arrays", with_stmt(base, 2, assignee=Access("z", (V("i"),))), "z is no par"),
        ("arrays", replace(base, temporaries=()), "nothing declares it"),
        (
            "arrays",
            replace(base, scoped_temporaries=(ScopedTemp(made, sized, ("i_b",)),)),
            "scoped to the loop i_b, and no statement",
        ),
        (
            "arrays",
            replace(base, scoped_temporaries=(ScopedTemp(made, sized, ("i", "j")),)),
            f"{made} is made inside the loop j",
        ),
        (
            "arrays",
            with_stmt(base, 2, assignee=Access(base.tables[0][0], (V("i"),))),
            "writes the table",
        ),
        ("written", replace(base, stmts=(add,)), f"reads {made}, which no"),
        (
            "subscripts",
            with_stmt(base, 2, assignee=Access("y", (V("i"), 0))),
            "y has 1 axes and is subscripted by 2",
        ),
        (
            "subscripts",
            with_stmt(base, 2, assignee=Access("y", (0.5 * V("i"),))),
            "of y is no integer",
        ),
        (
            "subscripts",
            with_stmt(
                base, 2, assignee=Access("y", (prim.Subscript(V("x"), (V("i"),)),))
            ),
            "of y is no integer",
        ),
    ]


def fill_sum(stmt):
    """The sum in ``y[i] = STEPS[1] * reduce_sum(...)``."""
    from loopty.ir.trace import reductions_in

    (found,) = reductions_in(stmt.expr)
    return found


def test_a_traced_kernel_is_well_formed():
    assert validate(term()) is None


def test_every_rule_has_a_term_that_breaks_it():
    for rule, broken, said in broken_terms():
        with pytest.raises(IllFormed, match=said) as refused:
            validate(broken)
        assert refused.value.rule == rule
        assert refused.value.kernel == "rows"
        assert RULES[rule] in str(refused.value)
    assert {rule for rule, _, _ in broken_terms()} == set(RULES)


def test_a_refusal_names_the_statement_and_where_it_is():
    broken = with_stmt(term(), 1, order=(0, 0, 0, 1))
    with pytest.raises(IllFormed, match=r"in statement S1 \(t\[j\] = .*test_validate"):
        validate(broken)


def test_an_update_alone_does_not_write_its_array_first():
    base = term()
    made = base.temporaries[0][0]
    cell = prim.Subscript(V(made), (V("j"),))
    fill = replace(base.stmts[1], kind="accumulate", expr=prim.Sum((cell, 1.0)))
    with pytest.raises(IllFormed, match="which no statement before it writes"):
        validate(replace(base, stmts=(fill, base.stmts[2])))


def test_a_value_kept_from_the_iteration_before_is_written_first():
    @kernel
    def carried(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):  # noqa: F821
        last: Arr[Fin[1], np.float64]
        for i in x.dom:
            y[i] = last[0] if i > 0 else 0.0  # noqa: F821
            last[0] = x[i]  # noqa: F821

    validate(carried.trace())


def test_a_kernel_that_never_writes_what_it_reads_is_traced_and_refuted():
    # The author's mistake keeps its place in the ledger, with the cell.
    @kernel
    def stale(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):  # noqa: F821
        t: Arr[Fin[1], np.float64]
        for i in x.dom:
            y[i] = t[0] + x[i]  # noqa: F821

    traced = stale.trace()
    validate(traced, written=False)
    with pytest.raises(IllFormed, match="which no statement before it writes"):
        validate(traced)


def test_the_hand_written_terms_are_well_formed():
    made = [
        fixture()
        for name, fixture in vars(hand_terms).items()
        if name.endswith("_term") and callable(fixture)
    ]
    assert len(made) > 5
    for each in made:
        validate(each)


def test_a_step_that_leaves_a_term_ill_formed_is_refused():
    schedule = Schedule(rows)
    broken = with_stmt(schedule.term, 1, order=(0, 0, 0, 1))
    with pytest.raises(IllFormed, match="its order"):
        schedule._from_term(broken, "a step", ("step", (), {}))


def test_a_program_is_checked():
    @program
    def twice(a, x, y):
        z = Arr.zeros_like(y)
        rows(a, x, z)
        rows(a, x, y)

    validate(twice.trace())


def test_numbers_past_the_depth_of_a_statement_become_places():
    # A nest written as (block, zeros, position): a start, a loop, an output.
    base = term()
    _zeros, fill, add = base.stmts
    start = replace(add, id="start", order=(3, 0, 0, 0, 0))
    step = replace(fill, id="step", order=(3, 0, 0, 0, 1))
    last = replace(add, id="last", order=(3, 0, 0, 0, 2))
    found = sequenced((start, step, last))
    assert [stmt.order for stmt in found] == [(0, 0), (0, 1, 0), (0, 2)]
    assert sequenced(base.stmts) == base.stmts


def test_a_kernel_first_traced_inside_a_sum_keeps_its_own_loops():
    @kernel
    def fill(u: Arr[Fin[n], np.float64], v: Arr[Fin[n], np.float64]):  # noqa: F821
        for k in u.dom:
            v[k] = 2.0 * u[k]

    @kernel
    def inside(
        a: Arr[Fin[m], Fin[n], np.float64],  # noqa: F821
        b: Arr[Fin[m], Fin[n], np.float64],  # noqa: F821
        y: Arr[Fin[m], np.float64],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = reduce_sum(fill(a[j], b[j]) for j in a.dom)

    with pytest.raises(TraceError, match="writes an array inside a sum"):
        inside.trace()
    # The loop over u.dom was taken for a binder of the caller's sum, and kept.
    assert fill.term.stmts[0].inames == ("k",)


@pytest.mark.parametrize("layout", ["leading", "trailing"])
def test_batch_keeps_the_order_inside_a_loop(layout):
    @kernel
    def shifted(
        x: Arr[Fin[n], np.float64],  # noqa: F821
        y: Arr[Fin[n], np.float64],  # noqa: F821
        z: Arr[Fin[n], np.float64],  # noqa: F821
    ):
        for i in x.dom:
            z[i] = y[i - 1] if i > 0 else 0.0
            y[i] = x[i]

    x = np.arange(1.0, 9.0).reshape(2, 4)
    want = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 5.0, 6.0, 7.0]])
    if layout == "trailing":
        x, want = x.T.copy(), want.T
    lifted = shifted.batch("b", 2, layout=layout).term
    validate(lifted)
    args = {"x": x, "y": np.zeros_like(x), "z": np.zeros_like(x)}
    interpret(lifted, args)
    np.testing.assert_array_equal(args["z"], want)


def test_a_let_inside_a_sum_may_use_what_the_sum_binds():
    @kernel
    def squares(a: Arr[Fin[n], Fin[m], np.float64], y: Arr[Fin[n], np.float64]):  # noqa: F821
        for i in y.dom:
            y[i] = reduce_sum(let(a[i, j] * a[i, j]) for j in a.dom[i])

    @kernel
    def shared(a: Arr[Fin[n], Fin[m], np.float64], y: Arr[Fin[n], np.float64]):  # noqa: F821
        for i in y.dom:
            total = let(reduce_sum(a[i, j] for j in a.dom[i]))
            y[i] = total * total

    for kern in (squares, shared):
        assert kern.trace().stmts[-1].lets
        validate(kern.trace())


def test_a_derived_recurrence_stays_in_one_loop():
    # The derivation writes (nest, position) for the statements of its scan.
    @kernel
    def variance(x: Arr[Fin[n], Fin[m], np.float64], var: Arr[Fin[n], np.float64]):  # noqa: F821
        for i in var.dom:
            var[i] = reduce_sum(x[i, k] * x[i, k] for k in x.dom[i])

    derived = derive(variance).stabilize("var", method="welford").kernel.term
    validate(derived)
    x = np.random.default_rng(0).normal(size=(3, 8))
    args = {"x": x, "var": np.zeros(3)}
    interpret(derived, args)
    np.testing.assert_allclose(args["var"], x.var(axis=1), rtol=1e-13)


def test_a_size_that_stands_only_in_a_bound_is_declared():
    D = Var("D")

    @kernel
    def fill(y: Arr[Fin[n], np.float64]):  # noqa: F821
        for i in Fin[D]:
            y[i] = reduce_sum(1.0 for _ in Fin[D])

    assert fill.trace().sizes == ("D", "n")
    args = {"y": np.zeros(3), "D": 2}
    interpret(fill.trace(), args)
    np.testing.assert_array_equal(args["y"], [2.0, 2.0, 0.0])
