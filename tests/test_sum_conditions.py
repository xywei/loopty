"""A sum's term carries conditions, written as plain Python.

A generator's ``if`` clause that reads data, ``reduce_sum(u[e, n] * w[n] for
n in u.dom[e] if active[e, n])``, masks the sum's term: the part isl states
narrows the sum's domain, and the rest stays in the term, which adds ``t if
c else 0`` and so adds the same bits as skipping the point. A branch inside
the term itself, ``1.0 if abs(x - nodes[j]) < tol else 0.0``, ``min(a, b)``
or an ``if`` in a helper the term calls, is followed both ways as any branch
of the body is, where lanky tells the generator's ``if`` clause from the
term's questions (``lanky.terms.asked_by_if_clause``), and the runs are
joined into one sum whose term chooses. Every kernel that runs is run
natively, interpreted and compiled, which have to agree.
"""

from __future__ import annotations

import re

import lanky.prelude
import lanky.terms
import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Bool, Int, Nat, Real
from lanky.terms import evaluate_annotations

import loopty.math
from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.compiled import SlowCall
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.backends.lower import lower_generic
from loopty.ir.interpret import interpret
from loopty.ir.trace import (
    MAX_RUNS,
    Masked,
    Select,
    TraceError,
    _nodes,
    reductions_in,
    trace,
)
from loopty.verify.decided import Outcome
from loopty.verify.typing import decided_facts

pytest.importorskip("loopy")

#: Stage two, a branch inside a sum's term, needs lanky to say which truth
#: value a generator asks for is its ``if`` clause.
needs_if_clause = pytest.mark.skipif(
    not hasattr(lanky.terms, "asked_by_if_clause"),
    reason=(
        "the installed lanky has no lanky.terms.asked_by_if_clause, which "
        "tells a generator's if clause from a branch in its term"
    ),
)


def term_of(fn):
    """Trace a plain function the way ``@kernel`` would."""
    return trace(fn, evaluate_annotations(fn))


def three_runs(caller, make, output):
    """``output`` after the native, interpreted and compiled C runs of ``caller``.

    ``make`` builds fresh arguments for each run, so that a ragged array is
    built as the caller builds it.
    """
    runs = []
    for run in (
        lambda args: caller(**args),
        lambda args: interpret(caller.term, args),
        lambda args: LoopyExecutor().run(caller, **args),
    ):
        args = make()
        run(args)
        runs.append(np.array(args[output].numpy()))
    return runs


def agrees(caller, make, output, expected, exact=False):
    """The three runs agree with each other and with ``expected``.

    ``exact`` asks for the same bits, signed zeros included.
    """
    native, interpreted, compiled = three_runs(caller, make, output)
    if exact:
        np.testing.assert_array_equal(native, expected)
        np.testing.assert_array_equal(interpreted, native)
        np.testing.assert_array_equal(compiled, native)
        assert (np.signbit(compiled) == np.signbit(native)).all()
    else:
        np.testing.assert_allclose(native, expected)
        np.testing.assert_allclose(interpreted, native)
        np.testing.assert_allclose(compiled, native)


def dense(**arrays):
    """A factory of dense arguments, a fresh copy for each run."""
    return lambda: {name: Arr.from_numpy(np.array(v)) for name, v in arrays.items()}


def opencl_executor():
    """The OpenCL executor, or a skip where there is no double-precision device."""
    cl = pytest.importorskip("pyopencl")
    try:
        context = cl.create_some_context(interactive=False)
    except (cl.Error, RuntimeError) as exc:
        pytest.skip(f"no OpenCL device: {exc}")
    if "cl_khr_fp64" not in context.devices[0].extensions.split():
        pytest.skip("device has no double precision")
    return LoopyExecutor(target="opencl")


def on_opencl(caller, arrays, output):
    """``output`` of ``caller`` run on an OpenCL device."""
    executor = opencl_executor()
    result = executor.run(Schedule(caller, target="opencl"), **arrays)
    return np.asarray(result[output])


RNG = np.random.default_rng(7)


# {{{ stage one: a condition on data in the generator's if clause


@kernel
def positive_rows(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in a.dom[i] if x[j] > 0.0)


def test_a_condition_on_data_masks_the_term_of_a_dense_sum() -> None:
    (stmt,) = positive_rows.term.stmts
    assert stmt.guard is None
    (reduction,) = reductions_in(stmt.expr)
    assert isinstance(reduction.body, Masked)
    assert reduction.unnarrowed == (("x[j] > 0.0", "reads an array or is not affine"),)
    # The zero is of the term's type, so the sum accumulates in it.
    assert reduction.body.else_ == 0.0
    assert type(reduction.body.else_) is np.float64
    assert reduction.exactness == "approx"
    a = RNG.standard_normal((4, 6))
    x = RNG.standard_normal(6)
    agrees(
        positive_rows,
        dense(a=a, x=x, y=np.zeros(4)),
        "y",
        (a * (x > 0.0)).sum(axis=1),
    )


def test_a_masked_sum_passes_the_differential_test() -> None:
    a = RNG.standard_normal((3, 5))
    x = np.array([1.0, -1.0, 0.0, 2.0, -3.0])
    fact = LoopyExecutor().differential(
        positive_rows, Schedule(positive_rows), {"a": a, "x": x, "y": np.zeros(3)}
    )
    assert fact.status is Status.TESTED, fact.provenance


@kernel
def kept(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    keep: Arr[Fin[n], Fin[cnt], Bool],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r] if keep[r, j])


def test_a_truth_value_read_in_the_clause_of_a_ragged_sum_masks_its_term() -> None:
    # The truth of a number in a generator's clause was answered by its
    # shape, True, and the sum added every point of the row.
    (stmt,) = kept.term.stmts
    (reduction,) = reductions_in(stmt.expr)
    assert isinstance(reduction.body, Masked)
    assert [conjunct for conjunct, _why in reduction.unnarrowed] == ["keep[r, j] != 0"]
    counts = [0, 3, 0, 1, 2]
    values = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    keep = [True, False, True, False, True, True]

    def make():
        return {
            "cnt": Arr.from_numpy(np.array(counts, dtype=np.int64)),
            "val": Arr.ragged(counts, values=values),
            "keep": Arr.ragged(counts, values=keep, dtype=np.bool_),
            "y": Arr.zeros(len(counts)),
        }

    agrees(kept, make, "y", [0.0, 5.0, 0.0, 0.0, 48.0], exact=True)


@kernel
def nested(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    c: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[1], Real],  # noqa: F821
):
    y[0] = reduce_sum(
        reduce_sum(a[j, k] for k in a.dom[j] if b[k] > 0.0)
        for j in a.dom
        if c[j] < 0.5
    )


def test_nested_sums_mask_their_terms_each_by_its_own_clause() -> None:
    (stmt,) = nested.term.stmts
    outer, inner = reductions_in(stmt.expr)
    assert isinstance(outer.body, Masked) and isinstance(inner.body, Masked)
    assert outer.body.then is inner
    a = RNG.standard_normal((5, 4))
    b = RNG.standard_normal(4)
    c = RNG.random(5)
    want = ((a * (b > 0.0)).sum(axis=1) * (c < 0.5)).sum()
    agrees(nested, dense(a=a, b=b, c=c, y=np.zeros(1)), "y", [want])


@kernel
def counted(
    k: Arr[Fin[n], Int],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[1], Int],  # noqa: F821
):
    y[0] = reduce_sum(k[j] for j in k.dom if x[j] > 0.0)


def test_an_integer_sum_is_masked_by_an_integer_zero_and_stays_exact() -> None:
    (reduction,) = reductions_in(counted.term.stmts[0].expr)
    assert type(reduction.body.else_) is np.int64
    assert reduction.exactness == "exact"
    k = np.array([3, -7, 11, 2**40, 5], dtype=np.int64)
    x = np.array([1.0, -1.0, 0.5, 2.0, -0.0])
    agrees(counted, dense(k=k, x=x, y=np.zeros(1, dtype=np.int64)), "y", [14 + 2**40])


@kernel
def masked_exactly(
    a: Arr[Fin[n], Fin[m], Real.exact],  # noqa: F821
    x: Arr[Fin[m], Real.exact],  # noqa: F821
    y: Arr[Fin[n], Real.exact],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in a.dom[i] if x[j] > 0.0)


def test_a_masked_sum_adds_the_same_bits_as_skipping_the_points() -> None:
    # A sequential sum from +0.0 adds +0.0 where the point is skipped, which
    # changes no value: -0.0 is the only one it would, and the accumulator
    # never is -0.0. A row of negative zeros sums to +0.0 either way.
    (reduction,) = reductions_in(masked_exactly.term.stmts[0].expr)
    assert reduction.exactness == "exact"
    a = np.array(
        [
            [0.1, 0.2, 0.3, 1e16, -1e16],
            [-0.0, -0.0, -0.0, -0.0, -0.0],
            [1.0, 1e-17, 1e-17, 1e-17, 1e-17],
        ]
    )
    x = np.array([1.0, -1.0, 1.0, 1.0, 1.0])
    want = np.zeros(3)
    for i in range(3):
        for j in range(5):
            if x[j] > 0.0:
                want[i] = want[i] + a[i, j]
    agrees(
        masked_exactly, dense(a=a, x=x, y=np.zeros(3)), "y", want, exact=True
    )


@kernel
def neighbours(
    nbr: Arr[Fin[ne], Fin[q], Int],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[ne], Real],  # noqa: F821
):
    for e in y.dom:
        y[e] = reduce_sum(x[nbr[e, k]] for k in nbr.dom[e] if nbr[e, k] >= 0)


NBR = np.array([[0, 2, -1], [-1, -1, -1], [1, -1, 3], [3, 3, 0]], dtype=np.int64)
X = np.array([1.0, 10.0, 100.0, 1000.0])


def test_an_index_valid_only_under_the_condition_is_never_read() -> None:
    # -1 marks a missing neighbour, and x[-1] is no cell of x. The term is
    # evaluated only where nbr[e, k] >= 0 natively, interpreted and compiled.
    make = dense(nbr=NBR, x=X, y=np.zeros(4))
    with pytest.raises(IndexError):
        make()["x"][-1]
    agrees(neighbours, make, "y", [101.0, 0.0, 1010.0, 2001.0], exact=True)


def test_the_interpreter_evaluates_the_term_only_where_the_condition_holds() -> None:
    # A numpy where of the two sides would read x[-1] at the masked points.
    args = dense(nbr=NBR, x=X, y=np.zeros(4))()
    interpret(neighbours.term, args)
    np.testing.assert_array_equal(args["y"].numpy(), [101.0, 0.0, 1010.0, 2001.0])


def test_a_read_in_a_masked_term_says_the_domain_is_wider_than_its_reads() -> None:
    # The statement-level rule for a guard isl cannot state: a fact over the
    # sum's domain is about the masked points too, and says which conjunct.
    from loopty.verify.typing import in_bounds_facts

    bounds = {
        fact.provenance.get("access"): fact
        for fact in in_bounds_facts(positive_rows.term, owner="positive_rows")
        if fact.kind == "in-bounds"
    }
    assert bounds["a[i, j]"].provenance["unnarrowed"] == [
        {"conjunct": "x[j] > 0.0", "why": "reads an array or is not affine"}
    ]
    # The condition's own read is made at every point of the domain.
    assert "unnarrowed" not in bounds["x[j]"].provenance


@kernel
def scaled(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    s: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(s[i] * 2.0 * a[i, j] for j in a.dom[i] if x[j] > 0.0)


@kernel
def scaled_everywhere(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    s: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(s[i] * 2.0 * a[i, j] for j in a.dom[i])


def test_an_operand_of_a_masked_term_is_not_hoisted_out_of_the_mask() -> None:
    # Unmasked, s[i] * 2.0 is computed once per row; masked, the term is
    # computed only where x[j] > 0.0, and the operand stays in it.
    assert "invariant_0 = s[i] * 2.0;" in emit_code(scaled_everywhere)
    assert "invariant_" not in emit_code(scaled)
    a = RNG.standard_normal((3, 4))
    s = RNG.standard_normal(3)
    x = np.array([1.0, -1.0, 1.0, 0.0])
    agrees(
        scaled,
        dense(a=a, s=s, x=x, y=np.zeros(3)),
        "y",
        (s[:, None] * 2.0 * a * (x > 0.0)).sum(axis=1),
    )


@kernel
def off_diagonal(
    a: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in a.dom[i] if (j < 3) & (j != i))


def test_the_part_isl_states_narrows_the_domain_and_the_rest_masks() -> None:
    import islpy as isl

    (reduction,) = reductions_in(off_diagonal.term.stmts[0].expr)
    assert reduction.domain.is_equal(
        isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and j < 3 }")
    )
    assert [conjunct for conjunct, _why in reduction.unnarrowed] == ["j != i"]
    a = RNG.standard_normal((5, 5))
    want = [sum(a[i, j] for j in range(3) if j != i) for i in range(5)]
    agrees(off_diagonal, dense(a=a, y=np.zeros(5)), "y", want)


def test_a_select_in_a_sum_does_not_fire_the_device_workaround(plain_opencl) -> None:
    # PoCL 7.0 and 7.1 lose an inner loop under a predicated instruction
    # with a reduction, and the executor builds such a kernel unoptimized.
    # A masked term is a select inside the sum, not a predicate.
    for caller in (positive_rows, kept, neighbours, nested):
        kernel_ = lower_generic(caller.term, "opencl").kernel
        assert not any(
            insn.predicates and insn.reduction_inames()
            for insn in kernel_.default_entrypoint.instructions
        )


def test_masked_sums_run_on_an_opencl_device() -> None:
    a = RNG.standard_normal((4, 6))
    x = RNG.standard_normal(6)
    got = on_opencl(positive_rows, {"a": a, "x": x, "y": np.zeros(4)}, "y")
    np.testing.assert_allclose(got, (a * (x > 0.0)).sum(axis=1))
    got = on_opencl(neighbours, {"nbr": NBR, "x": X, "y": np.zeros(4)}, "y")
    np.testing.assert_array_equal(got, [101.0, 0.0, 1010.0, 2001.0])
    counts = [0, 3, 0, 1, 2]
    got = on_opencl(
        kept,
        {
            "cnt": Arr.from_numpy(np.array(counts, dtype=np.int64)),
            "val": Arr.ragged(counts, values=[1.0, 2.0, 4.0, 8.0, 16.0, 32.0]),
            "keep": Arr.ragged(
                counts, values=[True, False, True, False, True, True], dtype=np.bool_
            ),
            "y": Arr.zeros(len(counts)),
        },
        "y",
    )
    np.testing.assert_array_equal(got, [0.0, 5.0, 0.0, 0.0, 48.0])


def test_without_lankys_question_a_branch_in_a_term_names_what_to_write(
    monkeypatch,
) -> None:
    monkeypatch.delattr(lanky.terms, "asked_by_if_clause", raising=False)

    def chosen(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):  # noqa: F821
        y[0] = reduce_sum(1.0 if x[j] > 0.0 else 0.0 for j in x.dom)

    with pytest.raises(TraceError) as caught:
        term_of(chosen)
    message = str(caught.value)
    assert "A sum's term does not branch on a value yet at test_sum_conditions.py:" in (
        message
    )
    assert "or put a condition on which points count in the generator's if" in message
    assert "reduce_sum(t for k in D if c)" in message

    # What it says to write traces, without lanky's question, and runs.
    @kernel
    def counted(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):  # noqa: F821
        y[0] = reduce_sum(1.0 for j in x.dom if x[j] > 0.0)

    x = np.array([0.5, -1.0, 2.0, 0.0, 3.0])
    agrees(counted, dense(x=x, y=np.zeros(1)), "y", [3.0])


@kernel
def outside_unit(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):  # noqa: F821
    y[0] = reduce_sum(x[j] for j in x.dom if (x[j] > 1.0) | (x[j] < -1.0))


def test_a_clause_written_with_the_connectives_named_masks_the_term() -> None:
    # The refusal of `or` in a clause, and of a branch the runs cannot join,
    # says to write `|`: this is that clause, and it runs with or without
    # lanky's question.
    (stmt,) = outside_unit.term.stmts
    (reduction,) = reductions_in(stmt.expr)
    assert isinstance(reduction.body, Masked)
    x = np.array([2.0, 0.5, -3.0, 1.0, -1.0, -0.25, 1.5])
    agrees(outside_unit, dense(x=x, y=np.zeros(1)), "y", [0.5])
    fact = LoopyExecutor().differential(
        outside_unit, Schedule(outside_unit), {"x": x, "y": np.zeros(1)}
    )
    assert fact.status is Status.TESTED, fact.provenance


# }}}


# {{{ stage two: a branch inside a sum's term


@kernel
def basis(
    x: Arr[Fin[n], Real],  # noqa: F821
    nodes: Arr[Fin[m], Real],  # noqa: F821
    weights: Arr[Fin[m], Real],  # noqa: F821
    tol: Real,
    hits: Arr[Fin[n], Real],  # noqa: F821
    rest: Arr[Fin[n], Real],  # noqa: F821
):
    """The two sums of a barycentric Lagrange basis at a point near a node."""
    for i in x.dom:
        hits[i] = reduce_sum(
            1.0 if abs(x[i] - nodes[j]) < tol else 0.0 for j in nodes.dom
        )
        rest[i] = reduce_sum(
            0.0 if abs(x[i] - nodes[k]) < tol else weights[k] / (x[i] - nodes[k])
            for k in nodes.dom
        )


@needs_if_clause
def test_a_conditional_in_two_sums_is_a_select_inside_each() -> None:
    hits_stmt, rest_stmt = basis.term.stmts
    for stmt, binder in ((hits_stmt, "j"), (rest_stmt, "k")):
        assert stmt.guard is None
        (reduction,) = reductions_in(stmt.expr)
        assert reduction.inames == (binder,)
        assert isinstance(reduction.body, Select)
        assert not isinstance(reduction.body, Masked)
    nodes = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    weights = np.array([1.0, -4.0, 6.0, -4.0, 1.0])
    x = np.array([0.25, 0.5 + 1e-15, -1.0, 0.75])
    near = np.abs(x[:, None] - nodes[None, :]) < 1e-12
    with np.errstate(divide="ignore"):
        terms = np.where(near, 0.0, weights / (x[:, None] - nodes[None, :]))
    make = dense(
        x=x, nodes=nodes, weights=weights, hits=np.zeros(4), rest=np.zeros(4)
    )

    def made():
        args = make()
        args["tol"] = 1e-12
        return args

    agrees(basis, made, "hits", near.sum(axis=1).astype(float))
    agrees(basis, made, "rest", terms.sum(axis=1))


@kernel
def inner_condition(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[1], Real],  # noqa: F821
):
    y[0] = reduce_sum(
        reduce_sum((a[j, k] if b[k] > 0.0 else 0.5 * a[j, k]) for k in a.dom[j])
        for j in a.dom
    )


@needs_if_clause
def test_a_condition_on_the_inner_binder_is_a_select_in_the_inner_sum() -> None:
    (stmt,) = inner_condition.term.stmts
    outer, inner = reductions_in(stmt.expr)
    assert outer.body is inner
    assert isinstance(inner.body, Select)
    a = RNG.standard_normal((3, 4))
    b = np.array([1.0, -1.0, 0.0, 2.0])
    want = (a * np.where(b > 0.0, 1.0, 0.5)).sum()
    agrees(inner_condition, dense(a=a, b=b, y=np.zeros(1)), "y", [want])


@kernel
def outer_condition(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    c: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[1], Real],  # noqa: F821
):
    y[0] = reduce_sum(
        reduce_sum((a[j, k] if c[j] > 0.0 else -a[j, k]) for k in a.dom[j])
        for j in a.dom
    )


@needs_if_clause
def test_a_condition_on_the_outer_binder_asked_in_the_inner_sum_runs() -> None:
    (stmt,) = outer_condition.term.stmts
    outer = reductions_in(stmt.expr)[0]
    assert outer.inames == ("j",)
    # The condition mentions j, so its select is inside the sum over j.
    assert not isinstance(stmt.expr, Select)
    assert any(isinstance(node, Select) for node in _nodes(outer.body))
    a = RNG.standard_normal((4, 3))
    c = np.array([1.0, -1.0, 0.0, 2.0])
    want = (a.sum(axis=1) * np.where(c > 0.0, 1.0, -1.0)).sum()
    agrees(outer_condition, dense(a=a, c=c, y=np.zeros(1)), "y", [want])


@kernel
def smaller(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(min(a[i, j], b[j]) for j in a.dom[i])


@needs_if_clause
def test_min_of_two_terms_in_a_sum_runs() -> None:
    a = RNG.standard_normal((3, 5))
    b = RNG.standard_normal(5)
    agrees(smaller, dense(a=a, b=b, y=np.zeros(3)), "y", np.minimum(a, b).sum(axis=1))


def clipped(v):
    """A helper of the kernel's with an if of its own."""
    if v > 1.0:
        return 1.0
    return v


@kernel
def clipped_rows(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(clipped(a[i, j]) for j in a.dom[i])


@needs_if_clause
def test_a_helper_with_an_if_called_from_a_term_runs() -> None:
    a = 2.0 * RNG.standard_normal((3, 4))
    agrees(clipped_rows, dense(a=a, y=np.zeros(3)), "y", np.minimum(a, 1.0).sum(axis=1))


@kernel
def shared(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    s: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(
            s[i] * 2.0 * a[i, j] if x[j] > 0.0 else s[i] * 2.0 * b[j]
            for j in a.dom[i]
        )


@needs_if_clause
def test_an_operand_both_sides_read_is_hoisted_and_the_rest_chosen() -> None:
    # The select chooses between the parts the two sides differ in, so the
    # operand both read is outside it, and computed once per row.
    code = emit_code(shared)
    assert "invariant_0 = s[i] * 2.0;" in code
    a = RNG.standard_normal((3, 4))
    b = RNG.standard_normal(4)
    s = RNG.standard_normal(3)
    x = np.array([1.0, -1.0, 1.0, 0.0])
    want = (s[:, None] * 2.0 * np.where(x > 0.0, a, b)).sum(axis=1)
    agrees(shared, dense(a=a, b=b, s=s, x=x, y=np.zeros(3)), "y", want)
    (reduction,) = reductions_in(shared.term.stmts[0].expr)
    assert reduction.exactness == "approx"


@needs_if_clause
def test_branches_in_sums_run_on_an_opencl_device() -> None:
    a = RNG.standard_normal((3, 5))
    b = RNG.standard_normal(5)
    got = on_opencl(smaller, {"a": a, "b": b, "y": np.zeros(3)}, "y")
    np.testing.assert_allclose(got, np.minimum(a, b).sum(axis=1))
    c = np.array([1.0, -1.0, 0.0])
    got = on_opencl(outer_condition, {"a": a, "c": c, "y": np.zeros(1)}, "y")
    np.testing.assert_allclose(
        got, [(a.sum(axis=1) * np.where(c > 0.0, 1.0, -1.0)).sum()]
    )
    got = on_opencl(inner_condition, {"a": a, "b": b, "y": np.zeros(1)}, "y")
    np.testing.assert_allclose(got, [(a * np.where(b > 0.0, 1.0, 0.5)).sum()])
    got = on_opencl(clipped_rows, {"a": 2.0 * a, "y": np.zeros(3)}, "y")
    np.testing.assert_allclose(got, np.minimum(2.0 * a, 1.0).sum(axis=1))
    nodes = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    weights = np.array([1.0, -4.0, 6.0, -4.0, 1.0])
    x = np.array([0.25, 0.5 + 1e-15, -1.0, 0.75])
    arrays = {
        "x": x, "nodes": nodes, "weights": weights, "tol": 1e-12,
        "hits": np.zeros(4), "rest": np.zeros(4),
    }
    executor = opencl_executor()
    result = executor.run(Schedule(basis, target="opencl"), **arrays)
    near = np.abs(x[:, None] - nodes[None, :]) < 1e-12
    with np.errstate(divide="ignore"):
        terms = np.where(near, 0.0, weights / (x[:, None] - nodes[None, :]))
    np.testing.assert_array_equal(result["hits"], near.sum(axis=1))
    np.testing.assert_allclose(result["rest"], terms.sum(axis=1))


@needs_if_clause
def test_too_many_conditions_in_a_term_name_the_sum_that_made_the_paths() -> None:
    def thresholds(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):  # noqa: F821
        y[0] = reduce_sum(
            (1.0 if x[j] > 0.0 else 0.0)
            + (1.0 if x[j] > 1.0 else 0.0)
            + (1.0 if x[j] > 2.0 else 0.0)
            + (1.0 if x[j] > 3.0 else 0.0)
            + (1.0 if x[j] > 4.0 else 0.0)
            + (1.0 if x[j] > 5.0 else 0.0)
            + (1.0 if x[j] > 6.0 else 0.0)
            + (1.0 if x[j] > 7.0 else 0.0)
            + (1.0 if x[j] > 8.0 else 0.0)
            for j in x.dom
        )

    with pytest.raises(TraceError) as caught:
        term_of(thresholds)
    message = str(caught.value)
    assert f"more than {MAX_RUNS} paths" in message
    assert "x[j] > 0.0 (inside the sum over j at test_sum_conditions.py:" in message
    assert "are asked inside a sum (the sum over j at" in message


@needs_if_clause
def test_an_or_in_the_clause_names_the_connective_to_write() -> None:
    # Python's `or` asks its left side for a truth value, and answering it
    # either way changes which points the sum adds, not its term.
    def either(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):  # noqa: F821
        y[0] = reduce_sum(x[j] for j in x.dom if x[j] > 1.0 or x[j] < -1.0)

    with pytest.raises(TraceError) as caught:
        term_of(either)
    message = str(caught.value)
    assert "rests on the condition 'x[j] > 1.0'" in message
    assert "asked inside the sum over j at test_sum_conditions.py:" in message
    assert "written with '&', '|' and '~' rather than 'and', 'or' and 'not'" in message


def test_where_inside_a_sum_is_a_select_in_its_term() -> None:
    where = loopty.math.where

    @kernel
    def counted_near(
        x: Arr[Fin[n], Real],  # noqa: F821
        nodes: Arr[Fin[m], Real],  # noqa: F821
        tol: Real,
        hits: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in x.dom:
            hits[i] = reduce_sum(
                where(abs(x[i] - nodes[j]) < tol, 1.0, 0.0) for j in nodes.dom
            )

    (reduction,) = reductions_in(counted_near.term.stmts[0].expr)
    assert isinstance(reduction.body, Select)
    nodes = np.array([0.0, 0.5, 1.0])
    x = np.array([0.5, 0.25])

    def made():
        args = dense(x=x, nodes=nodes, hits=np.zeros(2))()
        args["tol"] = 1e-12
        return args

    agrees(counted_near, made, "hits", [1.0, 0.0])


# }}}


def reads_past_the_end(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[1], Real],
):
    s: Arr[Fin[n], Real]  # noqa: F821
    for q in x.dom:
        s[q] = x[q]  # noqa: F821
    y[0] = reduce_sum(s[p] for p in x.dom if x[p + 1] > 0.0 and p < n - 1)  # noqa: F821


def bounded_first(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[1], Real],
):
    s: Arr[Fin[n], Real]  # noqa: F821
    for q in x.dom:
        s[q] = x[q]  # noqa: F821
    y[0] = reduce_sum(s[p] for p in x.dom if p < n - 1 and x[p + 1] > 0.0)  # noqa: F821


def bounded_on_both_sides(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[1], Real],
):
    s: Arr[Fin[n], Real]  # noqa: F821
    for q in x.dom:
        s[q] = x[q]  # noqa: F821
    # On one line, or lanky refuses the second pair of conditions.
    y[0] = reduce_sum(s[p] for p in x.dom if p > 0 and x[p - 1] > 0.0 and p < n - 1 and x[p + 1] > 0.0)  # noqa: E501, F821


def in_bounds(kern, text):
    (fact,) = [
        fact for fact in decided_facts(kern.term)
        if fact.kind == "in-bounds" and fact.statement.startswith(f"{text} is in")
    ]
    return fact


def test_a_condition_that_reads_before_a_later_one_bounds_the_sum() -> None:
    """Python asks ``x[p + 1] > 0.0`` first, and reads ``x[n]`` (#865)."""
    kern = kernel(reads_past_the_end)
    said = "x[p + 1] > 0.0 comes before p < n - 1; write p < n - 1 first"
    fact = in_bounds(kern, "x[p + 1]")
    assert fact.outcome is Outcome.REFUTED
    assert said in str(fact)
    x = np.ones(4)
    with pytest.raises(IndexError):
        kern(x=x, y=np.zeros(1))
    with pytest.raises(IndexError, match=re.escape(said)):
        interpret(kern.term, {"x": x, "y": np.zeros(1)})
    with (
        pytest.warns(SlowCall), pytest.raises(IndexError, match=re.escape(said))
    ):
        Schedule(kern, target="c").compiled()(x=x, y=np.zeros(1))


@pytest.mark.parametrize("source", [bounded_first, bounded_on_both_sides])
def test_a_bound_that_comes_first_guards_the_reads_after_it(source) -> None:
    kern = kernel(source)
    for text in ("x[p + 1]", "x[p - 1]")[: 1 + (source is bounded_on_both_sides)]:
        assert in_bounds(kern, text).outcome is Outcome.PROVED
    agrees(kern, dense(x=np.ones(4), y=np.zeros(1)), "y",
           [2.0 if source is bounded_on_both_sides else 3.0])


# }}}


def test_a_condition_with_and_may_stand_on_its_own_line() -> None:
    """Python 3.12 compiles it differently there, and lanky read it wrongly (#917)."""
    try:
        lanky.terms.sum_(
            i for i in lanky.prelude.Fin[lanky.terms.Var("n")]
            if (i > 0) and (i < 3)
        )
    except lanky.terms.SymbolicBoolError:
        pytest.skip("the installed lanky lacks the fix for Python 3.12, lanky #278")

    @kernel
    def after_a_positive(
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[1], Real],
    ):
        y[0] = reduce_sum(
            x[p] for p in x.dom
            if p > 0 and x[p - 1] > 0.0
        )

    x = np.array([1.0, 2.0, -3.0, 4.0, 5.0])
    native, compiled = np.zeros(1), np.zeros(1)
    after_a_positive(x, native)
    Schedule(after_a_positive, target="c").compiled()(x=x, y=compiled)
    assert native[0] == compiled[0] == 2.0 - 3.0 + 5.0
