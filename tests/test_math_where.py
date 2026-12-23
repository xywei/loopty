"""``loopty.math.where``: a value chosen by a condition, without a branch.

An ``if`` on data runs the body once more per condition, and a body with
more than eight conditions in a row is refused (``MAX_RUNS``). A kernel that
clips, saturates and switches formulas by range has that many easily, and
each is a choice of a value, not of what to store. ``where`` is that choice:
one select in the term, ``?:`` in C, numpy's ``where`` of one cell natively.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real
from lanky.terms import Var, evaluate_annotations, structurally_equal

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.ir.interpret import interpret
from loopty.ir.trace import (
    Chosen,
    Masked,
    TraceError,
    _nodes,
    _variable_names,
    reductions_in,
    trace,
)
from loopty.math import exp, fmax, sqrt, where
from loopty.stdlib.activations import relu
from loopty.verify.faithful import KIND

pytest.importorskip("loopy")


@kernel
def clipped(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """Twelve conditions on data in one statement, and no branch."""
    for i in y.dom:
        value = 0.0
        for k in range(12):
            chosen = where(x[i] > 0.25 * k, exp(-x[i]) / (k + 1), sqrt(fmax(x[i], 0.0)))
            value = value + chosen
        y[i] = value


@kernel
def saturated(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = where(x[i] * x[i] <= 40.0, exp(-x[i] * x[i]), 0.0)


@kernel
def snapped(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A chosen value computed with, and compared: within 1e-14 of zero is zero."""
    for i in y.dom:
        offset = where(x[i] > 0.0, x[i] - 1.0, x[i] + 1.0)
        y[i] = where(abs(offset) < 1e-14, 0.0, 2.0 * offset)


def test_relu_is_a_select() -> None:
    x = Var("x")
    assert structurally_equal(relu(x), where(x < 0.0, 0.0, x))
    assert relu(-2.5) == 0.0
    assert relu(2.5) == 2.5
    assert np.signbit(relu(-0.0))
    assert np.isnan(relu(np.nan))


def test_natively_it_chooses() -> None:
    assert where(True, 1.0, 2.0) == 1.0 and where(np.bool_(False), 1.0, 2.0) == 2.0
    with pytest.raises(TypeError, match="not an array"):
        where(Arr.from_numpy(np.ones(2)), 1.0, 2.0)


def test_twelve_conditions_are_one_statement() -> None:
    term = clipped.term
    assert len(term.stmts) == 1
    assert emit_code(clipped).count("?") >= 12


def test_compiled_agrees_with_native() -> None:
    x = np.linspace(-1.0, 3.5, 41)
    for kern in (clipped, saturated, snapped):
        inputs = {"x": Arr.from_numpy(x), "y": Arr.zeros(x.size)}
        fact = LoopyExecutor().differential(kern, Schedule(kern), inputs)
        assert fact.status is Status.TESTED, fact.provenance
        (faithful,) = [f for f in kern.facts() if f.kind == KIND]
        assert faithful.status is Status.TESTED, faithful.provenance
    out = LoopyExecutor().run(saturated, x=x, y=np.zeros(x.size))["y"]
    # the C library's exp and numpy's own may differ in the last place
    expected = np.where(x * x <= 40.0, np.exp(-x * x), 0.0)
    np.testing.assert_array_max_ulp(out, expected, 1)


@kernel
def capped(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A sum's term that chooses by a condition on the sum's binder, under a clause."""
    for i in y.dom:
        y[i] = reduce_sum(
            where(a[i, j] > 1.0, 1.0, a[i, j]) * x[j] for j in a.dom[i] if x[j] > 0.0
        )


def test_in_a_sum_it_chooses_by_a_condition_on_the_binder() -> None:
    (stmt,) = capped.term.stmts
    (reduction,) = reductions_in(stmt.expr)
    assert isinstance(reduction.body, Masked)  # the generator's if clause
    (chosen,) = [
        node for node in _nodes(reduction.body.then) if isinstance(node, Chosen)
    ]
    assert "j" in _variable_names(chosen.condition)
    rng = np.random.default_rng(3)
    a, x = 2.0 * rng.standard_normal((4, 6)), rng.standard_normal(6)
    expected = (np.where(a > 1.0, 1.0, a) * np.where(x > 0.0, x, 0.0)).sum(axis=1)

    native = Arr.zeros(4)
    capped(a=Arr.from_numpy(a), x=Arr.from_numpy(x), y=native)
    interpreted = {"a": Arr.from_numpy(a), "x": Arr.from_numpy(x), "y": Arr.zeros(4)}
    interpret(capped.term, interpreted)
    compiled = LoopyExecutor().run(capped, a=a, x=x, y=np.zeros(4))["y"]
    np.testing.assert_allclose(native.numpy(), expected, rtol=1e-14)
    np.testing.assert_allclose(interpreted["y"].numpy(), native.numpy(), rtol=1e-14)
    np.testing.assert_allclose(compiled, native.numpy(), rtol=1e-14)
    inputs = {"a": a, "x": x, "y": np.zeros(4)}
    fact = LoopyExecutor().differential(capped, Schedule(capped), inputs)
    assert fact.status is Status.TESTED, fact.provenance


def test_a_refused_branch_in_a_sum_names_where_and_its_import(monkeypatch) -> None:
    import lanky.terms

    # Without lanky's question the trace cannot follow a branch in a term.
    monkeypatch.delattr(lanky.terms, "asked_by_if_clause", raising=False)

    def counted(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):  # noqa: F821
        y[0] = reduce_sum(1.0 if x[j] > 0.0 else 0.0 for j in x.dom)

    with pytest.raises(TraceError) as caught:
        trace(counted, evaluate_annotations(counted))
    message = str(caught.value)
    assert "where(c, a, b)" in message
    assert "from loopty.math import where" in message

    # What it says to write traces and runs.
    @kernel
    def counted_with_where(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):  # noqa: F821
        y[0] = reduce_sum(where(x[j] > 0.0, 1.0, 0.0) for j in x.dom)

    x = np.array([0.5, -1.0, 2.0, 0.0, 3.0])
    out = LoopyExecutor().run(counted_with_where, x=x, y=np.zeros(1))["y"]
    assert out.tolist() == [3.0]
