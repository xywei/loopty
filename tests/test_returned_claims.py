"""A rule's return refinement refers to the scalar visible to its caller."""

from __future__ import annotations

import numpy as np
from lanky.ledger import Status
from lanky.prelude import Int, Real
from lanky.terms import render

from loopty import Arr, Fin, kernel, reduce_sum
from loopty.backends.executor import LoopyExecutor


@kernel
def increment(x: Int) -> Int & (result == x + 1):  # noqa: F821
    return x + 1


@kernel
def wrong(x: Int) -> Int & (result == x + 2):  # noqa: F821
    return x + 1


@kernel
def trunc(d: Real) -> Int & (result >= 0):  # noqa: F821
    return d


@kernel
def use_increment(x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):  # noqa: F821
    for i in y.dom:
        y[i] = increment(x[i])


@kernel
def use_trunc(x: Arr[Fin[n], Real], y: Arr[Fin[n], Int]):  # noqa: F821
    for i in y.dom:
        y[i] = trunc(x[i])


@kernel
def collision(result: Int) -> Int & (result_0 == result + 1):  # noqa: F821
    return result + 1


def test_refined_returns_check_true_and_false_native_results():
    assert increment.returns is Int
    assert render(increment.term.post) == "result[0] == x + 1"
    assert increment(x=np.int64(9)) == 10
    assert LoopyExecutor().run(increment, x=9)["result"].tolist() == [10]
    fact, = [f for f in increment.facts() if f.kind == "postcondition"]
    assert fact.status in (Status.TESTED, Status.DECIDED), fact.provenance
    false, = [f for f in wrong.facts() if f.kind == "postcondition"]
    assert false.status is Status.REFUTED, false.provenance


def test_the_caller_uses_the_converted_value_in_its_restatement():
    call, = use_increment.term.calls
    assert "x[i]" in render(call.post)
    assert "result" not in render(call.post)
    assert call.postcondition is not None
    call, = use_trunc.term.calls
    assert "np.int64(x[i])" in render(call.post)
    x = np.array([-0.75, 3.8])
    assert trunc(-0.75) == 0
    out = LoopyExecutor().run(use_trunc, x=x, y=np.ones(2, np.int64))
    np.testing.assert_array_equal(out["y"], [0, 3])


def test_a_parameter_named_result_remains_distinct_from_the_returned_value():
    assert collision.term.result == "result_0"
    assert render(collision.term.post) == "result_0[0] == result + 1"
    assert collision(result=5) == 6
    assert LoopyExecutor().run(collision, result=5)["result_0"].tolist() == [6]


def test_a_size_named_result_keeps_its_value_in_a_return_refinement():
    @kernel
    def extent(x: Arr[Fin[result], Int]) -> Int & (result_0 >= result):  # noqa: F821
        return x.dom.size + reduce_sum(x[i] * x[i] for i in x.dom)

    assert extent.term.result == "result_0"
    assert render(extent.term.post) == "result_0[0] >= result"
    assert extent(Arr(np.arange(3))) == 8
    assert LoopyExecutor().run(extent, x=np.arange(3))["result_0"].tolist() == [8]
