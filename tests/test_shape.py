"""``u.shape[1]`` in a kernel and in a program is the length numpy says it is.

It is known where an outer axis is empty. ``u.dom[0].size`` is not: there is no row 0
to ask.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, Schedule, TraceError, kernel, program, reduce_sum
from loopty.verify.typing import decided_facts

pytest.importorskip("loopy")

RUNS = {
    "native": lambda source: source,
    "c": lambda source: Schedule(source).compile_c(),
    "loopy": lambda source: Schedule(source).compiled(),
}
every_run = pytest.mark.parametrize("run", RUNS.values(), ids=RUNS)


@kernel
def summed(u: Arr[Fin[r], Fin[c], Real], y: Arr[Fin[r], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = reduce_sum(u[i, j] for j in Fin[u.shape[1]])


@kernel
def too_far(u: Arr[Fin[r], Fin[c], Real], y: Arr[Fin[r], Real]):  # noqa: F821
    """The length of the wrong axis."""
    for i in y.dom:
        y[i] = reduce_sum(u[i, j] for j in Fin[u.shape[0]])


@kernel
def doubled(u: Arr[Fin[r], Fin[c], Real], v: Arr[Fin[r], Fin[c], Real]):  # noqa: F821
    for i, j in v.dom:
        v[i, j] = 2 * u[i, j]


@program
def doubled_sum(u, y):
    v = Arr.zeros((u.shape[0], u.shape[-1]))
    doubled(u, v)
    summed(v, y)


@every_run
@pytest.mark.parametrize("source, factor", [(summed, 1), (doubled_sum, 2)])
@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (2, 0), (0, 3), (0, 0)])
def test_the_length_of_an_axis_also_with_no_rows(run, source, factor, shape) -> None:
    u = np.arange(float(np.prod(shape))).reshape(shape)
    y = np.full(shape[0], np.nan)
    run(source)(u=Arr.from_numpy(u), y=Arr.from_numpy(y))
    np.testing.assert_equal(y, factor * u.sum(axis=1))


def test_the_wrong_axis_is_refuted() -> None:
    def refuted(source) -> list[str]:
        facts = decided_facts(source.term)
        return [fact.id for fact in facts if fact.status.value == "refuted"]

    assert refuted(summed) == []
    assert any("in-bounds" in each for each in refuted(too_far)), refuted(too_far)


def test_a_ragged_array_has_no_shape() -> None:
    @kernel
    def rows(
        cnt: Arr[Fin[r], Nat], val: Arr[Fin[r], Fin[cnt], Real],  # noqa: F821
        y: Arr[Fin[r], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = reduce_sum(1.0 for j in Fin[val.shape[1]])

    with pytest.raises(TraceError, match="only a dense array has a shape"):
        rows.trace()


@pytest.mark.parametrize(
    ("size", "said"),
    [
        (lambda u: u.shape[2], "has 2 axes"),
        (lambda u: u.shape[-3], "has 2 axes"),
        (lambda u: len(u.shape), "asks for the length of the shape of"),
        (lambda u: tuple(u.shape), "iterates over the shape of"),
        (lambda u: u.shape[0:1], "takes more than one axis of the shape of"),
    ],
)
def test_what_a_program_may_not_ask_of_a_shape(size, said) -> None:
    def made(u, y):
        v = Arr.zeros((u.dom.size, size(u)))
        doubled(u, v)
        summed(v, y)

    with pytest.raises(TraceError, match=said):
        program(made).trace()
