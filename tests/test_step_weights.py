"""Native scratch allocation and the streamed weighting example."""

from __future__ import annotations

import numpy as np
from benchmarks.fixtures.stable_average import (
    ENERGY,
    VALUE,
    average,
    compact,
    reference,
)
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, Scratch, Where, kernel


@kernel
def triangular(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    t: Scratch[Where[i : Fin[n], j : Fin[n], j <= i], Real],  # noqa: F821
):
    for i, j in t.dom:
        t[i, j] = x[j]
    for i in y.dom:
        y[i] = t[i, i]


@kernel
def integers(
    x: Arr[Fin[n], Nat],  # noqa: F821
    y: Arr[Fin[n], Nat],  # noqa: F821
    t: Scratch[Fin[n], Nat],  # noqa: F821
):
    for i in t.dom:
        t[i] = x[i]
    for i in y.dom:
        y[i] = t[i]


def test_native_symbolic_scratch_in_a_box_and_a_domain():
    for operation, x in (
        (triangular, np.array([1.5, -2.0, 1.0e-50])),
        (integers, np.array([3, 2**53 + 1], dtype=np.int64)),
    ):
        y = np.zeros_like(x)
        operation(x=Arr.from_numpy(x), y=Arr.from_numpy(y))
        np.testing.assert_array_equal(y, x)


def test_offset_handles_extreme_shifts_and_recycled_storage():
    mean = np.empty(2)
    data = dict(
        energy=Arr.from_numpy(ENERGY),
        value=Arr.from_numpy(VALUE),
        mean=Arr.from_numpy(mean),
    )
    average(**data)
    expected = reference(ENERGY, VALUE)
    np.testing.assert_allclose(mean, expected, rtol=1e-13)
    plan = compact()
    call = plan.compiled()
    for shifted in (ENERGY, ENERGY + np.array([[-800.0], [800.0]])):
        mean.fill(np.nan)
        call(energy=shifted, value=VALUE, mean=mean)
        np.testing.assert_allclose(mean, expected, rtol=1e-13)
    facts = plan.example(**data).facts()
    for kind, number in (("no-clobber", 4), ("derivation", 3), ("rewrite-compared", 3)):
        rows = [f for f in facts if f.kind == kind]
        assert len(rows) == number
        assert all(f.status.value in ("decided", "tested", "proved") for f in rows)
