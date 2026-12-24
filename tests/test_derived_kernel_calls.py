"""A derived kernel is called the way the kernel it comes from is called."""

from __future__ import annotations

import numpy as np
import pytest
from lanky import Nat

from loopty import Arr, Fin, Real, derive, kernel, reduce_sum
from loopty.schedule.batch_lift import TermKernel


@kernel
def scaled(n: Nat, a: Real, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
    for i in Fin.loop(n):
        y[i] = a * x[i]


@kernel
def total(x: Arr[Fin[4], Real], y: Arr[Fin[1], Real]) -> None:
    for i in Fin.loop(1):
        y[i] = reduce_sum(x[j] for j in Fin.loop(4))


@pytest.mark.parametrize("n", [0, 1, 5])
def test_arguments_by_place_and_by_name_give_the_same(n):
    x, again = np.arange(1.0, n + 1), TermKernel(scaled.term)
    outputs = [np.zeros(n) for _ in range(4)]
    scaled(n, 3.0, x, outputs[0])
    again(n, 3.0, x, outputs[1])
    again(n, 3.0, y=outputs[2], x=x)
    again(n=n, a=3.0, x=x, y=outputs[3])
    for y in outputs:
        np.testing.assert_array_equal(y, 3.0 * x)


def test_the_kernel_of_a_derivation_takes_arguments_by_place():
    x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(1)
    derive(total).stabilize(method="compensated_sum").kernel(x, y)
    assert y[0] == 10.0


def test_wrong_arguments_are_named():
    again, x = TermKernel(total.term), np.zeros(4)
    with pytest.raises(TypeError, match=r"total\(\) takes at most 2 .*\(3 given\)"):
        again(x, np.zeros(1), 0)
    with pytest.raises(TypeError, match="multiple values for argument 'x'"):
        again(x, x=x)
    with pytest.raises(TypeError, match="total needs y"):
        again(x)
