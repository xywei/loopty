"""Kernels whose schedules ``tests/test_certificate.py`` certifies in Lean."""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, program, reduce_sum, scratch


@kernel
def matmul(
    A: Arr[Fin[m], Fin[p], Real],
    B: Arr[Fin[p], Fin[n], Real],
    C: Arr[Fin[m], Fin[n], Real],
):
    """Three loops, all of them loops of the statement."""
    for i in A.dom:
        for k in B.dom:
            for j in B.dom[k]:
                C[i, j] += A[i, k] * B[k, j]


@kernel
def twice(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = 2 * x[i]


@kernel
def more(y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in y.dom:
        z[i] = y[i] + 1


@kernel
def neighbours(y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in z.dom:
        if i + 1 < z.dom.size:
            z[i] = y[i] + y[i + 1]


@program
def stages(x, z):
    """Two calls, whose loops can be one."""
    y = Arr.zeros_like(x)
    twice(x, y)
    more(y, z)


@program
def staggered(x, z):
    """Two calls: the second reads one cell ahead."""
    y = Arr.zeros_like(x)
    twice(x, y)
    neighbours(y, z)


@kernel
def residual(
    A: Arr[Fin[m], Fin[n], Real], x: Arr[Fin[n], Real], r: Arr[Fin[m], Real]
):
    """A sum that is added to what is there."""
    for i in r.dom:
        r[i] += reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def refilled(A: Arr[Fin[m], Fin[n], Real], y: Arr[Fin[m], Real]):
    """A scratch cell for each row, whose own zero is stored over at once."""
    for i in y.dom:
        total = scratch((1,), dtype=np.float64)
        total[0] = 1.0
        for j in A.dom[i]:
            total[0] += A[i, j]
        y[i] = total[0]


@kernel
def off_diagonal(A: Arr[Fin[n], Fin[n], Real], y: Arr[Fin[n], Real]):
    """A sum that skips a term in the middle."""
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] for j in y.dom if j != i)
