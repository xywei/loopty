"""Kernels whose schedules ``tests/test_certificate.py`` certifies in Lean."""

from __future__ import annotations

from lanky.prelude import Real

from loopty import Arr, Fin, kernel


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
