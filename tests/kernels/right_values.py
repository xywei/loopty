"""Small kernels whose right values Lean proves, and the inputs they run on.

``verified/export_values.py`` writes the proofs of :func:`cases`, and
``tests/test_right_value.py`` compiles the kernels.
"""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, reduce_sum
from loopty.math import fmax, fmin, sqrt, where


@kernel
def dot(
    x: Arr[Fin[n], np.float32], w: Arr[Fin[n], np.float32], y: Arr[Fin[1], np.float32]
):
    """The sum that clang 21 gets wrong in relaxed WebAssembly."""
    for i in y.dom:
        y[i] = reduce_sum(x[j] * w[j] for j in x.dom)


@kernel
def matvec(
    A: Arr[Fin[m], Fin[n], np.float32], x: Arr[Fin[n], np.float32],
    y: Arr[Fin[m], np.float32],
):
    """A matrix times a vector."""
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def heat(u: Arr[Fin[t], Fin[n], Real]):
    """A stencil in time that reads the step before."""
    for s in u.dom:
        for i in u.dom[s]:
            if s >= 1 and i >= 1 and i + 1 < u.dom[s].size:
                u[s, i] = (
                    0.25 * u[s - 1, i - 1] + 0.5 * u[s - 1, i] + 0.25 * u[s - 1, i + 1]
                )


@kernel
def lower(L: Arr[Fin[n], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """A sum over a triangle."""
    for i in y.dom:
        y[i] = reduce_sum(L[i, j] * x[j] for j in x.dom if j <= i)


@kernel
def mean(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    """A quotient, which rounds."""
    for i in y.dom:
        y[i] = reduce_sum(x[j] for j in x.dom) / x.dom.size


@kernel
def norm(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    """A length, which is no fraction."""
    for i in y.dom:
        y[i] = sqrt(reduce_sum(x[j] * x[j] for j in x.dom))


@kernel
def rows(A: Arr[Fin[m], Fin[n], np.float32], y: Arr[Fin[m], Fin[n], np.float32]):
    """Each row over its length, with a literal that is rounded when it is read."""
    for i, j in y.dom:
        y[i, j] = A[i, j] / sqrt(
            0.1 + reduce_sum(A[i, k] * A[i, k] for k in A.dom[i])
        )


@kernel
def clipped(x: Arr[Fin[n], Real], a: Real, y: Arr[Fin[n], Real]):
    """The other operations that fractions have."""
    for i in y.dom:
        y[i] = where(x[i] > a, a, fmin(abs(x[i]) - x[i] ** 3, fmax(-a, x[i] / 7)))


def cases() -> dict:
    """Each kernel by the name of its theorem, with its inputs."""
    x = np.arange(1, 17, dtype=np.float32)
    A = np.array([[1, -2, 3], [0.5, 4, -0.25]], np.float32)
    u = np.zeros((4, 6))
    u[0] = [0, 1, 4, 9, 16, 25]
    u[:, 5] = 25
    L = np.arange(16.0).reshape(4, 4) - 6
    return {
        "dot": (dot, {"x": x, "w": np.full(16, 2, np.float32)}),
        "matvec": (matvec, {"A": A, "x": np.array([2, 1, 4], np.float32)}),
        "heat": (heat, {"u": u}),
        "lower": (lower, {"L": L, "x": np.array([1.0, -2, 3, 0.5])}),
        "mean": (mean, {"x": np.array([1.0, 2, 4])}),
        "tenths": (dot, {
            "x": np.arange(1, 9, dtype=np.float32) / 10,
            "w": np.full(8, 0.1, np.float32),
        }),
        "norm": (norm, {"x": np.array([1.0, 2, 4])}),
        "rows": (rows, {"A": A}),
    }
