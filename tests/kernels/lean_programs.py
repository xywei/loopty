"""Small kernels whose exported Lean programs are run beside ``interpret()``.

``tests/test_lean_program.py`` compares the two, and ``verified/export.py``
writes ``matvec``, ``waves`` and ``triangle`` for the checker's examples.
"""

from __future__ import annotations

import numpy as np
from lanky.prelude import Int, Nat, Real

from loopty import Arr, Fin, argmin, kernel, reduce_max, reduce_sum
from loopty.math import sqrt, where


@kernel
def matvec(A: Arr[Fin[m], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
    """A reduction over a rectangle."""
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def waves(u: Arr[Fin[t], Fin[n], Real]):
    """A stencil that reads the time step before."""
    for s in u.dom:
        for i in u.dom[s]:
            if s >= 1 and i >= 1 and i + 1 < u.dom[s].size:
                u[s, i] = u[s - 1, i - 1] + u[s - 1, i + 1]


@kernel
def triangle(a: Arr[Fin[n], Fin[n], Real], b: Arr[Fin[n], Fin[n], Real]):
    """A triangular domain, and a scratch row that every ``i`` overwrites."""
    row: Arr[Fin[n], Real]
    for i in a.dom:
        for j in a.dom[i]:
            if j <= i:
                row[j] = 2 * a[i, j]
        for j in a.dom[i]:
            if j <= i:
                b[i, j] = row[j] - a[j, i]


@kernel
def forward(L: Arr[Fin[n], Fin[n], Real], b: Arr[Fin[n], Real], x: Arr[Fin[n], Real]):
    """Forward substitution: a sum over a triangle that reads earlier rows."""
    for i in x.dom:
        x[i] = (b[i] - reduce_sum(L[i, j] * x[j] for j in b.dom if j < i)) / L[i, i]


@kernel
def running(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """One scratch cell that carries a value from each iteration to the next."""
    last: Arr[Fin[1], Real]
    last[0] = 0.5
    for i in x.dom:
        last[0] = last[0] * x[i] + 1
        y[i] = last[0]


@kernel
def accumulated(A: Arr[Fin[m], Fin[n], np.float32], y: Arr[Fin[m], np.float32]):
    """Updates in place, rounded to ``float32`` at each store."""
    for i in y.dom:
        y[i] = 0
        for j in A.dom[i]:
            y[i] += A[i, j] * 0.1


@kernel
def nested(A: Arr[Fin[m], Fin[n], Real], w: Arr[Fin[n], Real], z: Arr[Fin[m], Real]):
    """A sum inside a sum, a second sum, and the old value of the cell stored."""
    for i in z.dom:
        z[i] = z[i] + reduce_sum(
            A[i, j] * reduce_sum(w[k] for k in w.dom if k <= j) for j in w.dom
        ) - reduce_sum(w[k] * w[k] for k in w.dom)


@kernel
def largest(A: Arr[Fin[m], Fin[n + 1], Real], y: Arr[Fin[m], Real]):
    """The largest of a row that is never empty."""
    for i in y.dom:
        y[i] = reduce_max(A[i, j] for j in A.dom[i])


@kernel
def every_other(x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):
    """Integers, guards with a remainder, and subscripts with a quotient."""
    for i in y.dom:
        if i % 2 == 0:
            y[i] = x[i // 2] * i - 3
        if i % 2 != 0:
            y[i] = -y[i - 1]


@kernel
def mixed(a: Real, w: Arr[Fin[n], np.float32], x: Arr[Fin[n], Real],
          y: Arr[Fin[n], Real]):
    """A scalar, a function, a choice, a power and a sum in ``float32``."""
    for i in y.dom:
        y[i] = where(x[i] > a, sqrt(abs(x[i])), x[i] ** 2 - a) + i * reduce_sum(
            w[j] for j in w.dom if j >= i
        )


# {{{ what the Lean syntax cannot say


@kernel
def gather(ix: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    """A subscript read from data."""
    for i in y.dom:
        y[i] = x[ix[i]]


@kernel
def rows(
    cnt: Arr[Fin[n], Nat], val: Arr[Fin[n], Fin[cnt], Real], y: Arr[Fin[n], Real]
):
    """A loop as long as the data says."""
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])


@kernel
def chosen(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """A store that data decides on."""
    for i in y.dom:
        if x[i] > 0:
            y[i] = x[i]


@kernel
def nearest(A: Arr[Fin[m], Fin[n + 1], Real], y: Arr[Fin[m], Int]):
    """The place of a smallest entry."""
    for i in y.dom:
        y[i] = argmin(A[i, j] for j in A.dom[i])


# }}}
