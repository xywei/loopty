"""Polymorphic Loopty kernel/program templates for separable N-D tensor contractions.

Imported lazily by :mod:`loopty.stdlib.einsum` so importing ``loopty`` or
``loopty.stdlib.einsum`` incurs no ``loopy``/``islpy`` startup cost.
"""

from __future__ import annotations

from lanky.prelude import Real

from loopty import Arr, Const, DType, Fin, kernel, program, reduce_sum

TX = DType("TX", default=Real, kind="inexact")
TF = DType("TF", default=Real, kind="inexact")
TOUT = DType("TOUT", default=Real, kind="inexact")


@kernel
def contract_1d(
    x: Arr[Fin[nb], Fin[n0], TX],  # noqa: F821
    a0: Arr[Fin[m0], Fin[n0], TF],  # noqa: F821
    out: Arr[Fin[nb], Fin[m0], TOUT],  # noqa: F821
    *,
    n0: Const[int] = 4,
    m0: Const[int] = 4,
    accumulate: Const[bool] = False,
):
    for b, i0 in out.dom:
        val = reduce_sum(x[b, j0] * a0[i0, j0] for j0 in a0.dom[0])
        if accumulate:
            out[b, i0] += val
        else:
            out[b, i0] = val


@kernel
def s0_2d(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], TX],  # noqa: F821
    a0: Arr[Fin[m0], Fin[n0], TF],  # noqa: F821
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], TOUT],  # noqa: F821
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    m0: Const[int] = 4,
):
    for b, i0, j1 in t0.dom:
        t0[b, i0, j1] = reduce_sum(x[b, j0, j1] * a0[i0, j0] for j0 in a0.dom[0])


@kernel
def s1_2d(
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], TOUT],  # noqa: F821
    a1: Arr[Fin[m1], Fin[n1], TF],  # noqa: F821
    out: Arr[Fin[nb], Fin[m0], Fin[m1], TOUT],  # noqa: F821
    *,
    n1: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    accumulate: Const[bool] = False,
):
    for b, i0, i1 in out.dom:
        val = reduce_sum(t0[b, i0, j1] * a1[i1, j1] for j1 in a1.dom[0])
        if accumulate:
            out[b, i0, i1] += val
        else:
            out[b, i0, i1] = val


@program
def contract_2d(
    x,
    a0,
    a1,
    out,
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    accumulate: Const[bool] = False,
):
    t0 = Arr.zeros((x.dom.size, m0, n1), dtype=TOUT)
    s0_2d(x, a0, t0, n0=n0, n1=n1, m0=m0)
    s1_2d(t0, a1, out, n1=n1, m0=m0, m1=m1, accumulate=accumulate)


@kernel
def s0_3d(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], Fin[n2], TX],  # noqa: F821
    a0: Arr[Fin[m0], Fin[n0], TF],  # noqa: F821
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], Fin[n2], TOUT],  # noqa: F821
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
):
    for b, i0, j1, j2 in t0.dom:
        t0[b, i0, j1, j2] = reduce_sum(
            x[b, j0, j1, j2] * a0[i0, j0] for j0 in a0.dom[0]
        )


@kernel
def s1_3d(
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], Fin[n2], TOUT],  # noqa: F821
    a1: Arr[Fin[m1], Fin[n1], TF],  # noqa: F821
    t1: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[n2], TOUT],  # noqa: F821
    *,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
):
    for b, i0, i1, j2 in t1.dom:
        t1[b, i0, i1, j2] = reduce_sum(
            t0[b, i0, j1, j2] * a1[i1, j1] for j1 in a1.dom[0]
        )


@kernel
def s2_3d(
    t1: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[n2], TOUT],  # noqa: F821
    a2: Arr[Fin[m2], Fin[n2], TF],  # noqa: F821
    out: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[m2], TOUT],  # noqa: F821
    *,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
    accumulate: Const[bool] = False,
):
    for b, i0, i1, i2 in out.dom:
        val = reduce_sum(t1[b, i0, i1, j2] * a2[i2, j2] for j2 in a2.dom[0])
        if accumulate:
            out[b, i0, i1, i2] += val
        else:
            out[b, i0, i1, i2] = val


@program
def contract_3d(
    x,
    a0,
    a1,
    a2,
    out,
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
    accumulate: Const[bool] = False,
):
    t0 = Arr.zeros((x.dom.size, m0, n1, n2), dtype=TOUT)
    t1 = Arr.zeros((x.dom.size, m0, m1, n2), dtype=TOUT)
    s0_3d(x, a0, t0, n0=n0, n1=n1, n2=n2, m0=m0)
    s1_3d(t0, a1, t1, n1=n1, n2=n2, m0=m0, m1=m1)
    s2_3d(t1, a2, out, n2=n2, m0=m0, m1=m1, m2=m2, accumulate=accumulate)


@kernel
def contract_axis_3d(
    x: Arr[Fin[bo], Fin[n_in], Fin[bi], TX],  # noqa: F821
    a: Arr[Fin[n_out], Fin[n_in], TF],  # noqa: F821
    out: Arr[Fin[bo], Fin[n_out], Fin[bi], TOUT],  # noqa: F821
    *,
    n_in: Const[int] = 4,
    n_out: Const[int] = 4,
    accumulate: Const[bool] = False,
):
    for o, i, k in out.dom:
        val = reduce_sum(x[o, j, k] * a[i, j] for j in a.dom[0])
        if accumulate:
            out[o, i, k] += val
        else:
            out[o, i, k] = val
