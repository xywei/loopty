"""Batch a sinh quadrature rule across rays with different offsets."""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.math import cosh, sinh, sqrt
from loopty.verify.artifact import vectorization_report


@kernel
def samples(
    t: Arr[Fin[n], Real], offset: Arr[Fin[r], Real], out: Arr[Fin[n], Fin[r], Real]
):
    x = Arr.zeros_like(t)
    weight = Arr.zeros_like(t)
    for k in t.dom:
        x[k] = sinh(t[k])
        weight[k] = cosh(t[k])
    for i, j in out.dom:
        d = x[i] - offset[j]
        out[i, j] = weight[i] / sqrt(1.0 + d * d)


def batch(width, *, report=False):
    h = 2.0 / 16
    t = -1.0 + (np.arange(16) + 0.5) * h
    offset = np.linspace(-0.5, 0.5, width)
    args = dict(t=t, offset=offset, out=np.empty((len(t), width)))
    reference = np.cosh(t[:, None]) / np.hypot(1.0, np.sinh(t[:, None]) - offset)
    base = Schedule(samples)
    full = base.assume(samples.r % 4 == 0).split(samples.j, 4)
    lanes = (
        full.tag(samples.j.inner, "omp_simd")
        if width % 4 == 0
        else base.simd(samples.j)
    )
    for plan in (base, lanes.with_host_isa(contract=False)):
        args["out"].fill(np.nan)
        plan.compiled()(**args)
        np.testing.assert_allclose(args["out"], reference, rtol=1e-14)
    if report:
        remarks = vectorization_report(plan, args)
        print(remarks.source, remarks)
    return h * args["out"].sum(axis=0)


if __name__ == "__main__":
    print(batch(8, report=True))
    print(batch(7))
