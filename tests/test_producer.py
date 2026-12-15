"""Fuse a per-cell calculation into a reduction without changing sum order."""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, IllegalCast, Schedule, kernel, program, reduce_sum
from loopty.stdlib.transforms import fuse_producer


@kernel
def multiply(
    x: Arr[Fin[n], Fin[m], Real],
    w: Arr[Fin[m], Real],
    weighted: Arr[Fin[n], Fin[m], Real],
):
    for i, j in weighted.dom:
        weighted[i, j] = x[i, j] * w[j]


@kernel
def multiply2(
    x: Arr[Fin[n], Fin[m], Real],
    w: Arr[Fin[n], Fin[m], Real],
    weighted: Arr[Fin[n], Fin[m], Real],
):
    for i, j in weighted.dom:
        weighted[i, j] = x[i, j] * w[i, j]


@kernel
def row_sum(weighted: Arr[Fin[n], Fin[m], Real], total: Arr[Fin[n], Real]):
    for r in total.dom:
        total[r] = reduce_sum(weighted[r, q] for q in weighted.dom[r])


@program
def load(x, w, total):
    weighted = Arr.zeros_like(x)
    multiply(x, w, weighted)
    row_sum(weighted, total)


@program
def load2(x, w, total):
    weighted = Arr.zeros_like(x)
    multiply2(x, w, weighted)
    row_sum(weighted, total)


@pytest.mark.parametrize(
    "source,producer,shape",
    [(load, load.multiply.i, (5,)), (load2, load2.multiply2.i, (3, 5))],
)
def test_fuse_into_sum(source, producer, shape):
    base = Schedule(source)
    result = fuse_producer(base, producer, source.row_sum.r, inline=source.weighted)
    assert (
        result.key
        == base.fuse(producer, source.row_sum.r).substitute(source.weighted).key
    )
    assert "weighted" not in result.kernel.default_entrypoint.temporary_variables
    assert {"monotone", "bijective", "definedness"} <= {
        f.kind for f in result.facts() if f.status.value == "decided"
    }
    x = np.arange(15.0).reshape(3, 5)
    w = np.arange(float(np.prod(shape))).reshape(shape)
    total = np.empty(3)
    result.compiled()(x=x, w=w, total=total)
    np.testing.assert_array_equal(total, (x * w).sum(axis=1))


def test_fusion_and_substitution_refuse_independently():
    args = Schedule(load), load.multiply.i, load.row_sum.r
    with pytest.raises(IllegalCast) as error:
        fuse_producer(*args, inline=load.weighted, shift=-1)
    assert error.value.witness
    with pytest.raises(ValueError, match="parameter"):
        fuse_producer(*args, inline=load.total)
