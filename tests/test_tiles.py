# ruff: noqa: F821
from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.executor import emit_code
from loopty.stdlib.tiles import register_tile


@kernel
def combine(
    a: Arr[Fin[m], Fin[k], Real],
    b: Arr[Fin[k], Fin[n], Real],
    w: Arr[Fin[k], Fin[n], Real],
    y: Arr[Fin[m], Fin[n], Real],
):
    for i, j in y.dom:
        y[i, j] = reduce_sum((a[i, t] + b[t, j]) * w[t, j] for t in a.dom[i])


@kernel
def shifted(
    a: Arr[Fin[3], Fin[5], Real],
    b: Arr[Fin[5], Fin[4], Real],
    y: Arr[Fin[3], Fin[4], Real],
):
    for i, j in y.dom:
        y[i, j] = reduce_sum(a[i, t] * b[t, 3 - j] for t in a.dom[i])


def fixed(m=3, n=5, k=7):
    return (
        Schedule(combine)
        .assume(combine.m == m)
        .assume(combine.n == n)
        .assume(combine.k == k)
        .with_host_isa(contract=False)
    )


@pytest.mark.parametrize(("lanes", "packs"), [(2, 0), (4, 1), (8, 2)])
def test_sum_and_broadcast_with_partial_tiles(lanes, packs):
    origin = fixed()
    tile = register_tile(origin, combine.i, combine.j, rows=2, lanes=lanes, vectors=2)
    assert "lt_vec" not in emit_code(tile.schedule)
    recipe = tile.pack(*(combine.b, combine.w)[:packs], depth=3) if packs else tile
    assert recipe.panel_bytes == packs * lanes * 2 * 3 * 8
    assert not tile.panel_bytes
    assert recipe.source.count("__attribute__((aligned(64)))") == packs
    rng = np.random.default_rng(71)
    a = rng.random((3, 7))
    b, w = rng.random((2, 7, 5))
    buf = np.full(17, -1.0)
    y = buf[1:-1].reshape(3, 5)
    run = recipe.compiled().prepare(a=a, b=b, w=w, y=y)
    for _ in range(2):
        expected = np.zeros((3, 5))
        for t in range(7):
            expected += (a[:, t : t + 1] + b[t]) * w[t]
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_array_equal(buf[[0, -1]], [-1.0, -1.0])
        a[:] += 1.0
        run()


def test_size_contract_and_strips():
    tile = register_tile(fixed(), combine.i, combine.j, rows=4, lanes=4)
    assert tile.pack(combine.b, depth=88).depth == 7
    with pytest.raises(ValueError, match="distinct"):
        tile.pack(combine.a, depth=1)
    with pytest.raises(ValueError, match="distinct"):
        tile.pack(combine.b, combine.b, depth=2)
    with pytest.raises(ValueError, match="positive depth"):
        tile.pack(combine.b, depth=0)
    with pytest.raises(ValueError):
        tile.compiled()(
            a=np.empty((4, 7)),
            b=np.empty((7, 5)),
            w=np.empty((7, 5)),
            y=np.zeros((4, 5)),
        )


def test_refuse_missing_coverage():
    with pytest.raises(ValueError, match="positive sizes"):
        register_tile(Schedule(combine), combine.i, combine.j, rows=2, lanes=4)
    with pytest.raises(ValueError, match="unguarded sum"):
        register_tile(fixed(), combine.j, combine.i, rows=2, lanes=4)
    with pytest.raises(ValueError, match="lanes"):
        register_tile(fixed(), combine.i, combine.j, rows=2, lanes=3)
    with pytest.raises(ValueError, match="direct"):
        register_tile(Schedule(shifted), shifted.i, shifted.j, rows=2, lanes=4)
    tile = register_tile(
        fixed(k=2048), combine.i, combine.j, rows=4, lanes=8, vectors=4
    )
    with pytest.raises(ValueError, match="512 KiB"):
        tile.pack(combine.b, combine.w, depth=2048)


@kernel
def offsets(
    origin: Arr[Fin[2], Real],
    distance: Arr[Fin[4], Real],
    bias: Arr[Fin[4], Fin[3], Real],
    y: Arr[Fin[2], Fin[3], Real],
):
    for i, j in y.dom:
        y[i, j] = reduce_sum(
            (origin[i] + distance[t]) * bias[t, j] for t in distance.dom
        )


def test_row_and_reduction_scalars():
    tile = register_tile(Schedule(offsets), offsets.i, offsets.j, rows=4, lanes=8).pack(
        offsets.bias, depth=1
    )
    origin = np.array([-1.0, 3.0])
    distance = np.arange(4.0)
    bias = np.arange(12.0).reshape(4, 3)
    y = np.full((2, 3), np.nan)
    tile.compiled()(origin=origin, distance=distance, bias=bias, y=y)
    np.testing.assert_array_equal(y, (origin[:, None] + distance) @ bias)
    with pytest.raises(ValueError, match="one pack call"):
        tile.pack(offsets.bias, depth=1)
