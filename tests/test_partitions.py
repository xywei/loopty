"""Block coverage, kernel composition and regrouping checks."""

# ruff: noqa: F821
from __future__ import annotations

from itertools import islice

import numpy as np
import pytest
from examples.steps import step_44
from examples.steps.step_07 import smooth
from examples.steps.step_44 import center, energy, program
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, reduce_sum
from loopty.stdlib.partitions import TileProgram, blocks
from loopty.stdlib.workers import Worker


@kernel
def exact(x: Arr[Fin[m], Fin[n], Real.exact], y: Arr[Fin[m], Real.exact]):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def cube(x: Arr[Fin[d], Fin[h], Fin[w], Real], y: Arr[Fin[d], Fin[h], Fin[w], Real]):
    for i, j, k in y.dom:
        y[i, j, k] = 2 * x[i, j, k]


@kernel
def indexed(x: Arr[Fin[m], Fin[n], Real], y: Arr[Fin[m], Fin[n], Real]):
    for i, j in y.dom:
        y[i, j] = x[i, j] + j


def test_lazy_clipped_blocks():
    count = np.zeros((3, 7, 2))
    for part in blocks(count.shape, (2, 3, 1)):
        count[part] += 1
    np.testing.assert_array_equal(count, 1)
    assert list(islice(blocks((10**12,), (4,)), 2)) == [(slice(0, 4),), (slice(4, 8),)]
    for size in [(1,), (1, 0), (1, True), (2.5, 3)]:
        with pytest.raises(ValueError, match="block size"):
            blocks((5, 3), size)


def test_stacked_maps_three_dimensions_and_strided_input():
    x = np.arange(105.0).reshape(5, 3, 7)[:, ::-1, ::2]
    y = TileProgram(cube, cube).run(x, block=(3, 2, 3), workers=(None, None, None))
    np.testing.assert_array_equal(y, x * 4)


def test_whole_or_partial_reductions():
    x = np.arange(35.0).reshape(5, 7)
    expected = np.sum((x - 8) ** 2, axis=1)
    np.testing.assert_array_equal(program.run(x, block=(2, 7)), expected)
    for size in [(3, 4), (1, 1), (9, 3)]:
        np.testing.assert_array_equal(
            program.run(x, block=size, reassociate=True), expected
        )
    with pytest.raises(ValueError, match="reassociate"):
        program.run(x, block=(3, 4))
    with pytest.raises(ValueError, match="nonexact"):
        TileProgram(exact).run(x, block=(3, 4), reassociate=True)


def test_worker_receives_only_input_and_returns_only_partials():
    x = np.arange(35.0).reshape(5, 7)
    with Worker(step_44.__file__).connect() as peer:
        y = program.run(x, block=(3, 4), workers=(None, peer), reassociate=True)
        assert (peer.sent_bytes, peer.received_bytes) == (120, 40)
    np.testing.assert_array_equal(y, np.sum((x - 8) ** 2, axis=1))


def test_reject_context_dependent_maps_and_broken_chains():
    with pytest.raises(ValueError, match="unguarded"):
        TileProgram(smooth)
    with pytest.raises(ValueError, match="index"):
        TileProgram(indexed)
    with pytest.raises(ValueError, match="matching"):
        TileProgram(energy, center)
    with pytest.raises(ValueError, match="matching"):
        TileProgram(center, cube)
    with pytest.raises(ValueError, match="dtype"):
        program.run(np.arange(4).reshape(2, 2), block=(1, 2))


def test_bad_partial():
    class WrongShape:
        def invoke(self, key, x):
            return x

    with pytest.raises(ValueError, match="unexpected block"):
        program.run(np.ones((3, 2)), block=(2, 2), workers=(WrongShape(),))
