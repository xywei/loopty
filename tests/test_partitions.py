"""Block coverage, kernel composition and regrouping checks."""

# ruff: noqa: F821
from __future__ import annotations

from itertools import islice

import numpy as np
import pytest
from benchmarks.fixtures import tile_partition
from benchmarks.fixtures.smooth_signal import smooth
from benchmarks.fixtures.tile_partition import center, energy, program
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
    with Worker(tile_partition.__file__).connect() as peer:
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


@kernel
def scale(
    w: Arr[Fin[n], Real], x: Arr[Fin[m], Fin[n], Real], z: Arr[Fin[m], Fin[n], Real]
):
    for i, j in z.dom:
        z[i, j] = x[i, j] * w[j]


@kernel
def summarize(z: Arr[Fin[m], Fin[n], Real], total: Arr[Fin[m], Real]):
    for i in total.dom:
        total[i] = reduce_sum(z[i, j] for j in z.dom[i])


@kernel
def moments(
    z: Arr[Fin[m], Fin[n], Real],
    squares: Arr[Fin[m], Fin[n], Real],
    second: Arr[Fin[m], Real],
):
    for i, j in squares.dom:
        squares[i, j] = z[i, j] * z[i, j]
    for r in second.dom:
        second[r] = reduce_sum(z[r, k] * z[r, k] for k in z.dom[r])


def test_named_weighted_sum_and_branch():
    x = np.arange(15.0).reshape(3, 5)
    w = np.arange(5.0)
    y = TileProgram(scale, summarize).run(x=x, w=w, block=(2, 3), reassociate=True)
    np.testing.assert_array_equal(y, (x * w).sum(axis=1))
    pair = TileProgram(scale, summarize, moments)
    assert pair.input_names == ("w", "x")
    assert pair.output_names == ("total", "squares", "second")
    got = pair.run(x=x, w=w, block=(2, 3), reassociate=True)
    np.testing.assert_array_equal(got["total"], y)
    np.testing.assert_array_equal(got["squares"], (x * w) ** 2)
    np.testing.assert_array_equal(got["second"], ((x * w) ** 2).sum(axis=1))
    with pytest.raises(ValueError, match="shapes"):
        pair.run(x=x, w=w[:-1], block=(2, 3))
    with pytest.raises(ValueError, match="inputs"):
        pair.run(x=x, block=(2, 3))


def test_named_results_over_worker(tmp_path):
    import inspect

    script = tmp_path / "weighted.py"
    script.write_text(
        """from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, kernel, reduce_sum
from loopty.stdlib.partitions import TileProgram
"""
        + "\n".join(inspect.getsource(k.fn) for k in (scale, summarize, moments))
        + "\nTileProgram(scale,summarize,moments).serve(__file__)\n"
    )
    pair = TileProgram(scale, summarize, moments)
    x = np.arange(15.0).reshape(3, 5)
    w = np.arange(5.0)
    with Worker(str(script)).connect() as peer:
        y = pair.run(w=w, x=x, block=(2, 3), workers=(peer,), reassociate=True)
        # Weight vector split into matching column intervals and sent once
        # per group of rows. Two partial sums accompany each block result.
        assert peer.sent_bytes == x.nbytes + 2 * w.nbytes
        assert peer.received_bytes == x.nbytes + 2 * 2 * 3 * 8
    np.testing.assert_array_equal(y["total"], (x * w).sum(axis=1))
    np.testing.assert_array_equal(y["second"], ((x * w) ** 2).sum(axis=1))
