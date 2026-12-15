"""Distributed translation checks and end-to-end typed worker execution."""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
import pytest
from benchmarks.fixtures import row_partition, stencil_halo
from benchmarks.fixtures.smooth_signal import smooth
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.distributed import advance
from loopty.stdlib.execution import evaluate
from loopty.stdlib.workers import Worker


@kernel
def position(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i] + i


@kernel
def skip_first(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if i > 0:
            y[i] = x[i]


def test_translate_requires_same_formula_and_guard():
    x = np.arange(8.0)
    with pytest.raises(ValueError, match="index or extent"):
        evaluate(position, x=x, workers=(None, None))
    with pytest.raises(ValueError, match="local bounds"):
        evaluate(skip_first, x=x, workers=(None, None))
    with pytest.raises(ValueError, match="bare"):
        evaluate(Schedule(smooth), x=x, workers=(None, None))
    with pytest.raises(ValueError, match="at least one"):
        evaluate(smooth, x=x, workers=())
    with pytest.raises(ValueError, match="cuts"):
        advance(smooth, x, workers=(None, None), steps=1, cuts=(0, 6, 9))
    with pytest.raises(ValueError, match="same-type"):
        advance(row_partition.usage, x, workers=(None,), steps=1)


def test_two_inputs_with_uneven_rows():
    start, end = row_partition.readings()
    with Worker(row_partition.__file__).connect() as peer:
        y = evaluate(row_partition.usage, end=end, start=start, workers=(None, peer))
        assert (peer.sent_bytes, peer.received_bytes) == (96, 48)
    np.testing.assert_array_equal(y, end - start)


@pytest.mark.parametrize("cuts", [(0, 2, 2, 8), (0, 1, 7, 8), (0, 4, 5, 8)])
def test_short_and_idle_strips(cuts):
    x = np.arange(8.0)
    expected = x.copy()
    for _ in range(3):
        expected = evaluate(smooth, x=expected)
    np.testing.assert_array_equal(
        advance(smooth, x, workers=(None,) * 3, steps=3, cuts=cuts), expected
    )


def test_old_generation_shared_across_processes():
    x = np.arange(22.0).reshape(11, 2)
    k = stencil_halo.diffuse
    with (
        Worker(stencil_halo.__file__).connect() as a,
        Worker(stencil_halo.__file__).connect() as b,
    ):
        y = advance(k, x, workers=(a, b), steps=3)
        # Each peer sends one row per step and its strip once at the end.
        assert a.received_bytes + b.received_bytes == x.nbytes + 6 * x[0].nbytes
        once = evaluate(k, old=x, workers=(None, b))
    np.testing.assert_array_equal(once, evaluate(k, old=x))
    expected = x
    for _ in range(3):
        expected = evaluate(k, old=expected)
    np.testing.assert_array_equal(y, expected)


def test_release_successful_sibling_on_error():
    # Both strips use the same connection here. Only the first update succeeds.
    with Worker(stencil_halo.__file__).connect() as peer:
        # Use an explicit second worker proxy to trigger the error reliably.
        class Broken:
            put = peer.put
            release = peer.release

            def invoke(self, operation, *args, keep=False):
                if keep:
                    raise RuntimeError("interrupted")
                return peer.invoke(operation, *args)

        with pytest.raises(RuntimeError, match="interrupted"):
            advance(
                stencil_halo.diffuse,
                np.ones((11, 2)),
                workers=(peer, Broken()),
                steps=1,
            )
        assert not peer._slots
