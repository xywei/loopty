"""OpenMP uses the outer prefix to delimit parallel loops."""

from __future__ import annotations

import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, IllegalCast, Schedule, kernel


@kernel
def share(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i == 0:
            y[i] = x[i]
        if i > 0:
            y[i] = y[0]


@kernel
def previous(x: Arr[Fin[n], Fin[m], Real]):  # noqa: F821
    for i, j in x.dom:
        if i > 0:
            x[i, j] = x[i - 1, 0]


@pytest.mark.parametrize("method", ["simd", "parallel"])
def test_sibling_statement_order_does_not_synchronize_lanes(method):
    with pytest.raises(IllegalCast, match="writes .*read by") as error:
        getattr(Schedule(share), method)(share.i)
    assert error.value.witness[0][1]["i"] == 0
    assert error.value.witness[1][1]["i"] > 0
    assert error.value.fact.kind == "host-independence"


def test_outer_loop_joins_parallel_iterations():
    Schedule(previous).parallel(previous.j)


def test_same_lane_in_next_invocation_loses_private_window():
    from examples.fusion import burgers_rhs as k
    from examples.fusion import fused

    # The consumer in iteration j reads values from j and j-2. The latter
    # has the same lane index but belongs to the previous pair of iterations.
    pairs = fused.split(k.flux.j, 2)
    pairs.simd(k.flux.j.inner)
    window = pairs.contract(k.f, lambda j: j % 4, registers=False)
    with pytest.raises(IllegalCast, match="private window does not survive"):
        window.simd(k.flux.j.inner)
