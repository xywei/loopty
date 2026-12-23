# ruff: noqa: F821
"""``alias_scratchpads`` shares cells only between windows never live together."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import Arr, Fin, Real, Schedule, kernel
from loopty.backends.executor import emit_code
from loopty.schedule.storage import UnsupportedStoragePlan


@kernel
def read_again(x: Arr[Fin[n], Real], b: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    s: Arr[Fin[n], Real]
    t: Arr[Fin[n], Fin[m], Real]
    for i in Fin[n]:
        s[i] = x[i]
        for j in Fin[m]:
            y[i] += s[i] * b[j]
            t[i, j] = y[i] + 1.0
            y[i] = t[i, j]


@kernel
def written_again(x: Arr[Fin[n], Real], b: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    s: Arr[Fin[n], Fin[m], Real]
    t: Arr[Fin[n], Fin[m], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            s[i, j] = x[i] * b[j]
            y[i] += s[i, j]
            t[i, j] = y[i] + 1.0
            y[i] = t[i, j]


@kernel
def second_kept(x: Arr[Fin[n], Real], b: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    s: Arr[Fin[n], Fin[m], Real]
    t: Arr[Fin[n], Fin[m + 1], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            s[i, j] = b[j]
            y[i] += s[i, j]
            if j == 0:
                t[i, 0] = x[i]
            y[i] += t[i, j]
            t[i, j + 1] = y[i]


def staged(fn, *, t=lambda i, j: (0, 0)) -> Schedule:
    """``fn`` with a ``__local`` window for each scratch array, one cell for ``s``."""
    s = (lambda i: 0) if fn is read_again else (lambda i, j: (0, 0))
    return (
        Schedule(fn, target="opencl")
        .contract(fn.s, s, memory="local")
        .contract(fn.t, t, memory="local")
    )


def same_as_python(schedule: Schedule, fn) -> None:
    cl = pytest.importorskip("pyopencl")
    pytest.importorskip("pyopencl.array")
    try:
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except (cl.Error, RuntimeError) as exc:
        pytest.skip(f"no OpenCL device: {exc}")
    run = schedule.compiled(queue)
    rng = np.random.default_rng(772)
    for rows, columns in ((1, 1), (1, 3), (2, 2), (5, 4)):
        x, b, y = (
            rng.integers(-3, 4, size).astype(float) for size in (rows, columns, rows)
        )
        on_device = {
            name: cl.array.to_device(queue, value)
            for name, value in {"x": x, "b": b, "y": y}.items()
        }
        run(**on_device)
        fn(x=x, b=b, y=y)
        np.testing.assert_array_equal(on_device["y"].get(), y)


@pytest.mark.parametrize("fn", [read_again, second_kept])
def test_a_value_read_in_a_later_iteration_keeps_its_cell(fn) -> None:
    placement = (lambda i, j: (0, j % 2)) if fn is second_kept else None
    windows = staged(fn, **({"t": placement} if placement else {}))
    aliased = windows.alias_scratchpads(fn.s, fn.t).on_groups(fn.i)
    code = emit_code(aliased)
    assert "s_window" in code and "t_window" in code
    assert "_shared" not in code
    same_as_python(aliased, fn)


def test_a_value_stored_again_in_each_iteration_shares_its_cell() -> None:
    fn = written_again
    aliased = staged(fn).alias_scratchpads(fn.s, fn.t).on_groups(fn.i)
    code = emit_code(aliased)
    assert "__local double s_shared[1]" in code
    same_as_python(aliased, fn)


@kernel
def in_phases(
    x: Arr[Fin[n], Real],
    b: Arr[Fin[m], Real],
    y: Arr[Fin[n], Fin[m], Real],
    z: Arr[Fin[n], Fin[m], Real],
):
    s: Arr[Fin[n], Fin[m], Real]
    t: Arr[Fin[n], Fin[m], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            s[i, j] = x[i] * b[j]
        for k in Fin[m]:
            if k == 0:
                y[i, k] = s[i, k]
            else:
                y[i, k] = s[i, k] + s[i, k - 1]
        for h in Fin[m]:
            t[i, h] = y[i, h] + 1.0
        for q in Fin[m]:
            z[i, q] = t[i, q]


def test_a_later_step_may_not_bring_shared_cells_together() -> None:
    fn = in_phases

    def fused(schedule: Schedule) -> Schedule:
        return schedule.fuse(fn.s.j, fn.y.k, fn.t.h, fn.z.q)

    windows = (
        Schedule(fn, target="opencl")
        .assume(fn.m <= 8)
        .contract(fn.s, lambda i, j: (0, j % 8), memory="local")
        .contract(fn.t, lambda i, j: (0, j % 8), memory="local")
    )
    aliased = windows.alias_scratchpads(fn.s, fn.t)
    assert "s_shared" in emit_code(aliased.on_groups(fn.i))
    with pytest.raises(UnsupportedStoragePlan, match="the same cells"):
        fused(aliased)
    late = fused(windows).alias_scratchpads(fn.s, fn.t).on_groups(fn.i)
    assert "_shared" not in emit_code(late)


def test_the_groups_may_be_made_first() -> None:
    fn = read_again
    aliased = staged(fn).on_groups(fn.i).alias_scratchpads(fn.s, fn.t)
    assert "_shared" not in emit_code(aliased)
    fn = written_again
    aliased = staged(fn).on_groups(fn.i).alias_scratchpads(fn.s, fn.t)
    assert "s_shared" in emit_code(aliased)
