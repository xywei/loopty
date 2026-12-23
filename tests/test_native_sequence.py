"""One native dispatch of multiple calls on the original buffers."""

# ruff: noqa: F821
from __future__ import annotations

import ctypes as ct
import gc

import numpy as np
import pytest
from benchmarks.fixtures import camera_filter, heat_pulse
from lanky.prelude import Real

import loopty.backends.compiled as compiled_module
from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.execution import sequence


@kernel
def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i] * 2.0


@kernel
def add(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in z.dom:
        z[i] = x[i] + y[i]


@kernel
def lookup(idx: Arr[Fin[k], Fin[n]], x: Arr[Fin[n], Real], y: Arr[Fin[k], Real]):
    for i in y.dom:
        y[i] = x[idx[i]]


def test_shared_validation_and_native_order(monkeypatch):
    x, increment = np.arange(7.0), np.ones(7)
    increment.flags.writeable = False
    tmp = np.zeros(7)
    first = Schedule(double).compiled().prepare(x=x, y=tmp)
    second = Schedule(add).compiled().prepare(x=tmp, y=increment, z=x)
    after_prepare = x.copy()
    checks = []
    check = compiled_module.check_buffers

    def count(buffers):
        checks.append([id(b[0]) for b in buffers])
        check(buffers)

    monkeypatch.setattr(compiled_module, "check_buffers", count)
    run = sequence(first, second)
    np.testing.assert_array_equal(x, after_prepare)
    del first, second
    gc.collect()
    x[:] = np.arange(7.0)
    assert run(repeat=3)["z"] is x
    np.testing.assert_array_equal(x, np.arange(7.0) * 8 + 7)
    assert checks == [[id(x), id(tmp), id(increment)]]


def test_each_call_keeps_its_own_sizes_and_bound_arguments():
    op = Schedule(double).compiled()
    a, b = np.arange(2.0), np.arange(7.0)
    x, y = np.zeros_like(a), np.zeros_like(b)
    run = sequence(op.prepare(x=a, y=x), op.prepare(x=b, y=y))
    a[:] += 1
    b[:] += 2
    run()
    np.testing.assert_array_equal(x, 2 * a)
    np.testing.assert_array_equal(y, 2 * b)


def test_all_guards_before_writes():
    a, b, c = np.ones(4), np.zeros(4), np.zeros(4)
    op = Schedule(double).compiled()
    run = sequence(op.prepare(x=a, y=b), op.prepare(x=b, y=c))
    b.fill(-1)
    c.flags.writeable = False
    with pytest.raises(ValueError, match="prepare again"):
        run()
    np.testing.assert_array_equal(b, -1)
    c.flags.writeable = True
    c.resize((2, 2))
    with pytest.raises(ValueError, match="prepare again"):
        run()
    np.testing.assert_array_equal(b, -1)


def test_no_inconsistent_guard_deduplication():
    a, b = np.ones(4), np.zeros(4)
    op = Schedule(double).compiled()
    first = op.prepare(x=a, y=b)
    a.flags.writeable = False
    second = op.prepare(x=a, y=b)
    with pytest.raises(ValueError, match="incompatible"):
        sequence(first, second)


def test_reject_unsupported_calls_and_counts():
    with pytest.raises(TypeError, match="prepared"):
        sequence()
    with pytest.raises(TypeError, match="prepared"):
        sequence(lambda: None)
    op = Schedule(double).compiled()
    empty = op.prepare(x=np.zeros(0), y=np.zeros(0))
    with pytest.raises(ValueError, match="direct"):
        sequence(empty)

    call = Schedule(lookup).compiled()
    indexed = call.prepare(
        idx=np.array([1], dtype=call.dtypes["idx"]), x=np.arange(3.0), y=np.zeros(1)
    )
    with pytest.raises(ValueError, match="layout-only"):
        sequence(indexed)

    direct = op.prepare(x=np.ones(4), y=np.empty(4))
    run = sequence(direct)
    for bad in (0, -1, True, 1.0, 1 << (8 * ct.sizeof(ct.c_size_t))):
        with pytest.raises(ValueError, match="positive"):
            run(repeat=bad)
    direct._bound.source = ""
    with pytest.raises(ValueError, match="FP64"):
        sequence(direct)
    direct._plain = False
    with pytest.raises(ValueError, match="direct"):
        sequence(direct)


def test_fixed_boundaries_and_repeated_diffusion():
    np.testing.assert_array_equal(heat_pulse.run(3, 1), [0, 0.25, 0])
    np.testing.assert_array_equal(heat_pulse.run(9, 2)[[0, -1]], [0, 0])


def test_camera_reuses_exactly_one_slot_after_the_final_reader():
    camera_filter.run(5, 7)
    first, last = camera_filter.walkthrough()
    assert first.lifetime.slot == [0]
    assert first.lifetime.readers == 4
    assert first.lifetime.next == [2]
    assert last.point == {"i": 1, "j": 2}
