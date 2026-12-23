"""A compiled kernel called again is lowered once and looked up once.

A call the loop-arithmetic refusal walk refused nothing in is not walked again
with the same sizes and integers. A ``@library`` function declared again
changes what its calls compile to, so a kernel that calls one is lowered again.

loopy makes a new executor at each ``executor()`` call, and a C executor looks
its code up again (hashing the translation unit, asking the compiler for its
version in a subprocess); loopty lowered a plain kernel again at every run.
For a kernel with hundreds of statements that was most of a second per call,
whatever the size of its arrays.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Schedule, kernel, library
from loopty.backends import executor as executor_module
from loopty.backends.executor import LoopyExecutor

pytest.importorskip("loopy")


@kernel
def axpy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):  # noqa: F821
    for i in z.dom:
        z[i] = 2.0 * x[i] + y[i]


def test_a_kernel_is_lowered_once(monkeypatch) -> None:
    import loopty.backends.lower as lower_module

    calls = []
    real = lower_module.lower_generic

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(lower_module, "lower_generic", counting)
    ex = LoopyExecutor()
    x, y = np.arange(5.0), np.ones(5)
    first = ex.run(axpy, x=x, y=y, z=np.zeros(5))["z"]
    lowered = len(calls)
    for size in (5, 9, 2):
        x, y = np.arange(float(size)), np.full(size, 3.0)
        out = ex.run(axpy, x=x, y=y, z=np.zeros(size))["z"]
        assert np.array_equal(out, 2.0 * x + y)
    assert len(calls) == lowered
    assert np.array_equal(first, 2.0 * np.arange(5.0) + 1.0)


def test_the_executor_is_made_once_per_translation_unit() -> None:
    schedule = Schedule(axpy)
    ex = LoopyExecutor()
    ex.run(schedule, x=np.ones(3), y=np.ones(3), z=np.zeros(3))
    kept = executor_module._EXECUTORS.get(id(schedule.kernel))
    assert kept is not None and kept[0] is schedule.kernel
    made = kept[1]
    out = ex.run(schedule, x=np.full(4, 2.0), y=np.zeros(4), z=np.zeros(4))["z"]
    assert executor_module._EXECUTORS[id(schedule.kernel)][1] is made
    assert np.array_equal(out, np.full(4, 4.0))


@kernel
def counter(y: Arr[Fin[n], np.int8]):  # noqa: F821
    """Loop arithmetic stored into an int8: the case the refusal walk is for."""
    for i in y.dom:
        y[i] = i


def test_the_refusal_walk_is_remembered_where_it_refused_nothing(monkeypatch) -> None:
    import loopty.verify.refusal as refusal

    calls = []
    real = refusal.refuse_where_native_does

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(refusal, "refuse_where_native_does", counting)
    monkeypatch.setattr(refusal, "_NOT_REFUSED", {})
    ex = LoopyExecutor()
    for _ in range(3):
        ex.run(axpy, x=np.ones(3), y=np.ones(3), z=np.zeros(3))
    assert len(calls) == 1
    ex.run(axpy, x=np.ones(4), y=np.ones(4), z=np.zeros(4))  # new sizes, walked again
    assert len(calls) == 2
    out = ex.run(counter, y=np.zeros(10, dtype=np.int8))["y"]
    assert out.tolist() == list(range(10))
    for _ in range(2):  # a refusal is never remembered
        with pytest.raises(Exception, match="int8|128"):
            ex.run(counter, y=np.zeros(200, dtype=np.int8))
    assert len(calls) == 5


@pytest.fixture
def registrations():
    """A library function a test declares is gone after it, as if never declared."""
    from loopty.ir.library import _REGISTRY, _VERSION

    saved = dict(_REGISTRY)
    yield
    _REGISTRY.clear()
    _REGISTRY.update(saved)
    _VERSION[0] += 1


def test_a_library_function_declared_again_between_two_runs_is_lowered_again(
    registrations, monkeypatch
) -> None:
    import loopty.backends.lower as lower_module

    calls = []
    real = lower_module.lower_generic

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(lower_module, "lower_generic", counting)

    def declare(symbol):
        @library(c=symbol, within=1e-14)
        def bessel(n: Int, x: Real) -> Real:
            return 0.0  # the reference; only the compiled run is called here

        return bessel

    bessel = declare("jn")

    @kernel
    def order_zero(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            y[i] = bessel(0, x[i])

    ex = LoopyExecutor()
    x = np.array([0.5, 1.0, 2.0])
    first = ex.run(order_zero, x=x, y=np.zeros(3))["y"]
    lowered = len(calls)
    declare("yn")  # the same function, now calling the C library's yn
    second = ex.run(order_zero, x=x, y=np.zeros(3))["y"]
    third = ex.run(order_zero, x=x, y=np.zeros(3))["y"]
    assert len(calls) == lowered + 1
    j0 = [0.9384698072408130, 0.7651976865579666, 0.22389077914123567]
    y0 = [-0.44451873350670656, 0.08825696421567696, 0.5103756726497451]
    np.testing.assert_allclose(first, j0, rtol=1e-13)
    np.testing.assert_allclose(second, y0, rtol=1e-13)
    assert np.array_equal(second, third)


def test_a_native_run_is_unaffected() -> None:
    z = Arr.zeros(3)
    axpy(x=Arr.from_numpy(np.ones(3)), y=Arr.from_numpy(np.ones(3)), z=z)
    assert np.array_equal(z.numpy(), np.full(3, 3.0))
