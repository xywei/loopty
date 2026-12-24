"""Calls and steps that used to end in an error that named nothing."""

# ruff: noqa: F821
from __future__ import annotations

import islpy as isl
import numpy as np
import pytest

from loopty import Arr, Fin, Real, Schedule, kernel, program
from loopty.backends.executor import LoopyExecutor
from loopty.backends.widths import within_int
from loopty.verify.named import as_isl_set


@kernel
def first_row(a: Arr[Fin[m], Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = a[0, i]


@kernel
def gathered(a: Arr[Fin[m], Real], ix: Arr[Fin[n], Fin[m]], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = a[ix[i]]


@kernel
def filled(a: Real, y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = a


@kernel
def filled_with_index(a: Fin[n], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = a


@kernel
def copied(_x: Arr[Fin[_m], Real], y: Arr[Fin[_m], Real]):
    for _j in y.dom:
        y[_j] = _x[_j]


@program
def copied_twice(_x: Arr[Fin[_m], Real], y: Arr[Fin[_m], Real]):
    copied(_x, y)


@kernel
def ones_on_the_diagonal(y: Arr[Fin[n], Fin[n], np.int64]):
    for i in y.dom:
        y[i, i] = 1


@kernel
def diagonal(a: Arr[Fin[n], Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = a[i, i]


# {{{ an assumption on a size no loop uses (#908)


@pytest.mark.parametrize("kern", [first_row, gathered])
def test_an_assumption_on_an_extent_no_loop_uses(kern) -> None:
    schedule = Schedule(kern, target="c").assume(kern.m <= 3)
    run = schedule.compiled()

    def call(m):
        given = {"a": np.arange(4.0 * m).reshape(m, 4), "y": np.zeros(4)}
        if kern is gathered:
            given.update(a=np.arange(1.0 * m), ix=np.array([1, 0, 1, 0]))
        run(**given)
        return given["y"].tolist()

    expected = [0.0, 1.0, 2.0, 3.0] if kern is first_row else [1.0, 0.0, 1.0, 0.0]
    assert call(2) == expected
    assert call(3) == expected
    with pytest.raises(ValueError, match="assumes m <= 3 .* here m = 4"):
        call(4)


def test_a_helper_with_int_sizes_takes_an_extent_no_loop_uses() -> None:
    unit = within_int(Schedule(first_row, target="c").kernel, ["m", "n + 1"])
    assumed = as_isl_set(unit.default_entrypoint.assumptions)
    assert not assumed.is_empty()
    assert set(assumed.get_var_names_not_none(isl.dim_type.param)) >= {
        "m", "n"
    }


# }}}


# {{{ a 0-d array for a scalar (#910)


@pytest.mark.parametrize("value", [2.0, 2, np.float32(2), np.int32(2), True])
def test_a_scalar_given_as_an_array_without_axes(value) -> None:
    native, direct, compiled = np.zeros(3), np.zeros(3), np.zeros(3)
    given = np.array(value)
    filled(given, native)
    LoopyExecutor("c").run(filled, a=given, y=direct)
    Schedule(filled, target="c").compiled()(a=given, y=compiled)
    assert native.tolist() == [float(value)] * 3
    assert direct.tolist() == native.tolist()
    assert compiled.tolist() == native.tolist()


def test_an_index_given_as_an_array_without_axes() -> None:
    run = Schedule(filled_with_index, target="c").compiled()
    y = np.zeros(3)
    run(a=np.array(1), y=y)
    assert y.tolist() == [1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="the argument a is 5"):
        run(a=np.array(5), y=y)
    with pytest.raises(ValueError, match="the argument a is .*a float"):
        run(a=np.array(1.0), y=y)


def test_an_array_with_axes_is_not_a_scalar() -> None:
    run = Schedule(filled, target="c").compiled()
    with pytest.raises(TypeError, match="the argument a is an array, .*pass a number"):
        run(a=np.array([2.0]), y=np.zeros(3))
    with pytest.raises(ValueError, match=r"a is an array .*pass a\.item\(\)"):
        LoopyExecutor("c").run(filled, a=np.array([2.0]), y=np.zeros(3))


# }}}


def test_compiled_of_a_wasm_schedule_names_the_call_to_make() -> None:
    """#914."""
    with pytest.raises(NotImplementedError, match=r"compile_wasm\(schedule\)"):
        Schedule(filled, target="wasm").compiled()


# {{{ names that start with an underscore (#789)


def test_a_private_name_has_its_long_form() -> None:
    with pytest.raises(AttributeError, match=r"write copied\.arrays\._x"):
        _ = copied._x
    with pytest.raises(AttributeError, match=r"copied\.loops\._j"):
        _ = copied._j
    with pytest.raises(AttributeError, match=r"copied_twice\.copied\.arrays\._x$"):
        _ = copied_twice.copied._x
    assert not hasattr(copied, "_nothing")
    assert not hasattr(copied.loops, "_k")
    assert str(copied.arrays._x) == "copied.arrays._x"
    assert str(copied.y.loops._j) == "copied.y.loops._j"
    schedule = Schedule(copied, target="c").split(copied.loops._j, 4)
    schedule = schedule.assume(copied.sizes._m <= 100)
    assert "copied.loops._j, 4" in repr(schedule)
    y = np.zeros(9)
    schedule.compiled()(_x=np.arange(9.0), y=y)
    assert y.tolist() == list(range(9))


# }}}


# {{{ size 0 (#781, #782)


@pytest.mark.parametrize("n", [0, 5])
def test_a_waterfall_of_an_array_with_two_axes(n) -> None:
    schedule = Schedule(ones_on_the_diagonal, target="c")
    program = schedule.tile_waterfall("i", widths=(4, 2, 1))
    y = np.zeros((n, n), np.int64)
    program.run(y=y, executor="c")
    assert y.tolist() == np.eye(n, dtype=np.int64).tolist()


@pytest.mark.parametrize("n", [0, 5])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_packed_array(n, compiled) -> None:
    schedule = Schedule(diagonal, target="c").pack(
        diagonal.a, tile=(4, 4), micro_tile=(2, 2)
    )
    a, y = np.arange(1.0 * n * n).reshape(n, n), np.zeros(n)
    if compiled:
        schedule.compiled()(a=a, y=y)
    else:
        LoopyExecutor("c").run(schedule, a=a, y=y)
    assert y.tolist() == np.diag(a).tolist()


# }}}
