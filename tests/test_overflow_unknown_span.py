"""Exact loop arithmetic the call's sizes do not bound is never taken to fit.

Python computes loop arithmetic exactly and the compiled kernel in C's type,
so the compiled run is refused where the value leaves that type (#139). The
check used to accept two cases it could not answer: a loop whose bound no
size fixes, the length of a ragged row, and a value it found no bound of,
``abs`` of loop arithmetic. In both the compiled run wrapped round and
returned a value the native run does not compute. Each is now refused unless
the value is shown to fit, with what it could not show and the fix.
"""

from __future__ import annotations

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
import pytest
from lanky.prelude import Nat, Real
from lanky.terms import Var

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.compiled import Rows
from loopty.backends.executor import LoopyExecutor
from loopty.verify.refusal import _integer_overflow


@kernel
def ragged_fifth(cnt: Arr[Fin[n], Nat], y: Arr[Fin[n], Fin[cnt], Real]):  # noqa: F821
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = 1.0 * j ** 5


@kernel
def ragged_shift(cnt: Arr[Fin[n], Nat], y: Arr[Fin[n], Fin[cnt], Real]):  # noqa: F821
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = 1.0 * (j << 62)


@kernel
def ragged_square(cnt: Arr[Fin[n], Nat], y: Arr[Fin[n], Fin[cnt], Real]):  # noqa: F821
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = 1.0 * (j * j + i)


@kernel
def absolute_fifth(y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = 1.0 * abs(i - 3) ** 5


def _ragged(counts: list[int]) -> dict:
    cnt = np.array(counts, dtype=np.int64)
    return {"cnt": cnt, "y": Arr.ragged(cnt)}


def _rows(arguments: dict) -> dict:
    y = arguments["y"]
    rows = Rows(y.numpy(), offsets=np.asarray(y.offsets, np.int32))
    return {**arguments, "y": rows}


@pytest.mark.parametrize(
    ("kern", "written", "first"),
    [(ragged_fifth, r"j\*\*5", 6209), (ragged_shift, r"j << 62", 2)],
)
@pytest.mark.parametrize("counts", [[6210], [3, 0, 2]])
def test_arithmetic_of_a_ragged_loop_is_refused_unless_it_fits(
    kern, written, first, counts
):
    # 6209**5 and 1 << 62 leave int64, and the compiled run wrapped round
    # where the native one computes them exactly. The row lengths are the
    # data's, which a call's sizes do not fix, so a short row is refused too.
    message = (
        rf"cannot show that {written} at .* fits a signed 64-bit integer "
        rf"\(outside int64 at j = {first}, a point the loops reach for some "
        r"value of cnt\[i\], which the call's sizes do not fix\)"
    )
    arguments = _ragged(counts)
    before = arguments["y"].numpy().copy()
    with pytest.raises(OverflowError, match=message):
        LoopyExecutor().run(kern, **arguments)
    assert np.array_equal(arguments["y"].numpy(), before)
    with pytest.raises(OverflowError, match=message):
        Schedule(kern).compiled()(**_rows(_ragged(counts)))


def test_arithmetic_of_a_ragged_loop_that_fits_is_accepted():
    # j * j + i stays below 2**62 + 2**31 over every row length int32 holds.
    native = _ragged([4, 0, 3])
    ragged_square(**native)
    compiled = _ragged([4, 0, 3])
    LoopyExecutor().run(ragged_square, **compiled)
    assert np.array_equal(native["y"].numpy(), compiled["y"].numpy())


def test_abs_of_loop_arithmetic_is_bounded():
    # |i - 3|**5 first leaves int64 at i = 6212, where |i - 3| is 6209.
    native = {"y": np.zeros(6212)}
    absolute_fifth(**native)
    compiled = {"y": np.zeros(6212)}
    LoopyExecutor().run(absolute_fifth, **compiled)
    assert np.array_equal(native["y"], compiled["y"])
    untouched = np.full(6213, -1.0)
    with pytest.raises(
        OverflowError, match=r"cannot represent .* signed 64-bit.*at i = 6212"
    ):
        LoopyExecutor().run(absolute_fifth, y=untouched)
    assert np.all(untouched == -1.0)


def test_an_unresolved_parameter_ranges_over_the_index_type():
    j = Var("j")
    loops = isl.Set("[c] -> { [j] : 0 <= j < c }")
    witness = _integer_overflow(j**5, loops, {})
    assert witness is not None and witness.unresolved == ("c",)
    assert witness.point == "outside int64 at j = 6209"
    assert _integer_overflow(j * j, loops, {}) is None
    assert _integer_overflow(j + 1, loops, {}, bits=32) is None
    # With the parameter a size of the call, the loops are what they are.
    assert _integer_overflow(j**5, loops, {"c": 6209}) is None
    assert _integer_overflow(j**5, loops, {"c": 6210}).unresolved == ()


def test_an_enclosing_binder_keeps_how_it_bounds_the_loops():
    # The binder a of an outer sum is a parameter of the inner sum's points:
    # a - b over b <= a stays inside int32 for every a, so it fits.
    a, b = Var("a"), Var("b")
    loops = isl.Set("[a] -> { [b] : 0 <= b <= a }")
    assert _integer_overflow(a - b, loops, {}, bits=32) is None
    witness = _integer_overflow(a + b, loops, {}, bits=32)
    assert witness is not None and witness.unresolved == ("a",)


def test_a_value_with_no_known_bound_does_not_fit():
    i = Var("i")
    loops = isl.Set("[n] -> { [i] : 0 <= i < n }")
    unknown = prim.Call(prim.Variable("mystery"), (i,)) ** 5
    witness = _integer_overflow(unknown, loops, {"n": 4})
    assert witness is not None and witness.unbounded
    assert _integer_overflow(prim.Max((i, 3)) ** 5, loops, {"n": 4}) is None
    assert _integer_overflow(prim.If(i, i, 2) ** 5, loops, {"n": 4}) is None
