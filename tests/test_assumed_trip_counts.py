"""A short loop whose count is a size: ``assume(k.m == 3)`` makes the bound a number.

With a count the compiler cannot see, a short inner loop is compiled as it is
written, one batch element at a time. With the count a number in the code, the
compiler may unroll it completely and compute several batch elements together,
which on a Horner step of degree 26 over 4,096 points made the kernel twice as
fast (about three and a half times with the host's instruction set), as fast
as C written with the degree as a constant. How much a kernel gains depends on
its loop. The schedule says so with ``assume``, which is checked at every
call.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import emit_code

pytest.importorskip("loopy")


@kernel
def horner(
    x: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = 0.0
        for k in a.dom:
            y[i] = y[i] * x[i] + a[k]


def test_an_assumed_count_is_a_number_in_the_code() -> None:
    assert "k <= -1 + m;" in emit_code(Schedule(horner))
    fixed = Schedule(horner).assume(horner.m == 3)
    assert "k <= 2;" in emit_code(fixed)
    assert "assume(" in "\n".join(fixed.history)
    x = np.array([-2.0, 0.0, 0.5, 3.0])
    a = np.array([2.0, -3.0, 1.0])
    y = np.empty_like(x)
    fixed.compiled()(x=x, a=a, y=y)
    np.testing.assert_array_equal(y, np.polyval(a, x))


def test_a_call_with_another_count_is_refused() -> None:
    fixed = Schedule(horner).assume(horner.m == 3).compiled()
    x = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="assumes m == 3 of its sizes, and here m = 4"):
        fixed(x=x, a=np.ones(4), y=np.empty_like(x))
