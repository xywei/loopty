"""A literal kept by its bits reaches loopy as integers loopy can type.

Two literals that pymbolic finds equal, ``1.0`` in ``(k - 1.0)`` and ``1`` in
``p[k - 1]``, are kept apart by their bits
(:class:`loopty.ir.operations.ScalarLiteral`).
loopy types those bits as an integer constant and refuses one past ``int64``,
so a kernel with a negative real literal kept so, such as the ``-1.0`` of
``k - 1.0``, stopped in loopy's type inference ("integer constant
'13830554455654793216' too large", the bits of ``-1.0`` read unsigned).
"""

from __future__ import annotations

import numpy as np
import pymbolic.primitives as prim
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import LoopyExecutor
from loopty.ir.operations import ScalarLiteral

pytest.importorskip("loopy")

INT64 = np.iinfo(np.int64)


@pytest.mark.parametrize(
    "value",
    [
        np.float64(-1.0),
        np.float64(-0.0),
        np.float64(0.0),
        np.float64(1.5),
        np.float64(-np.inf),
        np.float32(-2.5),
        np.int8(-128),
        np.uint64(2**64 - 1),
        np.int64(-(2**63)),
        np.complex64(-1.0 - 2.0j),
        np.complex128(-1.0 + 0.0j),
        np.complex128(-3.0 - 4.0j),
    ],
    ids=repr,
)
def test_a_literal_is_kept_in_words_loopy_types(value) -> None:
    literal = ScalarLiteral.of(value)
    child = literal.child
    words = child.children if isinstance(child, prim.Sum) else (child,)
    assert all(INT64.min <= word <= INT64.max for word in words)
    back = literal.value
    assert back.dtype == value.dtype
    assert back.tobytes() == value.tobytes()


def test_a_negative_zero_and_a_zero_stay_two_literals() -> None:
    assert ScalarLiteral.of(np.float64(-0.0)) != ScalarLiteral.of(np.float64(0.0))


@kernel
def recurrence(
    h: Arr[Fin[4], Fin[n], Real],  # noqa: F821
    p: Arr[Fin[14], Fin[n], Real],  # noqa: F821
):
    """A three-term recurrence whose coefficients are real in its index ``k``."""
    for k, a in p.dom:
        if k == 0:
            p[k, a] = h[0, a]
        elif k == 1:
            p[k, a] = h[1, a] - 0.5 * h[2, a] * p[0, a]
        else:
            p[k, a] = (
                h[1, a]
                + 0.5 * (1.0 - 2.0 * k) * h[2, a] * p[k - 1, a]
                - (k - 1.0) * h[3, a] * p[k - 2, a]
            ) / k


def _arrays() -> dict:
    rng = np.random.default_rng(7)
    return {"h": rng.normal(size=(4, 5)), "p": np.zeros((14, 5))}


def test_a_negative_real_literal_beside_an_equal_integer_builds() -> None:
    native = _arrays()
    recurrence(**native)
    compiled = _arrays()
    LoopyExecutor().run(recurrence, **compiled)
    assert np.array_equal(native["p"], compiled["p"])


def test_a_compiled_call_of_it_builds_for_the_host() -> None:
    call = Schedule(recurrence).with_host_isa().compiled()
    native = _arrays()
    recurrence(**native)
    compiled = _arrays()
    call(**compiled)
    np.testing.assert_allclose(compiled["p"], native["p"], rtol=1e-13, atol=0)
