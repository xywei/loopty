"""``loopty.stdlib.special``: the exponential integral and Owen's T, in both runs.

Neither function is in any target's library, so each is written from its
formulas with a fixed number of operations: a series by Horner's rule, a
continued fraction from the bottom, Gauss-Legendre over a table. The tests
hold the accuracy the module states against mpmath at 50 digits, show that
the functions trace (a fixed Python loop carrying a value is straight-line
code, a choice by the argument a select that branches nothing), and compare
the compiled run with the native one.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.stdlib.special import ein, exp1, owens_t
from loopty.verify.faithful import KIND

pytest.importorskip("loopy")
mpmath = pytest.importorskip("mpmath")


@kernel
def special_values(
    x: Arr[Fin[n], Real],  # noqa: F821
    h: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[n], Real],  # noqa: F821
    e1: Arr[Fin[n], Real],  # noqa: F821
    t: Arr[Fin[n], Real],  # noqa: F821
):
    """E_1 of every x, and Owen's T of every (h, a)."""
    for i in x.dom:
        e1[i] = exp1(x[i])
        t[i] = owens_t(h[i], a[i])


def exp1_reference(x: float) -> float:
    with mpmath.workdps(50):
        return float(mpmath.e1(mpmath.mpf(x)))


def owens_t_reference(h: float, a: float) -> float:
    with mpmath.workdps(50):
        h, a = mpmath.mpf(h), mpmath.mpf(a)
        # break points crowd towards zero, where the integrand's mass is
        points = [mpmath.mpf(0)] + [a * mpmath.mpf(10) ** -k for k in range(8, -1, -1)]
        value = mpmath.quad(
            lambda s: mpmath.exp(-h * h * (1 + s * s) / 2) / (1 + s * s), points
        )
        return float(value / (2 * mpmath.pi))


X_POINTS = np.concatenate([
    [1e-300, 1e-12, 1e-6, 0.01, 0.1, 0.5, 0.999, 1.0, 1.0 + 1e-12, 1.001, 1.5, 2.0],
    np.geomspace(2.5, 700.0, 25),
])

H_POINTS = (0.0, 1e-8, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 40.0)
A_POINTS = (1e-8, 0.01, 0.3, 0.999, 1.0, 1.001, 2.0, 10.0, 1e3, 1e6)


def test_exp1_relative_error_on_its_range() -> None:
    worst = 0.0
    for x in X_POINTS:
        got = float(exp1(np.float64(x)))
        want = exp1_reference(float(x))
        if want == 0.0:
            assert got == 0.0
            continue
        worst = max(worst, abs(got - want) / abs(want))
    assert worst <= 1e-15, worst


def test_ein_is_exp1_plus_gamma_plus_log_without_the_singularity() -> None:
    assert ein(0.0) == 0.0
    with mpmath.workdps(50):
        for x in (1e-12, 1e-3, 0.5, 1.0, 1.5, 3.0, 12.0, 200.0):
            want = float(mpmath.e1(x) + mpmath.euler + mpmath.log(x))
            assert abs(float(ein(np.float64(x))) - want) <= 1e-15 * abs(want), x


def test_owens_t_error_on_its_range() -> None:
    for h in H_POINTS:
        for a in A_POINTS:
            for sign_h, sign_a in ((1, 1), (-1, -1)):
                got = float(owens_t(np.float64(sign_h * h), np.float64(sign_a * a)))
                want = sign_a * owens_t_reference(h, a)
                allowed = max(1e-15 * abs(want), 1e-17)
                assert abs(got - want) <= allowed, (h, a, got, want)


def test_owens_t_closed_forms() -> None:
    # T(0, a) = atan(a) / (2 pi), T(h, 1) = Phi(h) (1 - Phi(h)) / 2.
    for a in (0.25, 1.0, 3.0):
        assert owens_t(0.0, a) == pytest.approx(np.arctan(a) / (2 * np.pi), rel=1e-15)
    q = 0.5 * float(mpmath.erfc(1.5 / mpmath.sqrt(2)))
    assert owens_t(1.5, 1.0) == pytest.approx(0.5 * q * (1 - q), rel=1e-15)


def test_they_trace_and_compile_without_a_loop_that_waits() -> None:
    term = special_values.term
    assert len(term.stmts) == 2  # one statement each: no branch was run twice
    code = emit_code(special_values)
    assert "while" not in code and " ? " in code
    assert "erfc(" in code and "exp(" in code and "log(" in code


def test_compiled_agrees_with_native() -> None:
    rng = np.random.default_rng(7)
    size = 64
    half = size // 2
    x = np.concatenate([rng.uniform(1e-3, 1.0, half), rng.uniform(1.0, 45.0, half)])
    h = rng.uniform(-9.0, 9.0, size)
    steep = rng.uniform(-50.0, 50.0, size)
    a = np.where(rng.random(size) < 0.5, rng.uniform(-1.0, 1.0, size), steep)
    inputs = {
        "x": Arr.from_numpy(x), "h": Arr.from_numpy(h), "a": Arr.from_numpy(a),
        "e1": Arr.zeros(size), "t": Arr.zeros(size),
    }
    schedule = Schedule(special_values)
    fact = LoopyExecutor().differential(special_values, schedule, inputs)
    assert fact.status is Status.TESTED, fact.provenance
    (faithful,) = [f for f in special_values.facts() if f.kind == KIND]
    assert faithful.status is Status.TESTED, faithful.provenance
    native = {k: Arr.from_numpy(v.numpy().copy()) for k, v in inputs.items()}
    special_values(**native)
    compiled = LoopyExecutor().run(
        special_values, x=x, h=h, a=a, e1=np.zeros(size), t=np.zeros(size)
    )
    # The same operations in the same order, and the same library calls.
    np.testing.assert_array_max_ulp(compiled["e1"], native["e1"].numpy(), 2)
    np.testing.assert_allclose(
        compiled["t"], native["t"].numpy(), rtol=1e-14, atol=1e-18
    )


def test_scipys_exp1_and_owens_t_of_a_traced_value_name_loopty_special() -> None:
    special = pytest.importorskip("scipy.special")
    from loopty.ir.trace import TraceError

    @kernel
    def scipys_exp1(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            y[i] = special.exp1(x[i])

    @kernel
    def scipys_owens_t(
        h: Arr[Fin[n], Real],  # noqa: F821
        a: Arr[Fin[n], Real],  # noqa: F821
        t: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in t.dom:
            t[i] = special.owens_t(h[i], a[i])

    for traced, name in ((scipys_exp1, "exp1"), (scipys_owens_t, "owens_t")):
        with pytest.raises(TraceError) as caught:
            traced.trace()
        message = str(caught.value)
        assert f"the ufunc {name} of a traced value at test_special.py:" in message
        assert f"from loopty.stdlib.special import {name}" in message
        assert "@library" not in message
