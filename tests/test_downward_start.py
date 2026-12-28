# ruff: noqa: F821
"""Where a downward recurrence starts, and loops that run downward (#934)."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from lanky.prelude import Nat

import loopty.derive.downward as downward
from loopty import Arr, Fin, Schedule, emit_code, kernel, require
from loopty.derive import DerivationRefusal, downward_start
from loopty.ir.trace import TraceError

try:
    import mpmath
except ImportError:
    mpmath = None

F = np.float64
PAGE = Path(__file__).resolve().parents[1] / "docs" / "recurrences.md"


def step(n, z2, y1, y2):
    return y1 - z2 / ((2 * n + 1) * (2 * n + 3)) * y2


def growing(n, z2, y1, y2):
    return y1 + z2 / ((2 * n + 1) * (2 * n + 3)) * y2


def plain(n, z, y1, y2):
    """The same functions without the scaling: j[n - 1] from j[n] and j[n + 1]."""
    return (2 * n + 1) / z * y1 - y2


def f(n: int, z2, sign: int = 1):
    """j_n(z) (or i_n(z) for sign -1) divided by its first term."""
    return mpmath.hyp0f1(mpmath.mpf(2 * n + 3) / 2, -sign * z2 / 4)


def worst(one_step, start: int, last: int, points, wanted) -> mpmath.mpf:
    """The largest error of the loop from ``start``, with 60 digits."""
    out = mpmath.mpf(0)
    for x in points:
        x = mpmath.mpf(x)
        y = [mpmath.mpf(0), mpmath.mpf(1)]
        for n in range(start, 0, -1):
            y.append(one_step(mpmath.mpf(n), x, y[-1], y[-2]))
        y.reverse()
        ref = [wanted(n, x) for n in range(last + 1)]
        out = max(
            out, *(abs(y[n] * ref[0] / y[0] - ref[n]) for n in range(last + 1))
        )
    return out


@pytest.fixture
def digits():
    """Sixty digits, for the tests that compare with a reference."""
    if mpmath is None:
        pytest.skip("mpmath is not installed")
    with mpmath.workdps(60):
        yield


@pytest.mark.usefixtures("digits")
@pytest.mark.parametrize("last, top", [(0, 4), (4, 1), (8, 4), (8, 9), (32, 9)])
@pytest.mark.parametrize("tol", [1e-6, 1e-15])
def test_the_start_keeps_the_tolerance(last: int, top: int, tol: float) -> None:
    points = np.linspace(0, top, 9)
    cases = (step, 1, 1.0), (growing, -1, 4.0)
    for one_step, sign, bound in cases:
        found = downward_start(one_step, last=last, tol=tol, bound=bound, z2=(0, top))

        def wanted(n, x, sign=sign):
            return f(n, x, sign)

        assert worst(one_step, found.index, last, points, wanted) <= tol
        # it is not far above the lowest one: two or three lower and the loop is wrong
        if found.index - 3 > last:
            assert worst(one_step, found.index - 3, last, points, wanted) > tol


@pytest.mark.usefixtures("digits")
def test_the_unscaled_recurrence_starts_as_well() -> None:
    found = downward_start(plain, last=8, tol=1e-15, bound=1, z=(1, 2))

    def wanted(n, x):
        return mpmath.sqrt(mpmath.pi / 2 / x) * mpmath.besselj(n + 0.5, x)

    points = np.linspace(1, 2, 9)
    assert worst(plain, found.index, 8, points, wanted) <= 1e-15
    # y[0] is large here, and the report says how large the loop gets
    assert found.divisor > 1e20
    y = [Fraction(0), Fraction(1)]
    for n in range(found.index, 0, -1):
        y.append((2 * n + 1) * y[-1] - y[-2])
    assert found.divisor <= abs(y[-1]) <= found.largest
    assert max(map(abs, y)) <= found.largest


def test_a_start_that_is_too_low_is_refused_with_one_that_passes() -> None:
    given = dict(last=8, tol=1e-15, bound=1, z2=(0, 4))
    good = downward_start(step, **given).index
    assert downward_start(step, start=good, **given).index == good
    assert downward_start(step, start=good + 7, **given).index == good + 7
    for lower in (1, 3):
        with pytest.raises(DerivationRefusal, match=f"that passes is {good}$"):
            downward_start(step, start=good - lower, **given)
    with pytest.raises(DerivationRefusal, match="does not reach every value"):
        downward_start(step, start=8, **given)


def test_a_loop_that_starts_at_the_last_index_would_not_store_it() -> None:
    """Small arguments: the tail is tiny at once, and the start is above ``last``."""
    found = downward_start(step, last=8, tol=1e-6, bound=1, z2=(0, 1e-6))
    assert found.index == 9


@pytest.mark.usefixtures("digits")
def test_a_recurrence_whose_tail_does_not_shrink_has_no_start() -> None:
    def chebyshev(n, x, y1, y2):
        return 2 * x * y1 - y2

    with pytest.raises(DerivationRefusal, match="The tail does not shrink"):
        downward_start(chebyshev, last=8, tol=1e-15, bound=1, x=(-0.5, 0.5))
    # outside of [-1, 1] one solution dies out, and the loop finds it
    found = downward_start(chebyshev, last=8, tol=1e-15, bound=1, x=(1.5, 2))
    points = (1.5, 1.75, 2)

    def dies_out(n, x):
        return (x - mpmath.sqrt(x * x - 1)) ** n

    assert worst(chebyshev, found.index, 8, points, dies_out) <= 1e-15

    def grows(n, x):
        return mpmath.chebyt(n, x)

    assert worst(chebyshev, found.index, 8, points, grows) > 1
    assert "A solution that grows with n has no such bound" in str(found)


@pytest.mark.usefixtures("digits")
def test_a_range_where_the_division_has_no_bound_needs_the_word_of_the_caller() -> None:
    """y[0] is close to sin(z) / z, which is 0 at z = pi."""
    given = dict(last=8, tol=1e-15, bound=1)
    downward_start(step, z2=(0, 9), **given)
    with pytest.raises(DerivationRefusal, match=r"y\[0\] may be 0, for z2 from 0 to"):
        downward_start(step, z2=(0, 10), **given)
    said = downward_start(step, z2=(0, 10), divisor=0.1, **given)
    assert "assumed: abs(y[0]) >= 0.1" in str(said)
    points = [x for x in np.linspace(0, 10, 21) if abs(f(0, x)) > 0.11]
    assert worst(step, said.index, 8, points, f) <= 1e-15


@pytest.mark.usefixtures("digits")
def test_where_y0_is_small_the_loop_can_divide_by_y1() -> None:
    def above(n, z2, y1, y2):
        return step(n + 1, z2, y1, y2)

    found = downward_start(above, last=7, tol=1e-15, bound=1, z2=(9, 11))

    def wanted(n, x):
        return f(n + 1, x)

    assert worst(above, found.index, 7, np.linspace(9, 11, 9), wanted) <= 1e-15


def test_a_loop_that_may_leave_the_range_of_fp64_is_said() -> None:
    far = downward_start(plain, last=60, tol=1e-15, bound=1, z=(1e-3, 1))
    assert "which FP64 does not hold: the loop may overflow" in str(far)
    scaled = downward_start(step, last=60, tol=1e-15, bound=1, z2=(1e-6, 1))
    assert "overflow" not in str(scaled) and scaled.largest <= 2


@pytest.mark.parametrize(
    "wrong, said",
    [
        (lambda n, x, y1, y2: y1 * y2, "it multiplies two values of the recurrence"),
        (lambda n, x, y1, y2: x / y1, "it divides by a value of the recurrence"),
        (lambda n, x, y1, y2: y1 - x * y2 + 1, "it adds a term without"),
        (lambda n, x, y1, y2: y1 / x, "it divides by a number that may be 0"),
        (lambda n, x, y1, y2: y1 if x > 1 else y2, "it compares values"),
        (lambda n, x, y1, y2: y1 - np.sin(x) * y2, "it stops with: "),
        (lambda n, x, y1, y2: y1 - abs(x) * y2, "it calls a function"),
        (lambda n, x, y1, y2: y1 - x**0.25 * y2, "it raises to the power 0.25"),
        (lambda n, x, y1, y2: y1 - float("nan") * y2, "it uses nan"),
    ],
)
def test_a_step_that_is_not_read_is_refused(wrong, said: str) -> None:
    with pytest.raises(DerivationRefusal, match=re.escape(said)):
        downward_start(wrong, last=4, tol=1e-8, bound=1, x=(0, 1))


def test_wrong_arguments_are_named() -> None:
    given = dict(last=4, tol=1e-8, bound=1)
    with pytest.raises(TypeError, match="the arguments z2 between n and"):
        downward_start(step, z=(0, 1), **given)
    with pytest.raises(ValueError, match="runs downward"):
        downward_start(step, z2=(1, 0), **given)
    with pytest.raises(ValueError, match="not a range of finite numbers"):
        downward_start(step, z2=(0, np.inf), **given)
    for name, value in (("last", -1), ("tol", 0.0), ("bound", -1), ("start", 2.5)):
        with pytest.raises(ValueError, match=name):
            downward_start(step, z2=(0, 1), **{**given, name: value})


@pytest.mark.parametrize("x", [Fraction(1, 3), Fraction(-7), Fraction(2) ** -400])
def test_rounding_is_outward(x: Fraction) -> None:
    third = x / 3**200
    low, high = downward._short(third, False), downward._short(third, True)
    assert low <= third <= high
    assert high - low <= abs(third) / 2**90


@pytest.mark.parametrize(
    "x, up, text",
    [
        (Fraction(1, 3), True, "0.34"),
        (Fraction(1, 3), False, "0.33"),
        (Fraction(999, 1000), True, "1"),
        (Fraction(1, 10**30), True, "1e-30"),
        (Fraction(1234567), False, "1.2e6"),
        (Fraction(10) ** 400, True, "1e400"),
        (Fraction(0), True, "0"),
    ],
)
def test_numbers_are_said_rounded_to_the_safe_side(x, up: bool, text: str) -> None:
    assert downward._say(x, up) == text


def test_the_rule_is_proved() -> None:
    found = downward_start(step, last=8, tol=1e-15, bound=1, z2=(0, 4))
    said = "proved in Lean, lanky.known.downward_recurrence_start"
    assert found.evidence == said
    assert f"rule: {said}" in str(found)


# {{{ the kernel of the page


@kernel
def bessel(
    start: Nat,
    z2: Arr[Fin[m], Fin[8], F],
    f0: Arr[Fin[m], Fin[8], F],
    y: Arr[Fin[m], Fin[p], Fin[8], F],
):
    require(start >= 0)
    p = y.dom[0].size
    t: Arr[Fin[m], Fin[start + 2], Fin[8], F]
    for i in z2.dom:
        for v in Fin.loop(8):
            t[i, start, v] = 1.0
            t[i, start + 1, v] = 0.0
        for n in reversed(Fin[start]):
            for v in Fin.loop(8):
                t[i, n, v] = step(n + 1, z2[i, v], t[i, n + 1, v], t[i, n + 2, v])
            if n < p:
                for v in Fin.loop(8):
                    y[i, n, v] = t[i, n, v]
        for n in Fin[p]:
            for v in Fin.loop(8):
                y[i, n, v] = y[i, n, v] * f0[i, v] / t[i, 0, v]


def _bessel(plan, start: int, last: int = 8) -> np.ndarray:
    z = np.linspace(0.125, 2.0, 16).reshape(2, 8)
    y = np.full((2, last + 1, 8), np.nan)
    plan(start=start, z2=z * z, f0=np.sin(z) / z, y=y)
    want = np.empty_like(y)
    for i, n, v in np.ndindex(y.shape):
        want[i, n, v] = f(n, mpmath.mpf(z[i, v]) ** 2)
    return np.abs(y - want).max()


@pytest.mark.usefixtures("digits")
def test_the_kernel_gives_the_bessel_functions_in_fp64() -> None:
    start = downward_start(step, last=8, tol=1e-15, bound=1, z2=(0, 4)).index
    window = Schedule(bessel, target="c").ring_buffer(bessel.t, bessel.n[0])
    code = emit_code(window)
    assert "t_r2[" in code and "%" not in code and "alloc" not in code
    for plan in (
        bessel,
        window.compiled(),
        window.split(bessel.i, 2).compiled(),
        window.split(bessel.v[1], 4).compiled(),
    ):
        assert _bessel(plan, start) < 4e-15
        # a start that is refused gives wrong digits in the kernel as well
        assert _bessel(plan, start - 4) > 1e-13


def test_the_window_follows_a_whole_number_that_the_kernel_takes() -> None:
    """``t[i, start]`` in front of the loop stopped with UnknownVariableError: start."""

    @kernel
    def halves(start: Nat, y: Arr[Fin[1], F]):
        t: Arr[Fin[start + 1], F]
        t[start] = 1.0
        for n in reversed(Fin[start]):
            t[n] = 0.5 * t[n + 1]
        y[0] = t[0]

    plan = Schedule(halves, target="c").ring_buffer(halves.t, halves.n)
    y = np.empty(1)
    plan.compiled()(start=5, y=y)
    assert y[0] == 0.5**5


def test_the_page_shows_what_is_printed() -> None:
    page = PAGE.read_text(encoding="utf-8")
    given = dict(last=8, tol=1e-15, bound=1, z2=(0, 4))
    printed = str(downward_start(step, **given))
    if "rule: proved in Lean" in printed:
        assert f"```text\n{printed}\n```" in page
    with pytest.raises(DerivationRefusal) as refused:
        downward_start(step, start=12, **given)
    assert f"```text\n{refused.value}\n```" in page


# }}}


# {{{ reversed(Fin[n])


def test_a_fixed_or_symbolic_range_runs_downward() -> None:
    @kernel
    def tails(c: Arr[Fin[q], F], s: Arr[Fin[q + 1], F]):
        q = c.dom.size
        s[q] = 0.0
        for k in reversed(Fin[q]):
            s[k] = s[k + 1] + c[k]

    @kernel
    def written_out(c: Arr[Fin[4], F], s: Arr[Fin[5], F]):
        s[4] = 0.0
        for k in reversed(Fin[4]):
            s[k] = s[k + 1] + c[k]

    @kernel
    def unrolled(c: Arr[Fin[4], F], s: Arr[Fin[5], F]):
        s[4] = 0.0
        for k in reversed(Fin.unrolled(4)):
            s[k] = s[k + 1] + c[k]

    c = np.array([1.0, 2.0, 4.0, 8.0])
    for k in (tails, written_out, unrolled):
        for run in (k, Schedule(k, target="c").compiled()):
            s = np.empty(5)
            run(c=c, s=s)
            np.testing.assert_array_equal(s, [15, 14, 12, 8, 0])
    assert emit_code(Schedule(tails, target="c")).count("for (") == 1
    assert emit_code(Schedule(written_out, target="c")).count("for (") == 0


def test_reversed_points_outside_a_kernel() -> None:
    assert list(reversed(Fin[3])) == [2, 1, 0]
    assert list(reversed(Fin.unrolled(3))) == [2, 1, 0]
    assert list(reversed(Fin.loop(3))) == [2, 1, 0]
    assert list(reversed(Fin[0])) == []


def test_a_fixed_range_outside_a_kernel_is_lankys_own() -> None:
    """A claim with a subclass of it has no Lean statement."""
    from lanky.lean import lean_type
    from lanky.prelude import FinType

    assert type(Fin[3]) is type(Fin.unrolled(3)) is FinType
    assert lean_type(Fin[3]) == "Int"


def test_a_sum_has_no_direction() -> None:
    from loopty import reduce_sum

    @kernel
    def total(c: Arr[Fin[q], F], s: Arr[Fin[1], F]):
        q = c.dom.size
        s[0] = reduce_sum(c[k] for k in reversed(Fin[q]))

    with pytest.raises(TraceError, match="has no direction"):
        Schedule(total, target="c")


# }}}


# {{{ #934: sqrt coefficients, safe y[0]/y[1] divisor, rounding growth, SIMD window


def test_downward_start_supports_sqrt_coefficients() -> None:
    from loopty.math import sqrt as lsqrt

    def sqrt_np(n, x, y1, y2):
        return y1 - np.sqrt(x) / ((2 * n + 1) * (2 * n + 3)) * y2

    def sqrt_loopty(n, x, y1, y2):
        return y1 - lsqrt(x) / ((2 * n + 1) * (2 * n + 3)) * y2

    def sqrt_pow(n, x, y1, y2):
        return y1 - (x**0.5) / ((2 * n + 1) * (2 * n + 3)) * y2

    def sqrt_frac(n, x, y1, y2):
        return y1 - (x ** Fraction(1, 2)) / ((2 * n + 1) * (2 * n + 3)) * y2

    # For x in [0, 16], sqrt(x) is in [0, 4], matching step with z2=(0, 4)
    ref = downward_start(step, last=8, tol=1e-15, bound=1, z2=(0, 4))
    for fn in (sqrt_np, sqrt_loopty, sqrt_pow, sqrt_frac):
        got = downward_start(fn, last=8, tol=1e-15, bound=1, x=(0, 16))
        assert got.index == ref.index

    # Negative interval under sqrt is refused cleanly
    with pytest.raises(DerivationRefusal, match="may be negative"):
        downward_start(sqrt_np, last=4, tol=1e-8, bound=1, x=(-1, 4))


@pytest.mark.usefixtures("digits")
def test_downward_start_auto_selects_y1_divisor_where_y0_may_be_zero() -> None:
    # Around z = pi (z2 in [9, 11]), y[0] ~ sin(z)/z crosses 0, while y[1] stays safe
    with pytest.raises(DerivationRefusal, match=r"y\[0\] may be 0"):
        downward_start(step, last=8, tol=1e-15, bound=1, z2=(9, 11))

    auto = downward_start(
        step, last=8, tol=1e-15, bound=1, divisor_index="auto", z2=(9, 11)
    )
    assert auto.divisor_index == 1
    assert auto.divisor > 0
    assert "f[1] / y[1]" in str(auto)

    # Verify normalized loop y[n] * f[1] / y[1] stays within tol for n = 0..8
    for x in np.linspace(9, 11, 9):
        x_mp = mpmath.mpf(x)
        y = [mpmath.mpf(0), mpmath.mpf(1)]
        for n in range(auto.index, 0, -1):
            y.append(step(mpmath.mpf(n), x_mp, y[-1], y[-2]))
        y.reverse()
        ref_vals = [f(n, x_mp) for n in range(9)]
        err = max(abs(y[n] * ref_vals[1] / y[1] - ref_vals[n]) for n in range(9))
        assert err <= 1e-15


@pytest.mark.usefixtures("digits")
def test_downward_start_rounding_growth_bound() -> None:
    # FP64 rounding bound for scaled Bessel step on z2 in [0, 4]
    found64 = downward_start(step, last=8, tol=1e-12, bound=1, bits=53, z2=(0, 4))
    assert found64.rounding is not None
    assert found64.bits == 53
    assert found64.rounding > 0
    assert float(found64.tail / found64.divisor + found64.rounding) <= 1e-12
    assert "rounding (FP64):" in str(found64)
    # Empirical FP64 kernel error stays strictly below the certified rounding+tail bound
    seen = _bessel(
        Schedule(bessel, target="c").ring_buffer(bessel.t, bessel.n[0]).compiled(),
        found64.index,
    )
    assert seen <= float(found64.tail / found64.divisor + found64.rounding)

    # FP32 rounding cannot meet 1e-10 -> refused clearly
    with pytest.raises(DerivationRefusal, match="rounding growth in 24-bit"):
        downward_start(step, last=8, tol=1e-10, bound=1, bits=24, z2=(0, 4))


def test_ring_buffer_simd_register_window_lowering_check() -> None:
    from loopty.perf.budget import assert_hardware_budget

    window_simd = (
        Schedule(bessel, target="c")
        .ring_buffer(bessel.t, bessel.n[0])
        .simd(bessel.v[1])
    )
    assert window_simd.buildable == (True, "")
    code = emit_code(window_simd)
    assert "#pragma omp simd" in code
    assert "t_r2[" in code and "%" not in code and "alloc" not in code
    report = assert_hardware_budget(
        window_simd, target="avx512_cpu", allow_spills=False
    )
    assert report.fits


# }}}
