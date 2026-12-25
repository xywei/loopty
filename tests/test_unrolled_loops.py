"""Loops over a fixed count: what the author is told, and the two spellings."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, dims, kernel
from loopty.perf.cost_model import PerformanceWarning

(n,) = dims("n")


def _body(x, y, s):
    for i in x.dom:
        y[s, i] = x[i]
        y[s, i] = 2.0 * y[s, i]
        y[s, i] = y[s, i] + 1.0
        y[s, i] = y[s, i] * x[i]
        y[s, i] = y[s, i] + 3.0
        y[s, i] = y[s, i] * 0.5
        y[s, i] = y[s, i] - x[i]
        y[s, i] = y[s, i] + 0.25


def _copied():
    @kernel
    def copied(x: Arr[Fin[n], Real], y: Arr[Fin[4], Fin[n], Real]):
        for s in Fin[4]:
            _body(x, y, s)

    return copied


def _one_loop():
    @kernel
    def one_loop(x: Arr[Fin[n], Real], y: Arr[Fin[4], Fin[n], Real]):
        for s in Fin.loop(4):
            _body(x, y, s)

    return one_loop


def _wanted_copies():
    @kernel
    def wanted_copies(x: Arr[Fin[n], Real], y: Arr[Fin[4], Fin[n], Real]):
        for s in Fin.unrolled(4):
            _body(x, y, s)

    return wanted_copies


def _said(make):
    kern = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        term = kern.term
    return term, [w for w in caught if w.category is PerformanceWarning]


def test_a_long_unrolled_loop_is_reported_at_its_line():
    term, said = _said(_copied)
    assert len(term.stmts) == 32
    (warning,) = said
    text = str(warning.message)
    assert "unrolled `for s in Fin[4]` (test_unrolled_loops.py:" in text
    assert "4 times" in text
    assert "32 statements" in text
    assert "Fin.loop(4)" in text and "Fin.unrolled(4)" in text
    assert warning.filename == __file__
    with open(__file__) as source:
        assert "for s in Fin[4]:" in source.read().splitlines()[warning.lineno - 1]


def test_both_spellings_are_quiet_and_do_what_they_say():
    term, said = _said(_one_loop)
    assert (len(term.stmts), said) == (8, [])
    term, said = _said(_wanted_copies)
    assert (len(term.stmts), said) == (32, [])


def test_the_three_spellings_compute_the_same_numbers():
    x = np.linspace(-1.0, 2.0, 5)
    found = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        for make in (_copied, _one_loop, _wanted_copies):
            y = np.zeros((4, 5))
            Schedule(make()).compile_c()(x=x, y=y)
            found.append(y)
    np.testing.assert_array_equal(found[0], found[1])
    np.testing.assert_array_equal(found[0], found[2])


def test_the_environment_switch_silences_the_message(monkeypatch):
    monkeypatch.setenv("LOOPTY_NO_PERF_WARNINGS", "1")
    assert _said(_copied)[1] == []


def test_a_short_unrolled_loop_is_quiet():
    def make():
        @kernel
        def short(x: Arr[Fin[n], Real], y: Arr[Fin[4], Fin[n], Real]):
            for s in Fin[4]:
                for i in x.dom:
                    y[s, i] = x[i]

        return short

    term, said = _said(make)
    assert (len(term.stmts), said) == (4, [])


def test_nested_loops_are_named_together():
    def make():
        @kernel
        def nested(x: Arr[Fin[n], Real], y: Arr[Fin[6], Fin[6], Fin[n], Real]):
            for a in Fin[6]:
                for b in Fin[6]:
                    for i in x.dom:
                        y[a, b, i] = x[i]

        return nested

    term, said = _said(make)
    assert len(term.stmts) == 36
    (warning,) = said
    text = str(warning.message)
    assert text.index("`for a in Fin[6]`") < text.index("`for b in Fin[6]`")


def test_a_sum_over_a_fixed_count_is_no_copied_loop():
    def make():
        @kernel
        def summed(x: Arr[Fin[n], Fin[40], Real], y: Arr[Fin[n], Real]):
            for i in y.dom:
                y[i] = sum(x[i, k] for k in Fin[40])

        return summed

    term, said = _said(make)
    assert (len(term.stmts), said) == (1, [])


def test_the_points_are_python_integers_as_before():
    @kernel
    def pick(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        weights = [1.0, 2.0, 4.0]
        for i in x.dom:
            for k in Fin[3]:
                assert type(k) is int
                y[i] = weights[k] * x[i]

    assert len(pick.term.stmts) == 3
    assert Fin[3] == Fin.unrolled(3)


def test_unrolled_needs_a_fixed_count():
    assert list(Fin.unrolled(3)) == [0, 1, 2]
    with pytest.raises(TypeError, match=r"write Fin\[n\]"):
        Fin.unrolled(n)
    with pytest.raises(ValueError, match="nonnegative"):
        Fin.unrolled(-1)


def test_unroll_with_outer_only_guard_on_inner_loop():
    """Outer unroll handles inner loops that are empty in some lane (#924)."""
    from loopty import emit_code

    @kernel
    def guard_inside_inner(
        x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]
    ):
        for i in x.dom:
            x[i] = 2.0
            for j in Fin[i]:
                if i <= 1:
                    y[j] = 1.0

    @kernel
    def guard_around_inner(
        x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]
    ):
        for i in x.dom:
            x[i] = 2.0
            if i == 0:
                for j in y.dom:
                    y[j] = 1.0

    for factor in (2, 3, 4):
        for target in ("c", "wasm"):
            assert emit_code(
                Schedule(guard_inside_inner, target=target).unroll(
                    guard_inside_inner.i, factor
                )
            )
            assert emit_code(
                Schedule(guard_around_inner, target=target).unroll(
                    guard_around_inner.i, factor
                )
            )

        compiled_in = (
            Schedule(guard_inside_inner, target="c")
            .unroll(guard_inside_inner.i, factor)
            .compile_c()
        )
        compiled_out = (
            Schedule(guard_around_inner, target="c")
            .unroll(guard_around_inner.i, factor)
            .compile_c()
        )
        for length in range(1, 9):
            x1 = np.zeros(length, dtype=np.float64)
            y1 = np.zeros(length, dtype=np.float64)
            compiled_in(x=x1, y=y1)
            np.testing.assert_allclose(x1, np.full(length, 2.0))
            expected_y1 = np.zeros(length, dtype=np.float64)
            if length >= 2:
                expected_y1[0] = 1.0
            np.testing.assert_allclose(y1, expected_y1)

            x2 = np.zeros(length, dtype=np.float64)
            y2 = np.zeros(length, dtype=np.float64)
            compiled_out(x=x2, y=y2)
            np.testing.assert_allclose(x2, np.full(length, 2.0))
            np.testing.assert_allclose(y2, np.ones(length, dtype=np.float64))
