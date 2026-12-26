"""Regression tests for #966: mixed-operator commuting updates on the same cell."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import (
    Arr,
    IllegalCast,
    Schedule,
    atomic_max,
    atomic_min,
    atomic_or,
    dims,
    kernel,
)
from loopty.ir.flow import dependences as flow_dependences


def test_mixmax_reproducer_refuses_illegal_interchange() -> None:
    """Exact #966 reproducer: += and atomic_max on one cell do NOT commute."""
    n, m, p = dims("n m p")

    @kernel
    def mixmax(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    y[k] += a[i]
                    atomic_max(y, k, b[j])

    sched = Schedule(mixmax.term)
    assert len(sched._deps) > 0
    assert not flow_dependences(mixmax.term).is_empty()
    assert "agree" in sched._flow_note

    with pytest.raises(IllegalCast):
        sched.interchange(mixmax.j, mixmax.i)

    with pytest.raises(IllegalCast):
        sched.atomic(mixmax.y).on_groups(mixmax.i)

    # Base schedule still executes and matches native Python.
    a = np.array([-7, 3, 5], dtype=np.int64)
    b = np.array([4, -2, 1], dtype=np.int64)
    y_nat = np.array([0, 9], dtype=np.int64)
    y_c = np.array([0, 9], dtype=np.int64)
    mixmax(a, b, y_nat)
    sched.compiled()(a=a, b=b, y=y_c)
    np.testing.assert_array_equal(y_c, y_nat)
    np.testing.assert_array_equal(y_c, np.array([25, 25], dtype=np.int64))


def test_atomic_min_and_atomic_max_do_not_commute() -> None:
    """#966: atomic_min and atomic_max on one cell must carry dependences."""
    n, m, p = dims("n m p")

    @kernel
    def minmax(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    atomic_min(y, k, a[i])
                    atomic_max(y, k, b[j])

    sched = Schedule(minmax.term)
    assert len(sched._deps) > 0
    assert not flow_dependences(minmax.term).is_empty()
    with pytest.raises(IllegalCast):
        sched.interchange(minmax.j, minmax.i)


def test_atomic_or_mixed_with_sum_or_max_does_not_commute() -> None:
    """#966: atomic_or does not commute with += or atomic_max."""
    n, m, p = dims("n m p")

    @kernel
    def or_and_add(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    atomic_or(y, k, a[i])
                    y[k] += b[j]

    s1 = Schedule(or_and_add.term)
    assert len(s1._deps) > 0
    assert not flow_dependences(or_and_add.term).is_empty()
    with pytest.raises(IllegalCast):
        s1.interchange(or_and_add.j, or_and_add.i)

    @kernel
    def or_and_max(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    atomic_or(y, k, a[i])
                    atomic_max(y, k, b[j])

    s2 = Schedule(or_and_max.term)
    assert len(s2._deps) > 0
    assert not flow_dependences(or_and_max.term).is_empty()
    with pytest.raises(IllegalCast):
        s2.interchange(or_and_max.j, or_and_max.i)


def test_same_operator_updates_still_commute() -> None:
    """#966 positive control: matching ops (+=/-=, max/max) still commute."""
    n, m, p = dims("n m p")

    @kernel
    def sum_and_sub(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    y[k] += a[i]
                    y[k] -= b[j]

    s_sum = Schedule(sum_and_sub.term)
    assert len(s_sum._deps) == 0
    assert flow_dependences(sum_and_sub.term).is_empty()
    swapped = s_sum.interchange(sum_and_sub.j, sum_and_sub.i)
    a = np.array([-7, 3, 5], dtype=np.int64)
    b = np.array([4, -2, 1], dtype=np.int64)
    y0 = np.array([0, 9], dtype=np.int64)
    y1 = np.array([0, 9], dtype=np.int64)
    s_sum.compiled()(a=a, b=b, y=y0)
    swapped.compiled()(a=a, b=b, y=y1)
    np.testing.assert_array_equal(y0, y1)

    @kernel
    def max_and_max(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    atomic_max(y, k, a[i])
                    atomic_max(y, k, b[j])

    s_max = Schedule(max_and_max.term)
    assert len(s_max._deps) == 0
    assert flow_dependences(max_and_max.term).is_empty()
    s_max.interchange(max_and_max.j, max_and_max.i)
