# ruff: noqa: F821
"""Textbook recurrences over an array, upward or downward, in a few registers (#934)."""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.terms import Var

from loopty import Arr, Fin, Schedule, emit_code, kernel
from loopty.ir.interpret import interpret
from loopty.ir.trace import TraceError
from loopty.schedule import IllegalCast, rewrites
from loopty.schedule.ring_buffer import _rewrite_expr_subscripts

F = np.float64
SIZES = (0, 1, 2, 3, 4, 7, 8)


@kernel
def clenshaw(c: Arr[Fin[p], F], x: Arr[Fin[n], Fin[4], F], y: Arr[Fin[n], Fin[4], F]):
    p = c.dom.size
    b: Arr[Fin[n], Fin[p + 2], Fin[4], F]
    for i in y.dom:
        for v in Fin.loop(4):
            b[i, p, v] = 0.0
            b[i, p + 1, v] = 0.0
        for k in reversed(c.dom):
            for v in Fin.loop(4):
                b[i, k, v] = c[k] + 2.0 * x[i, v] * b[i, k + 1, v] - b[i, k + 2, v]
        for v in Fin.loop(4):
            y[i, v] = b[i, 0, v] - x[i, v] * b[i, 1, v]


@kernel
def bessel(
    z2: Arr[Fin[n], Fin[4], F],
    cf: Arr[Fin[p], F],
    g: Arr[Fin[n], Fin[p + 2], Fin[4], F],
):
    p = cf.dom.size
    for i in z2.dom:
        for v in Fin.loop(4):
            g[i, p, v] = 1.0
            g[i, p + 1, v] = 0.0
        for k in reversed(cf.dom):
            for v in Fin.loop(4):
                g[i, k, v] = g[i, k + 1, v] - cf[k] * z2[i, v] * g[i, k + 2, v]
        for j in Fin.loop(p + 2):
            for v in Fin.loop(4):
                g[i, j, v] = g[i, j, v] * z2[i, v]


@kernel
def harmonics(
    a: Arr[Fin[p], Fin[p], F],
    b: Arr[Fin[p], Fin[p], F],
    w: Arr[Fin[p], Fin[p], F],
    z: Arr[Fin[n], Fin[4], F],
    r2: Arr[Fin[n], Fin[4], F],
    y: Arr[Fin[n], Fin[p], Fin[4], F],
):
    p = a.dom.size
    A: Arr[Fin[n], Fin[p], Fin[p], Fin[4], F]
    for i in r2.dom:
        for m in a.dom:
            for v in Fin.loop(4):
                A[i, m, m, v] = 1.0
                y[i, m, v] = w[m, m]
            if m + 1 < p:
                for v in Fin.loop(4):
                    A[i, m, m + 1, v] = a[m, m + 1] * z[i, v]
                    y[i, m, v] += w[m, m + 1] * A[i, m, m + 1, v]
            for d in a.dom:
                if d >= m + 2:
                    for v in Fin.loop(4):
                        A[i, m, d, v] = (
                            a[m, d] * z[i, v] * A[i, m, d - 1, v]
                            - b[m, d] * r2[i, v] * A[i, m, d - 2, v]
                        )
                        y[i, m, v] += w[m, d] * A[i, m, d, v]


def _data(k, p: int) -> tuple[dict, str]:
    rng = np.random.default_rng(p)
    x = rng.uniform(-1, 1, (3, 4))
    if k is clenshaw:
        return dict(c=rng.standard_normal(p), x=x, y=np.full((3, 4), np.nan)), "y"
    if k is bessel:
        return dict(z2=x, cf=rng.random(p), g=np.full((3, p + 2, 4), np.nan)), "g"
    a, b, w = rng.uniform(0, 1, (3, p, p))
    return dict(a=a, b=b, w=w, z=x, r2=x * x, y=np.full((3, p, 4), np.nan)), "y"


RECURRENCES = [
    pytest.param(clenshaw, "b", "k", id="clenshaw"),
    pytest.param(bessel, "g", "k", id="bessel"),
    pytest.param(harmonics, "A", "d", id="harmonics"),
]


def _plans(k, buf: str, axis: str):
    plan = Schedule(k, target="c")
    modulo = plan.ring_buffer(buf, axis, mode="modulo")
    return {
        "whole": plan,
        "registers": plan.ring_buffer(buf, axis),
        "modulo": modulo,
        "unrolled": modulo.unroll(getattr(k, axis), 3),
    }


@pytest.mark.parametrize("k, buf, axis", RECURRENCES)
def test_the_window_gives_the_values_of_the_whole_array(k, buf: str, axis: str) -> None:
    plans = {name: (s, s.compiled()) for name, s in _plans(k, buf, axis).items()}
    for name, (plan, _) in plans.items():
        assert not [f for f in plan.facts() if f.status == Status.REFUTED], name
    for p in SIZES:
        if k is clenshaw and p == 0:
            continue  # y reads b[i, 0] and b[i, 1], the start values: covered below
        want, out = _data(k, p)
        k(**want)
        assert np.isfinite(want[out]).all()
        for name, (plan, run) in plans.items():
            got, _ = _data(k, p)
            run(**got)
            np.testing.assert_allclose(got[out], want[out], atol=1e-13, err_msg=name)
            again, _ = _data(k, p)
            interpret(plan.term, again)
            np.testing.assert_allclose(again[out], want[out], atol=1e-13, err_msg=name)


def test_no_step_at_all_leaves_the_start_values() -> None:
    for plan in _plans(clenshaw, "b", "k").values():
        got, _ = _data(clenshaw, 0)
        got["y"][:] = np.nan
        plan.compiled()(**got)
        np.testing.assert_array_equal(got["y"], 0.0)


@pytest.mark.parametrize("k, buf, axis", RECURRENCES)
def test_no_modulo_and_no_long_array_is_left(k, buf: str, axis: str) -> None:
    plans = _plans(k, buf, axis)
    for name in ("registers", "unrolled"):
        code = emit_code(plans[name])
        body = code[code.index(f"void {plans[name].term.name}") :]
        assert "loopty_mod" not in body, name
        assert "%" not in body, name
        shapes = [t.axes for _, t in plans[name].term.temporaries]
        assert all(isinstance(size, int) for axes in shapes for size in axes), name


def test_the_unrolled_window_is_read_at_three_fixed_slots() -> None:
    code = emit_code(_plans(clenshaw, "b", "k")["unrolled"])
    slots = set(re.findall(r"b_ring\[([^\]]*)\]", code))
    assert slots and not any("k" in slot for slot in slots), slots


def test_an_array_of_the_caller_keeps_every_value() -> None:
    plan = Schedule(bessel, target="c").ring_buffer("g", "k")
    # The later loop scales the values it finds in g, so all of them must be there.
    got, _ = _data(bessel, 6)
    want, _ = _data(bessel, 6)
    bessel(**want)
    plan.compiled()(**got)
    np.testing.assert_allclose(got["g"], want["g"], atol=1e-14)
    # The recurrence itself takes no value from g.
    steps = [s for s in plan.term.stmts if "k" in s.inames]
    assert not any("g[" in str(s.expr) for s in steps)


# -- a window that is too short, or that misses a value ------------------------------


@pytest.mark.parametrize("mode", ["registers", "modulo"])
def test_a_short_window_is_refused_with_the_read_that_breaks_it(mode: str) -> None:
    said = (
        r"reads b\[i, p - 1 - k \+ 2, \w+\] \(k counts the steps from 0\), which was "
        r"stored 2 steps back, and a window of 2 keeps the 2 newest ones.*"
        r"smallest window is 3"
    )
    with pytest.raises(IllegalCast, match=said):
        Schedule(clenshaw).ring_buffer("b", "k", window=2, mode=mode)


@pytest.mark.parametrize("old, new", [("b_r1", "b_r2"), ("b_r2", "b_r1")])
def test_a_wrong_register_does_not_pass_the_check(monkeypatch, old, new) -> None:
    """The rewrite is checked by itself: isl compares it with the kernel's values."""
    check, planted = rewrites.rewritten, []

    def with_a_fault(before, after, record, **kw):
        def other(indices):
            from lanky.ir import Subscript

            index = indices if len(indices) > 1 else indices[0]
            return Subscript(Var(new), index)

        stmts = []
        for s in after.stmts:
            if "k" in s.inames and s.assignee.array == "b_r0":
                expr = _rewrite_expr_subscripts(s.expr, old, other)
                if str(expr) != str(s.expr):
                    planted.append(s.id)
                    s = dataclasses.replace(s, expr=expr)
            stmts.append(s)
        after = dataclasses.replace(after, stmts=tuple(stmts))
        return check(before, after, record, **kw)

    monkeypatch.setattr(rewrites, "rewritten", with_a_fault)
    with pytest.raises(IllegalCast):
        Schedule(clenshaw).ring_buffer("b", "k")
    assert planted


@pytest.mark.parametrize("slot", [0, 1])
def test_a_wrong_slot_does_not_pass_the_check(monkeypatch, slot: int) -> None:
    check, planted = rewrites.rewritten, []

    def with_a_fault(before, after, record, **kw):
        text = "b_ring"
        stmts = []
        for s in after.stmts:
            if "k" in s.inames and s.assignee.array == text:
                from lanky.ir import Subscript

                expr = _rewrite_expr_subscripts(
                    s.expr, text, lambda ix: Subscript(Var(text), (slot, *ix[1:]))
                )
                planted.append(s.id)
                s = dataclasses.replace(s, expr=expr)
            stmts.append(s)
        after = dataclasses.replace(after, stmts=tuple(stmts))
        return check(before, after, record, **kw)

    monkeypatch.setattr(rewrites, "rewritten", with_a_fault)
    with pytest.raises(IllegalCast):
        Schedule(clenshaw).ring_buffer("b", "k", mode="modulo")
    assert planted


@kernel
def callers_start(c: Arr[Fin[p], F], g: Arr[Fin[p + 2], F]):
    for k in reversed(c.dom):
        g[k] = c[k] + 2.0 * g[k + 1] - g[k + 2]


def test_start_values_of_the_caller_are_not_missed() -> None:
    said = r"g\[k \+ 1\].* reads g\[.*what the caller put there"
    with pytest.raises(IllegalCast, match=said):
        Schedule(callers_start).ring_buffer("g", "k")


@kernel
def changed_later(c: Arr[Fin[p], F], g: Arr[Fin[p + 2], F]):
    p = c.dom.size
    g[p] = 1.0
    g[p + 1] = 0.0
    for t in Fin.loop(3):
        for k in reversed(c.dom):
            g[k] = c[k] + 2.0 * g[k + 1] - g[k + 2]
        g[p] = 5.0


def test_a_start_value_that_changes_later_is_refused() -> None:
    with pytest.raises(IllegalCast):
        Schedule(changed_later).ring_buffer("g", "k")


@kernel
def adds_up(c: Arr[Fin[p], F], g: Arr[Fin[p + 1], F]):
    p = c.dom.size
    g[p] = 1.0
    for k in reversed(c.dom):
        g[k] += c[k] * g[k + 1]


def test_an_array_of_the_caller_that_is_added_to_is_refused() -> None:
    with pytest.raises(IllegalCast, match="adds to 'g'"):
        Schedule(adds_up).ring_buffer("g", "k")


@kernel
def reads_too_late(c: Arr[Fin[p], F], y: Arr[Fin[1], F]):
    p = c.dom.size
    b: Arr[Fin[p + 2], F]
    b[p] = 0.0
    b[p + 1] = 0.0
    for k in reversed(c.dom):
        b[k] = c[k] + b[k + 1] - b[k + 2]
    y[0] = b[0] + b[p]


def test_a_value_the_window_lost_is_refused_after_the_loop() -> None:
    with pytest.raises(IllegalCast, match=r"b\[p\].*cannot compact"):
        Schedule(reads_too_late).ring_buffer("b", "k")


@kernel
def reads_too_early(c: Arr[Fin[p], F], y: Arr[Fin[1], F]):
    p = c.dom.size
    b: Arr[Fin[p + 1], F]
    b[p] = 1.0
    y[0] = 0.0
    if p > 0:
        y[0] = b[p - 1]
    for k in reversed(c.dom):
        b[k] = c[k] + b[k + 1]
    y[0] += b[0]


def test_a_read_in_front_of_the_value_is_refused() -> None:
    with pytest.raises(IllegalCast):
        Schedule(reads_too_early).ring_buffer("b", "k")


# -- the loop that runs downward ------------------------------------------------------


@kernel
def suffix_sums(x: Arr[Fin[n], Fin[m], F], y: Arr[Fin[n], Fin[m + 1], F]):
    m = x.dom[0].size
    for i in x.dom:
        y[i, m] = 0.0
        for j in reversed(x.dom[i]):
            y[i, j] = y[i, j + 1] + x[i, j]


@kernel
def suffix_sums_of_five(x: Arr[Fin[5], F], y: Arr[Fin[6], F]):
    y[5] = 0.0
    for j in reversed(Fin.loop(5)):
        y[j] = y[j + 1] + x[j]


def test_a_reversed_loop_runs_from_the_last_index_to_the_first() -> None:
    for shape in ((3, 4), (2, 1), (2, 0)):
        x = np.random.default_rng(0).standard_normal(shape)
        want = np.zeros((shape[0], shape[1] + 1))
        want[:, :-1] = np.cumsum(x[:, ::-1], axis=1)[:, ::-1]
        for run in (
            suffix_sums,
            Schedule(suffix_sums, target="c").compiled(),
            Schedule(suffix_sums, target="c").ring_buffer("y", "j").compiled(),
        ):
            y = np.full_like(want, np.nan)
            run(x=x, y=y)
            np.testing.assert_allclose(y, want, atol=1e-14)
    x = np.arange(1.0, 6.0)
    five = suffix_sums_of_five
    for run in (five, Schedule(five, target="c").compiled()):
        y = np.full(6, np.nan)
        run(x=x, y=y)
        np.testing.assert_array_equal(y, [15.0, 14.0, 12.0, 9.0, 5.0, 0.0])


def test_the_steps_of_a_downward_recurrence_do_not_run_together() -> None:
    with pytest.raises(IllegalCast):
        Schedule(suffix_sums_of_five).simd(suffix_sums_of_five.j)


def test_a_sum_has_no_direction() -> None:
    from loopty import reduce_sum

    @kernel
    def total(x: Arr[Fin[n], F], y: Arr[Fin[1], F]):
        y[0] = reduce_sum(x[i] for i in reversed(x.dom))

    with pytest.raises(TraceError, match="a sum has no direction"):
        Schedule(total)


def test_a_downward_loop_over_two_names_is_refused() -> None:
    @kernel
    def two(x: Arr[Fin[n], Fin[m], F], y: Arr[Fin[n], Fin[m], F]):
        for i, j in reversed(x.dom):
            y[i, j] = x[i, j]

    with pytest.raises(TraceError, match="one loop per axis"):
        Schedule(two)


# -- Clenshaw with its two rows written by hand (#719) --------------------------------


@kernel
def rows_by_hand(c: Arr[Fin[p], F], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
    row: Arr[Fin[n], Fin[3], F]
    for i in y.dom:
        row[i, 0] = 0.0
        row[i, 1] = 0.0
        for k in reversed(c.dom):
            row[i, 2] = c[k] + 2.0 * x[i] * row[i, 1] - row[i, 0]
            row[i, 0] = row[i, 1]
            row[i, 1] = row[i, 2]
        y[i] = row[i, 1] - x[i] * row[i, 0]


def test_rows_that_change_places_by_hand_give_the_chebyshev_sum() -> None:
    c, x = np.random.default_rng(5).standard_normal(7), np.linspace(-1, 1, 5)
    plan = Schedule(rows_by_hand, target="c")
    assert not [f for f in plan.facts() if f.status == Status.REFUTED]
    y = np.full(5, np.nan)
    plan.compiled()(c=c, x=x, y=y)
    np.testing.assert_allclose(y, np.polynomial.chebyshev.chebval(x, c), atol=1e-13)


@kernel
def two_values(
    c: Arr[Fin[p], F], x: Arr[Fin[n], F], lo: Arr[Fin[n], F], hi: Arr[Fin[n], F]
):
    for i in x.dom:
        lo[i] = 0.0
        hi[i] = 1.0
    for k in c.dom:
        for i in x.dom:
            lo[i] = hi[i]
            hi[i] = c[k] * hi[i] + x[i] * lo[i]


def test_the_two_values_of_a_recurrence_may_be_moved_on_by_hand() -> None:
    plan = Schedule(two_values, target="c")
    assert not [f for f in plan.facts() if f.status == Status.REFUTED]
    c, x = np.arange(1.0, 6.0), np.linspace(0, 1, 4)
    lo, hi = np.zeros(4), np.zeros(4)
    plan.compiled()(c=c, x=x, lo=lo, hi=hi)
    np.testing.assert_allclose(hi, np.prod(c[:, None] + x, axis=0), rtol=1e-14)
    np.testing.assert_allclose(lo * (c[-1] + x), hi, rtol=1e-14)
