"""Tabulate: coefficients, the sampled bound, the table row, the fallback, refusals."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.math import exp, log
from loopty.schedule.tabulate import (
    IllegalTabulate,
    coefficients,
    evaluate,
    function_name,
    panels_within,
    sample_bound,
    table_check,
)

mpmath = pytest.importorskip("mpmath")


@kernel
def expo(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Twice the exponential of each element."""
    for i in y.dom:
        y[i] = exp(x[i]) * 2.0


@kernel
def expo_exact(
    x: Arr[Fin[n], Real.exact],  # noqa: F821
    y: Arr[Fin[n], Real.exact],  # noqa: F821
):
    """The same, compared bit for bit."""
    for i in y.dom:
        y[i] = exp(x[i]) * 2.0


@kernel
def logarithm(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The logarithm of each element."""
    for i in y.dom:
        y[i] = log(x[i])


@kernel
def scaled(
    a: Arr[Fin[ne], Real],  # noqa: F821
    b: Arr[Fin[nq], Real],  # noqa: F821
    y: Arr[Fin[ne], Fin[nq], Real],  # noqa: F821
):
    """A plain assignment with a call: ``exp(a[e])`` scaled by ``b[q]``."""
    for e in y.dom:
        for q in y.dom[e]:
            y[e, q] = exp(a[e]) * b[q]


@kernel
def scaled_exact(
    a: Arr[Fin[ne], Real.exact],  # noqa: F821
    b: Arr[Fin[nq], Real.exact],  # noqa: F821
    y: Arr[Fin[ne], Fin[nq], Real.exact],  # noqa: F821
):
    """The same, compared bit for bit."""
    for e in y.dom:
        for q in y.dom[e]:
            y[e, q] = exp(a[e]) * b[q]


def tabled(degree: int = 10, panels: int = 16) -> Schedule:
    return Schedule(expo).tabulate(
        expo.y, exp, domain=(-4.0, 0.0), degree=degree, panels=panels
    )


# {{{ the coefficients and the bound


def test_the_coefficients_are_the_same_bits_every_time() -> None:
    first = coefficients("exp", -2.0, 0.0, 8, 4)
    again = coefficients("exp", -2.0, 0.0, 8, 4)
    for label in ("ends", "centers", "scales", "coefficients"):
        mine, theirs = getattr(first, label), getattr(again, label)
        assert np.array_equal(mine.view(np.uint64), theirs.view(np.uint64)), label


def test_the_sampled_bound_holds_on_a_dense_grid() -> None:
    panels = coefficients("exp", -4.0, 0.0, 10, 16)
    bound = sample_bound(panels, contraction=False)
    assert bound.points > 0
    worst = 0.0
    with mpmath.workprec(113):
        for x in np.linspace(-4.0, 0.0, 4001):
            got = evaluate(panels, float(x))
            worst = max(worst, float(abs(mpmath.mpf(got) - mpmath.exp(mpmath.mpf(x)))))
    assert worst <= bound.claimed, (worst, bound)


def test_more_panels_meet_a_tighter_bound() -> None:
    table, bound = panels_within("exp", -1.0, 0.0, 6, 1e-13, contraction=False)
    assert table.panels & (table.panels - 1) == 0, "a power of two"
    assert bound.claimed <= 1e-13


def test_a_function_is_named_as_the_term_calls_it() -> None:
    assert function_name(exp) == "exp"
    assert function_name("arcsin") == "asin"
    with pytest.raises(IllegalTabulate, match="high-precision reference"):
        function_name("bessel_j0")


# }}}


# {{{ the step and its rows


def test_the_bound_row_is_tested_with_the_points_it_reached() -> None:
    facts = {fact.kind: fact for fact in tabled().facts()}
    bound = facts["tabulation-bound"]
    assert bound.status is Status.TESTED
    assert bound.provenance["goal_reached"] > 0
    assert "within" in bound.statement and "absolute" in bound.statement
    table = facts["tabulation-table"]
    assert table.status is Status.DECIDED, table.provenance
    assert facts["exactness"].status is Status.DECIDED


def test_one_flipped_bit_of_a_coefficient_is_found() -> None:
    schedule = tabled()
    rows = schedule.__dict__["_tabulates"][-1]
    done = rows.done
    assert table_check(done) is None
    flipped = done.panels.coefficients.copy()
    flipped.view(np.uint64)[0, 0] ^= 1
    broken = dataclasses.replace(
        done, panels=dataclasses.replace(done.panels, coefficients=flipped)
    )
    assert table_check(broken) is not None


def test_the_output_becomes_approx() -> None:
    assert "y" in tabled().rewritten


def test_an_exact_output_is_refused() -> None:
    with pytest.raises(IllegalTabulate, match="compared exact"):
        Schedule(expo_exact).tabulate(
            expo_exact.y, exp, domain=(-4.0, 0.0), degree=8, panels=8
        )


def test_a_table_an_exact_output_reads_is_not_tabulated() -> None:
    # the table's own element type is approx, and y, which reads it, is not
    fast = Schedule(scaled_exact).precompute(
        scaled_exact.y, over=(scaled_exact.e,), name="G"
    )
    assert "G" in {table.name for table in fast.precomputed}
    with pytest.raises(IllegalTabulate, match="compared exact"):
        fast.tabulate(fast.G, exp, domain=(-4.0, 0.0), degree=8, panels=8)


def test_a_tabulated_table_makes_what_reads_it_approx() -> None:
    fast = Schedule(scaled).precompute(scaled.y, over=(scaled.e,), name="G")
    tabled = fast.tabulate(fast.G, exp, domain=(-4.0, 0.0), degree=8, panels=8)
    assert {"G", "y"} <= tabled.rewritten
    said = [fact.statement for fact in tabled.facts() if fact.kind == "exactness"]
    assert any("G is compared at approx" in text for text in said), said
    assert any(
        "y is compared at approx" in text and "reads G" in text for text in said
    ), said


def test_a_function_the_statement_does_not_call_is_refused() -> None:
    with pytest.raises(IllegalTabulate, match="calls log of one double nowhere"):
        Schedule(expo).tabulate(expo.y, log, domain=(0.5, 2.0), degree=8, panels=8)


def test_a_domain_the_function_is_not_real_on_is_refused() -> None:
    with pytest.raises(IllegalTabulate, match="not"):
        Schedule(logarithm).tabulate(
            logarithm.y, log, domain=(-1.0, 1.0), degree=8, panels=8
        )


def test_panels_and_within_are_one_or_the_other() -> None:
    with pytest.raises(IllegalTabulate, match="one\\s+of them"):
        Schedule(expo).tabulate(expo.y, exp, domain=(-4.0, 0.0), degree=8)


# }}}


# {{{ what the compiled code computes


def _run(schedule: Schedule, x: np.ndarray) -> np.ndarray:
    from loopty.backends.executor import LoopyExecutor

    out = LoopyExecutor().run(
        schedule, x=Arr.from_numpy(x.copy()), y=Arr.zeros(x.shape)
    )
    return np.ascontiguousarray(out["y"])


def test_outside_the_domain_the_call_itself_runs_bit_for_bit() -> None:
    x = np.array([-7.5, -4.000001, 0.5, 3.0, np.nan, np.inf, -np.inf, 1e-300])
    got = _run(tabled(), x)
    want = _run(Schedule(expo), x)
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64))


def test_inside_the_domain_the_compiled_table_is_the_binary64_evaluation() -> None:
    schedule = tabled()
    done = schedule.__dict__["_tabulates"][-1].done
    x = np.linspace(-4.0, 0.0, 257)
    got = _run(schedule, x)
    want = np.array([2.0 * evaluate(done.panels, float(value)) for value in x])
    # where the compiler contracts, a multiply-add may round once
    assert np.max(np.abs(got - want)) <= 8 * np.spacing(2.0)


def test_the_table_agrees_with_the_native_run_at_approx() -> None:
    from loopty.backends.executor import LoopyExecutor

    rng = np.random.default_rng(0)
    data = {
        "x": Arr.from_numpy(rng.uniform(-6.0, 1.0, size=64)),
        "y": Arr.zeros(64),
    }
    fact = LoopyExecutor().differential(expo, tabled(), data)
    assert fact.status.value == "tested", fact.provenance


# }}}
