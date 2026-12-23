# ruff: noqa: F821
"""Every transform that checks its result refuses one isl refutes.

The transforms used to look for refuted facts among facts nobody had decided,
so no kernel could be refused. Each test here gives a transform a kernel that
reads one cell past the end of its input. The transformed kernel does so too.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    IslOracle,
    Schedule,
    decided_facts,
    derive,
    dims,
    facts_for,
    kernel,
    reduce_sum,
)
from loopty.derive import accuracy, predicates, series, structured
from loopty.derive._core import DerivationRefusal
from loopty.ir.term import placed
from loopty.migrate.verify import _check_formal_obligations
from loopty.schedule import IllegalCast

n, p = dims("n p")


@kernel
def past_the_end(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = 2.0 * x[i + 1]


@kernel
def sum_past_the_end(
    W: Arr[Fin[n], Fin[n], np.float64],
    x: Arr[Fin[n], np.float64],
    y: Arr[Fin[n], np.float64],
    z: Arr[Fin[n], np.float64],
):
    for i in y.dom:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])
    for k in z.dom:
        z[k] = x[k + 1]


@kernel
def complex_past_the_end(
    x: Arr[Fin[n], np.complex128], y: Arr[Fin[n], np.complex128]
):
    for i in y.dom:
        y[i] = x[i + 1] * x[i]


@kernel
def powers_past_the_end(
    x: Arr[Fin[n], np.float64],
    c: Arr[Fin[p], np.float64],
    out: Arr[Fin[n], np.float64],
):
    u: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for k in c.dom:
            if k == 0:
                u[i, k] = 1.0
            else:
                u[i, k] = x[i + 1] * u[i, k - 1]
        if c.dom.size > 0:
            out[i] = u[i, p - 1] + c[0]


@kernel
def series_past_the_end(
    c: Arr[Fin[p], np.float64],
    x: Arr[Fin[n], np.float64],
    y: Arr[Fin[n], np.float64],
    z: Arr[Fin[n], np.float64],
):
    for i in y.dom:
        y[i] = reduce_sum(c[k] * x[i] ** k for k in Fin[p])
    for i in z.dom:
        z[i] = x[i + 1]


@kernel
def last_row_scale(
    W: Arr[Fin[n], Fin[n], np.float64],
    x: Arr[Fin[n], np.float64],
    t: Arr[Fin[1], np.float64],
    y: Arr[Fin[n], np.float64],
):
    for i in y.dom:
        t[0] = 1.0 * i + 1.0
        y[i] = reduce_sum(W[i, j] * t[0] * x[j] for j in Fin[n])


def refusal(kind, change) -> str:
    with pytest.raises(kind) as caught:
        change()
    return str(caught.value)


def test_batch_refuses() -> None:
    said = refusal(IllegalCast, lambda: Schedule(past_the_end).batch("b", 3))
    assert "failed ISL verification" in said
    # the access and isl's counterexample
    assert "x[i + 1" in said
    assert "at [n=" in said


def test_split_complex_refuses() -> None:
    said = refusal(
        IllegalCast, lambda: Schedule(complex_past_the_end).split_complex()
    )
    assert "failed ISL verification" in said
    assert "x_re[i + 1]" in said


@pytest.mark.parametrize("parity", ["even", "even_odd"])
def test_fold_symmetric_refuses(parity) -> None:
    knl = sum_past_the_end
    said = refusal(
        IllegalCast, lambda: Schedule(knl).fold_symmetric(knl.j, parity=parity)
    )
    assert "failed ISL verification" in said
    assert "x[k + 1]" in said


def test_an_argument_written_once_per_row_is_refused() -> None:
    """A caller can see ``t``, so writing its cell twice is refused."""
    knl = last_row_scale
    said = refusal(
        IllegalCast, lambda: Schedule(knl).fold_symmetric(knl.j, parity="even")
    )
    assert "failed ISL verification" in said
    assert "t[0]" in said


@pytest.mark.parametrize("mode", ["registers", "modulo"])
def test_ring_buffer_refuses(mode) -> None:
    said = refusal(
        IllegalCast,
        lambda: Schedule(powers_past_the_end).ring_buffer("u", "k", mode=mode),
    )
    assert "failed ISL verification" in said
    assert "x[i + 1]" in said


def test_a_derivation_step_refuses() -> None:
    said = refusal(
        DerivationRefusal,
        lambda: derive(series_past_the_end).horner("y", "k"),
    )
    assert "failed ISL verification" in said
    assert "x[i + 1]" in said


def test_an_accuracy_transform_refuses() -> None:
    said = refusal(
        accuracy.DerivationError,
        lambda: accuracy.compensated_sum(sum_past_the_end),
    )
    assert "failed ISL verification" in said
    assert "x[k + 1]" in said


def test_a_semiring_lift_refuses() -> None:
    said = refusal(
        DerivationRefusal,
        lambda: predicates.log_semiring(sum_past_the_end, mode="logsumexp"),
    )
    assert "failed ISL verification" in said
    assert "x[k + 1]" in said


def test_the_checks_of_loopty_s_own_kernels_refuse() -> None:
    """These transforms build their kernel, so a caller cannot give them a bad one."""
    with pytest.raises(DerivationRefusal, match="failed ISL verification"):
        predicates._isl_facts_checked(past_the_end, cache=False)
    with pytest.raises(series.SeriesRefusal, match="failed ISL verification"):
        series._verify_kernel_isl(past_the_end)
    with pytest.raises(RuntimeError, match="refuted ISL obligations"):
        structured._build_evidence(
            past_the_end,
            name="shift",
            tier="Exact",
            statement="",
            max_error_bound=0.0,
            summary="",
        )


def test_a_migration_counts_the_refuted_fact() -> None:
    assert _check_formal_obligations(past_the_end, None)["refuted"] == 1


def test_facts_for_says_what_to_call_instead_of_taking_an_oracle() -> None:
    with pytest.raises(TypeError, match=r"call decided_facts\(term\)"):
        facts_for(past_the_end.term, IslOracle())


def test_decided_facts_decides_what_facts_for_generates() -> None:
    generated = facts_for(past_the_end.term)
    decided = decided_facts(past_the_end.term)
    assert [fact.id for fact in decided] == [fact.id for fact in generated]
    for claim in generated:
        with pytest.raises(TypeError, match="no status until it is decided"):
            claim.status  # noqa: B018
    assert [fact.kind for fact in decided if fact.status is Status.REFUTED] == [
        "in-bounds"
    ]


def test_steps_in_one_loop_body_get_different_positions() -> None:
    """A transform may number its steps past the loop depth; isl would drop those."""
    old = past_the_end.term.stmts[0]
    base = old.order
    steps = [
        replace(old, id="second", order=(*base, 1)),
        replace(old, id="first", order=(*base, 0)),
    ]
    second, first = placed(steps, [old])
    assert len(first.order) == len(second.order) == len(old.inames) + 1
    assert first.order[:-1] == second.order[:-1]
    assert first.order < second.order


def test_steps_with_a_loop_of_their_own_share_it() -> None:
    old = past_the_end.term.stmts[0]
    base = old.order
    inner = (*old.inames, "k")
    steps = [
        replace(old, id="start", order=(*base, 0)),
        replace(old, id="one", inames=inner, order=(*base, 1, 0, 0)),
        replace(old, id="two", inames=inner, order=(*base, 1, 0, 1)),
        replace(old, id="end", order=(*base, 2)),
    ]
    start, one, two, end = placed(steps, [old])
    assert [len(s.order) for s in (start, one, two, end)] == [2, 3, 3, 2]
    assert one.order[:2] == two.order[:2] and one.order < two.order
    assert start.order < one.order[:2] < end.order
