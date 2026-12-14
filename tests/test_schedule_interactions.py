from dataclasses import replace

import pytest
from examples.reshape_layouts import transpose as k
from examples.stencil_skew import jacobi
from lanky.ledger import Fact, Ledger, Status

from loopty import IllegalCast, Schedule
from loopty.order import compare_order
from loopty.stdlib.observations import SupportIndex
from loopty.stdlib.transforms import (
    Changed,
    at,
    compare_transforms,
    compose,
    preserving,
)


def test_at_and_preserve_work_on_whole_recipes_or_each_step():
    base = Schedule(k)
    rows = at(k.i, lambda s, i: s.split(i, 4))
    columns = at(k.j, lambda s, j: s.split(j, 8))
    pair = compare_transforms(
        base, preserving(rows, order=compare_order), columns, order=compare_order
    )
    assert pair.commutes and pair.individually_valid
    assert pair.forward.result.history != pair.reverse.result.history
    assert pair.report.results["order"].equal
    swap = at(k.j, lambda s, j: s.interchange(j, k.i))
    undo = at(k.i, lambda s, i: s.interchange(i, k.j))
    with pytest.raises(Changed) as error:
        preserving(swap, order=compare_order)(base)
    assert error.value.report.results["order"].witness
    preserving(compose(swap, undo), order=compare_order)(base)
    opposite = compare_transforms(base, swap, undo, order=compare_order)
    assert not opposite.commutes and opposite.report.results["order"].witness


def test_interference_and_invalid_regions():
    base = Schedule(k)
    rows = at(k.i, lambda s, i: s.split(i, 4))
    failed = compare_transforms(base, rows, rows, order=compare_order)
    assert failed.individually_valid and not failed.commutes
    assert failed.report is None and failed.forward.failed_step == 2
    assert "replaced" in failed.forward.refusal
    with pytest.raises(ValueError, match="schedule is of"):
        at(jacobi.i, lambda s, i: s)(base)
    with pytest.raises(TypeError, match="handle"):
        at("i", lambda s, i: s)
    with pytest.raises(TypeError, match="must return"):
        compare_transforms(base, lambda s: None, rows, order=compare_order)
    with pytest.raises(ValueError, match="at least one"):
        compare_transforms(base, rows, rows)
    with pytest.raises(ValueError, match="at least one"):
        preserving(rows)


def test_rejected_schedule_keeps_its_witness():
    base = Schedule(jacobi, sizes={"nt": 16, "nx": 16})
    pair = compare_transforms(
        base,
        lambda s: s.tile(jacobi.t, jacobi.i, 8, 8),
        lambda s: s.skew(jacobi.i, by=jacobi.t),
        order=compare_order,
    )
    assert pair.forward.failed_step == 1
    assert isinstance(pair.forward.error, IllegalCast)
    assert pair.forward.error.witness
    assert pair.reverse.result is not None


def test_incremental_support_matches_fresh_ledger():
    a = Fact("a", "claim", "A", status=Status.PROVED, rests_on=("b",))
    b = replace(a, id="b", rests_on=("c",), provenance={})
    c = replace(
        a,
        id="c",
        rests_on=(),
        status=Status.ASSUMED,
        provenance={"runtime_check": True},
    )
    d = replace(a, id="d", rests_on=(), provenance={})
    initial = SupportIndex([a, b, d])
    refresh = initial.refresh([a, b, c, d])
    assert refresh.invalidated == {"a", "b"}
    assert refresh.reused == {"d"}
    assert refresh.support["d"] is initial.support["d"]
    a.provenance["passed_runtime_checks"] = ["c"]
    scoped = refresh.refresh([a, b, c, d])
    assert scoped.invalidated == {"a"}
    assert scoped.support["a"] == Ledger([a, b, c, d]).support("a")
    c.provenance["runtime_check"] = False
    updated = scoped.refresh([a, b, c, d])
    assert updated.invalidated == {"a", "b", "c"}
    assert updated.support["a"].effective == Status.ASSUMED
    for facts in (
        [a, b, d],
        [a, b, replace(c, rests_on=("a",)), d],
        [a, b, replace(c, status=Status.REFUTED), d],
    ):
        updated = updated.refresh(facts)
        ledger = Ledger(facts)
        assert updated.support == {f.id: ledger.support(f) for f in ledger}
        assert updated.reused == {"d"}


def test_prefix_support_is_reused():
    first = Schedule(k).split(k.i, 4)
    index = SupportIndex(first.facts())
    next_index = index.refresh(first.split(k.j, 8).facts())
    assert next_index.reused == set(index.support)
    assert not next_index.invalidated
    assert len(next_index.support) > len(index.support)
