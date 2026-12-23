from dataclasses import replace

import pytest
from examples.execution.diamond import competing_removals, swap

from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.contracts import Condition, Contract, Evidence, compare_orders

base = ExecutionPlan(tuple(Event(x, "worker", writes=(x,)) for x in "abcd"))


def test_commuting_swaps():
    trial = compare_orders(base, swap("a", "b"), swap("c", "d"))
    assert trial.individually_valid and trial.commutes
    assert trial.forward.failed_step is None and trial.reverse.failed_step is None
    assert trial.forward.result == trial.reverse.result
    assert trial.forward.result.reference == base.events


def test_disjoint_edges_compete_for_one_guarantee():
    plan, early, late = competing_removals()
    trial = compare_orders(plan, early, late)
    assert trial.individually_valid and not trial.commutes
    for path in (trial.forward, trial.reverse):
        assert path.failed_step == 2 and path.result is None
        assert "send -> use on x" in path.refusal


def test_one_order_only():
    plan, _, _ = competing_removals()

    def local(p):
        return replace(p, events=tuple(replace(e, agent="q") for e in p.events))

    trial = compare_orders(plan, local, lambda p: replace(p, syncs=()))
    assert trial.forward.result is not None and trial.reverse.failed_step == 1
    assert not trial.commutes and not trial.individually_valid


def test_two_successes_can_differ_under_selected_observation():
    def assign(worker):
        return lambda p: replace(
            p, events=tuple(replace(e, agent=worker) for e in p.events)
        )

    steps = assign("p"), assign("q")
    trial = compare_orders(base, *steps)
    assert trial.forward.result and trial.reverse.result and not trial.commutes

    def names(p):
        return tuple(e.name for e in p.events)

    assert compare_orders(base, *steps, observe=names).commutes


def test_contracts_enforce_requirements_and_preserve_reference():
    starts_a = Condition(
        "a first", lambda p: p.events[:1], lambda events: events[0].name == "a"
    )
    move = Contract("move", swap("a", "b"), requires=(starts_a,))
    keep = Contract("keep", swap("c", "d"), preserves=(starts_a,))
    assert base.transform(keep, move).events[0].name == "b"
    for guard in ("ensures", "preserves"):
        with pytest.raises(ValueError, match="condition failed: a first"):
            replace(move, **{guard: (starts_a,)})(base)
    with pytest.raises(ValueError, match="move: condition failed: a first"):
        base.transform(move, move)

    writer = Event("write", "p", writes=("x",))
    reader = Event("read", "p", reads=("x",))
    reset = Contract("reverse", lambda _: ExecutionPlan((reader, writer)))
    with pytest.raises(ValueError, match="reverse: write -> read on x"):
        reset(ExecutionPlan((writer, reader)))


def test_reuse_tracks_actual_inputs_and_rechecks_changed_snapshots():
    calls = []

    def accepts(events):
        calls.append(events)
        return events[0].agent == "worker"

    first = Condition("first worker", lambda p: p.events[:1], accepts)
    fact = first.establish(base)
    edit = Contract("last two", swap("c", "d"), preserves=(fact,))
    same = base.transform(edit)
    assert fact.reusable(same) and fact.refresh(same) is fact
    assert len(calls) == 1
    other = same.transform(swap("a", "b"))
    assert not fact.reusable(other)
    new = fact.refresh(other)
    assert new.inputs == other.events[:1] and len(calls) == 2
    stale = replace(
        base, events=(replace(base.events[0], agent="other"), *base.events[1:])
    )
    with pytest.raises(ValueError, match="first worker"):
        edit(stale)


def test_condition_evidence_cannot_authorize_an_unsafe_step():
    plan, early, late = competing_removals()
    local = Condition(
        "three events", lambda p: p.events, lambda events: len(events) == 3
    )
    fact = local.establish(plan)
    assert fact.reusable(plan.transform(early))
    with pytest.raises(ValueError, match="send -> use on x"):
        plan.transform(early, Contract("drop", late, preserves=(fact,)))


def test_malformed_evidence_and_programming_errors_propagate():
    valid = Condition(
        "names", lambda p: tuple(e.name for e in p.events), lambda _: True
    )
    with pytest.raises(TypeError, match="tuple"):
        Evidence(valid, ["a"])
    with pytest.raises(TypeError, match="tuple"):
        replace(valid, observe=lambda p: list(p.events)).establish(base)
    with pytest.raises(ValueError, match="failed"):
        replace(valid, accepts=lambda _: False).establish(base)
    with pytest.raises(TypeError, match="ExecutionPlan"):
        compare_orders(base, lambda p: None, lambda p: p)
