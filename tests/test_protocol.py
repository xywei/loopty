from dataclasses import replace

import pytest
from examples.accelerator import adapter
from scripts.export_tla import protocol_model

from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.physical import View, transfer_event
from loopty.stdlib.progress import Credits, Protocol, handoff
from loopty.stdlib.synchronization import delay


def copy(name, source, destination):
    return Event(name, "a", reads=(source,), writes=(destination,), asynchronous=True)


def test_two_levels_and_lifetimes():
    load = handoff(copy("load", "device", "host"))
    send = handoff(copy("send", "host", "halo"), receiver="b")
    work = Protocol(
        ExecutionPlan(
            (
                Event("inner", "a", reads=("host",)),
                Event("edge", "b", reads=("halo",)),
                Event("reuse", "a", writes=("host",)),
            )
        )
    )
    p = load.then(send).then(work).transform(delay("send.done", until="inner"))
    assert p.local == ("load",)
    assert p.matches == (("send", "send.receive"),)
    path = p.trace()
    path.progress.require()
    assert not path.steps[-1].held
    actions = {s.event.name: s for s in path.steps}
    assert actions["load"].held[0].peer is None
    assert "send.receive" in actions["send.done"].needs
    assert any(b.peer == "send.receive" for b in actions["inner"].held)
    with pytest.raises(ValueError, match="host.*write after read"):
        p.transform(delay("send.done", until="reuse"))
    with pytest.raises(ValueError, match="host.*read after write"):
        p.transform(delay("load.done", until="send"))
    with pytest.raises(ValueError, match="halo.*read after write"):
        p.transform(delay("send.ready", until="edge"))
    assert p.lower(lambda checked: checked.matches) == p.matches


def test_local_and_paired_same_physical_edges():
    dma, _ = adapter.lower(19).moves[0]
    bindings = {dma.source.memory: View("origin"), dma.destination.memory: View("tile")}
    move = transfer_event("move", "a", dma, bindings=bindings, asynchronous=True)
    for receiver in (None, "b"):
        p = handoff(move, receiver=receiver)
        consumer = Event("use", receiver or "a", reads=move.writes)
        result = p.then(Protocol(ExecutionPlan((consumer,))))
        result.check().require()
        wait = "move.ready" if receiver else "move.done"
        with pytest.raises(ValueError, match=r"tile\[0\]"):
            result.transform(delay(wait, until="use"))


def test_mixed_capacity_and_counterexample():
    a = handoff(copy("x", "a0", "a1"))
    b = handoff(copy("y", "a2", "b2"), receiver="b")
    p = a.then(b).transform(delay("x.done", until="y"))
    p.check().require()
    tight = p.limited(Credits("queue", 1, ("x", "y")))
    trace = tight.trace()
    assert trace.progress.blocked
    assert trace.steps[-1].held
    with pytest.raises(ValueError, match="needs queue"):
        tight.lower(lambda _: pytest.fail("lowered a deadlock"))
    assert r"\notin done THEN 1" in protocol_model(tight)
    assert "THEN" not in protocol_model(p)


def test_cross_agent_local_completion_needs_explicit_sync():
    start = copy("start", "old", "new")
    end = Event("end", "b", completes=("start",))
    p = Protocol(ExecutionPlan((start, end)), local=("start",))
    with pytest.raises(ValueError, match="unordered completion"):
        p.check()
    edge = Sync("start", "end", participants=("a", "b"))
    replace(p, plan=ExecutionPlan((start, end), (edge,))).check().require()


def test_explicit_completion_class():
    move = copy("x", "s", "d")
    p = handoff(move)
    with pytest.raises(ValueError, match="unmatched"):
        Protocol(p.plan).check()
    with pytest.raises(ValueError, match="twice"):
        replace(handoff(move, receiver="b"), local=("x",)).check()
    with pytest.raises(ValueError, match="disjoint"):
        handoff(copy("x", "same", "same"))
    with pytest.raises(ValueError, match="pure"):
        handoff(replace(move, asynchronous=False))
