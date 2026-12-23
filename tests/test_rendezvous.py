from dataclasses import replace

import pytest
from benchmarks.fixtures.halo_exchange import check, schedules

from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.progress import Credits, Rendezvous
from loopty.stdlib.synchronization import delay


def transfer(i, sender="source", receiver="sink"):
    """Alternating physical slots, unique tags per transfer."""
    send = Event(f"s{i}", sender, reads=(f"x{i}",), asynchronous=True)
    recv = Event(f"r{i}", receiver, writes=(f"tile{i % 2}",), asynchronous=True)
    posted = Rendezvous(ExecutionPlan((send, recv)), ((send.name, recv.name),))
    waited = Rendezvous(
        ExecutionPlan(
            (
                Event(f"sent{i}", sender, completes=(send.name,)),
                Event(f"ready{i}", receiver, completes=(recv.name,)),
            )
        )
    )
    return posted.then(waited)


def test_double_buffered_ring_and_premature_reuse():
    plan = transfer(0).then(transfer(1)).then(transfer(2))
    edits = [delay("ready0", until="r1"), delay("sent0", until="s1")]
    ring = plan.limited(Credits("receiver", 2, ("r0", "r1", "r2"))).transform(*edits)
    assert ring.plan.reference == plan.plan.events
    assert ring.check().ok
    with pytest.raises(ValueError, match="tile0.*write after write"):
        ring.transform(delay("ready0", until="r2"))

    # The same overlap fails with one outstanding handle. The second edit
    # would release a handle too late to repair the first intermediate plan.
    smaller = plan.limited(Credits("receiver", 1, ("r0", "r1", "r2")))
    smaller.check().require()
    with pytest.raises(ValueError, match="r1 needs receiver held by .*r0"):
        smaller.transform(*edits)


def test_delayed_wait_still_owns_buffer():
    serial, active = schedules(2)
    assert serial.check().ok and active.check().ok
    assert serial.check().states == 49 and active.check().states == 57
    assert len(active.check().prefix) == len(active.plan.events)
    assert active.plan.reference == serial.plan.events
    assert active.pools == serial.pools
    with pytest.raises(ValueError, match="top0.*read after write"):
        active.transform(delay("wait0", until="edges0"))
    with pytest.raises(ValueError, match="pure wait"):
        serial.transform(delay("inner0", until="edges0"))
    with pytest.raises(ValueError, match="same agent"):
        serial.transform(delay("wait0", until="inner1"))
    with pytest.raises(ValueError, match="same agent"):
        active.transform(delay("wait0", until="inner0"))


def test_order_dependent_deadlock():
    # Posting both ends of pair zero first would work, but interleaving
    # both sends can consume the two slots needed by their peer receives.
    a = transfer(0, "a", "b")
    b = transfer(1, "c", "d")
    both = a.then(b)
    both.check().require()
    issues = ("s0", "r0", "s1", "r1")
    limited = both.limited(Credits("shared", 2, issues))
    result = limited.check()
    assert not result.ok
    assert len(result.prefix) == 2
    assert result.prefix[0][1] != result.prefix[1][1]
    with pytest.raises(ValueError, match="deadlock.*needs shared"):
        result.require()
    enough = both.limited(Credits("shared", 3, issues))
    witness = enough.check()
    assert witness.ok
    assert len(witness.prefix) == len(both.plan.events)
    with pytest.raises(OverflowError, match="exceeded"):
        enough.check(max_states=1)


def test_fragment_obligations_and_matching():
    transfer0 = transfer(0)
    source = Rendezvous(
        ExecutionPlan(transfer0.plan.events[:2]), transfer0.matches
    ).limited(Credits("one", 1, ("s0",)))
    with pytest.raises(ValueError, match="missing completion"):
        source.check()
    done = Rendezvous(ExecutionPlan(transfer0.plan.events[2:]))
    source.then(done).check().require()
    assert source.then(done).pools == source.pools
    with pytest.raises(ValueError, match="more than one completion"):
        source.then(done).then(
            Rendezvous(
                ExecutionPlan((Event("duplicate", "source", completes=("s0",)),))
            )
        ).check()

    def move(plan):
        return ExecutionPlan(
            tuple(
                replace(e, agent="another") if e.agent == "source" else e
                for e in plan.events
            )
        )

    with pytest.raises(ValueError, match="preserve events"):
        transfer0.transform(move)


def test_return_and_take_in_one_event():
    # Both ranks consume their first request before posting the second.
    events = (
        Event("s", "a", reads=("x",), asynchronous=True),
        Event("r", "b", writes=("y",), asynchronous=True),
        Event("t", "b", reads=("y",), completes=("r",), asynchronous=True),
        Event("u", "a", writes=("x",), completes=("s",), asynchronous=True),
        Event("stop", "a", completes=("u",)),
        Event("finish", "b", completes=("t",)),
    )
    plan = Rendezvous(ExecutionPlan(events), (("s", "r"), ("t", "u")))
    assert (
        plan.limited(Credits("a", 1, ("s", "u")), Credits("b", 1, ("r", "t")))
        .check()
        .ok
    )


def test_invalid_credit_limits():
    with pytest.raises(ValueError, match="positive"):
        Credits("pool", 0, ("r0",))
    with pytest.raises(ValueError, match="positive"):
        transfer(0).check(max_states=False)
    with pytest.raises(ValueError, match="nonempty"):
        Credits("pool", 1, (" ",))
    with pytest.raises(TypeError, match="pairs"):
        Rendezvous(ExecutionPlan(()), ("ab",))
    with pytest.raises(ValueError, match="distinct"):
        Credits("pool", 2, ("r0", "r0"))
    with pytest.raises(ValueError, match="unknown requests"):
        transfer(0).limited(Credits("pool", 1, ("bad",))).check()
    pool = Credits("pool", 1, ("r0",))
    with pytest.raises(ValueError, match="unique"):
        transfer(0).limited(pool, pool).check()


@pytest.mark.parametrize(("rows", "width"), [(3, 1), (5, 7), (8, 16)])
def test_local_halo(rows, width):
    check(rows, width)


def test_static_cycle_and_bounded_witness():
    from examples.distributed.exchange import MATCHES, exchange

    broken = Rendezvous(exchange(early_wait=True), MATCHES)
    assert broken.check().cycle
    bounded = broken.limited(Credits("send", 2, ("send0", "send1"))).check()
    assert not bounded.ok
    assert bounded.states == 4
    assert bounded.blocked == ("sent0 needs receive1", "sent1 needs receive0")
    assert bounded.prefix == ("send0", "send1")


def test_shared_credits_count_and_witness():
    # Each transfer has four events, with two sends/receives in either
    # order and their two waits in either order. Independently enumerate
    # each path from the order rules and compare the discovered states.
    from itertools import permutations

    plan = transfer(0, "a", "b").then(transfer(1, "c", "d"))
    issues = ("s0", "r0", "s1", "r1")
    ends = {"s0": "sent0", "r0": "ready0", "s1": "sent1", "r1": "ready1"}
    pool = Credits("shared", 3, issues)
    witness = plan.limited(pool).check()
    states = set()
    found = False
    for order in permutations((*issues, *ends.values())):
        done = set()
        live = set()
        for event in order:
            states.add(frozenset(done))
            i = event[-1]
            if event in issues:
                if len(live) == pool.slots:
                    break
                live.add(event)
            else:
                if not {f"s{i}", f"r{i}"} <= done:
                    break
                live.remove(f"s{i}" if event.startswith("sent") else f"r{i}")
            done.add(event)
        else:
            states.add(frozenset(done))
            found |= order == witness.prefix
    assert found
    assert witness.states == len(states)
