from operator import add, sub

import pytest
from benchmarks.fixtures import stop_collective

from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Group
from loopty.stdlib.collectives import broadcast, reduce
from loopty.stdlib.progress import Credits, Protocol


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 9])
@pytest.mark.parametrize("tree", [False, True])
def test_every_member_in_order_once(count, tree):
    # Tuple concatenation is associative but not commutative. Duplicate,
    # dropped or reordered operands are all visible in the final value.
    members = tuple(reversed(tuple(map(str, range(count)))))
    group = Group("g", members)
    inputs = {m: (m,) for m in reversed(members)}
    op = reduce(group, add, tree=tree, reassociate=tree)
    assert op.evaluate(inputs) == {members[0]: members}
    assert len(op.transfers) == count - 1
    both = op.broadcast()
    assert both.evaluate(inputs) == dict.fromkeys(members, members)
    plan = both.protocol
    assert {e.agent for e in plan.plan.events} == set(members)
    assert len(plan.matches) == 2 * (count - 1)
    assert not plan.trace().steps[-1].held
    assert both.transfers[count - 1 :] == tuple(
        (b, a) for a, b in reversed(op.transfers)
    )


def test_broadcast_and_composition():
    group = Group("workers", ("a", "b", "c", "d", "e"))
    op = broadcast(group, root="c")
    assert op.evaluate({"c": 42}) == dict.fromkeys(group.members, 42)
    before = Protocol(ExecutionPlan((Event("load", "c", writes=(op.slot("c"),)),)))
    after = Protocol(
        ExecutionPlan(
            tuple(Event(f"take/{m}", m, reads=(op.slot(m),)) for m in group.members)
        )
    )
    before.then(op.protocol).then(after).check().require()
    with pytest.raises(ValueError, match="outside"):
        op.slot("z")
    with pytest.raises(ValueError, match="outside"):
        broadcast(group, root="z")
    with pytest.raises(ValueError, match="exactly one"):
        op.evaluate({"a": 0, "c": 1})


def test_tree_needs_explicit_permission():
    team = Group("row", ("d", "b", "c", "a"))
    op = reduce(team, sub)
    assert op.evaluate({"a": 1, "b": 2, "c": 3, "d": 20}) == {"d": 14}
    with pytest.raises(ValueError, match="exactly one"):
        op.evaluate({"a": 1})
    with pytest.raises(ValueError, match="reassociate"):
        reduce(team, add, tree=True)
    with pytest.raises(TypeError, match="booleans"):
        reduce(team, add, tree=True, reassociate=1)
    with pytest.raises(TypeError, match="binary"):
        reduce(team, None)


def test_stopping_rule_and_progress():
    assert stop_collective.simulate() == stop_collective.simulate(vector=True)
    plan = stop_collective.decision().protocol
    posts = tuple(e.name for e in plan.plan.events if e.asynchronous)
    # A synchronous send and its matching receive must both be posted.
    assert not plan.limited(Credits("shared", 1, posts)).check().ok
    assert len(plan.matches) == 6
