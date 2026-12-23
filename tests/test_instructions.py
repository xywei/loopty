from dataclasses import replace

import pytest
from examples.execution.exchange import direct, scratchpad, simulate

from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Group, Instruction

row = Group("row", ("a", "b", "c", "d"))


def test_groups_can_overlap_and_preserve_requested_order():
    left = row.subgroup("left", ("a", "b"))
    diagonal = row.subgroup("diagonal", ("c", "a"))
    assert diagonal.members == ("c", "a")
    with pytest.raises(ValueError, match="outside left"):
        left.subgroup("nested", diagonal.members)
    with pytest.raises(ValueError, match="duplicate"):
        row.subgroup("repeated", ("a", "a"))
    with pytest.raises(ValueError, match="at least one"):
        Group("empty", ())
    with pytest.raises(TypeError, match="tuple"):
        row.subgroup("single", "a")


def test_exchange_uses_the_same_logical_slots():
    wide = scratchpad(row)
    narrow = wide.transform(lambda _: direct(row))
    assert (len(wide.syncs), len(narrow.syncs)) == (16, 4)
    inputs = {"a": 0, "b": 1, "c": 2, "d": 3}
    assert (
        simulate(wide, inputs)
        == simulate(narrow, inputs)
        == {"a": 1, "b": 0, "c": 3, "d": 2}
    )
    with pytest.raises(ValueError, match="send/a -> receive/b on slot/a"):
        narrow.transform(lambda p: replace(p, syncs=p.syncs[1:]))
    moved = replace(narrow.events[0], agent="b")
    with pytest.raises(ValueError, match="endpoint assignment"):
        narrow.transform(lambda p: replace(p, events=(moved, *p.events[1:])))
    with pytest.raises(ValueError, match="pairs"):
        direct(row.subgroup("odd", ("a", "b", "c")))


def test_collective_and_scope_are_checked_at_binding():
    event = Event("run", "a")
    one = Instruction("one", lambda g: ExecutionPlan((event,)))
    assert one(row).check().ok
    with pytest.raises(ValueError, match="missing participants"):
        replace(one, collective=True)(row)
    with pytest.raises(ValueError, match="outside pair"):
        one(row.subgroup("pair", ("b", "c")))
    with pytest.raises(ValueError, match="outside row"):
        edge = Sync("run", "next", participants=("a", "elsewhere"))
        Instruction("escape", lambda g: ExecutionPlan((event,), (edge,)))(row)
    with pytest.raises(TypeError, match="ExecutionPlan"):
        Instruction("invalid", lambda g: event)(row)


def test_async_instruction_can_finish_in_a_later_fragment():
    def submit(group, resource, *, name):
        return ExecutionPlan(
            (Event(name, group.members[0], writes=(resource,), asynchronous=True),)
        )

    issue = Instruction("submit", submit)
    first = issue(row, "tile", name="transfer")
    assert not first.check().ok
    wait = Event("wait", "b", completes=("transfer",), reads=("tile",))
    handoff = Sync("transfer", "wait", participants=("a", "b"), resources=("tile",))
    first.then(ExecutionPlan((wait,)), syncs=(handoff,)).check().require()
