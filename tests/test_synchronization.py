from dataclasses import replace

import pytest

from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.synchronization import coalesce, narrow, substitute


def test_scope_and_composition():
    events = (Event("a", "p", writes=("x",)), Event("b", "q", reads=("x",)))
    edge = Sync("a", "b", participants=("p", "q", "r"))
    x = replace(edge, resources=("x",))
    y = replace(edge, resources=("y",))
    plan = ExecutionPlan(events, (x, y))
    merged = plan.transform(coalesce(x, y))
    assert merged.syncs[0].resources == ("x", "y")
    slim = merged.transform(
        narrow(merged.syncs[0], resources=("x",), participants=("p", "q"))
    )
    assert slim.syncs == (replace(x, participants=("p", "q")),)
    assert plan.transform(substitute((y,))).syncs == (x,)
    with pytest.raises(ValueError, match="unordered"):
        plan.transform(substitute((x,)))
    with pytest.raises(ValueError, match="scope"):
        plan.transform(narrow(x, participants=("q",)))
    with pytest.raises(ValueError, match="introduce"):
        narrow(x, resources=("z",))
    with pytest.raises(ValueError, match="stale"):
        slim.transform(substitute((x,)))
    with pytest.raises(ValueError, match="matching"):
        coalesce(x, slim.syncs[0])


def test_two_locally_safe_edits_can_disable_each_other():
    from examples.execution.diamond import competing_removals, diamond

    left, right = diamond()
    assert left == right
    assert [e.name for e in left.events] == [*"badc", "sum"]
    p, f, g = competing_removals()
    for first, second in ((f, g), (g, f)):
        assert p.transform(first).check().ok
        with pytest.raises(ValueError, match="send -> use on x"):
            p.transform(first, second)
