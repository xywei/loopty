import json
from pathlib import Path

import pytest
from examples.distributed.exchange import MATCHES, exchange, walkthrough
from scripts.export_tla import model

from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.progress import check_progress, prerequisites


@pytest.mark.parametrize("early,count", [(True, 4), (False, 17)])
def test_all_interleavings(early, count):
    plan = exchange().transform(lambda _: exchange(early))
    graph = prerequisites(plan, MATCHES)
    result = check_progress(plan, MATCHES)
    seen = set()
    todo = [frozenset()]
    while todo:
        done = todo.pop()
        if done in seen:
            continue
        seen.add(done)
        ready = [
            e for e, deps in graph.items() if e not in done and done.issuperset(deps)
        ]
        if not ready:
            assert done == set(result.prefix)
        todo.extend(done | {e} for e in ready)
    assert len(seen) == count
    assert result.ok != early
    if early:
        with pytest.raises(ValueError, match="cyclic rendezvous"):
            result.require()
        assert result.cycle[0] == result.cycle[-1]
        for a, b in zip(result.cycle, result.cycle[1:], strict=False):
            assert a in graph[b]
    else:
        result.require()
        assert len(result.prefix) == 8


def test_lifetime_and_control():
    events = exchange().events
    overwrite = Event("reuse", "0", writes=("out0",))
    with pytest.raises(ValueError):
        check_progress(ExecutionPlan((*events[:1], overwrite, *events[1:])), MATCHES)
    edge = Sync("sent0", "receive1", participants=("0", "1"), resources=())
    assert not check_progress(ExecutionPlan(events, (edge,)), MATCHES).ok


@pytest.mark.parametrize(
    ("pairs", "error"),
    [
        (MATCHES[:1], "unmatched"),
        (MATCHES * 2, "twice"),
        ([("sent0", "receive0")], "asynchronous"),
        ([("receive1", "send0")], "read-only"),
    ],
)
def test_matching(pairs, error):
    with pytest.raises(ValueError, match=error):
        check_progress(exchange(), pairs)


def test_published_model():
    assert json.loads(Path("docs/progress.json").read_text()) == walkthrough()
    assert "Requires == <<{}, {1}, {2, 6, 1}" in model(exchange(), MATCHES)


def test_recheck_external_order():
    from examples.distributed.propose import reorder

    with pytest.raises(ValueError, match="permutation"):
        reorder([1] * 8)
    with pytest.raises(ValueError, match="cyclic rendezvous"):
        reorder(list(range(1, 9)))
    candidate = reorder([1, 4, 5, 6, 2, 7, 3, 8])
    assert candidate.reference == exchange(early_wait=True).events
    assert check_progress(candidate, MATCHES).ok
