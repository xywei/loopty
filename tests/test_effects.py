from dataclasses import replace

import pytest

from loopty.pipeline.effects import Event, Sync, barrier, check

group = ("a", "b")
write = Event("fill", "a", writes=("tile",))
read = Event("use", "b", reads=("tile",))
publish = Sync("fill", "use", participants=group, resources=("tile",))


def test_removal_and_substitution():
    events = (write, read)
    check(events, (publish,)).require()
    for edges in (
        (),
        (replace(publish, resources=()),),
        (replace(publish, resources=("other",)),),
    ):
        result = check(events, edges)
        assert not result.ok
        with pytest.raises(
            ValueError, match="fill -> use on tile: unordered read after write"
        ):
            result.require()
    assert (
        "scope"
        in check(events, (replace(publish, participants=("a",)),)).witness.reason
    )
    assert check((write, replace(read, agent="a")), reference=events).ok


def test_reordering_preserves_conflicts_even_on_one_agent():
    local = replace(read, agent="a")
    assert check((local, write)).ok
    assert not check((local, write), reference=(write, local)).ok
    with pytest.raises(ValueError, match="same effects"):
        check((write,), reference=(write, read))
    assert "backwards" in check((read, write), (publish,)).witness.reason


def test_reuse_needs_every_reader():
    overwrite = Event("reuse", "a", writes=("tile",))
    other = replace(read, name="local_use", agent="a")
    events = (write, read, other, overwrite)
    race = check(events, (publish,)).witness
    assert (race.before, race.after, race.reason) == (
        "use",
        "reuse",
        "unordered write after read",
    )
    release = Sync("use", "reuse", participants=group)
    assert check(events, (publish, release)).ok
    race = check((write, replace(overwrite, agent="b"))).witness
    assert race.reason == "unordered write after write"


def test_transitive_handoff_needs_one_continuous_resource():
    signal = Event("signal", "c")
    events = (write, signal, read)
    first = Sync("fill", "signal", participants=("a", "c"))
    second = Sync("signal", "use", participants=("b", "c"), resources=("tile",))
    assert check(events, (first, second)).ok
    assert not check(events, (replace(first, resources=("elsewhere",)), second)).ok


def test_barrier_arrivals_scope_and_reassignment():
    arrivals = (write, Event("ready", "b"))
    departures = (Event("next", "a"), read)
    edges = barrier(arrivals, departures, participants=group)
    events = arrivals + departures
    assert len(edges) == 4
    assert check(events, edges).ok
    assert not check(
        events, barrier(arrivals, departures, participants=group, resources=())
    ).ok
    assert not check((replace(write, agent="b"), *events[1:]), edges).ok
    with pytest.raises(ValueError, match="arrive and depart"):
        barrier((write,), departures, participants=group)


def test_completion_before_publication_and_source_reuse():
    issue = replace(write, asynchronous=True, reads=("input",))
    wait = Event("wait", "a", completes=("fill",))
    reuse = Event("reuse", "a", writes=("input",))
    assert "missing completion" in check((issue, read), (publish,)).witness.reason
    assert "unordered completion" in check((wait, issue)).witness.reason
    assert check((issue, reuse, wait)).witness.resource == "input"
    events = (issue, wait, reuse, read)
    assert check(events, (publish,)).witness.before == "wait"
    assert check(events, (replace(publish, before="wait"),)).ok
    assert check((issue, replace(wait, reads=("tile",)))).ok
    remote = replace(read, completes=("fill",))
    assert check((issue, remote), (publish,)).witness.resource == "input"
    assert check((issue, remote), (replace(publish, resources=None),)).ok


def test_invalid_declarations():
    with pytest.raises(ValueError, match="unique"):
        check((write, write))
    with pytest.raises(ValueError, match="unknown event"):
        check((read,), (publish,))
    with pytest.raises(TypeError, match="tuple"):
        replace(read, reads="tile")
    with pytest.raises(ValueError, match="duplicate"):
        replace(publish, participants=("a", "a"))
    wait = Event("wait", "a", completes=("fill",))
    with pytest.raises(ValueError, match="not an asynchronous issue"):
        check((write, wait))
    with pytest.raises(ValueError, match="more than one completion"):
        check((replace(write, asynchronous=True), wait, replace(wait, name="again")))
