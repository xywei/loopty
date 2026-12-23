# Check synchronization after a transform

Suppose one agent fills a tile and another reads it. Can a transform drop
the barrier between them? The answer depends on where those operations
run and what other ordering guarantees survive.

## Try a narrower handoff

```python
from dataclasses import replace
from loopty.pipeline.effects import Event, Sync, barrier, check

fill = Event("fill", "a", writes=("tile",))
ready = Event("ready", "b")
resume = Event("resume", "a")
use = Event("use", "b", reads=("tile",))
events = (fill, ready, resume, use)
group = ("a", "b")

edges = barrier((fill, ready), (resume, use), participants=group)
check(events, edges).require()

race = check(events).witness
assert (race.before, race.after, race.resource) == ("fill", "use", "tile")

publish = Sync("fill", "use", participants=group, resources=("tile",))
check(events, (publish,)).require()
```

The barrier orders every arrival before every departure. The final check
shows that a single handoff suffices for these accesses. A backend still
has to provide that guarantee. A fence confined to agent `a` supplies no
edge to `b`. A rendezvous with `resources=()` orders control flow alone.
Every link on a path between conflicting accesses must cover their common
resource. Omitting `resources` asserts that the link covers all resources.

## Change the schedule

```python
local = replace(use, agent="a")
check((fill, local), reference=events).require()
assert not check((local, fill), reference=events).ok
```

Events on a serial agent follow program order. Events on different agents
can run concurrently, even if listed consecutively. Supply `reference` when
reordering so that a read moved ahead of its writer still has to observe the
original write. The checker also protects readers against early reuse and
keeps successive writes in order.

Keep event names and their read and write sets stable across this comparison.
You can add or remove effect-free handoffs. Rebuild barriers after reassigning
agents. The helper checks one arrival and departure per participant and binds
each edge to its original pair of agents.

## Wait for an asynchronous copy

```python
copy = replace(fill, asynchronous=True, reads=("source",))
wait = Event("wait", "a", completes=("fill",))
candidate = (copy, wait, use)
assert check(candidate, (publish,)).witness.before == "wait"
check(candidate, (replace(publish, before="wait"),)).require()
```

Each asynchronous issue needs exactly one completion. The copy can keep
reading `source` and writing `tile` until `wait`. At that event the source
can be overwritten and the tile read by agent `a`, including by accesses
on `wait` itself. Other agents need an ordered path from that completion.
A completion on a different agent needs a path from the issue covering
each resource it touched.

## Scope of the check

A resource names an alias class. Use the same name for accesses that may
overlap, including repeated uses of one physical slot. Give independent
allocations distinct names. A change in physical layout needs its own
alias and value checks.

`check` inspects a finite list in topological order. A malformed declaration
such as an unknown event raises an exception. A failed ordering check
returns a witness. `require()` raises with the failing edge and resource.
The caller supplies the effects and synchronization guarantees. The check
does not establish that participants reach a barrier at runtime or that an
instruction implements a declared guarantee. See the [cooperative launch
checks](cooperative.md) for a backend example and the [pipeline
checker](../src/loopty/pipeline/__init__.py) for symbolic iteration spaces.

## Edit guarantees as a recipe

Two guarantees between the same events can cover different resources.
`coalesce` combines their coverage. `narrow` restricts resources or
participants. `substitute` replaces a group of edges together or removes
them when the replacement is empty.

```python
from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.synchronization import coalesce, narrow, substitute

a = Event("fill", "A", writes=("tile",))
b = Event("read", "B", reads=("tile",))
x = Sync("fill", "read", participants=("A", "B"), resources=("tile",))
y = Sync("fill", "read", participants=("A", "B"), resources=("spare",))
p = ExecutionPlan((a, b), (x, y))
merged = p.transform(coalesce(x, y))
slim = merged.transform(narrow(merged.syncs[0], resources=("tile",)))
assert slim == p.transform(substitute((y,)))
```

Use `transform` to check each step. Calling a recipe directly produces a
candidate you can inspect with `check()`, including a failing candidate.
These operations change declared guarantees. A target still has to choose
a legal instruction or reject the result. See [why two safe removals can
conflict](invariants.md#do-independent-changes-commute).
