# Local copies and messages

A worker has filled a buffer. Another computation needs its contents.
When may that computation read it? When may the first worker reuse the
space? What has to happen for either worker to get there?

For a local copy the two permissions often return together. For a
message they can return at different times. Completing a send lets the
sender reuse its input. The receiver still has to finish its own request
before reading the result.

```text
Local copy

     read source ──┐
                   ├── copy completes ── reuse source, read destination
write destination ─┘

Matched transfer

sender     post send ─────────┬── send completes ──── reuse source
                              │
                       both posts exist
                              │
receiver   post receive ──────┴── receive completes ─ read destination
```

The vertical line indicates a prerequisite. Neither completion has to
come first. This model uses a fixed partner for each message and requires
both posts for completion. An implementation that buffers a send may
allow it to finish earlier.

## Use one copy description

An `Event` describes an action. Its **agent** is a sequence of operations
that run in order, such as a command queue or an MPI rank. Its **resources**
name the actual storage touched. A borrower may read a source while another
reader uses it. A destination under construction needs exclusive access.

```python
from loopty.effects import Event
from loopty.execution import ExecutionPlan
from loopty.stdlib.progress import Protocol, handoff
from loopty.stdlib.synchronization import delay

copy = Event("pack", "a", reads=("device",), writes=("host",),
             asynchronous=True)
local = handoff(copy)

move = Event("send", "a", reads=("host",), writes=("halo",),
             asynchronous=True)
remote = handoff(move, receiver="b")
print(local.local, remote.matches)
```

`handoff(move)` would copy into storage accessible to agent `a`.
Adding `receiver="b"` splits the same effects into a send and a receive
with separate completions. The adapter must realize that route and
preserve the payload. To derive effects for a particular layout, pass
the result of [transfer_event](physical-effects.md) as the copy.

## Move a wait through work

Suppose the sender can also compute the interior cells of a grid.
They read the same host data as the send. The receiver needs the new
halo to compute its boundary.

```python
work = Protocol(ExecutionPlan((
    Event("inner", "a", reads=("host",)),
    Event("edge", "b", reads=("halo",)),
    Event("reuse", "a", writes=("host",)),
)))
serial = local.then(remote).then(work)
overlap = serial.transform(delay("send.done", until="inner"))
timeline = overlap.trace()
timeline.progress.require()
for step in timeline.steps:
    print(step.event.name, [loan.issue for loan in step.held])
```

This prints one allowed order. Follow `send` in the list of outstanding
requests. It stays live during `inner`. At `send.done` the sender gets
permission to overwrite `host`. Try moving that wait one operation further.

```python
try:
    overlap.transform(delay("send.done", until="reuse"))
except ValueError as error:
    assert "host" in str(error)
    print(error)
```

Moving `pack.done` past `send` would instead put a read ahead of the
copy that supplies its data. Moving `send.ready` past `edge` would let
the receiving worker read an incomplete halo. All three errors are
checked by the same resource ordering rules.

## When safe accesses can still stall

A queue with one slot can force a wait even when there are no conflicting
array accesses. Here the worker tries to start a second copy before
returning the first slot. The only event that can free the slot sits
behind the blocked operation.

```python
from loopty.stdlib.progress import Credits

other = Event("other", "a", reads=("x",), writes=("y",), asynchronous=True)
pair = local.then(handoff(other, receiver="b"))
early = pair.transform(delay("pack.done", until="other"))
one = early.limited(Credits("queue", 1, ("pack", "other")))
two = early.limited(Credits("queue", 2, ("pack", "other")))
assert not one.check().ok
print(one.trace().progress.blocked)
two.check().require()
```

The checker explores four states with one slot and twelve with two.
For an independent check, export the same finite rules to TLA+.
From a checkout, append this block to the preceding Python.

```python
from scripts.export_tla import protocol_model

for candidate in (one, two):
    text = protocol_model(candidate)
    assert "Terminates" in text
```

Save `text` for the chosen candidate as `Exchange.tla` and use the
[model checking instructions](progress.md). The exporter uses event
numbers in plan order. A wait returns its slot before issuing a new
operation at the same event. The model assumes enabled steps eventually run.

## Choose the level of checking

| Question | Representation | Check |
| --- | --- | --- |
| Which iterations may change order? | `Schedule` | Loop domains, accesses and dependence relations |
| Which bytes or elements overlap? | Spaces, layouts and physical views | Allocation identity and offsets |
| Who may use a buffer now? | `ExecutionPlan` | Conflicting effects, completion and visibility |
| Can the workers finish? | `Protocol` | Prerequisites, fixed partners and optional finite capacities |

These checks compose. A serial kernel can stay in Loopy. A local GPU
[copy pipeline](staging.md) and a [two-rank exchange](step-05.md) can
both use `Protocol`. Pass `local=` explicitly for asynchronous operations
that can complete without another post. An unclassified request is an
error. The earlier `Rendezvous` name remains available.

Use `protocol.lower(adapter)` to require the progress and ownership
checks before passing the whole protocol to a backend. The backend is
responsible for visibility, routing, tags, message sizes and the actual
implementation. A barrier can order access to shared storage. It cannot
copy a value between disjoint address spaces.

The hierarchy describes placement. Links and scopes describe which
workers can reach each other. Real machines can have overlapping groups,
so a single tree of progressively slower memories cannot capture all
legal routes. The current checks cover finite programs with declared
resources. They do not infer MPI matching from source code or model
wildcards, failed workers, arbitrary loops or hardware forward progress.

Try [Step 07](step-07.md) to derive transfers from a tiled loop and
[Step 08](step-08.md) to combine results across workers.

To plan larger workloads, [Step 18](step-18.md) computes boundary sets
symbolically. [Step 22](step-22.md) assigns unequal batches to computers
with different throughput, memory limits and communication costs.
