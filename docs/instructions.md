# Describe an instruction

Suppose four workers hold one number each. Workers `a` and `b` want to swap
numbers, and so do `c` and `d`. Should every worker wait for all four sends
to finish? We can describe both a group barrier and a pairwise exchange,
then check which handoffs each needs.

## Name the workers

An agent is a worker whose operations run in order. A `Group` gives a name
and an order to a set of agents. A target can use groups for lanes, queues
or any other participants. A subgroup keeps the same agent identities.

```python
from loopty.pipeline.instructions import Group

row = Group("row", ("a", "b", "c", "d"))
pair = row.subgroup("pair", ("a", "b"))
diagonal = row.subgroup("diagonal", ("c", "a"))
```

These two subgroups share `a`. You can represent overlapping connections
without giving each agent a single parent. Membership alone imposes no
execution order.

## Describe what changes

An instruction takes a group and any operands its adapter needs. Its effect
builder returns a fragment of an [execution plan](execution.md). Here is an
instruction that writes one resource on the first member of a group.

```python
from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Instruction

def write(group, resource, *, name):
    event = Event(name, group.members[0], writes=(resource,))
    return ExecutionPlan((event,))

put = Instruction("put", write)
first = put(pair, "tile", name="fill")
second = put(pair, "tile", name="replace")
first.then(second).check().require()
```

Both writes run on `a`. Try using `diagonal` for the second call. Its first
member is `c`, so the two writes need an explicit [ordering edge](effects.md).

Calling the instruction checks that its agents and synchronization
participants belong to the group. For `collective=True` every member must
have an event. Check ordering on the assembled plan so an asynchronous issue
can have its completion in a later fragment.

## Swap neighbors

The [example](../examples/execution/exchange.py) uses one logical slot per
sender. In the scratchpad version each worker stores its number, waits at
a group barrier and reads its neighbor's slot. The direct version sends the
number to its peer. Only that peer waits for it.

```python
from examples.execution.exchange import direct, scratchpad, simulate

inputs = {"a": 0, "b": 1, "c": 2, "d": 3}
wide = scratchpad(row)
narrow = wide.transform(lambda _: direct(row))
assert simulate(wide, inputs) == simulate(narrow, inputs)
print(simulate(narrow, inputs))  # {'a': 1, 'b': 0, 'c': 3, 'd': 2}
```

The barrier contributes 16 ordering edges, one from each send to each
receive. The direct version needs four. Both use the same event names and
logical resources, so `transform` can check the replacement against the
original conflicts. Remove one direct edge to see which value is at risk.

```python
from dataclasses import replace

broken = replace(narrow, syncs=narrow.syncs[1:])
assert broken.check().witness.resource == "slot/a"
```

The simulator interprets copies in submission order. Edge counts describe
the declared guarantees. Timing, physical storage and the availability of
a direct link depend on the target. A backend must validate these assumptions
and implement the data transfers. See the [DMA simulator](adapter.md) for
an example that checks physical bank selection and reuse.
