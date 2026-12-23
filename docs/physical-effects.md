# Check when two transfers reuse memory

A tile number tells you which values a copy carries. Its destination
addresses tell you when it might overwrite another tile. In the
[two-buffer simulator](adapter.md), tile 0 occupies SRAM elements 0–7,
tile 1 occupies 8–15, and tile 2 uses 0–7 again.

## Name the allocations

Run the following snippets in order from a checkout. The simulator needs
no device. A 19-element input gives three transfers of eight elements each
with padding in the last transfer.

```python
from examples.accelerator import adapter
from loopty.stdlib.physical import View, transfer_event

moves = adapter.lower(19).moves
dma, load = moves[0]
views = {
    dma.source.memory: View("input"),
    dma.destination.memory: View("cluster0/sram"),
    load.destination.memory: View("group0/registers"),
}
```

Each key is a [memory space](hardware.md) in the storage plan. A view
identifies the actual allocation used for this instance of the space.
Include the owner in its name when hardware replicates the allocation.
For example, `cluster1/sram` identifies a second cluster's private copy.

## Follow the physical addresses

```python
put = transfer_event("put", "dma", dma, bindings=views)
take = transfer_event("take", "worker", load, bindings=views)

print(dma.writes)  # (1, 0, 3, 2, 5, 4, 7, 6)
assert put.writes == take.reads == View("cluster0/sram").resources(range(8))
```

The [transfer records](../src/loopty/pipeline/transfers.py) already include the
placement and layout. Swapping adjacent lanes changes their address order.
The set of elements touched stays the same.

## Check a refill

For this first check each event represents a completed operation. The
worker can take the first tile after the DMA agent publishes its writes.

```python
from loopty.pipeline.effects import Sync
from loopty.pipeline.execution import ExecutionPlan

agents = ("dma", "worker")
publish = Sync("put", "take", participants=agents, resources=put.writes)
first = ExecutionPlan((put, take), (publish,))

def refill(tile):
    copy = transfer_event("next", "dma", moves[tile][0], bindings=views)
    return ExecutionPlan((copy,))

first.then(refill(1)).check().require()
race = first.then(refill(2)).check().witness
assert (race.before, race.after, race.resource) == (
    "take", "next", "cluster0/sram[0]"
)

release = Sync("take", "next", participants=agents, resources=take.reads)
first.then(refill(2), syncs=(release,)).check().require()
```

Tile 1 can use the second buffer immediately. The release makes tile 2
wait for the worker to finish reading the first buffer. To model an
asynchronous issue, pass `asynchronous=True` to `transfer_event` and add
a [completion event](effects.md) before publishing the result.

## Describe partial overlap

Two pools can be views into one larger allocation. Use the same name
and specify the starting element of each view.

```python
a = View("arena").resources(range(8))
b = View("arena", base=7).resources(range(8))
assert set(a) & set(b) == {"arena[7]"}
```

Use one element size throughout an allocation. The adapter supplies the
allocation names, owner instances and base offsets. The checker cannot
infer them from pointers. It compares the declared accesses across events
and rejects overlap between the source and destination of a single copy.
The [simulator](adapter.md) separately checks that emitted instructions
preserve the lane mapping and compute the intended values.
