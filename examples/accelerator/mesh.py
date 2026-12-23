"""Lower a three-point stencil to neighbor messages on a directed mesh."""

from __future__ import annotations

from collections import Counter
from functools import partial

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Group, Instruction
from loopty.pipeline.transfers import Space
from loopty.stdlib.physical import View
from loopty.stdlib.topology import Topology


@kernel
def stencil(x: Arr[Fin[m], Fin[n], Real], y: Arr[Fin[m], Fin[n], Real]):  # noqa: F821
    for i, j in y.dom:
        y[i, j] = (
            x[i, j] + (x[i - 1, j] if i > 0 else 0.0) + (x[i, j - 1] if j > 0 else 0.0)
        )


def _agent(i, j):
    return f"{i},{j}"


def mesh(rows=7, columns=11):
    """One-way wires run south and east. There is no wraparound."""
    cells = tuple(np.ndindex(rows, columns))
    workers = Group("mesh", tuple(_agent(i, j) for i, j in cells))
    links = frozenset(
        (_agent(i, j), _agent(r, c))
        for i, j in cells
        for r, c in ((i + 1, j), (i, j + 1))
        if r < rows and c < columns
    )
    return Topology(workers, links)


def _slot(space, row, offset):
    if not 0 <= offset < space.capacity:
        raise ValueError(f"outside {space.name} bank")
    return View(f"{space.name}/{row}").resources((offset,))[0]


def _stencil(group, shape, *, deferred):
    """Only the sender and the consuming worker participate in each handoff."""
    rows, columns = shape
    north = Space("north", "row", columns)
    west = Space("west", "row", columns - 1) if columns > 1 else None
    sends, waits, sums, edges = [], [], [], []
    for i, j in np.ndindex(rows, columns):
        dst = _agent(i, j)
        inputs = [f"x/{dst}"]
        incoming = []
        if i:
            incoming.append((_agent(i - 1, j), _slot(north, i, j)))
        if j:
            incoming.append((_agent(i, j - 1), _slot(west, i, j - 1)))
        for src, slot in incoming:
            inputs.append(slot)
            send = Event(
                f"put/{slot}",
                src,
                reads=(f"x/{src}",),
                writes=(slot,),
                asynchronous=deferred,
            )
            sends.append(send)
            after = f"add/{dst}"
            if deferred:
                after = f"wait/{slot}"
                waits.append(Event(after, dst, completes=(send.name,)))
            edges.append(
                Sync(
                    send.name,
                    after,
                    participants=(src, dst),
                    endpoints=(src, dst),
                    resources=send.reads + send.writes if deferred else send.writes,
                )
            )
        sums.append(Event(f"add/{dst}", dst, reads=inputs, writes=(f"y/{dst}",)))
    return ExecutionPlan(tuple(sends + waits + sums), tuple(edges))


blocking = Instruction("put", partial(_stencil, deferred=False), collective=True)
queued = Instruction("put_wait", partial(_stencil, deferred=True), collective=True)


def simulator(target, x):
    """Bind an FP64 input and return a lowering for ExecutionPlan.lower."""
    if x.ndim != 2 or x.dtype != np.float64 or not x.size:
        raise ValueError("expected a nonempty FP64 matrix")

    def run(plan):
        target.require_direct(plan)
        # Ordering checks cannot identify the intended arithmetic or determine
        # whether a signal implements a legal target instruction.
        reference = queued if any(e.asynchronous for e in plan.events) else blocking
        expected = reference(target.group, x.shape)
        if set(plan.events) != set(expected.events) or Counter(plan.syncs) != Counter(
            expected.syncs
        ):
            raise ValueError("unsupported mesh instructions or synchronization")
        memory = {f"x/{_agent(i, j)}": x[i, j] for i, j in np.ndindex(x.shape)}
        pending = {}
        for event in plan.events:
            if event.completes:
                (issue,) = event.completes
                slot, value = pending.pop(issue)
                memory[slot] = value
            else:
                (slot,) = event.writes
                first, *rest = event.reads
                value = memory[first]
                if event.name.startswith("add/"):
                    # Keep the reference additions of +0 at the boundaries.
                    neighbors = {
                        source.split("/")[0]: memory[source] for source in rest
                    }
                    value = (
                        value + neighbors.get("north", 0.0) + neighbors.get("west", 0.0)
                    )
                if event.asynchronous:
                    pending[event.name] = slot, value
                else:
                    memory[slot] = value
        y = np.empty_like(x)
        for i, j in np.ndindex(x.shape):
            y[i, j] = memory[f"y/{_agent(i, j)}"]
        return y

    return run


if __name__ == "__main__":
    target = mesh()
    x = np.arange(77.0).reshape(7, 11)
    y = Arr.zeros(x.shape)
    stencil(Arr.from_numpy(x), y)
    plan = blocking(target.group, x.shape)
    edited = plan.transform(lambda _: queued(target.group, x.shape))
    for variant in (plan, edited):
        np.testing.assert_array_equal(
            variant.lower(simulator(target, x)), np.asarray(y)
        )
        print(len(variant.events), "events,", len(variant.syncs), "links")
