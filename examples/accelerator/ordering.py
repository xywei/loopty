"""Check instruction ordering for the two-bank DMA simulator."""

from dataclasses import replace

from examples.accelerator import adapter

from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan


def ordering(program: adapter.Program) -> ExecutionPlan:
    """Compare emitted commands with a serial traversal of the logical tiles."""
    agents = ("dma", "consumer")
    operations = {}
    for t in range(program.tiles):
        bank = (f"sram[{adapter.slot(t)}]",)
        issue = Event(
            f"dma[{t}]", "dma", reads=(f"x[{t}]",), writes=bank, asynchronous=True
        )
        operations["dma", t] = issue
        operations["wait", t] = Event(f"wait[{t}]", "consumer", completes=(issue.name,))
        operations["load_release", t] = Event(
            f"load_release[{t}]", "consumer", reads=bank, writes=("rf",)
        )
        operations["square_store", t] = Event(
            f"square_store[{t}]", "consumer", reads=("rf",), writes=(f"y[{t}]",)
        )

    reference = ExecutionPlan(tuple(operations.values()))
    events, syncs = [], []
    for op in program.code:
        t = op.tile
        if type(t) is not int or (op.opcode, t) not in operations:
            raise ValueError(f"unknown instruction {op.opcode}[{t}]")
        event = operations[op.opcode, t]
        events.append(event)
        if op.opcode in ("dma", "load_release"):
            offsets = op.writes if op.opcode == "dma" else op.reads
            if {i // adapter.LANES for i in offsets} != {adapter.slot(t)}:
                raise ValueError(f"{event.name} accesses the wrong SRAM bank")
        if op.opcode == "wait":
            issue = operations["dma", t]
            syncs.append(
                Sync(
                    issue.name,
                    event.name,
                    participants=agents,
                    resources=issue.reads + issue.writes,
                )
            )
        if op.opcode == "dma" and t >= adapter.SLOTS:
            release = operations["load_release", t - adapter.SLOTS]
            syncs.append(
                Sync(
                    release.name,
                    event.name,
                    participants=agents,
                    resources=event.writes,
                )
            )
    return replace(reference, events=tuple(events), syncs=tuple(syncs))


if __name__ == "__main__":
    plan = ordering(adapter.lower(19))
    plan.check().require()
    print("Checked", *(event.name for event in plan.events))
    missing = tuple(edge for edge in plan.syncs if edge.after != "dma[2]")
    print("Without the first release", replace(plan, syncs=missing).check().witness)
