"""Two implementations of a neighbor exchange on a simulated group."""

from loopty.pipeline.effects import Event, Sync, barrier
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Group, Instruction


def _copies(group: Group):
    if len(group.members) % 2:
        raise ValueError("neighbor exchange needs pairs of agents")
    sends, receives = [], []
    for i, agent in enumerate(group.members):
        peer = group.members[i ^ 1]
        sends.append(
            Event(
                f"send/{agent}", agent, reads=(f"x/{agent}",), writes=(f"slot/{agent}",)
            )
        )
        receives.append(
            Event(
                f"receive/{agent}",
                agent,
                reads=(f"slot/{peer}",),
                writes=(f"y/{agent}",),
            )
        )
    return tuple(sends), tuple(receives)


def _scratchpad(group: Group):
    sends, receives = _copies(group)
    slots = tuple(send.writes[0] for send in sends)
    edges = barrier(sends, receives, participants=group.members, resources=slots)
    return ExecutionPlan(sends + receives, edges)


def _direct(group: Group):
    sends, receives = _copies(group)
    edges = []
    for i, send in enumerate(sends):
        receive = receives[i ^ 1]
        pair = group.subgroup("link", (send.agent, receive.agent))
        edges.append(
            Sync(
                send.name,
                receive.name,
                participants=pair.members,
                endpoints=(send.agent, receive.agent),
                resources=send.writes,
            )
        )
    return ExecutionPlan(sends + receives, tuple(edges))


scratchpad = Instruction("scratchpad", _scratchpad, collective=True)
direct = Instruction("direct", _direct, collective=True)


def simulate(plan: ExecutionPlan, inputs: dict[str, int]) -> dict[str, int]:
    """Interpret the example's single-value copies in submission order."""
    plan.check().require()
    memory = {f"x/{agent}": value for agent, value in inputs.items()}
    for event in plan.events:
        (source,), (destination,) = event.reads, event.writes
        memory[destination] = memory[source]
    return {agent: memory[f"y/{agent}"] for agent in inputs}


if __name__ == "__main__":
    group = Group("row", ("a", "b", "c", "d"))
    inputs = dict(zip(group.members, range(4), strict=True))
    for implementation in (scratchpad, direct):
        plan = implementation(group)
        print(implementation.name, len(plan.syncs), "edges", simulate(plan, inputs))
