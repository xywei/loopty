"""A synchronous NumPy and C interpreter for finite execution plans."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from loopty.effects import Event
from loopty.execution import ExecutionPlan
from loopty.flow import statement_accesses
from loopty.launches import LaunchPlan
from loopty.schedule import Schedule


def call_event(name: str, agent: str, call: Schedule | LaunchPlan) -> Event:
    """Summarize a call at whole-argument granularity, ignoring private storage."""
    term = (call._checked_schedule() if isinstance(call, LaunchPlan) else call).term
    params = dict(term.params)
    reads, writes = set(), set()
    for stmt in term.stmts:
        for array, _, kind, _, _ in statement_accesses(stmt, term):
            if array in params:
                if kind != "write":
                    reads.add(array)
                if kind != "read":
                    writes.add(array)
    # Contracts and size inference can inspect otherwise unused arguments.
    reads.update(params.keys() - writes)
    return Event(name, agent, reads=tuple(sorted(reads)), writes=tuple(sorted(writes)))


def host(calls: Mapping[str, Schedule | LaunchPlan | Callable]):
    """Build a serial adapter. Callbacks must finish all declared work on return."""
    bindings = dict(calls)

    def compile_plan(plan: ExecutionPlan):
        plan.check().require()
        if bindings.keys() != {e.name for e in plan.events}:
            raise ValueError("bind exactly one call per event")
        steps = []
        resources = set()
        for event in plan.events:
            if event.asynchronous:
                raise ValueError("host calls must be synchronous")
            call = bindings[event.name]
            if isinstance(call, Schedule | LaunchPlan):
                schedule = (
                    call._checked_schedule() if isinstance(call, LaunchPlan) else call
                )
                if schedule.target != "c":
                    raise ValueError("host requires a C schedule")
                actual = call_event(event.name, event.agent, schedule)
                if set(actual.reads) != set(event.reads) or set(actual.writes) != set(
                    event.writes
                ):
                    raise ValueError(f"{event.name} effects differ from the schedule")
                call = call.compiled()
            if not callable(call):
                raise TypeError(f"{event.name} needs a callable implementation")
            names = tuple(dict.fromkeys(event.reads + event.writes))
            resources.update(names)
            steps.append((call, names))

        def run(**arrays):
            if resources != arrays.keys():
                raise ValueError("supply exactly the declared resources")
            seen = []
            for name, value in arrays.items():
                if not isinstance(value, np.ndarray):
                    raise TypeError(f"{name} must be a NumPy array")
                if any(np.may_share_memory(value, other) for other in seen):
                    raise ValueError(f"{name} may alias another resource")
                seen.append(value)
            for call, names in steps:
                call(**{name: arrays[name] for name in names})

        return run

    return compile_plan
