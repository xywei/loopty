"""Refresh the interactive tutorial with python -m scripts.causality."""

import json
from dataclasses import asdict, replace
from itertools import permutations
from pathlib import Path

from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan


def cases():
    x = Event("write x", "A", writes=("x",))
    y = Event("write y", "B", writes=("y",))
    add = Event("add", "A", reads=("x", "y"), writes=("total",))
    handoff = Sync("write y", "add", participants=("B", "A"), resources=("y",))
    plan = ExecutionPlan((x, y, add), (handoff,))

    result = {}
    for name, candidate in (("wait", plan), ("free", replace(plan, syncs=()))):
        checked = candidate.check()
        # Enumerate the toy machine's possible runs separately from the checker.
        # Each step completes in full before the next worker takes a turn.
        orders = []
        for order in permutations(candidate.events):
            if order.index(x) > order.index(add):  # Worker A's own program.
                continue
            if candidate.syncs and order.index(y) > order.index(add):
                continue
            orders.append([event.name for event in order])
        result[name] = {
            "orders": orders,
            "witness": asdict(checked.witness) if checked.witness else None,
        }
    return result


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs" / "causality.json"
    path.write_text(json.dumps(cases(), indent=2) + "\n")
