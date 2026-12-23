"""Rebuild the three views of the neighbor exchange with python -m scripts.graphs."""

import json
from dataclasses import asdict, replace
from pathlib import Path

from examples.execution.exchange import direct, scratchpad, simulate
from scripts.graph_report import export_graphs, graph_report

from loopty.pipeline.instructions import Group
from loopty.stdlib.contracts import compare_orders
from loopty.stdlib.synchronization import substitute

__all__ = ["export_graphs", "graph_report", "graphs"]


def graphs():
    row = Group("row", tuple("abcd"))
    inputs = dict(zip(row.members, range(4), strict=True))
    wide, links = scratchpad(row), direct(row)

    def connect(pair):
        """Change the guarantees for these receivers. Keep a stable edge order."""
        targets = {e.name for e in wide.events if e.agent in pair}

        def edit(plan):
            kept = [s for s in plan.syncs if s.after not in targets]
            added = [s for s in links.syncs if s.after in targets]
            edges = sorted(kept + added, key=lambda s: (s.before, s.after))
            return replace(plan, syncs=tuple(edges))

        return edit

    routes = compare_orders(wide, connect("ab"), connect("cd"))
    if not routes.commutes or routes.forward.result != links:
        raise ValueError("the two routes must reach the direct plan")

    # Each transfer uses one logical slot with one writer and one reader.
    send = {e.agent: e for e in wide.events if e.reads[0].startswith("x/")}
    receive = {e.agent: e for e in wide.events if e.writes[0].startswith("y/")}
    flow = [
        [s.name, r.name]
        for s in send.values()
        for r in receive.values()
        if s.writes == r.reads
    ]
    serial = [[send[a].name, receive[a].name] for a in row.members]
    # Hypothetical durations chosen to expose an unnecessary cross-pair wait.
    costs = dict(
        zip((e.name for e in wide.events), (1, 2, 5, 1, 2, 4, 1, 2), strict=True)
    )

    def variant(plan):
        check = plan.check()
        waits = [[s.before, s.after] for s in plan.syncs]
        order = serial + [edge for edge in waits if edge not in serial]
        # Every path in this two-stage exchange consists of a send and a receive.
        longest = max(order, key=lambda pair: sum(costs[n] for n in pair))
        return {
            "syncs": len(waits),
            "order": order,
            "critical": longest if check.ok else None,
            "output": simulate(plan, inputs) if check.ok else None,
            "witness": asdict(check.witness) if check.witness else None,
        }

    return {
        "inputs": inputs,
        "costs": costs,
        "flow": flow,
        "commutes": routes.commutes,
        "plans": {
            "wide": variant(wide),
            "ab": variant(routes.forward.first),
            "cd": variant(routes.reverse.first),
            "both": variant(routes.forward.result),
            "broken": variant(substitute((links.syncs[0],))(links)),
        },
    }


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs" / "graphs.json"
    path.write_text(json.dumps(graphs(), indent=2) + "\n")
