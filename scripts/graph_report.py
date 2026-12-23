"""Export static graph descriptions without serializing executable objects."""

import json
from pathlib import Path

from scripts.inspect_recipes import evidence

from loopty import Schedule
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.placement import Placement
from loopty.stdlib.progress import Protocol


def _view(caption):
    return {"caption": caption, "nodes": {}, "edges": []}


def _operation(views, name, detail, reads, writes):
    key = "step/" + name
    for mode in ("values", "execution"):
        views[mode]["nodes"][key] = [name, detail]
    values = views["values"]
    for name in sorted(set(reads) | set(writes)):
        var = "var/" + name
        values["nodes"][var] = [name, "Variable or resource"]
        if name in reads:
            values["edges"].append([var, key, "read"])
        if name in writes:
            values["edges"].append([key, var, "write"])


def _plan(plan, views, costs):
    result = plan.check()
    run = _view("Agent order and explicit synchronization. Edge labels give the scope.")
    views["execution"] = run
    previous, incoming = {}, {}
    for e in plan.events:
        detail = f"Agent {e.agent}"
        if e.asynchronous:
            detail += " · asynchronous issue"
        if e.completes:
            detail += " · completes " + ", ".join(e.completes)
        _operation(views, e.name, detail, e.reads, e.writes)
        incoming[e.name] = []
        if e.agent in previous:
            before = previous[e.agent]
            incoming[e.name].append(before)
            run["edges"].append(["step/" + before, "step/" + e.name, "agent order"])
        previous[e.agent] = e.name
    for sync in plan.syncs:
        if sync.before not in incoming or sync.after not in incoming:
            raise ValueError("graph edge refers to an unknown event")
        visibility = (
            "all resources" if sync.resources is None else ", ".join(sync.resources)
        )
        label = (
            f"sync ({', '.join(sync.participants)}) · {visibility or 'control only'}"
        )
        incoming[sync.after].append(sync.before)
        run["edges"].append(["step/" + sync.before, "step/" + sync.after, label])

    history = _view(
        "The reference defines required conflicts. Intermediate edits are not recorded."
    )
    views["derivations"] = history
    history["nodes"]["reference"] = [
        "Reference",
        " → ".join(e.name for e in plan.reference),
    ]
    history["nodes"]["candidate"] = ["Candidate", " → ".join(incoming)]
    history["edges"].append(["reference", "candidate", "compared with"])
    witness = result.witness
    if witness:
        edge = " → ".join(filter(None, [witness.before, witness.after]))
        detail = " · ".join(filter(None, [edge, witness.resource, witness.reason]))
    else:
        detail = "Declared conflicts preserve reference order."
    history["nodes"]["check"] = ["Conflict" if witness else "Order checked", detail]
    history["edges"].append(["candidate", "check", "result"])
    if costs is not None:
        if set(costs) != set(incoming) or any(
            type(c) is not int or c < 0 for c in costs.values()
        ):
            raise ValueError(
                "supply nonnegative integer ticks for exactly the plan events"
            )
        if any(e.asynchronous for e in plan.events):
            raise ValueError("asynchronous durations require a separate timing model")
        if result.ok and incoming:
            # A checked execution plan lists events in topological order.
            totals, parent = {}, {}
            for name, preds in incoming.items():
                prior = max(preds, key=totals.get, default=None)
                parent[name] = prior
                totals[name] = costs[name] + totals.get(prior, 0)
                run["nodes"]["step/" + name][1] += f" · {costs[name]} ticks"
            last = max(totals, key=totals.get)
            ticks, path = totals[last], []
            while last is not None:
                path.append(last)
                last = parent[last]
            run["caption"] += f" Critical path · {ticks} ticks · " + " → ".join(
                reversed(path)
            )
    return "Execution plan", detail if witness else None


def _schedule(s, views):
    s.require_buildable()
    entry = s.kernel.default_entrypoint
    run = _view(
        "Explicit Loopy instruction dependencies before code generation. "
        "Loop iterations and implicit ordering are omitted."
    )
    views["execution"] = run
    variables = set(entry.arg_dict) | set(entry.temporary_variables)
    for insn in entry.instructions:
        _operation(
            views,
            insn.id,
            str(insn),
            insn.read_dependency_names() & variables,
            insn.assignee_var_names(),
        )
        for pred in sorted(insn.depends_on):
            run["edges"].append(
                ["step/" + pred, "step/" + insn.id, "depends on predecessor"]
            )

    history = _view(
        "Recorded schedule history. Facts belong to the resulting schedule."
    )
    views["derivations"] = history
    history["nodes"]["base"] = ["Original", s.term.name]
    last = "base"
    for i, step in enumerate(s.history, 1):
        key = f"edit/{i}"
        history["nodes"][key] = [f"Step {i}", step]
        history["edges"].append([last, key, "then"])
        last = key
    for fact in evidence(s.facts()):
        key = "fact/" + fact["id"]
        label = fact["kind"] + " · " + fact["effective"]
        if fact["heuristic"]:
            label += " (heuristic)"
        detail = fact["statement"] + "\n" + fact["id"]
        if fact["under"]:
            detail += "\nUnresolved · " + ", ".join(fact["under"])
        history["nodes"][key] = [label, detail]
        history["edges"].append([last, key, "records"])
        for dependency in fact["rests_on"]:
            parent = "fact/" + dependency
            history["nodes"].setdefault(parent, ["External fact", dependency])
            history["edges"].append([parent, key, "supports"])
    return s.key, None


def _protocol(obj, views, costs):
    """Keep an operation selected across all views, including its obligations."""
    placement = obj if isinstance(obj, Placement) else None
    protocol = placement.protocol if placement is not None else obj
    plan = protocol.plan
    _, conflict = _plan(plan, views, costs)
    if conflict:
        return "Protocol", conflict
    progress = protocol.check()
    values, execution, why = (
        views[key] for key in ("values", "execution", "derivations")
    )
    execution["caption"] = (
        "Agent order, synchronization and peer post prerequisites. "
        "Queue capacity is checked separately."
    )
    values["caption"] = (
        "Declared buffer accesses and payload links between matched posts."
    )
    release = protocol.completions()
    for send, receive in protocol.matches:
        values["edges"].append(["step/" + send, "step/" + receive, "payload"])
        for a, b in ((send, receive), (receive, send)):
            execution["edges"].append(
                ["step/" + a, "step/" + release[b], "peer must post"]
            )
    why["caption"] = "Follow each operation to its checks and assumptions."
    last = "reference"
    if placement is not None:
        for i, edit in enumerate(placement.schedule.history):
            key = f"edit/{i}"
            why["nodes"][key] = [f"Edit {i + 1}", edit]
            why["edges"].append([last, key, "schedule"])
            last = key
        why["nodes"]["tiles"] = [
            "Partition",
            f"{len(placement.work)} tiles, "
            f"{placement.scratch.capacity} scratch slots per worker",
        ]
        why["edges"].append([last, "tiles", "project accesses"])
        why["edges"].append(["tiles", "candidate", "place"])
    reason = " → ".join(progress.cycle) or "; ".join(progress.blocked)
    detail = reason or (
        f"Explored {progress.states} reachable states."
        if progress.states
        else "Acyclic prerequisites with fixed partners."
    )
    why["nodes"]["progress"] = ["Progress checked" if progress.ok else "Stall", detail]
    why["edges"].append(["check", "progress", "then"])
    for p in protocol.pools:
        key = "pool/" + p.name
        why["nodes"][key] = [p.name, f"{p.slots} available request slots"]
        for name in p.issues:
            why["edges"].append([key, "step/" + name, "limits"])
    for e in plan.events:
        key = "step/" + e.name
        why["nodes"][key] = execution["nodes"][key].copy()
        if e.asynchronous:
            why["edges"].append([key, "step/" + release[e.name], "borrow ends"])
        why["edges"].append([key, "check", "effects"])
    return "Placed tiles" if placement is not None else "Protocol", reason or None


def graph_report(obj, *, costs=None):
    """Return a JSON-compatible report for a kernel, schedule or execution plan."""
    views = {
        "values": _view(
            "Declared reads and writes by name. "
            "A resource can have many writers and readers."
        )
    }
    if isinstance(obj, (Protocol, Placement)):
        title, conflict = _protocol(obj, views, costs)
    elif isinstance(obj, ExecutionPlan):
        title, conflict = _plan(obj, views, costs)
    else:
        if costs is not None:
            raise ValueError("costs require an execution plan")
        title, conflict = _schedule(
            obj if isinstance(obj, Schedule) else Schedule(obj), views
        )
    return {
        "format": "loopty.graphs.v1",
        "title": title,
        "conflict": conflict,
        "views": views,
    }


def export_graphs(obj, path, *, costs=None):
    """Write an inspectable JSON file or a self-contained HTML page."""
    path = Path(path)
    data = json.dumps(graph_report(obj, costs=costs), indent=2)
    if path.suffix == ".html":
        docs = Path(__file__).resolve().parents[1] / "docs"
        css = "\n".join(
            (docs / name).read_text() for name in ("site.css", "graphs.css")
        )
        js = (docs / "graphs.js").read_text()
        data = data.replace("<", r"\u003c")
        data = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Loopty graph report</title><style>{css}</style>
<main><h1>Loopty graph report</h1><div id="portable"></div></main>
<script type="application/json" id="saved-graphs">{data}</script>
<script>{js}</script></html>"""
    elif path.suffix != ".json":
        raise ValueError("choose a .json or .html file")
    path.write_text(data + "\n", encoding="utf-8")
