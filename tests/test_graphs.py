import json
from pathlib import Path

from scripts.graphs import graphs


def test_exchange_graphs():
    data = graphs()
    assert data == json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "graphs.json").read_text()
    )
    assert data["commutes"]
    plans = data["plans"]
    assert [p["syncs"] for p in plans.values()] == [16, 10, 10, 4, 3]
    for name, duration in (("wide", 9), ("ab", 7), ("cd", 9), ("both", 7)):
        p = plans[name]
        assert p["output"] == {"a": 1, "b": 0, "c": 3, "d": 2}
        assert all(pair in p["order"] for pair in data["flow"])
        assert p["critical"] in p["order"]
        assert sum(data["costs"][e] for e in p["critical"]) == duration

    failed = plans["broken"]
    assert failed["critical"] is None and failed["output"] is None
    assert failed["witness"]["resource"] == "slot/a"
    assert ["send/a", "receive/b"] not in failed["order"]


def test_kernel_schedule_and_facts():
    from examples.execution.mixed import schedule, square
    from examples.fusion import burgers_rhs
    from scripts.graphs import graph_report

    views = graph_report(burgers_rhs)["views"]
    assert ["step/flux_S0", "var/f", "write"] in views["values"]["edges"]
    assert ["var/f", "step/divergence_S0", "read"] in views["values"]["edges"]
    assert views["execution"]["edges"][0][:2] == ["step/flux_S0", "step/divergence_S0"]
    edits = graph_report(schedule.split(square.i, 4))["views"]["derivations"]
    assert "split" in edits["nodes"]["edit/1"][1]
    assert any("bijective" in label for label, _ in edits["nodes"].values())


def test_execution_parallel_branches_and_check_failure():
    from dataclasses import replace

    import pytest
    from scripts.graphs import graph_report

    from loopty.pipeline.effects import Event, Sync
    from loopty.pipeline.execution import ExecutionPlan

    source = ExecutionPlan(
        (
            Event("x", "a", writes=("x",)),
            Event("y", "b", writes=("y",)),
            Event("add", "a", reads=("x", "y")),
        ),
        (Sync("y", "add", participants=("a", "b"), resources=("y",)),),
    )
    costs = {"x": 1, "y": 3, "add": 1}
    report = graph_report(source, costs=costs)
    assert not report["conflict"]
    view = report["views"]["execution"]
    assert "4 ticks · y → add" in view["caption"]
    assert len(view["edges"]) == 2
    assert ["var/x", "step/add", "read"] in report["views"]["values"]["edges"]

    broken = graph_report(replace(source, syncs=()), costs=costs)
    assert "y → add" in broken["conflict"]
    assert "Critical path" not in broken["views"]["execution"]["caption"]
    with pytest.raises(ValueError, match="ticks"):
        graph_report(source, costs={"x": -1})
    with pytest.raises(ValueError, match="asynchronous"):
        graph_report(
            ExecutionPlan((Event("copy", "a", asynchronous=True),)), costs={"copy": 1}
        )


def test_portable_graph_export(tmp_path):
    from scripts.graphs import export_graphs, graph_report

    from loopty.pipeline.effects import Event
    from loopty.pipeline.execution import ExecutionPlan

    name = "x</script> <note>"
    plan = ExecutionPlan((Event(name, "worker", reads=(name,), writes=(name,)),))
    export_graphs(plan, tmp_path / "g.json")
    data = json.loads((tmp_path / "g.json").read_text())
    assert data == graph_report(plan)
    assert len(data["views"]["values"]["nodes"]) == 2
    export_graphs(plan, tmp_path / "g.html")
    html = (tmp_path / "g.html").read_text()
    assert name not in html
    assert "<script src=" not in html and "<link " not in html
    assert json.loads(html.split('id="saved-graphs">')[1].split("</script>")[0]) == data
