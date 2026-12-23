import json

import pytest
from scripts.inspect_recipes import inspect_recipes
from scripts.stencil_recipes import base, recipes


def test_report_keeps_refusal_and_continues():
    report = json.loads(json.dumps(inspect_recipes(base, recipes)))
    original, refused, _, tiled = report["variants"]
    assert not original["history"]
    assert refused["state"] == "refused"
    assert refused["witness"]
    assert refused["facts"][0]["effective"] == "refuted"
    assert tiled["state"] == "checked"
    assert tiled["buildable"]
    assert len(tiled["history"]) == 2
    assert all(f["effective"] == "decided" for f in tiled["facts"])


def test_programmer_errors_propagate():
    with pytest.raises(TypeError, match="must return a Schedule"):
        inspect_recipes(base, {"broken": lambda s: None})


def test_timeline_is_opt_in_and_does_not_change_evidence():
    plain = inspect_recipes(base, recipes)
    report = inspect_recipes(base, recipes, timeline=True)
    for before, after in zip(plain["variants"], report["variants"], strict=True):
        if after["state"] != "refused":
            (launch,) = after.pop("launches")
            events = launch["events"]
            assert [e["name"] for e in events if e["kind"] == "instruction"] == ["S0"]
            assert events[0]["kind"] == "enter"
            assert events[-1]["kind"] == "leave"
        assert before == after


def test_codegen_refusal_keeps_recipe_result(monkeypatch, capsys):
    def refuse(plan):
        print("backend diagnostic")
        raise ValueError("unsupported control flow")

    monkeypatch.setattr("scripts.inspect_recipes.launch_plan", refuse)
    (original,) = inspect_recipes(base, {"base": recipes["Original"]}, timeline=True)[
        "variants"
    ]
    assert original["state"] == "checked"
    assert original["launch_error"] == "unsupported control flow"
    assert "backend diagnostic" in capsys.readouterr().err


def test_execution_order_and_conflict_in_demo():
    from scripts.inspect_recipes import execution_report
    from scripts.stencil_recipes import executions

    valid, invalid = map(execution_report, executions().values())
    assert valid["ok"] and valid["witness"] is None
    assert valid["events"] == invalid["events"]
    assert valid["syncs"] and not invalid["syncs"]
    assert not invalid["ok"]
    conflict = json.loads(json.dumps(invalid))["witness"]
    assert conflict["resource"] == "x"
    assert (conflict["before"], conflict["after"]) == ("copy", "square")


def test_execution_report_preserves_reference_across_reordering():
    from dataclasses import replace

    from scripts.inspect_recipes import execution_report

    from loopty.pipeline.effects import Event
    from loopty.pipeline.execution import ExecutionPlan

    write = Event("write", "cpu", writes=("x",))
    read = Event("read", "cpu", reads=("x",))
    original = ExecutionPlan((write, read))
    edited = execution_report(replace(original, events=(read, write)))
    fresh = execution_report(ExecutionPlan((read, write)))
    assert edited["events"] == fresh["events"]
    assert edited["reference"] == ["write", "read"] and not edited["ok"]
    assert fresh["reference"] == ["read", "write"] and fresh["ok"]


def test_stepper_preserves_successful_prefix_on_failure():
    from scripts.stencil_recipes import skew, tile

    result = inspect_recipes(base, {"bad": (tile,), "good": (skew, tile)})
    bad, good = result["variants"]
    assert bad["steps"][0]["nest"] == base.nest
    assert bad["steps"][1]["refusal"] == bad["reason"]
    assert [s["label"] for s in good["steps"]] == ["Start", "skew", "tile"]
    assert good["steps"][1]["nest"] == skew(base).nest
    assert good["steps"][2]["nest"] == good["nest"]
    assert "monotone" in good["steps"][2]["added"]
