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
