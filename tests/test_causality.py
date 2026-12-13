import json
from pathlib import Path

from scripts.causality import cases


def test_tutorial_matches_checker_and_enumerates_early_read():
    examples = cases()
    data = Path(__file__).resolve().parents[1] / "docs" / "causality.json"
    assert json.loads(data.read_text()) == examples

    safe = examples["wait"]
    assert safe["witness"] is None
    assert safe["orders"] == [
        ["write x", "write y", "add"],
        ["write y", "write x", "add"],
    ]

    unsafe = examples["free"]
    assert unsafe["witness"]["resource"] == "y"
    assert unsafe["witness"]["before"] == "write y"
    assert unsafe["witness"]["after"] == "add"
    assert len(unsafe["orders"]) == 3
    assert ["write x", "add", "write y"] in unsafe["orders"]
