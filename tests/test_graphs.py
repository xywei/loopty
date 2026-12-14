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
