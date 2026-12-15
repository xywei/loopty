"""Recompute the study claims from raw samples, without rerunning timings."""

import json
from pathlib import Path
from statistics import median

from benchmarks.plate_holdout import comparison

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_confirmation():
    study = json.loads((DOCS / "plate-study.json").read_text())
    assert study["confirmation"]["seed"] != study["discovery"]["seed"]
    for section in study.values():
        for field in section["results"]:
            for r in field["rows"]:
                assert median(r["samples_ns"]) == r["median_ns"]
                if r["method"] != "sample":
                    assert r["first"] == field["reference"]
    fields = study["confirmation"]["results"]
    assert len(fields) == 24
    for name, stats in study["confirmation"]["summary"].items():
        measured = comparison(fields, name)
        assert stats["wins"] == measured["wins"]
        assert round(stats["median"], 6) == round(measured["median"], 6)
        assert [round(x, 6) for x in stats["interval"]] == [
            round(x, 6) for x in measured["interval"]
        ]


def test_spectral_controls():
    for study in json.loads((DOCS / "spectral-study.json").read_text()):
        for key, data in study["cases"].items():
            for batch in ("uniform", "boundary"):
                trials = data[batch]["trials"]
                assert ("native_factor" in trials) == (key == "grid")
                for row in trials.values():
                    assert len(row["samples_ns"]) == 9
                    assert median(row["samples_ns"]) == row["median_ns"]
                    if "wrong" in row:
                        assert row["wrong"] == 0
                    else:
                        assert row["max_abs_error"] < 9e-16
