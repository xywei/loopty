import json
import runpy
from pathlib import Path

from examples.execution.diamond import competing_removals


def test_external_pair_budget():
    root = Path(__file__).resolve().parents[1]
    report = runpy.run_path(
        str(root / ".agents/skills/loopty-evolution/scripts/check_pairs.py")
    )["report"]
    base, early, late = competing_removals()
    edits = dict(late=late, early=early, unchanged=lambda p: p)
    data = json.loads(json.dumps(report(base, edits, 1)))
    assert data["untried"] == 2
    (pair,) = data["comparisons"]
    assert pair["names"] == ["early", "late"]
    assert pair["individually_valid"]
    assert not pair["commutes"]
    assert all(r["failed_step"] == 2 for r in pair["routes"])
