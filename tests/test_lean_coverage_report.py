from pathlib import Path
from runpy import run_path


def test_direct_proofs_have_their_own_denominator_and_keep_native_evidence():
    script = Path(__file__).resolve().parents[1] / "scripts" / "lean_coverage.py"
    report = run_path(str(script))["report"]
    base = dict(file="kernel.py", owner="kernel", kind="argument", seconds=1.0)
    rows = [
        {**base, "outcome": "proved", "basis": "isl"},
        {**base, "outcome": "not isl's"},
        {**base, "owner": "passes", "outcome": "proved", "why": "",
         "basis": "stored equations", "input_status": "tested"},
        {**base, "owner": "div_passes", "outcome": "not proved", "why": "needs Mathlib",
         "basis": "stored equations", "input_status": "assumed"},
    ]
    summary = report(rows)
    assert "Of 1 facts isl decides" in summary
    assert "1 more facts are not isl's to decide" in summary
    assert "Lean proved 1 of 2 program postconditions" in summary
    assert "`passes` | tested | proved" in summary
    assert "`div_passes` | assumed | not proved. needs Mathlib" in summary
