"""Check table lifetime and cast evidence before a placement can be timed."""

from dataclasses import replace
from pathlib import Path

import pytest
from lanky.check import import_path

pytest.importorskip("egglog")
pytest.importorskip("lanky.derivation")

bench = import_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/placement_search.py")
)


@pytest.mark.parametrize(
    ("workload", "tile_step"), [("weighted_rows", "split"), ("pairs", "tile")]
)
def test_placements_and_partial_final_tile(workload, tile_step):
    calls, records = bench.checked_calls(workload, rows=7, columns=3, tile=4)
    assert set(calls) == {"precomputed", "recomputed", "tiled"}
    assert "recompute.rewrite" in records["recomputed"]["decided"]
    assert f".{tile_step}(" in records["tiled"]["recipe"]
    assert "cast.monotone" in records["tiled"]["decided"]
    for record in records.values():
        assert record["max_abs_error"] < 1e-12
        assert "precompute.definedness" in record["decided"]
        assert "precompute.monotone" in record["decided"]


def test_reject_missing_and_weakened_lifetime_evidence():
    plans, *_ = bench.workload("weighted_rows", rows=7, columns=3, tile=4)
    facts = plans["tiled"].facts()
    (lifetime,) = [
        f for f in facts if f.kind == "monotone" and f.id.startswith("precompute:")
    ]
    without = [f for f in facts if f is not lifetime]
    with pytest.raises(ValueError, match="missing storage|only assumed"):
        bench.verify_rows("tiled", without)
    with pytest.raises(ValueError, match="only assumed"):
        bench.verify_rows("tiled", [*without, replace(lifetime, rests_on=("missing",))])
