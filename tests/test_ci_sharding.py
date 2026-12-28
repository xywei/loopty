"""Verification tests for CI pytest sharding and workflow invariants."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARD_SCRIPT = REPO_ROOT / ".github" / "scripts" / "shard_pytest.py"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_shard_module():
    if not SHARD_SCRIPT.is_file():
        pytest.skip("no .github/scripts/shard_pytest.py in source distribution")
    spec = importlib.util.spec_from_file_location("shard_pytest", SHARD_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shard_pytest_exact_partition_and_balance() -> None:
    """All 4 shards partition 100% of tests/**/test_*.py with 0 misses/dups."""
    mod = _load_shard_module()
    all_files = mod.discover_test_files(REPO_ROOT)
    assert len(all_files) > 100
    assert any(f.startswith("tests/soundness/test_") for f in all_files)

    buckets, loads = mod.build_shards(all_files, total=4, root=REPO_ROOT)
    assert len(buckets) == 4
    assert all(len(b) > 0 for b in buckets)

    flattened = [f for b in buckets for f in b]
    assert len(flattened) == len(set(flattened)), "duplicate test file across shards"
    assert set(flattened) == set(all_files), "missed or extra test files across shards"

    # Deterministic across repeated calls
    buckets2, loads2 = mod.build_shards(all_files, total=4, root=REPO_ROOT)
    assert buckets == buckets2
    assert loads == loads2

    # Balanced weights: heaviest shard within 15% of average
    avg = sum(loads) / len(loads)
    assert max(loads) <= avg * 1.15, f"unbalanced shards: {loads}"
    assert mod.verify_partition(REPO_ROOT, total=4) == 0


def test_ci_workflow_preserves_required_jobs_and_sharding() -> None:
    if not CI_WORKFLOW.is_file():
        pytest.skip("no .github/workflows/ci.yml in source distribution")
    text = CI_WORKFLOW.read_text(encoding="utf-8")
    assert "shard: [1, 2, 3, 4]" in text
    assert ".github/scripts/shard_pytest.py" in text
    assert "refresh_example_outputs.py --check" in text
    assert "Lean smoke (core Lean)" in text
    assert "Check Python 3.14 wheel metadata" in text
    assert "loopy main 8807bdd" in text
