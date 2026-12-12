"""Check the comparison contract independently of vendor libraries."""

from pathlib import Path

import numpy as np
import pytest
from lanky.check import import_path

root = Path(__file__).resolve().parents[1] / "benchmarks"
compare = import_path(str(root / "blas_compare.py"))
report = import_path(str(root / "blas_report.py"))


def test_reference_and_poison():
    data, ref = compare.fixture(8, 42)
    y = (data["A"] @ data["U"]) @ data["B"].T
    assert compare.checked_error(y, ref) < 1e-12
    with pytest.raises(ValueError):
        compare.checked_error(data["A"] @ data["U"] @ data["B"], ref)
    y[3, 4] = np.nan
    with pytest.raises(ValueError):
        compare.checked_error(y, ref)


def test_selection_ignores_holdout_winners():
    def sample(seed, times):
        names = [
            "cublas-left",
            "cublas-graph-right",
            "fused-w1-s1",
            "fused-w2-s4",
            "local16",
        ]
        return dict(
            n=16,
            device="gpu",
            seed=seed,
            results={
                k: dict(wall=[t] * 3, samples=[t] * 3, error=0)
                for k, t in zip(names, times, strict=True)
            },
        )

    train = sample(29, [10, 8, 3, 4, 6])
    hold = sample(2026, [9, 6, 4, 2, 8])
    rows = list(report.rows(train, hold))
    assert rows[2]["selected"] and not rows[3]["selected"]
    assert rows[2]["speedup"] == 1.5
    assert rows[4]["speedup"] == 0.75
    with pytest.raises(ValueError, match="overlapping"):
        list(report.rows(train, train))


def test_native_call_loop(tmp_path, monkeypatch):
    """Run the actual driver at two shapes without a vendor library."""
    import shutil
    from types import SimpleNamespace

    if not shutil.which("g++") or not shutil.which("gcc"):
        pytest.skip("native benchmark needs GCC and G++")
    pytest.importorskip("egglog")
    if not hasattr(pytest.importorskip("lanky.known"), "two_passes"):
        pytest.skip("needs Lanky two_passes")
    monkeypatch.syspath_prepend(str(root))
    import blas_cpu_loopty as plans

    # Keep the two generated libraries live to catch reused loader paths.
    schedule = next(plans.schedules(8))
    monkeypatch.setattr(plans, "schedules", lambda n: [schedule])
    lib = compare.library(tmp_path, "native", root / "blas_native.cpp")
    args = SimpleNamespace(blas=[], no_manual=True, blocked=False)
    cases = []
    for n in (8, 16):
        data, ref = compare.fixture(n, 23)
        [(name, call, _)] = compare.cpu_candidates(n, tmp_path, lib, data, args)
        assert name == "egraph"
        cases.append((data, ref, call))
    for data, ref, call in cases:
        data["Y"].fill(np.nan)
        assert call(3, True)[0] > 0
        assert compare.checked_error(data["Y"], ref) < 1e-12
