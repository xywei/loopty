"""CPU contraction schedules keep the rewrite and respect tile boundaries."""

from pathlib import Path

import numpy as np
import pytest
from lanky.check import import_path

from loopty.backends.executor import LoopyExecutor, emit_code

pytest.importorskip("egglog")
known = pytest.importorskip("lanky.known")
if not hasattr(known, "two_passes"):
    pytest.skip("needs Lanky two_passes", allow_module_level=True)

bench = import_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/blas_cpu_loopty.py")
)


def test_rewrite_and_fused_scratch():
    plans = dict(bench.schedules(8))
    assert {"egraph", "ilp4", "tile4x4", "fused4x4_u2", "fused4x8"} <= plans.keys()
    for name, plan in plans.items():
        (rewrite,) = plan.rewrites
        (step,) = rewrite.steps
        assert step.identity.theorem is known.two_passes
        assert plan.buildable[0], name
    # Two panels exercise reusing the same scratch cells for new columns.
    args = bench.demo.fixture(8, 16)
    expected = args["A"] @ (args["U"] @ args["B"].T)
    for name in ("fused8x8", "fused4x8_right_u4", "fused4x8_left8"):
        args["Y"].fill(np.nan)
        plans[name].compiled()(**args)
        np.testing.assert_allclose(args["Y"], expected, atol=1e-13, rtol=1e-13)
    staged = emit_code(plans["egraph"])
    assert " V)" in staged
    fused = plans["fused4x4_u2"]
    assert "V_window" in emit_code(fused)
    report = bench.check(fused)
    assert report["weakest"] in {"tested", "decided", "proved", "certified"}
    assert report["artifact"] in {"assumed", "decided"}
    assert report["assumptions"]
    with pytest.raises(ValueError, match="assumes"):
        LoopyExecutor().run(fused, **bench.demo.fixture(5, 5))


def test_guarded_split_checks_an_incomplete_panel():
    plans = dict(bench.schedules(5))
    assert all(not plan.assumptions for plan in plans.values())
    report = bench.check(plans["fused4x4"])
    assert report["shape"] == [5, 5]
    assert report["max_abs_error"] < 1e-13
