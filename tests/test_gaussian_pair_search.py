"""Matched Gaussian search requests and shareable reports, without timers."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from benchmarks.experiments.search import Dropped, Frontier
from lanky.check import import_path


@pytest.mark.parametrize("profile", [None, "profile.json"])
def test_gaussian_search_modes(profile):
    driver = import_path(
        str(Path(__file__).resolve().parents[1] / "benchmarks/gaussian_pair_search.py")
    )
    frontier = Frontier(
        kernel="pairs",
        platform={"label": "private"},
        state={"before": "private"},
        within=1e-12,
        dropped=[Dropped("trial", "wall", "/private/path")],
    )
    with patch.object(driver, "search", autospec=True, return_value=frontier) as search:
        reports = list(driver.compare(budgets=[4], elements=7, platform=profile))

    modes = ["existing", "tree", "work"] + (["ranked"] if profile else [])
    assert [r["mode"] for r in reports] == modes
    assert "private" not in json.dumps(reports)
    calls = [call.kwargs for call in search.call_args_list]
    for mode, options in zip(modes, calls, strict=True):
        assert options["budget"] == 4
        assert options.get("platform") == (
            profile if mode in {"existing", "ranked"} else None
        )
        assert options.get("rank_by_work", False) == (mode == "work")
        assert ("rewrite" in options) == (mode != "existing")
        if mode != "existing":
            assert options["rewrite"] is calls[1]["rewrite"]
        for key in ("inputs", "accuracy_inputs"):
            np.testing.assert_array_equal(options[key]["u"], calls[0][key]["u"])
