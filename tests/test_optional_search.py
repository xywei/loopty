"""The released pair can search without the optional egglog rewrite dependency."""

import sys
from pathlib import Path

import pytest
from benchmarks.experiments.egraphs import RewriteSearch
from benchmarks.experiments.search import candidates
from lanky.check import import_path

from loopty import Schedule


def test_optional_rewrite_diagnostic(monkeypatch):
    monkeypatch.setitem(sys.modules, "egglog", None)
    probe = import_path(
        str(Path(__file__).resolve().parents[1] / "scripts/egraph_probe.py")
    )
    base = Schedule(probe.pair, target="c")
    options = dict(sizes={"n": 4}, tabulate=None, within=1e-12, schedules=None)
    assert candidates(base, **options)[0].kind == "baseline"

    request = RewriteSearch(probe.pair.y, (probe.swap, probe.factor))
    with pytest.raises(ImportError, match=r"egglog 14") as exc:
        candidates(base, rewrite=request, **options)
    assert isinstance(exc.value.__cause__, ModuleNotFoundError)
    assert exc.value.__cause__.name == "egglog"
