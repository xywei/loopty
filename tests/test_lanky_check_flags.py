"""``loopty run --only``, and ``loopty check --only`` and ``--report json``.

The two flags of ``loopty check`` are Lanky's. Where the Lanky installed is older than
they are, the command says so, and that is tested with any Lanky.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from loopty import cli

pytest.importorskip("loopy")

TWO = '''"""Two kernels."""
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.schedule import Schedule


@kernel
def double_it(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Twice x, into y."""
    for i in y.dom:
        y[i] = 2.0 * x[i]


@kernel
def add_one(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """x and one, into y."""
    for i in y.dom:
        y[i] = x[i] + 1.0


sched = Schedule(double_it).split(double_it.i, 4)


def example_inputs():
    return {"x": Arr.from_numpy(np.arange(8, dtype=np.float64)), "y": Arr.zeros(8)}
'''

newer_lanky = pytest.mark.skipif(
    not (cli._lanky_takes("--only") and cli._lanky_takes("--report")),
    reason="the Lanky installed has no --only or --report",
)


@pytest.fixture()
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "two_kernels.py"
    path.write_text(TWO, encoding="utf-8")
    return path


def test_run_only_runs_the_kernels_a_prefix_names(file, capsys) -> None:
    assert cli.main(["run", "--only", "double", str(file)]) == 0
    printed = capsys.readouterr().out
    assert "double_it" in printed
    assert "--only left out: add_one" in printed
    assert printed.count("add_one") == 1
    assert cli.main(["run", str(file)]) == 0
    assert "left out" not in capsys.readouterr().out


def test_run_only_names_what_there_is_when_nothing_matches(file, capsys) -> None:
    for prefix in ("it", ""):
        assert cli.main(["run", "--only", prefix, str(file)]) == 2
        printed = capsys.readouterr().out
        assert f"no kernel whose name starts with {prefix!r}; it has" in printed
        assert "double_it" in printed and "add_one" in printed


def test_check_says_that_an_older_lanky_has_no_such_flag(
    file, capsys, monkeypatch
) -> None:
    monkeypatch.setattr(cli, "_lanky_takes", lambda flag: False)
    assert cli.main(["check", "--only", "double", str(file)]) == 2
    assert "--only needs a newer Lanky" in capsys.readouterr().out
    assert cli.main(["check", "--report", "json", str(file)]) == 2
    assert "--report needs a newer Lanky" in capsys.readouterr().out
    assert cli.main(["check", str(file)]) == 0


def test_the_flags_are_refused_with_teeth_rather_than_ignored(file, capsys) -> None:
    for flags in (["--only", "double"], ["--report", "json"]):
        assert cli.main(["check", "--teeth", *flags, str(file)]) == 2
        assert f"{flags[0]} does not go with --teeth" in capsys.readouterr().out


@newer_lanky
def test_check_only_checks_one_kernel(file, capsys) -> None:
    assert cli.main(["check", "--only", "add", str(file)]) == 0
    printed = capsys.readouterr().out
    assert "double_it" in printed.split("--only left")[1]
    assert "double_it" not in printed.split("--only left")[0]
    assert cli.main(["check", "--only", "nothing", str(file)]) == 2


@newer_lanky
def test_check_reports_what_each_kernel_cost(file, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LOOPTY_ISL_MAX_OPS", raising=False)
    assert cli.main(["check", "--report", "json", str(file)]) == 0
    report = json.loads(capsys.readouterr().out)
    (entry,) = report["files"]
    names = {claim["claim"].rsplit(".", 1)[-1] for claim in entry["claims"]}
    assert {"double_it", "add_one"} <= names
    used = [
        fact["checkers"]["isl"]
        for claim in entry["claims"]
        for fact in claim["facts"]
        if "isl" in fact["checkers"]
    ]
    assert any(each.get("queries") for each in used), used
    assert report["limits"]["isl"] == {"operations_per_query": 1_500_000}
