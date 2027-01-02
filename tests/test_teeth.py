"""``loopty check --teeth``: a strong claim rejects a wrong kernel."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from loopty import cli
from loopty.verify.teeth import check_teeth
from loopty.verify.teeth._changes import changes_to, choose, outline

pytest.importorskip("loopy")

PAGE = Path(__file__).resolve().parent.parent / "docs" / "teeth.md"
HEAD = """\
from __future__ import annotations

import numpy as np

from loopty import Arr, Fin, Int, Real, Schedule, kernel, reduce_max, reduce_sum


"""


def write(tmp_path: Path, body: str, name: str = "kernels.py") -> Path:
    path = tmp_path / name
    path.write_text(HEAD + body, encoding="utf-8")
    return path


# {{{ the changes


def _changed(line: str) -> set[tuple[str, str]]:
    source = f"{HEAD}@kernel\ndef f(x, y, n):\n    {line}\n"
    return {(change.what, change.after) for change in changes_to(source)}


@pytest.mark.parametrize(
    ("line", "what", "after"),
    [
        ("y[i] = a + b", "an operator changed", "y[i] = a - b"),
        ("y[i] = a + b", "a term dropped", "y[i] = a"),
        ("y[i] = a - b", "a term dropped", "y[i] = -b"),
        ("y[i] = (a + b) * (c - d)", "an operator changed", "y[i] = (a + b) + (c - d)"),
        ("y[i] = (a + b) * (c - d)", "a factor dropped", "y[i] = (a + b)"),
        ("y[i] = (a + b) * (c - d)", "a factor dropped", "y[i] = (c - d)"),
        ("y[i] = (a + b) * (c - d)", "a term dropped", "y[i] = (a + b) * (-d)"),
        ("y[i] = a / b", "an operator changed", "y[i] = a * b"),
        ("y[i] = -(a + b)", "a sign dropped", "y[i] = (a + b)"),
        ("y[i] = x[i + 1]", "off by one", "y[i] = x[i + 2]"),
        ("y[i] = x[i + 1]", "off by one", "y[i] = x[i + 0]"),
        ("y[i] = x[i, j]", "two indices swapped", "y[i] = x[j, i]"),
        ("g(x, (y))", "two arguments swapped", "g(y, (x))"),
        (
            "for i in x.dom: y[i] = 0",
            "a bound off by one",
            "for i in Fin[x.dom.size - 1]: y[i] = 0",
        ),
        (
            "for i in Fin[n]: y[i] = 0",
            "a bound off by one",
            "for i in Fin[n + 1]: y[i] = 0",
        ),
        (
            "y[0] = reduce_sum(x[j] for j in x.dom[i] if j > i)",
            "a guard removed",
            "y[0] = reduce_sum(x[j] for j in x.dom[i] if True)",
        ),
        (
            "y[0] = reduce_max(x[j] for j in s)",
            "min and max swapped",
            "y[0] = reduce_min(x[j] for j in s)",
        ),
        (
            "y[i] = a if p and q and r else b",
            "a guard weakened",
            "y[i] = a if q and r else b",
        ),
        (
            "y[i] = a if p and q and r else b",
            "a guard weakened",
            "y[i] = a if p and r else b",
        ),
        (
            "y[i] = a if p <= q else b",
            "a comparison changed",
            "y[i] = a if p < q else b",
        ),
        ("y[i] += x[i]", "an update dropped", "pass"),
        ("y[i] += x[i]", "an operator changed", "y[i] -= x[i]"),
        (
            "total: Arr[Fin[1], np.float64]",
            "a type narrowed",
            "total: Arr[Fin[1], np.float32]",
        ),
        (
            "total: Arr[Fin[1], Real]",
            "a type narrowed",
            "total: Arr[Fin[1], np.float32]",
        ),
        (
            "t = Arr.zeros(8, dtype=np.int64)",
            "a type narrowed",
            "t = Arr.zeros(8, dtype=np.int32)",
        ),
    ],
)
def test_each_kind_of_change(line: str, what: str, after: str) -> None:
    assert (what, after) in _changed(line)


def test_a_change_keeps_the_lines_and_the_signature() -> None:
    source = HEAD + (
        "@kernel\ndef é(x: Arr[Fin[3], Real]) -> x[0] == 1:\n"
        '    "ü + 1"\n'
        "    x[0] = (\n        reduce_sum(\n            x[i] * 2\n"
        "            for i in Fin[2]\n        )\n        + x[1]\n    )\n"
    )
    changes = changes_to(source)
    assert {"a term dropped", "a factor dropped", "off by one"} <= {
        c.what for c in changes
    }
    for change in changes:
        assert change.source.count("\n") == source.count("\n")
        assert change.source.startswith(source[: source.index("    x[0]")])
        assert change.source.split("\n")[change.line - 1].strip() == change.after


def test_a_change_to_the_same_program_is_left_out() -> None:
    assert "two arguments swapped" not in {what for what, _after in _changed("g(x, x)")}


def test_the_steps_of_a_schedule_are_changed() -> None:
    source = HEAD + (
        "@kernel\ndef f(x):\n    pass\n\n\n"
        "s = Schedule(f).tile(f.i, f.j, 4, 8).example(x=3)\n"
        "words = 'a b'.split('b', 1)\n"
        "_private = Schedule(f).split(f.i, 2)\n"
    )
    found = {(c.what, c.after) for c in changes_to(source)}
    assert found == {
        ("a step dropped", "s = Schedule(f).example(x=3)"),
        ("a size changed", "s = Schedule(f).tile(f.i, f.j, 5, 8).example(x=3)"),
        ("a size changed", "s = Schedule(f).tile(f.i, f.j, 4, 9).example(x=3)"),
        ("two loops swapped", "s = Schedule(f).tile(f.j, f.i, 4, 8).example(x=3)"),
    }
    assert all(c.schedule for c in changes_to(source))


def test_the_budget_is_spread_and_the_seed_repeats_it() -> None:
    source = f"{HEAD}@kernel\ndef f(x):\n    x[0] = 1 + 2 + 3\n\n\n"
    source += "@kernel\ndef g(x):\n    x[0] = -x[1]\n"
    every = changes_to(source)
    some = choose(every, 4, 0)
    assert len(some) == 4 < len(every) and some == choose(every, 4, 0)
    assert {change.owner for change in some} == {"f", "g"}
    assert any(choose(every, 4, seed) != some for seed in range(1, 6))


def test_a_name_leads_through_calls() -> None:
    source = HEAD + (
        "def half(v):\n    return v / 2\n\n\n"
        "@kernel\ndef f(x):\n    x[0] = half(x[1])\n\n\n"
        "def test_f():\n    f(0)\n\n\ndef unused(v):\n    return v + 1\n"
    )
    file = outline(ast.parse(source))
    assert set(file.kernels) == {"f"} and "half" in file.reaches("test_f")
    assert {change.owner for change in changes_to(source)} == {"half", "f"}


# }}}


# {{{ the page's file: a weak claim, a strong one, and a reference test


def _blocks() -> tuple[str, str]:
    source, test, *_ = re.findall(r"```python\n(.*?)```", PAGE.read_text("utf-8"), re.S)
    return source, test


def test_the_page_shows_what_the_command_prints(tmp_path: Path, capsys) -> None:
    page = PAGE.read_text("utf-8")
    source, test = _blocks()
    path = tmp_path / "smooth.py"
    path.write_text(source, encoding="utf-8")
    assert cli.main(["check", "--teeth", str(path)]) == 0
    printed = capsys.readouterr().out
    (shown,) = re.findall(
        r"```console\n\$ loopty check --teeth smooth.py\n(.*?)```", page, re.S
    )
    excerpt, rest = shown.split("...\n")
    assert printed.startswith(excerpt) and not rest
    # the file, and its directory, are as they were
    assert path.read_text("utf-8") == source
    assert list(tmp_path.iterdir()) == [path]

    path.write_text(f"{source}\n\n{test}", encoding="utf-8")
    assert cli.main(["check", "--teeth", str(path)]) == 0
    printed = capsys.readouterr().out
    (line,) = re.findall(r"has the line\n\n```text\n(.*?)```", page, re.S)
    assert line in printed
    assert "Blind spots" not in printed


def test_the_weak_claim_has_no_teeth_and_the_strong_one_has(tmp_path: Path) -> None:
    path = tmp_path / "smooth.py"
    path.write_text(_blocks()[0], encoding="utf-8")
    report = check_teeth(path, budget=100)
    weak, strong = report.claims
    assert (weak.name, weak.verdict) == ("jumps's postcondition", "NO TEETH")
    assert weak.passed and not weak.rejected
    assert (strong.name, strong.verdict) == ("halved's postcondition", "teeth")
    assert len(strong.rejected) == strong.tried
    assert report.toothless == (weak,)
    # an index past the end is refuted by isl, which is not to the credit of a claim
    assert any("x[i + 1]" in change.after for change in report.own_checks)
    assert {change for change, _why in report.blind_spots} == set(weak.passed)
    assert {change.owner for change in report.accepted} == {"blocks"}
    assert all(not change.schedule for change in (*weak.passed, *strong.rejected))


def test_one_change_is_too_few_to_call_a_claim_toothless(tmp_path: Path) -> None:
    path = tmp_path / "smooth.py"
    path.write_text(_blocks()[0], encoding="utf-8")
    every = changes_to(_blocks()[0])
    seed = next(
        seed
        for seed in range(1000)
        if choose(every, 1, seed)[0].after.startswith("y[i] = x[i] + x[i - 1]")
    )
    weak, strong = check_teeth(path, budget=1, seed=seed).claims
    assert (weak.verdict, weak.tried, weak.more) == ("unclear", 1, True)
    assert strong.not_judged == "no change tried gives a wrong kernel it is about"


# }}}


def test_an_equivalent_change_is_not_held_against_a_claim(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "@kernel\ndef doubled(x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]) -> all(\n"
        "    y[i] == x[i] + x[i] for i in Fin[n]\n):\n"
        "    for i in x.dom:\n        if i >= 0 and i < x.dom.size:\n"
        "            y[i] = x[i] + x[i]\n",
    )
    report = check_teeth(path, budget=100)
    (claim,) = report.claims
    assert claim.verdict == "teeth" and not claim.passed
    survived = {change.after: why for change, why in report.survived}
    assert survived["if i < x.dom.size:"] == "its results agree on the drawn inputs"
    assert not report.blind_spots
    assert "Survived, may be equivalent" in str(report)


def test_an_accumulator_in_less_precision_is_reported_as_roundoff(
    tmp_path: Path,
) -> None:
    path = write(
        tmp_path,
        "@kernel\ndef total(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):\n"
        "    acc: Arr[Fin[1], np.float64]\n    acc[0] = 0\n"
        "    for i in x.dom:\n        acc[0] += x[i]\n    y[0] = acc[0]\n",
    )
    report = check_teeth(path, budget=100)
    (why,) = [why for c, why in report.survived if c.what == "a type narrowed"]
    assert re.fullmatch(r"its results differ by \d\.\de-\d\d, as roundoff may", why)


def test_a_wrong_step_is_refused_and_a_legal_one_not_counted(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "@kernel\ndef sweep(u: Arr[Fin[n], Fin[m], Real]):\n"
        "    for t in u.dom:\n        for i in u.dom[t]:\n"
        "            if t > 0 and i > 0 and i + 1 < u.dom[t].size:\n"
        "                u[t, i] = u[t - 1, i - 1] + u[t - 1, i + 1]\n\n\n"
        "skewed = (\n    Schedule(sweep)\n    .skew(sweep.i, by=sweep.t)\n"
        "    .tile(sweep.t, sweep.i, 4, 4)\n)\n",
    )
    report = check_teeth(path, budget=100)
    refused = {(c.before, c.after) for c in report.own_checks if c.schedule}
    assert (".skew(sweep.i, by=sweep.t)", "") in refused
    accepted = {c.after for c in report.accepted}
    assert ".tile(sweep.t, sweep.i, 5, 4)" in accepted


def test_what_fails_already_is_not_judged(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "@kernel\ndef f(x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]) -> all(\n"
        "    y[i] == 2 * x[i] for i in Fin[n]\n):\n"
        "    for i in x.dom:\n        y[i] = 3 * x[i]\n\n\n"
        "def test_f():\n    assert False\n\n\n"
        "def test_g(fixture):\n    f(fixture, fixture)\n",
    )
    report = check_teeth(path, budget=2)
    assert {claim.name: claim.not_judged for claim in report.claims} == {
        "f's postcondition": "it fails before anything is changed",
        "test_f": "it fails before anything is changed",
        "test_g": "it takes arguments",
    }
    assert len(report.blind_spots) + len(report.survived) == 2


def test_a_kernel_that_cannot_be_read_is_said(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "@kernel\ndef f(x: Arr[Fin[n], Int]) -> all(x[i] == 0 for i in Fin[n]):\n"
        "    for i in x.dom:\n        x[i] = missing\n",
    )
    (claim,) = check_teeth(path).claims
    assert (claim.name, claim.verdict) == ("f", "not judged")
    assert claim.not_judged.startswith("Loopty cannot read the kernel: ")


def test_a_change_that_never_ends_is_stopped_and_the_rest_go_on(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "def halvings():\n    n, count = 8, 0\n    while n > 1:\n        n = n // 2\n"
        "        count += 1\n    return count\n\n\n"
        "@kernel\ndef f(x: Arr[Fin[n], Int]) -> all(x[i] == 3 for i in Fin[n]):\n"
        "    for i in x.dom:\n        x[i] = halvings()\n",
    )
    report = check_teeth(path, budget=100, seconds=8)
    stopped = [
        c.after
        for c, why in report.not_tried
        if why == "it was stopped after 8 seconds"
    ]
    assert "n = n // 1" in stopped
    (claim,) = report.claims
    assert claim.verdict == "teeth"


_JUMPS = (
    "@kernel\ndef jumps(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
    "    for i in x.dom:\n        y[i] = x[i] - x[i - 1] if i > 0 else 0\n\n\n"
)


def test_a_test_that_asserts_nothing_has_no_teeth(tmp_path: Path) -> None:
    # it does fail on an index past the end, which Loopty refuses without it
    path = write(
        tmp_path,
        _JUMPS + "def test_runs():\n    jumps(np.ones(3), np.zeros(3))\n",
    )
    report = check_teeth(path, budget=100)
    (claim,) = report.claims
    assert report.own_checks
    assert (claim.verdict, claim.rejected) == ("NO TEETH", ())


def test_a_test_is_found_through_any_name_of_the_module(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        _JUMPS + "_blocks, _run = Schedule(jumps).split(jumps.i, 4), jumps\n\n\n"
        "def test_jumps():\n    y = np.zeros(3)\n"
        "    _run(np.array([1.0, 4.0, 2.0]), y)\n"
        "    assert y.tolist() == [0, 3, -2]\n",
    )
    report = check_teeth(path, budget=100)
    (claim,) = report.claims
    assert claim.verdict == "teeth"
    assert not report.blind_spots


def test_a_failure_or_a_skip_by_pytest_is_no_crash(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "import pytest\n\n\n" + _JUMPS + "def test_jumps():\n    y = np.zeros(3)\n"
        "    jumps(np.array([1.0, 4.0, 2.0]), y)\n"
        "    if y.tolist() != [0, 3, -2]:\n        pytest.fail('wrong')\n\n\n"
        "def test_later():\n    pytest.skip('not today')\n",
    )
    report = check_teeth(path, budget=100)
    assert {c.name: (c.verdict, c.not_judged) for c in report.claims} == {
        "test_jumps": ("teeth", ""),
        "test_later": ("not judged", "it is skipped"),
    }
    assert not report.not_tried and not report.blind_spots


def test_a_wrong_kernel_a_test_does_not_run_is_not_held_against_it(
    tmp_path: Path,
) -> None:
    path = write(
        tmp_path,
        "def half(v):\n    return v / 2\n\n\n"
        "@kernel\ndef halved(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in x.dom:\n        y[i] = half(x[i])\n\n\n"
        "@kernel\ndef zeros(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in x.dom:\n        y[i] = 0 * half(x[i])\n\n\n"
        "def test_zeros():\n    y = np.ones(3)\n    zeros(np.ones(3), y)\n"
        "    assert y.tolist() == [0, 0, 0]\n",
    )
    report = check_teeth(path, budget=100)
    (claim,) = report.claims
    assert claim.verdict == "teeth" and not claim.passed
    assert {c.owner for c, _why in report.blind_spots} == {"half", "halved"}


# {{{ the command


def test_strict_json_and_the_options_that_go_with_teeth(tmp_path: Path, capsys) -> None:
    path = tmp_path / "smooth.py"
    path.write_text(_blocks()[0], encoding="utf-8")
    out = tmp_path / "out.json"
    flags = ["--strict", "--budget", "18", "--seed", "1", "--json", str(out)]
    assert cli.main(["check", "--teeth", *flags, str(path)]) == 1
    report = json.loads(out.read_text("utf-8"))
    assert report["tried"] == 18 and report["seed"] == 1
    assert report["claims"][0]["verdict"] == "NO TEETH"
    capsys.readouterr()

    assert cli.main(["check", "--budget", "8", str(path)]) == 2
    assert "--budget goes with --teeth" in capsys.readouterr().out
    assert cli.main(["check", "--teeth", "--budget", "0", str(path)]) == 2
    assert cli.main(["check", "--teeth", str(tmp_path / "none.py")]) == 2


def test_a_file_that_cannot_be_imported_and_one_without_kernels(
    tmp_path: Path, capsys
) -> None:
    bad = write(tmp_path, "raise ValueError('no mesh')\n", "bad.py")
    assert cli.main(["check", "--teeth", str(bad)]) == 1
    assert (
        "could not be checked as it is: ValueError: no mesh" in capsys.readouterr().out
    )
    empty = write(tmp_path, "X = 1\n", "empty.py")
    assert cli.main(["check", "--teeth", str(empty)]) == 0
    assert capsys.readouterr().out == "empty.py: no kernel to change\n"


# }}}
