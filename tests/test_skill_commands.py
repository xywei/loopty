"""The bundled skills say what Loopty does today: their names, commands and examples."""

from __future__ import annotations

import importlib
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import loopty
from loopty.cli import build_parser, main

ROOT = Path(__file__).resolve().parents[1]
SKILLS = sorted((ROOT / "skills").iterdir())
PLAYBOOK = (ROOT / "skills/idiomatic-loopty/SKILL.md").read_text(encoding="utf-8")
CONTRIBUTOR = (ROOT / "skills/loopty-contributor/SKILL.md").read_text(encoding="utf-8")

needs_cc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")


def _blocks(page: str, fence: str) -> list[str]:
    return re.findall(rf"^ *```{fence}\n(.*?)^ *```$", page, re.M | re.S)


def _front_matter(page: str) -> dict[str, str]:
    """The two fields of a skill, written on one line or folded with ``>-``."""
    _, front, _ = page.split("---\n", 2)
    fields: dict[str, str] = {}
    name = ""
    for line in front.splitlines():
        if line.startswith(" "):
            fields[name] = f"{fields[name]} {line.strip()}".strip()
        else:
            name, _, value = line.partition(":")
            fields[name] = value.strip().removeprefix(">-")
    return fields


@pytest.mark.parametrize("skill", SKILLS, ids=lambda path: path.name)
def test_front_matter_and_links(skill: Path) -> None:
    fields = _front_matter((skill / "SKILL.md").read_text(encoding="utf-8"))
    assert set(fields) == {"name", "description"}
    assert fields["name"] == skill.name
    assert 0 < len(fields["description"]) <= 1024  # the limit of the format
    from loopty._skill import skill_dir

    for target in re.findall(
        r"\]\((\./[^)#\s]+)", (skill / "SKILL.md").read_text(encoding="utf-8")
    ):
        assert (skill / target).is_file(), target
        # what `loopty install-skill` copies from the installed package
        assert (skill_dir(skill.name) / target).is_file(), target


def test_the_names_in_the_playbook_exist() -> None:
    """``loopty.a.b`` resolves, and ``.step(...)`` is a method of ``Schedule``."""
    spans = re.findall(r"`([^`\n]+)`", PLAYBOOK)
    dotted = {n for s in spans for n in re.findall(r"\bloopty(?:\.\w+)+", s)}
    assert len(dotted) > 20
    for name in sorted(dotted):
        parts = name.split(".")
        for cut in range(len(parts), 0, -1):
            try:
                found = importlib.import_module(".".join(parts[:cut]))
            except ModuleNotFoundError:
                continue
            for part in parts[cut:]:
                found = getattr(found, part)
            break
    steps = {n for s in spans for n in re.findall(r"(?:^|\bsched)\.(\w+)\(", s)}
    assert len(steps) > 20
    # of a compiled call and of a derivation, as the page says beside them
    steps -= {"bind", "replace", "verify_disjoint", "audit", "explain", "schedule"}
    assert not {name for name in steps if not hasattr(loopty.Schedule, name)}


def test_every_loopty_command_parses() -> None:
    commands = [
        line.strip()
        for page in (PLAYBOOK, CONTRIBUTOR)
        for block in _blocks(page, "sh")
        for line in block.splitlines()
        if line.strip().startswith("loopty ")
    ]
    assert len(commands) >= 3
    for command in commands:
        build_parser().parse_args(shlex.split(command, comments=True)[1:])


def test_every_preset_it_names_is_a_preset() -> None:
    from loopty.schedule.presets.registry import list_presets

    named = set(re.findall(r'"((?:cpu|gpu|aot)_\w+)"', PLAYBOOK))
    assert len(named) == 8
    assert named <= set(list_presets())


def test_no_skill_asks_facts_for_to_decide() -> None:
    """``facts_for`` states claims. ``decided_facts`` decides them."""
    for page in (ROOT / "skills").rglob("*.md"):
        assert "IslOracle())" not in page.read_text(encoding="utf-8"), page


@needs_cc
def test_the_contributors_reproducer_runs(tmp_path) -> None:
    (code,) = _blocks(CONTRIBUTOR, "python")
    script = tmp_path / "repro.py"
    script.write_text(code, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
    assert "refuted: 0" in done.stdout
    assert "max_abs_err: 0.0" in done.stdout


# The worked example of the check loop.
ROW_OFFSETS = _blocks(PLAYBOOK, "python")[0]


def _write(directory: Path, *edit: str) -> str:
    source = ROW_OFFSETS
    if edit:
        old, new = edit
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    path = directory / "row_offsets.py"
    path.write_text(source, encoding="utf-8")
    return str(path)


def test_the_example_checks_with_nothing_open(tmp_path, capsys) -> None:
    assert main(["check", "--table", _write(tmp_path)]) == 0
    table = capsys.readouterr().out
    assert "decided" in table
    assert "assumed" not in table
    assert "refuted" not in table


@needs_cc
def test_the_example_runs(tmp_path, capsys) -> None:
    assert main(["run", _write(tmp_path)]) == 0
    assert "start: difference 0 within 0 (exact) -> tested" in capsys.readouterr().out


@needs_cc
def test_a_run_without_inputs_runs_nothing_and_exits_0(tmp_path, capsys) -> None:
    """Rule 3: the row of a real run is there only when the kernel ran."""
    path = Path(_write(tmp_path))
    source = path.read_text(encoding="utf-8")
    row = "the scheduled run of row_offsets agrees with the native run"
    for text, ran in (
        (source, True),
        (source[: source.index("def example_inputs")], False),
    ):
        path.write_text(text, encoding="utf-8")
        assert main(["run", str(path)]) == 0
        assert (row in capsys.readouterr().out) == ran


def test_the_claim_has_teeth(tmp_path, capsys) -> None:
    body = "        start[r + 1] = start[r] + count[r]\n"
    path = _write(tmp_path, body, body.replace("count[r]", "count[0]"))
    assert main(["check", path]) == 1
    (shown,) = _blocks(PLAYBOOK, "text")
    assert shown.strip() in capsys.readouterr().out


def test_loopty_breaks_the_kernel_itself(tmp_path, capsys) -> None:
    """Rule 5: every wrong kernel it makes of the example is rejected."""
    assert main(["check", "--teeth", "--strict", _write(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "  teeth       row_offsets's postcondition" in said
    assert "Blind spots" not in said


def test_without_the_claim_the_same_mistake_passes(tmp_path, capsys) -> None:
    """Rule 1: a legal kernel that computes the wrong thing."""
    claim = ROW_OFFSETS[ROW_OFFSETS.index(" -> (\n") : ROW_OFFSETS.index('):\n    """')]
    path = Path(_write(tmp_path, claim + "):", ":"))
    wrong = path.read_text(encoding="utf-8").replace("+ count[r]", "+ count[0]")
    path.write_text(wrong, encoding="utf-8")
    assert main(["check", str(path)]) == 0


def test_the_refused_schedule(tmp_path, capsys) -> None:
    path = _write(
        tmp_path, ".split(row_offsets.r, 4)", ".parallel_for(row_offsets.r)"
    )
    assert main(["check", path]) == 1
    shown = capsys.readouterr()
    said = shown.out + shown.err
    for part in ("could not be imported", "IllegalCast", "Witness:", "Fix:"):
        assert part in said
        assert part.rstrip(":") in PLAYBOOK


@pytest.mark.parametrize(
    ("size", "row"), [("n", "assumed"), ("y.dom.size", "tested")]
)
def test_a_size_used_as_a_value(tmp_path, capsys, size: str, row: str) -> None:
    """A body that cannot run on NumPy leaves its row open, and the check exits 0."""
    path = tmp_path / "scale_inner.py"
    path.write_text(
        "from __future__ import annotations\n\nimport numpy as np\n\n"
        "from loopty import Arr, Real, dims, kernel\n\n"
        '(n,) = dims("n")\n\n\n@kernel\n'
        "def scale_inner(x: Arr[n, Real], y: Arr[n, Real]):\n"
        "    for i in y.dom:\n"
        f"        if i + 1 < {size}:\n"
        "            y[i] = 2 * x[i]\n\n\n"
        "def example_inputs():\n"
        '    return {"x": np.ones(4), "y": np.zeros(4)}\n',
        encoding="utf-8",
    )
    assert main(["check", "--table", str(path)]) == 0
    (reading,) = [
        line
        for line in capsys.readouterr().out.splitlines()
        if "the traced term computes what the body computes" in line
    ]
    assert reading.split()[0] == row


def test_a_loop_that_runs_too_far(tmp_path, capsys) -> None:
    path = tmp_path / "shift.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from loopty import Arr, Fin, Real, kernel\n\n\n"
        "@kernel\n"
        "def shift(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in y.dom:\n"
        "        y[i] = x[i + 1]\n",
        encoding="utf-8",
    )
    assert main(["check", str(path)]) == 1
    shown = capsys.readouterr().out
    assert re.search(r"is in bounds .* is false: .* except \[a0=\d+\] at \[n=", shown)
