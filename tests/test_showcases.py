"""Run the walkthroughs without timing, a GPU or vendor libraries."""

import re
from pathlib import Path

import pytest
from lanky.check import import_path

DOCS = Path(__file__).resolve().parents[1] / "docs"
STEPS = sorted(p.stem[5:] for p in (DOCS.parent / "examples/steps").glob("step_*.py"))


@pytest.mark.parametrize("step", STEPS)
def test_showcase_python(step, tmp_path):
    page = (DOCS / f"step-{step}.md").read_text()
    snippets = re.findall(r"^```python\n(.*?)^```$", page, flags=re.M | re.S)
    assert snippets
    source = tmp_path / f"step_{step}.py"
    source.write_text("\n".join(snippets))
    import_path(str(source))


@pytest.mark.parametrize(
    "path", sorted((DOCS.parent / "examples" / "steps").glob("step_*.py"))
)
def test_one_file(path, tmp_path):
    """The downloadable file must work without importing sibling programs."""
    import ast
    import subprocess
    import sys

    program = path.read_text()
    for node in ast.walk(ast.parse(program)):
        if isinstance(node, ast.ImportFrom):
            assert not node.level
            assert (node.module or "").split(".")[0] not in {"benchmarks", "examples"}
        elif isinstance(node, ast.Import):
            assert all(
                a.name.split(".")[0] not in {"benchmarks", "examples"}
                for a in node.names
            )
    (tmp_path / path.name).write_text(program)
    subprocess.run([sys.executable, path.name], cwd=tmp_path, check=True, timeout=120)


@pytest.mark.lean
def test_distributivity_proof():
    import shutil
    import subprocess

    from examples.steps.step_02 import PROOF

    if not shutil.which("lean"):
        pytest.skip("Lean unavailable")
    subprocess.run(["lean", "--stdin"], input=PROOF, text=True, check=True)


@pytest.mark.parametrize("step", STEPS)
def test_trace_matches_program(step):
    import json

    from scripts.walkthroughs import generate

    source = DOCS.parent / "examples" / "steps" / f"step_{step}.py"
    data = json.loads((DOCS / f"step-{step}.json").read_text())
    fresh = generate(source)
    assert data == fresh
    for timeline in data["timelines"]:
        assert not timeline["progress"]["blocked"]
        assert timeline["steps"][-1]["held"] == []
    for trace, actual in zip(data["traces"], fresh["traces"], strict=True):
        # Dict equality alone would miss a changed traversal order.
        assert trace == actual
        for visit, other in zip(trace["steps"], actual["steps"], strict=True):
            assert list(visit["coordinates"] or {}) == list(other["coordinates"] or {})


def test_export_with_program(tmp_path):
    from html import unescape

    from scripts.walkthroughs import export

    program = DOCS.parent / "examples" / "steps" / "step_03.py"
    dest = tmp_path / "lesson.html"
    export(program, dest)
    data = dest.read_text()
    assert (
        unescape(data.split('<pre id="source">')[1].split("</pre>")[0])
        == program.read_text()
    )
    assert "script src=" not in data
    assert "Recorded measurements" in data and "AVX-512" in data


def test_hierarchy_guide(tmp_path):
    source = tmp_path / "guide.py"
    snippets = re.findall(
        r"^```python\n(.*?)^```$", (DOCS / "hierarchy.md").read_text(), re.M | re.S
    )
    assert len(snippets) == 5
    source.write_text("\n".join(snippets))
    import_path(str(source))


def test_walkthrough_catalogue():
    catalogue = (DOCS / "recipes.md").read_text().split("## Measured")[0]
    assert sorted(
        re.findall(
            r"\(step-(\d+)\.md\)",
            catalogue.split("## Choose a task")[1].split("\n## ")[0],
        )
    ) == [step for step in STEPS if int(step) < 50]
    projects = (DOCS / "showcases.md").read_text()
    assert sorted(re.findall(r'href="step-(\d+)\.md"', projects)) == [
        step for step in STEPS if int(step) >= 50
    ]
    for suffix in ["md", "json"]:
        assert sorted(p.stem[5:] for p in DOCS.glob(f"step-*.{suffix}")) == STEPS
    for step in STEPS:
        assert (DOCS / f"step-{step}.md").read_text().count(
            '<div id="trace"></div>'
        ) == 1
