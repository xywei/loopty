"""Run the walkthroughs without timing, a GPU or vendor libraries."""

import re
from pathlib import Path

import pytest
from lanky.check import import_path

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.mark.parametrize("step", ["01", "02", "03", "04", "05", "06"])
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
