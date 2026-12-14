"""Run the walkthroughs without timing, a GPU or vendor libraries."""

import re
from pathlib import Path

import pytest
from lanky.check import import_path

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.mark.parametrize("step", ["01", "02", "03", "04"])
def test_showcase_python(step, tmp_path):
    page = (DOCS / f"step-{step}.md").read_text()
    snippets = re.findall(r"^```python\n(.*?)^```$", page, flags=re.M | re.S)
    assert snippets
    source = tmp_path / f"step_{step}.py"
    source.write_text("\n".join(snippets))
    import_path(str(source))
