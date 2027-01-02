"""The Python on the front pages runs as it is written, block after block."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r"^```python\n(.*?)^```$", re.M | re.S)

#: Each page, and how many blocks of it run at least.
PAGES = {
    "README.md": 3, "docs/index.md": 2, "docs/layers.md": 1, "docs/derive.md": 9,
    "docs/tolerance.md": 5,
    "docs/trust.md": 1,
}


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
@pytest.mark.parametrize("page", PAGES)
def test_the_blocks_of_a_front_page_run(page: str, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT))
    path = ROOT / page
    text = path.read_text(encoding="utf-8")
    found = list(BLOCK.finditer(text))
    assert len(found) >= PAGES[page]
    names: dict = {"__name__": "front_page"}
    for block in found:
        line = text.count("\n", 0, block.start(1))
        code = compile("\n" * line + block[1], str(path), "exec")
        exec(code, names)  # noqa: S102 - our own page
