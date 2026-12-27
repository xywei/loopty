"""Every ``from loopty import ...`` that the documentation shows works as written."""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

import pytest

import loopty

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    ROOT / "README.md",
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "src" / "loopty" / "_skills").rglob("*.md")),
]
CODE = re.compile(r"^( *)```python[^\n]*\n(.*?)^\1```", re.M | re.S)


def _imports(page: str) -> list[str]:
    """The import statements of loopty in the Python code of ``page``."""
    found = []
    for _, code in CODE.findall(page):
        try:
            tree = ast.parse(textwrap.dedent(code))
        except SyntaxError:
            # a part of a statement, which holds no import
            assert not re.search(r"^\s*(from|import) loopty", code, re.M), code
            continue
        for node in ast.walk(tree):
            names = (
                [node.module or ""] if isinstance(node, ast.ImportFrom)
                else [name.name for name in node.names]
                if isinstance(node, ast.Import) else []
            )
            if any(name.split(".")[0] == "loopty" for name in names):
                found.append(ast.unparse(node))
    return sorted(set(found))


WITH_IMPORTS = {
    str(page.relative_to(ROOT)): lines
    for page in PAGES if (lines := _imports(page.read_text()))
}


_RETIRED_OLD_PATHS: frozenset[str] = frozenset(
    {
        "arr",
        "autotile",
        "autotune",
        "backend",
        "budget",
        "compiled",
        "cost_model",
        "cuda",
        "evolve",
        "executor",
        "fusion",
        "guards",
        "lower",
        "oracle",
        "out_of_core",
        "precision",
        "profiler",
        "proofs",
        "roofline",
        "tcb_gate",
        "tools",
        "wasm",
    }
)


@pytest.mark.parametrize("page", WITH_IMPORTS)
def test_the_imports_on_a_page(page: str) -> None:
    wrong = []
    for line in WITH_IMPORTS[page]:
        try:
            exec(line, {})
        except ImportError as error:
            wrong.append(f"{line}\n    {error}")
    assert not wrong, "\n".join(wrong)


def test_a_wrong_import_is_seen() -> None:
    page = "```python\nfrom loopty import assert_zero_spills\n```\n"
    (line,) = _imports(page)
    with pytest.raises(ImportError):
        exec(line, {})


def test_no_page_names_a_module_by_its_old_path() -> None:
    """The text too, and not only the code. A few names are also exported."""
    old = _RETIRED_OLD_PATHS - set(loopty._EXPORTS)
    wrong = [
        f"{page.relative_to(ROOT)}:{number}: loopty.{name}"
        for page in PAGES
        for number, line in enumerate(page.read_text().splitlines(), 1)
        # the table of docs/layers.md lists the old names on purpose
        if not (page.name == "layers.md" and line.startswith("| `"))
        for name in re.findall(r"(?<![\w./-])loopty\.(\w+)", line)
        if name in old
    ]
    assert not wrong, "\n".join(wrong)
