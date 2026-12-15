"""Refresh named excerpts in the steps with python -m scripts.step_source."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = re.compile(
    r"^<!-- include: (\w+) -->$(?:\n```python\n.*?^```$)?", re.M | re.S
)


def blocks(text):
    """Python blocks appear in execution order, before the full listing."""
    return re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)


def solver(page):
    text = page.read_text()
    if text != refresh(page):
        raise ValueError(f"{page.name} needs python -m scripts.step_source")
    snippets = blocks(text)
    if not snippets:
        raise ValueError(f"{page.name} has no Python blocks")
    return "\n".join(snippets)


def refresh(page):
    """Keep the rendered source readable on GitHub as well as on Pages."""
    path = ROOT / "examples/steps" / (page.stem.replace("-", "_") + ".py")
    code = path.read_text()
    lines = code.splitlines()
    excerpts = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef):
            start = node.decorator_list[0] if node.decorator_list else node
            excerpts[node.name] = "\n".join(lines[start.lineno - 1 : node.end_lineno])

    def include(match):
        name = match[1]
        return f"<!-- include: {name} -->\n```python\n{excerpts[name]}\n```"

    return INCLUDE.sub(include, page.read_text())


if __name__ == "__main__":
    for page in (ROOT / "docs").glob("step-*.md"):
        updated = refresh(page)
        if updated != page.read_text():
            page.write_text(updated)
