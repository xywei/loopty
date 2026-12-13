"""The offline element guide points at real APIs and executable recipes."""

import ast
import importlib
import json
from pathlib import Path

import pytest
from lanky.check import import_path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/elements.html").read_text(encoding="utf-8")


def entries(section):
    marker = f'<script id="{section}" type="application/json">'
    return json.loads(GUIDE.split(marker)[1].split("</script>")[0])


def test_elements_are_unique_linked_and_importable():
    links = {}
    for _, _, _, rows in entries("data"):
        for path, fragment, _, _, related, *label in rows:
            parts = path.split(".")
            end = 2 if parts[0] in ("cuda", "stdlib") else 1
            obj = importlib.import_module("loopty." + ".".join(parts[:end]))
            for part in parts[end:]:
                obj = getattr(obj, part)
            name = label[0] if label else parts[-1]
            assert name not in links
            links[name] = related.split()
            ast.parse(fragment)
    for name, others in links.items():
        assert name not in others
        assert set(others) <= links.keys()


@pytest.mark.parametrize("name,description,lines", entries("recipes"))
def test_guide_recipe(tmp_path, name, description, lines):
    path = tmp_path / (name.split()[0].lower() + "_recipe.py")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    import_path(str(path))
