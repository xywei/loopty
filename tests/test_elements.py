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
    for group in entries("data"):
        for item in group["items"]:
            path = item["path"]
            assert (ROOT / "docs" / (item["guide"] + ".md")).exists()
            parts = path.split(".")
            # Resolve longest importable module prefix under loopty.
            obj = None
            end = len(parts)
            while end >= 1:
                try:
                    obj = importlib.import_module("loopty." + ".".join(parts[:end]))
                    break
                except ModuleNotFoundError:
                    end -= 1
            assert obj is not None, f"Cannot import module for {path}"
            for part in parts[end:]:
                obj = getattr(obj, part)
            name = item["name"]
            assert name not in links
            assert item["role"]
            links[name] = item["links"].split() + item.get("parts", [])
            for alias in item.get("aliases", ()):
                assert hasattr(importlib.import_module("loopty").Schedule, alias)
            ast.parse(item["use"])
    for name, others in links.items():
        assert name not in others
        assert set(others) <= links.keys()


@pytest.mark.parametrize("name,description,lines", entries("recipes"))
def test_guide_recipe(tmp_path, name, description, lines):
    path = tmp_path / (name.split()[0].lower() + "_recipe.py")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    import_path(str(path))


@pytest.mark.parametrize(
    "item",
    [
        pytest.param(item, id=item["name"])
        for group in entries("data")
        for item in group["items"]
    ],
)
def test_element_example(tmp_path, item):
    if item["name"] == "tabulate":
        pytest.importorskip("mpmath")
    path = tmp_path / ("card_" + item["name"].replace(".", "_") + ".py")
    path.write_text(item["use"] + "\n", encoding="utf-8")
    import_path(str(path))
