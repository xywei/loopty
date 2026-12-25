"""The kinds of fact loopty makes, read from its source.

A kind is the ``kind=`` of a call of ``Fact``. Where that is a parameter of the
function around it, the kinds are what the callers of that function pass.
:func:`fact_kinds` returns every kind with the places that make it, and the
places whose kind cannot be read, so a new kind cannot go unnoticed.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

__all__ = ["fact_kinds"]


def _constants(tree: ast.Module) -> dict[str, str]:
    """The module's names for strings."""
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(
            node.value, ast.Constant
        ) and isinstance(node.value.value, str):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            found.update(
                (name.id, node.value.value) for name in targets
                if isinstance(name, ast.Name)
            )
    return found


def _called(node: ast.Call) -> str:
    return getattr(node.func, "id", getattr(node.func, "attr", ""))


def _argument(call: ast.Call, name: str, position: int | None) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    if position is not None and position < len(call.args):
        return call.args[position]
    return None


def _around(tree: ast.Module) -> dict[ast.AST, ast.FunctionDef]:
    """The innermost function around each node."""
    around: dict[ast.AST, ast.FunctionDef] = {}
    for function in ast.walk(tree):  # outer functions first, so the inner one stays
        if isinstance(function, ast.FunctionDef):
            around.update(dict.fromkeys(ast.walk(function), function))
    return around


def _imported_names(tree: ast.Module) -> set[str]:
    """Names imported into a module via ``from ... import ...``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
    return names


def fact_kinds() -> tuple[dict[str, list[str]], list[str]]:
    """``{kind: places}``, and the ``module:function`` whose kind is not readable."""
    import loopty

    root = Path(loopty.__file__).parent
    kinds: dict[str, set[str]] = defaultdict(set)
    unread = set()
    modules, imports, calls, around = {}, {}, [], {}
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "fact(" not in text and "Fact(" not in text:
            continue
        tree = ast.parse(text)
        name = str(path.relative_to(root))
        modules[name] = _constants(tree)
        imports[name] = _imported_names(tree)
        around.update(_around(tree))
        calls += [(name, node) for node in ast.walk(tree) if isinstance(node, ast.Call)]

    def read(
        value: ast.expr | None, module: str, call: ast.Call, seen: frozenset[str]
    ) -> None:
        function = around.get(call)
        place = f"{module}:{call.lineno}"
        if isinstance(value, ast.Constant):
            kinds[value.value].add(place)
            return
        if isinstance(value, ast.IfExp):
            read(value.body, module, call, seen)
            read(value.orelse, module, call, seen)
            return
        if isinstance(value, ast.Name) and value.id in modules[module]:
            kinds[modules[module][value.id]].add(place)
            return
        if isinstance(value, ast.Name) and function and function.name not in seen:
            positional = [arg.arg for arg in function.args.args]
            if value.id in positional + [arg.arg for arg in function.args.kwonlyargs]:
                method = positional[:1] == ["self"]
                position = (
                    positional.index(value.id) - method
                    if value.id in positional else None
                )
                pkg_dir = Path(module).parent
                for where, other in calls:
                    # a method is called from other modules too, through an object;
                    # a package helper may be called from sibling modules that import it
                    same_pkg_import = (
                        Path(where).parent == pkg_dir
                        and function.name in imports[where]
                    )
                    if _called(other) == function.name and (
                        where == module
                        or same_pkg_import
                        or method and isinstance(other.func, ast.Attribute)
                    ):
                        read(
                            _argument(other, value.id, position), where, other,
                            seen | {function.name},
                        )
                return
        unread.add(f"{module}:{function.name if function else ''}")

    for module, call in calls:
        if _called(call) == "Fact":
            read(_argument(call, "kind", None), module, call, frozenset())
    return {kind: sorted(places) for kind, places in kinds.items()}, sorted(unread)
