"""The hints ``loopty check`` prints on patterns ``docs/zen.md`` advises against."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

__all__ = ["idiom_hints"]


def _annotation_uses_scratch(node: Any) -> bool:
    """Return whether an AST parameter annotation references ``Scratch[...]``."""
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript):
            val = sub.value
            if (isinstance(val, ast.Name) and val.id == "Scratch") or (
                isinstance(val, ast.Attribute) and val.attr == "Scratch"
            ):
                return True
    return False


def _is_non_empty_glue(node: Any) -> bool:
    """Return whether an ``entry_glue=`` keyword value is non-empty."""
    if isinstance(node, ast.Constant):
        if node.value is None:
            return False
        if isinstance(node.value, str):
            return bool(node.value.strip())
        return bool(node.value)
    if isinstance(node, ast.JoinedStr):
        return any(
            not isinstance(part, ast.Constant)
            or (isinstance(part.value, str) and bool(part.value.strip()))
            for part in node.values
        )
    return True


def idiom_hints(path: Path) -> list[str]:
    """Scan a Python source file for classic anti-patterns from ``docs/zen.md``."""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return []

    findings: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            params = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if node.args.vararg is not None:
                params.append(node.args.vararg)
            if node.args.kwarg is not None:
                params.append(node.args.kwarg)
            for arg in params:
                if _annotation_uses_scratch(arg.annotation):
                    lineno = getattr(arg, "lineno", node.lineno)
                    findings.append(
                        (
                            lineno,
                            f"[idiom] {path.name}:{lineno}: parameter {arg.arg!r} "
                            "uses retired Scratch[...]; declare kernel-local "
                            "arrays in the body (`name: Arr[...]`) instead "
                            "(see `loopty skill` / docs/zen.md).",
                        )
                    )
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "entry_glue" and _is_non_empty_glue(kw.value):
                    lineno = getattr(kw, "lineno", node.lineno)
                    findings.append(
                        (
                            lineno,
                            f"[idiom] {path.name}:{lineno}: non-empty entry_glue= "
                            "detected; compose stages in @kernel and compile via "
                            "Schedule.compile / Schedule.build_aot instead of "
                            "hand-written C glue (see `loopty skill` / docs/zen.md).",
                        )
                    )
    findings.sort(key=lambda item: (item[0], item[1]))
    return [msg for _, msg in findings]
