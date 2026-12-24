"""Shared extent-evaluation and alignment utilities for pipeline and Wasm lowering."""

from __future__ import annotations

import ast
import numbers
import operator
from collections.abc import Mapping
from typing import Any

from loopty.backends.hooks import DTYPE_TO_JS_TYPED_ARRAY, align_up

__all__ = ["DTYPE_TO_JS_TYPED_ARRAY", "align_up", "eval_dim_expr", "parse_dim"]

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Div: operator.truediv,
}


def parse_dim(text: str) -> Any:
    """The length ``text`` over names, read as Python reads it.

    pymbolic's own parser takes ``2*n//3`` for ``2*(n//3)``.
    """
    from pymbolic.primitives import Max, Min, Variable

    def read(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return Variable(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -read(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](read(node.left), read(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            found = {"min": Min, "max": Max}.get(node.func.id)
            if found is not None and node.args and not node.keywords:
                return found(tuple(read(arg) for arg in node.args))
        raise ValueError(f"cannot read {text!r} as a length: write it as 'n // 2 + 1'")

    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        tree = ast.Expression(ast.Tuple([]))
    return read(tree.body)


def eval_dim_expr(expr: Any, sizes: Mapping[str, int]) -> int:
    """Evaluate a concrete or symbolic extent expression against ``sizes``."""
    if isinstance(expr, numbers.Integral) and not isinstance(expr, bool):
        return int(expr)
    if isinstance(expr, str):
        stripped = expr.strip()
        if stripped in sizes:
            return int(sizes[stripped])
        try:
            return int(stripped)
        except ValueError:
            pass
        try:
            from pymbolic import evaluate

            return int(evaluate(parse_dim(stripped), dict(sizes)))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"cannot evaluate symbolic dimension {expr!r} without "
                f"size binding (have: {sorted(sizes)})"
            ) from exc

    from pymbolic import evaluate

    from loopty.backends.lower import _plain

    try:
        val = evaluate(_plain(expr), dict(sizes))
    except Exception as exc:
        raise ValueError(
            f"cannot evaluate symbolic extent {expr!r} with sizes {dict(sizes)}"
        ) from exc
    return int(val)
