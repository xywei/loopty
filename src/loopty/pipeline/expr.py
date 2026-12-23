"""Shared extent-evaluation and alignment utilities for pipeline and Wasm lowering."""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import Any

from loopty.backends.hooks import DTYPE_TO_JS_TYPED_ARRAY, align_up

__all__ = ["DTYPE_TO_JS_TYPED_ARRAY", "align_up", "eval_dim_expr"]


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
            from pymbolic import evaluate, parse

            return int(evaluate(parse(stripped), dict(sizes)))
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
