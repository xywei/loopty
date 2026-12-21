"""Shared extent-evaluation and alignment utilities for pipeline and Wasm lowering."""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import Any

__all__ = ["DTYPE_TO_JS_TYPED_ARRAY", "align_up", "eval_dim_expr"]

DTYPE_TO_JS_TYPED_ARRAY: dict[str, str] = {
    "float32": "Float32Array",
    "float64": "Float64Array",
    "int8": "Int8Array",
    "uint8": "Uint8Array",
    "int16": "Int16Array",
    "uint16": "Uint16Array",
    "int32": "Int32Array",
    "uint32": "Uint32Array",
    "int64": "BigInt64Array",
    "uint64": "BigUint64Array",
    "bool": "Uint8Array",
}


def align_up(nbytes: int, alignment: int = 16, *, power_of_two: bool = False) -> int:
    """Round ``nbytes`` up to the next multiple of ``alignment``."""
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    if power_of_two and (alignment & (alignment - 1)) != 0:
        raise ValueError(
            f"alignment must be a positive power of two, got {alignment}"
        )
    if (alignment & (alignment - 1)) == 0:
        return (nbytes + alignment - 1) & ~(alignment - 1)
    return ((nbytes + alignment - 1) // alignment) * alignment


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

    from loopty.lower import _plain

    try:
        val = evaluate(_plain(expr), dict(sizes))
    except Exception as exc:
        raise ValueError(
            f"cannot evaluate symbolic extent {expr!r} with sizes {dict(sizes)}"
        ) from exc
    return int(val)
