"""Numeric vs symbolic scalar arithmetic helpers for Clifford algebra."""

from __future__ import annotations

import math
from typing import Any

# ---------------------------------------------------------------------------
# Numeric vs symbolic scalar arithmetic (safe for Loopty tracing & floats)
# ---------------------------------------------------------------------------


def _is_numeric(x: Any) -> bool:
    """True for Python int/float or NumPy real scalars (never symbolic nodes)."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int | float):
        return True
    # Detect NumPy scalar without eagerly importing numpy.
    cls = type(x)
    if cls.__module__ == "numpy" and hasattr(x, "dtype") and not hasattr(
        x, "__len__"
    ):
        kind = getattr(x.dtype, "kind", "")
        return kind in ("i", "u", "f")
    return False


def _is_exact_zero(x: Any) -> bool:
    """Return True iff ``x`` is an exact numeric zero (never invokes symbolic bool)."""
    if _is_numeric(x):
        return float(x) == 0.0
    return False


def _is_exact_one(x: Any) -> bool:
    if _is_numeric(x):
        return float(x) == 1.0
    return False


def _is_exact_neg_one(x: Any) -> bool:
    if _is_numeric(x):
        return float(x) == -1.0
    return False


def _is_symbolic(x: Any) -> bool:
    return not _is_numeric(x)


def _scalar_neg(x: Any) -> Any:
    if _is_numeric(x):
        return -x
    # Avoid double-negation Product((-1, y)) bloat on pymbolic/lanky nodes.
    children = getattr(x, "children", None)
    if (
        children is not None
        and type(x).__name__ == "Product"
        and len(children) == 2
        and _is_exact_neg_one(children[0])
    ):
        return children[1]
    return -x


def _scalar_scale(sign: int, x: Any) -> Any:
    if sign == 0 or _is_exact_zero(x):
        return 0
    if sign == 1:
        return x
    if sign == -1:
        return _scalar_neg(x)
    if _is_numeric(x):
        return sign * x
    return sign * x


def _scalar_add(a: Any, b: Any) -> Any:
    if _is_exact_zero(a):
        return b
    if _is_exact_zero(b):
        return a
    if _is_numeric(a) and _is_numeric(b):
        res = a + b
        return 0 if float(res) == 0.0 else res
    return a + b


def _scalar_sub(a: Any, b: Any) -> Any:
    if _is_exact_zero(b):
        return a
    if _is_exact_zero(a):
        return _scalar_neg(b)
    if _is_numeric(a) and _is_numeric(b):
        res = a - b
        return 0 if float(res) == 0.0 else res
    return a - b


def _scalar_mul(a: Any, b: Any) -> Any:
    if _is_exact_zero(a) or _is_exact_zero(b):
        return 0
    if _is_exact_one(a):
        return b
    if _is_exact_one(b):
        return a
    if _is_exact_neg_one(a):
        return _scalar_neg(b)
    if _is_exact_neg_one(b):
        return _scalar_neg(a)
    if _is_numeric(a) and _is_numeric(b):
        return a * b
    return a * b


def _scalar_div(a: Any, b: Any) -> Any:
    if _is_exact_zero(a):
        return 0
    if _is_exact_zero(b):
        raise ZeroDivisionError("division by zero in Clifford algebra")
    if _is_exact_one(b):
        return a
    if _is_exact_neg_one(b):
        return _scalar_neg(a)
    if _is_numeric(a) and _is_numeric(b):
        return a / b
    return a / b


def _scalar_sqrt(x: Any) -> Any:
    if _is_numeric(x):
        return math.sqrt(float(x))
    import loopty.math as lm

    return lm.sqrt(x)


def _scalar_cos(x: Any) -> Any:
    if _is_numeric(x):
        return math.cos(float(x))
    import loopty.math as lm

    return lm.cos(x)


def _scalar_sin(x: Any) -> Any:
    if _is_numeric(x):
        return math.sin(float(x))
    import loopty.math as lm

    return lm.sin(x)


