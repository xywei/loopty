"""Scalar activation functions composed of Loopty expressions."""

from typing import Any

from loopty.math import where


def relu(x: Any) -> Any:
    """Clamp a negative real scalar to zero, preserving NaN and signed zero.

    Tracing records the same select as writing ``where(x < 0.0, 0.0, x)``.
    """
    return where(x < 0.0, 0.0, x)
