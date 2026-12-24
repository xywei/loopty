"""Zero-overhead execution observation hooks for compiled Loopty launches."""

from __future__ import annotations

import os
from contextvars import ContextVar
from typing import Any

__all__ = [
    "ACTIVE_LAUNCH_OBSERVER",
    "CONTRACT_SINK",
    "DTYPE_TO_JS_TYPED_ARRAY",
    "PerformanceWarning",
    "align_up",
    "cross_check_asked",
]


class PerformanceWarning(UserWarning):
    """Warning for severe static GPU performance cliffs or repeated sync overhead."""


def cross_check_asked() -> bool:
    """Whether ``LOOPTY_CROSS_CHECK`` is set, and not to ``0``, ``false`` or ``off``."""
    value = os.environ.get("LOOPTY_CROSS_CHECK", "")
    return value.strip().lower() not in ("", "0", "false", "off")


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

#: Active launch observer in the current execution context (``None`` on the hot path).
ACTIVE_LAUNCH_OBSERVER: ContextVar[Any | None] = ContextVar(
    "_loopty_active_launch_observer", default=None
)

#: Per-invocation contract telemetry sink, only populated while an observer is active.
CONTRACT_SINK: ContextVar[dict[str, Any] | None] = ContextVar(
    "_loopty_contract_sink", default=None
)
