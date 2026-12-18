"""Zero-overhead execution observation hooks for compiled Loopty launches.

Core execution modules (:mod:`loopty.compiled`, :mod:`loopty.launches`,
:mod:`loopty.device_contract`) check these ``ContextVar`` slots without
importing :mod:`loopty.tools`. Observers such as
:class:`loopty.tools.LaunchTracer` register themselves for the duration of a
context block.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

__all__ = [
    "ACTIVE_LAUNCH_OBSERVER",
    "CONTRACT_SINK",
]

#: Active launch observer in the current execution context (``None`` on the hot path).
ACTIVE_LAUNCH_OBSERVER: ContextVar[Any | None] = ContextVar(
    "_loopty_active_launch_observer", default=None
)

#: Per-invocation contract telemetry sink, only populated while an observer is active.
CONTRACT_SINK: ContextVar[dict[str, Any] | None] = ContextVar(
    "_loopty_contract_sink", default=None
)
