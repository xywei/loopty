"""Loopty performance: roofline, cost model, calibration, auto-tiling, evolution, tools.
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset(
    {
        "autotile",
        "autotune",
        "budget",
        "cost_model",
        "evolve",
        "profiler",
        "quirks",
        "roofline",
        "tools",
    }
)

__all__ = sorted(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.perf.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
