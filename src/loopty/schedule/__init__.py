"""Loopty scheduling: polyhedral & hardware transforms over checked schedules."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_SUBMODULES = frozenset(
    {
        "affine_handles",
        "algebraic",
        "batch_lift",
        "buildable",
        "certificate",
        "dependences",
        "explain",
        "footprints",
        "fusion",
        "guards",
        "helpers",
        "hoist",
        "implementation",
        "mma",
        "nest",
        "order",
        "pack",
        "precompute",
        "presets",
        "private_axes",
        "quantize",
        "recipes",
        "records",
        "regimes",
        "rewrites",
        "ring_buffer",
        "schedule",
        "slots",
        "space",
        "storage",
        "storage_ops",
        "streaming",
        "tabulate",
        "term_ops",
        "transforms",
        "values",
        "waterfall",
    }
)


_PRESET_EXPORTS = frozenset(
    {
        "PRESET_NAMES",
        "PresetReport",
        "PresetStepRecord",
        "TransformPreset",
        "apply_preset",
        "get_preset",
        "list_presets",
    }
)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.schedule.{name}")
        globals()[name] = mod
        return mod
    if name in _PRESET_EXPORTS:
        mod = importlib.import_module("loopty.schedule.presets")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    core = importlib.import_module("loopty.schedule.schedule")
    if hasattr(core, name):
        value = getattr(core, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    core = importlib.import_module("loopty.schedule.schedule")
    return sorted({*globals(), *_SUBMODULES, *dir(core)})


if TYPE_CHECKING:
    from loopty.schedule.schedule import (
        IllegalCast as IllegalCast,
    )
    from loopty.schedule.schedule import (
        Schedule as Schedule,
    )
    from loopty.schedule.schedule import (
        UnbuildableSchedule as UnbuildableSchedule,
    )
