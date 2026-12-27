"""Loopty IR: language, types, domains, terms, handles, tracing, and dim-generic."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset(
    {
        "arr",
        "bytecode",
        "calls",
        "compose",
        "contract",
        "description",
        "dim_generic",
        "domain",
        "flow",
        "handles",
        "idx",
        "interpret",
        "kernel",
        "layout",
        "lean_program",
        "library",
        "lir",
        "lir_schedule",
        "names",
        "operations",
        "promotion",
        "reduction",
        "size_conditions",
        "source",
        "specialize",
        "table",
        "term",
        "trace",
        "traits",
        "validate",
        "visitor",
        "xp",
    }
)

_EXPORTS: dict[str, str] = {
    "CompiledLIRKernel": "loopty.ir.lir_schedule",
    "DisjointWriteContract": "loopty.ir.lir_schedule",
    "LIRAffineRegionInfo": "loopty.ir.lir_schedule",
    "LIRLiftError": "loopty.ir.lir_schedule",
    "LIRSchedule": "loopty.ir.lir_schedule",
    "LIRTransformError": "loopty.ir.lir_schedule",
    "LIRTransformRecord": "loopty.ir.lir_schedule",
    "lift_region_to_schedule": "loopty.ir.lir_schedule",
}

__all__ = sorted({*_SUBMODULES, *_EXPORTS})


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.ir.{name}")
        globals()[name] = mod
        return mod
    module = _EXPORTS.get(name)
    if module is not None:
        mod = importlib.import_module(module)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
