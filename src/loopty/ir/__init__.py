"""Loopty IR: language, types, domains, terms, handles, tracing, and dim-generic."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset(
    {
        "anchors",
        "arr",
        "bytecode",
        "calls",
        "compose",
        "contract",
        "csr",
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
        "lir_frontend",
        "lir_multilayer",
        "lir_schedule",
        "names",
        "operations",
        "promotion",
        "reduction",
        "region_lineage",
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
    "AmbiguousRegionError": "loopty.ir.region_lineage",
    "CompiledLIRKernel": "loopty.ir.lir_schedule",
    "DisjointWriteContract": "loopty.ir.lir_schedule",
    "LIRAffineRegionInfo": "loopty.ir.lir_schedule",
    "LIRLiftError": "loopty.ir.lir_schedule",
    "LIRSchedule": "loopty.ir.lir_schedule",
    "LIRTransformError": "loopty.ir.lir_schedule",
    "LIRTransformRecord": "loopty.ir.lir_schedule",
    "NonPolyhedralError": "loopty.ir.trace.messages",
    "RegionHandle": "loopty.ir.region_lineage",
    "RegionLineage": "loopty.ir.region_lineage",
    "RegionLineageEdge": "loopty.ir.region_lineage",
    "RegionNotFoundError": "loopty.ir.region_lineage",
    "StaleRegionError": "loopty.ir.region_lineage",
    "csr_find": "loopty.ir.csr",
    "csr_segment_for": "loopty.ir.csr",
    "lift_region_to_schedule": "loopty.ir.lir_schedule",
    "region": "loopty.ir.anchors",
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
