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

__all__ = sorted(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.ir.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
