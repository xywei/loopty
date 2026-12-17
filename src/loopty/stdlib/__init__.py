"""Optional compositions written against the public Loopty primitives."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBMODULES = frozenset({"einsum"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
