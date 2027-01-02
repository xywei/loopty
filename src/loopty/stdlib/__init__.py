"""Optional compositions written against the public Loopty primitives."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.stdlib import linalg as linalg
    from loopty.stdlib import llm as llm
    from loopty.stdlib import ml as ml
    from loopty.stdlib import sort_csr as sort_csr

__all__ = ["linalg", "llm", "ml", "sort_csr"]

_LAZY_SUBMODULES: frozenset[str] = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

