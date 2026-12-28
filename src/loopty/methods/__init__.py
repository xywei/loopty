"""Verified numerical methods catalogue for Loopty.

``loopty.methods`` is the practical, schedulable counterpart to ``lanky.known``
and ``lanky.hpc``:

- ``lanky`` owns the mathematical specification, preconditions, stability and
  rounding bounds, and constructive proof definitions.
- ``loopty.methods`` owns the executable, ISL-checked ``@kernel`` / ``@program``
  realizations, checked ``Schedule`` presets, compiled C/device execution, and
  NumPy differential parity checks.

Importing :mod:`loopty.methods` is strictly lazy and loads neither ``loopy``
nor ``islpy``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import (
    DEFAULT_REGISTRY,
    Method,
    MethodRegistry,
    MethodSpec,
    get_method,
    list_methods,
    register_method,
    search_methods,
)

_SUBMODULES: frozenset[str] = frozenset(
    {
        "catalog",
        "fft",
        "krylov",
        "linalg",
        "ml",
        "ode",
        "parallel",
        "quadrature",
        "sparse",
        "special",
        "special_recurrences",
        "stencil",
        "tensor_sweep",
    }
)

__all__ = [
    "DEFAULT_REGISTRY",
    "Method",
    "MethodRegistry",
    "MethodSpec",
    "fft",
    "get_method",
    "krylov",
    "linalg",
    "list_methods",
    "ml",
    "ode",
    "parallel",
    "quadrature",
    "register_method",
    "search_methods",
    "sparse",
    "special",
    "special_recurrences",
    "stencil",
    "tensor_sweep",
]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


if TYPE_CHECKING:
    from loopty.methods import (
        fft as fft,
    )
    from loopty.methods import (
        krylov as krylov,
    )
    from loopty.methods import (
        linalg as linalg,
    )
    from loopty.methods import (
        ml as ml,
    )
    from loopty.methods import (
        ode as ode,
    )
    from loopty.methods import (
        parallel as parallel,
    )
    from loopty.methods import (
        quadrature as quadrature,
    )
    from loopty.methods import (
        sparse as sparse,
    )
    from loopty.methods import (
        special as special,
    )
    from loopty.methods import (
        special_recurrences as special_recurrences,
    )
    from loopty.methods import (
        stencil as stencil,
    )
    from loopty.methods import (
        tensor_sweep as tensor_sweep,
    )
