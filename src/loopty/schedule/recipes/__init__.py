"""Reusable schedule, tiling, staging, warp, and collective combinator recipes.

This subpackage holds the 12 reusable scheduling and lowering combinator modules
separated from :mod:`loopty.stdlib`:

- :mod:`~loopty.schedule.recipes.collectives` — Ordered reductions and broadcasts.
- :mod:`~loopty.schedule.recipes.distributed` — First-axis strip distribution and halos.
- :mod:`~loopty.schedule.recipes.fragments` — Sum splitting and lane/slot fragments.
- :mod:`~loopty.schedule.recipes.host_vectors` — Explicit CPU SIMD vectorization.
- :mod:`~loopty.schedule.recipes.opencl_staging` — OpenCL double-buffered staging.
- :mod:`~loopty.schedule.recipes.partitions` — Block-partitioned dense tile programs.
- :mod:`~loopty.schedule.recipes.staging` — Rotating-slot cooperative staging.
- :mod:`~loopty.schedule.recipes.symbolic_groups` — Symbolic ISL checks for groups.
- :mod:`~loopty.schedule.recipes.symmetry` — Reflection and permutation recipes.
- :mod:`~loopty.schedule.recipes.tiles` — Packed register-tiling schedule recipes.
- :mod:`~loopty.schedule.recipes.transforms` — Composable checked schedule transforms.
- :mod:`~loopty.schedule.recipes.warp` — FP64 CUDA warp-sum lowering combinators.

Submodules are imported lazily on first attribute access so importing
``loopty.schedule.recipes`` does not eagerly import ``loopy`` or heavy compiler
state.
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES: frozenset[str] = frozenset(
    {
        "collectives",
        "distributed",
        "fragments",
        "host_vectors",
        "opencl_staging",
        "partitions",
        "staging",
        "symbolic_groups",
        "symmetry",
        "tiles",
        "transforms",
        "warp",
    }
)

__all__ = sorted(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.schedule.recipes.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_SUBMODULES})
