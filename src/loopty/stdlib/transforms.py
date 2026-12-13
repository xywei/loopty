"""Reusable recipes composed of checked schedule steps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty import Schedule


def register_tile(
    schedule: Schedule, first: Any, second: Any, rows: int = 4, cols: int = 4
) -> Schedule:
    """Tile two independent output loops and tag their inner loops for ILP.

    For example, ``register_tile(s, mm.i, mm.j, rows=4, cols=8)`` keeps
    the reduction axis intact. The ordinary tile and tag steps appear
    separately in recipes and undergo their usual dependence checks.
    The compiler chooses whether the private values fit in registers.
    """
    if any(type(n) is not int or n < 1 for n in (rows, cols)):
        raise ValueError("register_tile expects positive integer rows and cols")
    tiled = schedule.tile(first, second, rows, cols)
    return tiled.tag({first.inner: "ilp", second.inner: "ilp"})
