"""A compile-time size in array annotations, as a user writes it.

ruff, basedpyright and mypy read this file in CI, and no line of it silences them.
"""

from __future__ import annotations

from typing import Annotated

from loopty import Arr, Const, DType, Fin, Real, dims, kernel, local, reduce_sum

n, tile_b = dims("n tile_b")
T = DType("T", default=Real, kind="floating")


@kernel
def tiled_kernel(
    x: Annotated[Arr, Fin[n], Fin[tile_b], T],
    w: Annotated[Arr, Fin[2 * tile_b], T],
    pick: Annotated[Arr, Fin[tile_b], Fin[2 * tile_b]],
    y: Annotated[Arr, Fin[n], T],
    *,
    tile_b: Const[int] = 8,
) -> None:
    row = local(Fin[n], Fin[tile_b], Real)
    for i, b in row.dom:
        row[i, b] = x[i, b] * w[pick[b]]
    for i in y.dom:
        y[i] = reduce_sum(row[i, b] for b in range(tile_b))


wide_kernel = tiled_kernel.specialize(tile_b=16)
