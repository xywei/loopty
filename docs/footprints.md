# Which input cells does a tile read?

A **footprint** groups the cells read by iterations that share the selected loop coordinates. Derive it after scheduling so that split loops and their boundary conditions are already known.

## Include the halo and handle the tail

Each output in this stencil reads its left and right neighbours. The boundary points produce no output. Group four iterations into each tile.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, layout
from loopty.schedule.footprints import footprint

@kernel
def blur(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if i > 0 and i + 1 < y.dom.size:
            y[i] = (x[i - 1] + x[i + 1]) / 2

s = Schedule(blur).split(blur.i, 4)
tile = footprint(s, blur.x, at=(blur.i.outer,))
print(tile.relation)
print(tile.cells(1, n=11))
```

The isl relation keeps `n` symbolic. The second line of output enumerates the requested tile at a specific size.

| Size | Outer coordinate | Active iterations | Distinct cells of `x` |
| --- | --- | --- | --- |
| 11 | 0 | 1, 2, 3 | 0 through 4 |
| 11 | 1 | 4 through 7 | 3 through 8 |
| 11 | 2 | 8, 9 | 7 through 10 |
| 10 | 2 | 8 | 7 and 9 |
| 10 | 3 | None | None |

The interior tile needs six cells, including two halo cells. For the last active tile at size ten, a contiguous copy would include the unused cell 8. The footprint preserves that gap.

## Map cells to physical offsets

Keep six slots per tile and arrange them as a three-by-two array stored by column.

```python
@layout
def by_column(row: Fin[3], col: Fin[2]) -> Fin[6]:
    return 3 * col + row

address = tile.layout(
    lambda i: i % 6,
    lambda j: (j // 2, j % 2),
    by_column,
    capacity=6,
)
assert address(3) == 4

# Add one element of padding between the two columns.
padded = tile.layout(address, lambda j: j + j // 3, capacity=7)
assert padded(3) == 5
```

Each step receives the coordinates returned by the preceding step. The final result is one offset in elements. Loopty checks that every active cell has an address, that every address fits, and that distinct cells in one tile have distinct addresses. The checks cover the symbolic domain under the schedule's assumptions.

Try `tile.layout(lambda i: i % 5, capacity=5)`. Two cells in the same tile collide. For instance, at `n=9`, tile 1 reads both 3 and 8. Both would occupy slot 3. A refusal includes a witness chosen by isl.

## Pass the map to a transfer adapter

```python
from loopty.pipeline.transfers import Space, transfers

plan = s.storage(blur.x)
src = plan.stage(name="input", memory=Space("dram", "device", 11))
dst = plan.stage(name="tile", memory=Space("sram", "group", 6), source=src)

(move,) = transfers(
    plan, tile.cells(1, n=11),
    layouts={src: lambda i: i, dst: address},
)
assert move.reads == (3, 4, 5, 6, 7, 8)
assert move.writes == (4, 2, 5, 0, 3, 1)
```

Here `address` already includes the modulo placement. Pass it directly to the destination layout. Skip empty tiles when emitting transfers. The [adapter](hardware.md) still checks the concrete offsets against the chosen spaces.

## Scope

The [footprint query](../src/loopty/schedule/footprints.py) covers logical accesses to a read-only input on exact affine domains. Each selected axis must belong to every reader. Pass `at=()` for the whole input footprint. Reads inside a reduction contribute every cell reached by the reduction. Indirect indices, widened guards, reflected bounds and substituted schedules are unsupported.

The layout accepts static quasi-affine maps and fixed `@layout` definitions. It allows reuse between tiles. If tiles overlap in time, the adapter must also establish safe lifetimes and synchronization. The query leaves the schedule unchanged.
