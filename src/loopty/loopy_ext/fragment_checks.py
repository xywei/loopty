"""Replay logical accesses and declared register dependencies for warp tiles.

The opaque PTX, compiled schedule, arithmetic and physical register allocation
are outside these checks.
"""

from __future__ import annotations

import islpy as isl
import loopy as lp

from .coverage import _WARP_AXES, _access, _entry, _expect, _unconditional


def _private_scalar(entry, name):
    temp = entry.temporary_variables.get(name)
    if (
        temp is None
        or temp.shape != ()
        or temp.address_space != lp.AddressSpace.PRIVATE
    ):
        raise ValueError(f"{name} must be a private scalar")


def _accumulators(entry, x, y):
    """Each pair of reused fragments updates its own two accumulator slots."""
    pair = f"{x}_{y}"
    mma_id = f"mma_{pair}"
    _unconditional(entry, mma_id, set(_WARP_AXES))
    mma = entry.id_to_insn[mma_id]
    registers = tuple(f"c_{pair}_{r}" for r in range(2))
    if mma.assignee_var_names() != registers or mma.read_variables != {
        f"a_{x}",
        f"b_{y}",
        *registers,
    }:
        raise ValueError(f"{mma_id} has incorrect fragment or accumulator bindings")
    if not {f"load_a_{x}", f"load_b_{y}"} <= mma.depends_on:
        raise ValueError(f"{mma_id} must depend on both fragment loads")
    for r, name in enumerate(registers):
        _private_scalar(entry, name)
        zero_id = f"zero_{pair}_{r}"
        zero = entry.id_to_insn.get(zero_id)
        if (
            not isinstance(zero, lp.Assignment)
            or zero.expression != 0
            or zero.within_inames != {"block", "tid"}
            or zero.predicates
            or entry.writer_map().get(name) != {zero_id, mma_id}
            or zero_id not in mma.depends_on
        ):
            raise ValueError(f"expected one initialization and update of {name}")
        store = entry.id_to_insn.get(f"store_{pair}_{r}")
        if (
            not isinstance(store, lp.Assignment)
            or str(store.expression) != name
            or mma_id not in store.depends_on
        ):
            raise ValueError(f"missing or incorrect store for {name}")
        yield r, store


def check_fragments(
    m: int,
    n: int,
    k: int,
    *,
    warps: int,
    tiles_m: int,
    tiles_n: int,
    transpose_a: bool = False,
    transpose_b: bool = False,
    unit: lp.TranslationUnit | None = None,
) -> tuple[str, ...]:
    """Inspect the supplied unscheduled unit, or construct one for replay."""
    from .fragments import gemm, launch

    shape = dict(warps=warps, tiles_m=tiles_m, tiles_n=tiles_n)
    if unit is None:
        unit = gemm(m, n, k, **shape, transpose_a=transpose_a, transpose_b=transpose_b)
    grid, threads = launch(m, n, **shape)
    entry = _entry(unit, m, n, k, transpose_a, transpose_b)
    if k % 4:
        raise ValueError("k must be a positive multiple of 4")
    panels = n // (8 * warps * tiles_n)
    domain = f"0<=b<{grid} and 0<=t<{threads}"
    steps = f"{domain} and 0<=s<{k // 4} and h=4s+(t%4)"
    # Recover the expected block, warp and fragment indices by dividing
    # logical coordinates by their owning tile extents.
    rows = [
        f"floor(i/{8 * tiles_m})=floor(b/{panels}) and floor(i/8)%{tiles_m}={x} "
        "and i%8=floor(t/4)%8"
        for x in range(tiles_m)
    ]
    columns = [
        f"floor(j/{8 * tiles_n})={warps}*(b%{panels})+floor(t/32) "
        f"and floor(j/8)%{tiles_n}={y}"
        for y in range(tiles_n)
    ]
    for array, indices, layouts in [
        ("A", "h,i" if transpose_a else "i,h", rows),
        (
            "B",
            "j,h" if transpose_b else "h,j",
            [f"{col} and j%8=floor(t/4)%8" for col in columns],
        ),
    ]:
        for i, layout in enumerate(layouts):
            name = f"{array.lower()}_{i}"
            _private_scalar(entry, name)
            load = entry.id_to_insn.get(f"load_{name}")
            if not isinstance(load, lp.Assignment) or entry.writer_map().get(name) != {
                load.id
            }:
                raise ValueError(f"expected one load for {name}")
            _expect(
                _access(entry, load, array, load.expression, _WARP_AXES),
                isl.Map(f"{{[b,t,s] -> [{indices}] : {steps} and {layout}}}"),
                f"{name} fragment",
            )

    stores = set()
    for x, row in enumerate(rows):
        for y, col in enumerate(columns):
            for r, store in _accumulators(entry, x, y):
                _expect(
                    _access(entry, store, "C", store.assignee, ("block", "tid")),
                    isl.Map(
                        f"{{[b,t] -> [i,j] : {domain} and {row} and {col} "
                        f"and j%8=2*(t%4)+{r}}}"
                    ),
                    f"C register {store.expression}",
                )
                stores.add(store.id)
    if entry.writer_map().get("C") != stores:
        raise ValueError("unexpected extra output writer")
    return (
        "A and B fragment loads match all K slices",
        "each fragment pair has separate accumulator dependencies",
        "warp stores cover each C cell once",
    )
