"""Replay logical accesses and declared register dependencies for warp tiles.

The opaque PTX, compiled schedule, arithmetic and physical register allocation
are outside these checks.
"""

from __future__ import annotations

import islpy as isl
import loopy as lp
from loopy.kernel.data import GroupInameTag, LocalInameTag

from .coverage import _WARP_AXES, _access, _entry, _expect, _unconditional


def _private_scalar(entry, name):
    temp = entry.temporary_variables.get(name)
    if (
        temp is None
        or temp.shape != ()
        or temp.address_space != lp.AddressSpace.PRIVATE
    ):
        raise ValueError(f"{name} must be a private scalar")


def _accumulators(entry, x, y, inputs, count):
    """Each pair of reused fragments updates its own accumulator slots."""
    pair = f"{x}_{y}"
    mma_id = f"mma_{pair}"
    _unconditional(entry, mma_id, set(_WARP_AXES))
    mma = entry.id_to_insn[mma_id]
    registers = tuple(f"c_{pair}_{r}" for r in range(count))
    if mma.assignee_var_names() != registers or mma.read_variables != {
        *inputs,
        *registers,
    }:
        raise ValueError(f"{mma_id} has incorrect fragment or accumulator bindings")
    if not {f"load_{name}" for name in inputs} <= mma.depends_on:
        raise ValueError(f"{mma_id} must depend on every fragment load")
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


def _barriers(entry, tiles_m, tiles_n):
    """Check the declared phase boundary at every K step."""
    for name in ("ready", "release"):
        barrier = entry.id_to_insn.get(name)
        if (
            not isinstance(barrier, lp.BarrierInstruction)
            or barrier.synchronization_kind != "local"
            or barrier.mem_kind != "local"
            or barrier.predicates
            or barrier.within_inames != set(_WARP_AXES)
        ):
            raise ValueError(f"expected unconditional local barrier {name}")
    release = entry.id_to_insn["release"]
    for x in range(tiles_m):
        for y in range(tiles_n):
            if f"mma_{x}_{y}" not in release.depends_on:
                raise ValueError(f"release must follow mma_{x}_{y}")


def _panel(entry, name, array, load, expected, warp_rows, warp_cols):
    """Check the writer warp for each panel and the slot read by every lane."""
    # A is shared along a warp row, B along a warp column. The first warp
    # on the shared axis must supply the panel to the entire row or column.
    row = f"floor(t/{32 * warp_cols})"
    col = f"floor(t/32)%{warp_cols}"
    if array == "A":
        count, group, owner = warp_rows, row, col
    else:
        count, group, owner = warp_cols, col, row
    panel = f"panel_{name}"
    fill_id = f"fill_{name}"
    fill = entry.id_to_insn.get(fill_id)
    temp = entry.temporary_variables.get(panel)
    if (
        temp is None
        or temp.address_space != lp.AddressSpace.LOCAL
        or temp.shape != (32 * count,)
        or not isinstance(fill, lp.Assignment)
        or entry.writer_map().get(panel) != {fill_id}
    ):
        raise ValueError(f"expected one shared producer for {panel}")
    if (
        fill_id not in entry.id_to_insn["ready"].depends_on
        or "ready" not in load.depends_on
    ):
        raise ValueError(f"missing ready barrier dependency for {name}")
    writes = expected.intersect_domain(isl.Set(f"{{[b,t,s]: {owner}=0}}"))
    slots = isl.Map(f"{{[b,t,s] -> [32*({group})+t%32]}}")
    _expect(
        _access(entry, fill, array, fill.expression, _WARP_AXES),
        writes,
        f"{panel} source",
    )
    _expect(
        _access(entry, fill, panel, fill.assignee, _WARP_AXES),
        slots.intersect_domain(writes.domain()),
        f"{panel} fill",
    )
    _expect(
        _access(entry, load, panel, load.expression, _WARP_AXES),
        slots.intersect_domain(expected.domain()),
        f"{panel} read",
    )


def _load(entry, array, name, expected, staged, warp_rows, warp_cols):
    _private_scalar(entry, name)
    load = entry.id_to_insn.get(f"load_{name}")
    if not isinstance(load, lp.Assignment) or entry.writer_map().get(name) != {load.id}:
        raise ValueError(f"expected one load for {name}")
    if staged:
        _panel(entry, name, array, load, expected, warp_rows, warp_cols)
    else:
        _expect(
            _access(entry, load, array, load.expression, _WARP_AXES),
            expected,
            f"{name} fragment",
        )


def check_fragments(
    m: int,
    n: int,
    k: int,
    *,
    warps: int,
    tiles_m: int,
    tiles_n: int,
    warp_rows: int = 1,
    instruction: str = "m8n8k4",
    stage_a: bool = False,
    stage_b: bool = False,
    transpose_a: bool = False,
    transpose_b: bool = False,
    unit: lp.TranslationUnit | None = None,
) -> tuple[str, ...]:
    """Inspect the supplied unscheduled unit, or construct one for replay."""
    from .fragments import _registers, gemm, instruction_shape, launch

    height, _, depth = instruction_shape(instruction)
    shape = dict(
        instruction=instruction,
        warps=warps,
        tiles_m=tiles_m,
        tiles_n=tiles_n,
        warp_rows=warp_rows,
    )
    if unit is None:
        unit = gemm(
            m,
            n,
            k,
            **shape,
            stage_a=stage_a,
            stage_b=stage_b,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
        )
    grid, threads = launch(m, n, **shape)
    entry = _entry(unit, m, n, k, transpose_a, transpose_b)
    if k % depth:
        raise ValueError(f"k must be a positive multiple of {depth}")
    if type(stage_a) is not bool or type(stage_b) is not bool:
        raise ValueError("stage_a and stage_b must be boolean")
    if (
        entry.inames["block"].tags != {GroupInameTag(0)}
        or entry.inames["tid"].tags != {LocalInameTag(0)}
        or entry.inames["step"].tags
    ):
        raise ValueError("expected block.x, thread.x and sequential K steps")
    if stage_a or stage_b:
        _barriers(entry, tiles_m, tiles_n)
    warp_cols = warps // warp_rows
    panels = n // (8 * warp_cols * tiles_n)
    domain = f"0<=b<{grid} and 0<=t<{threads}"
    steps = f"{domain} and 0<=s<{k // depth} and floor(h/{depth})=s and h%4=t%4"
    # PTX ISA 9.7.16.5.2 and 9.7.16.5.7. An A fragment numbers its
    # 8-row groups first, then 4-wide K groups. B varies only over K.
    # C assigns a pair of registers per 8-row group.
    row_groups, k_groups = height // 8, depth // 4
    # Recover the expected block, warp and fragment indices by dividing
    # logical coordinates by their owning tile extents.
    rows = [
        f"floor(i/{height * tiles_m})={warp_rows}*floor(b/{panels})"
        f"+floor(t/{32 * warp_cols}) "
        f"and floor(i/{height})%{tiles_m}={x} and i%8=floor(t/4)%8"
        for x in range(tiles_m)
    ]
    columns = [
        f"floor(j/{8 * tiles_n})={warp_cols}*(b%{panels})+floor(t/32)%{warp_cols} "
        f"and floor(j/8)%{tiles_n}={y}"
        for y in range(tiles_n)
    ]
    a_regs = [_registers(f"a_{x}", row_groups * k_groups) for x in range(tiles_m)]
    b_regs = [_registers(f"b_{y}", k_groups) for y in range(tiles_n)]
    ai = "h,i" if transpose_a else "i,h"
    bi = "j,h" if transpose_b else "h,j"
    for x, row in enumerate(rows):
        for r, name in enumerate(a_regs[x]):
            part_k, part_m = divmod(r, row_groups)
            expected = isl.Map(
                f"{{[b,t,s] -> [{ai}] : {steps} and {row} "
                f"and floor(i/8)%{row_groups}={part_m} "
                f"and floor(h/4)%{k_groups}={part_k}}}"
            )
            _load(entry, "A", name, expected, stage_a, warp_rows, warp_cols)
    for y, col in enumerate(columns):
        for r, name in enumerate(b_regs[y]):
            expected = isl.Map(
                f"{{[b,t,s] -> [{bi}] : {steps} and {col} "
                f"and j%8=floor(t/4)%8 and floor(h/4)%{k_groups}={r}}}"
            )
            _load(entry, "B", name, expected, stage_b, warp_rows, warp_cols)

    stores = set()
    for x, row in enumerate(rows):
        for y, col in enumerate(columns):
            inputs = a_regs[x] + b_regs[y]
            for r, store in _accumulators(entry, x, y, inputs, 2 * row_groups):
                _expect(
                    _access(entry, store, "C", store.assignee, ("block", "tid")),
                    isl.Map(
                        f"{{[b,t] -> [i,j] : {domain} and {row} and {col} "
                        f"and floor(i/8)%{row_groups}={r // 2} "
                        f"and j%8=2*(t%4)+{r % 2}}}"
                    ),
                    f"C register {store.expression}",
                )
                stores.add(store.id)
    if entry.writer_map().get("C") != stores:
        raise ValueError("unexpected extra output writer")
    facts = (
        "A and B fragment loads match all K slices",
        "each fragment pair has separate accumulator dependencies",
        "warp stores cover each C cell once",
    )
    if stage_a or stage_b:
        facts += ("shared panels have unique writers and ready/release dependencies",)
    return facts
