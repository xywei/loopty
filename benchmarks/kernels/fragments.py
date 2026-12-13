"""Warp register tiles built from a grid of FP64 MMA fragments."""

from __future__ import annotations

import loopy as lp
import numpy as np

from . import cuda


def instruction_shape(instruction: str) -> tuple[int, int, int]:
    """Return the M, N and K extents of one supported FP64 warp instruction."""
    if type(instruction) is str:
        if instruction == "m8n8k4":
            return 8, 8, 4
        if instruction == "m16n8k8":
            return 16, 8, 8
    raise ValueError("instruction must be 'm8n8k4' or 'm16n8k8'")


def launch(
    m: int,
    n: int,
    *,
    warps: int,
    tiles_m: int,
    tiles_n: int,
    warp_rows: int = 1,
    instruction: str = "m8n8k4",
) -> tuple[int, int]:
    """Return CUDA grid and block sizes for a rectangular tile per warp."""
    for name, size in (("tiles_m", tiles_m), ("tiles_n", tiles_n)):
        if type(size) is not int or size not in (1, 2, 4):
            raise ValueError(f"{name} must be 1, 2 or 4")
    if type(warps) is not int or not 1 <= warps <= 32:
        raise ValueError("warps must be an integer in [1, 32]")
    if type(warp_rows) is not int or warp_rows <= 0 or warps % warp_rows:
        raise ValueError("warp_rows must be a positive divisor of warps")
    height, width, _ = instruction_shape(instruction)
    grid, _ = cuda._launch(
        m, n, warps // warp_rows, height * tiles_m * warp_rows, width * tiles_n
    )
    return grid, 32 * warps


def _barrier(name, dependencies):
    return lp.BarrierInstruction(
        id=name,
        synchronization_kind="local",
        mem_kind="local",
        within_inames=frozenset(("block", "tid", "step")),
        depends_on=frozenset(dependencies),
    )


def _registers(prefix, count):
    if count == 1:
        return (prefix,)
    return tuple(f"{prefix}_{r}" for r in range(count))


def gemm(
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
) -> lp.TranslationUnit:
    """Compute C = A @ B using multiple output fragments per warp on SM80+.

    Each step loads tiles_m A fragments and tiles_n B fragments, then
    issues tiles_m * tiles_n independent MMAs. The m8n8k4 default holds
    two accumulators per lane per fragment. The SM90+ m16n8k8 variant
    holds four across the entire K loop. Supply disjoint dense
    row-major arrays with the physical shapes specified by the transpose
    flags. This lowering needs full tiles and uses MMA rounding semantics.

    Warps form a warp_rows by (warps // warp_rows) rectangle. Optional A
    staging shares each row's fragments across warp columns. B staging
    shares each column's fragments across warp rows. Both panels use a
    single pair of block barriers per reduction step.
    """
    grid, threads = launch(
        m,
        n,
        warps=warps,
        tiles_m=tiles_m,
        tiles_n=tiles_n,
        warp_rows=warp_rows,
        instruction=instruction,
    )
    if type(stage_a) is not bool or type(stage_b) is not bool:
        raise ValueError("stage_a and stage_b must be boolean")
    height, width, depth = instruction_shape(instruction)
    args = cuda._arrays(m, n, k, transpose_a, transpose_b, step_k=depth)

    warp_cols = warps // warp_rows
    # CUDA requires dynamic allocation and an opt-in above 48 KiB.
    shared_rows = height * tiles_m * warp_rows if stage_a else 0
    shared_cols = width * tiles_n * warp_cols if stage_b else 0
    if (shared_rows + shared_cols) * depth * 8 > 48 * 1024:
        raise ValueError("staged fragments exceed 48 KiB static shared memory")
    panels = n // (width * warp_cols * tiles_n)
    wr = f"(tid//{32 * warp_cols})"
    wc = f"((tid//32)%{warp_cols})"
    row_group = f"(block//{panels})"
    col_group = f"((block%{panels})*{warp_cols} + tid//32)"
    if warp_rows > 1:
        row_group = f"((block//{panels})*{warp_rows} + {wr})"
        col_group = f"((block%{panels})*{warp_cols} + {wc})"
    rows = [
        f"{height * tiles_m}*{row_group} + {height * x} + (tid%32)//4"
        for x in range(tiles_m)
    ]
    cols = [f"{width * tiles_n}*{col_group} + {width * y}" for y in range(tiles_n)]
    inner = f"{depth}*step + tid%4"
    names, loads, zeros, updates, stores = [], [], [], [], []
    fills = {}

    def load(name, source, stage, groups, group, owner):
        names.append(name)
        if not stage:
            loads.append(f"{name} = {source} {{id=load_{name}}}")
            return
        panel = f"panel_{name}"
        args.append(
            lp.TemporaryVariable(
                panel,
                np.float64,
                shape=(32 * groups,),
                address_space=lp.AddressSpace.LOCAL,
            )
        )
        slot = f"{panel}[32*{group} + tid%32]"
        fills[f"fill_{name}"] = f"{slot} = {source} {{id=fill_{name},if={owner}==0}}"
        loads.append(
            f"{name} = {slot} {{id=load_{name},dep=ready,inames=block:tid:step}}"
        )

    # NVIDIA PTX ISA §9.7.16.5.2 and §9.7.16.5.7. For FP64 m16n8k8,
    # A alternates two groups of eight rows before moving four K steps.
    # B alternates K halves. Accumulators are pairs in the same row.
    a_regs = [_registers(f"a_{x}", height * depth // 32) for x in range(tiles_m)]
    b_regs = [_registers(f"b_{y}", width * depth // 32) for y in range(tiles_n)]
    for x, row in enumerate(rows):
        for r, name in enumerate(a_regs[x]):
            i = f"{row} + {8 * (r % 2)}"
            h = f"{inner} + {4 * (r // 2)}"
            ai = f"{h}, {i}" if transpose_a else f"{i}, {h}"
            load(name, f"A[{ai}]", stage_a, warp_rows, wr, wc)
    for y, col in enumerate(cols):
        j = f"{col} + (tid%32)//4"
        for r, name in enumerate(b_regs[y]):
            h = f"{inner} + {4 * r}"
            bi = f"{j}, {h}" if transpose_b else f"{h}, {j}"
            load(name, f"B[{bi}]", stage_b, warp_cols, wc, wr)

    for x, row in enumerate(rows):
        for y, col in enumerate(cols):
            tag = f"{x}_{y}"
            c_regs = _registers(f"c_{tag}", height * width // 32)
            for r, name in enumerate(c_regs):
                slot = f"{tag}_{r}"
                names.append(name)
                zeros.append(f"{name} = 0.0 {{id=zero_{slot},inames=block:tid}}")
                stores.append(
                    f"C[{row} + {8 * (r // 2)}, {col} + 2*(tid%4) + {r % 2}] = {name} "
                    f"{{id=store_{slot},dep=mma_{tag}}}"
                )
            updates.append(
                cuda._mma(
                    a_regs[x],
                    b_regs[y],
                    c_regs,
                    name=f"mma_{tag}",
                    init=tuple(f"zero_{tag}_{r}" for r in range(len(c_regs))),
                    instruction=instruction,
                )
            )
    steps = [*loads, *updates]
    if fills:
        steps = [
            *fills.values(),
            _barrier("ready", fills),
            *steps,
            _barrier("release", (update.id for update in updates)),
        ]
    return cuda._unit(grid, threads, k // depth, [*zeros, *steps, *stores], args, names)
