"""Warp register tiles built from a grid of FP64 m8n8k4 MMA fragments."""

from __future__ import annotations

import loopy as lp

from . import cuda


def launch(
    m: int, n: int, *, warps: int, tiles_m: int, tiles_n: int
) -> tuple[int, int]:
    """Return CUDA grid and block sizes for a rectangular tile per warp."""
    for name, size in (("tiles_m", tiles_m), ("tiles_n", tiles_n)):
        if type(size) is not int or size not in (1, 2, 4):
            raise ValueError(f"{name} must be 1, 2 or 4")
    return cuda._launch(m, n, warps, tiles_m, tiles_n)


def gemm(
    m: int,
    n: int,
    k: int,
    *,
    warps: int,
    tiles_m: int,
    tiles_n: int,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> lp.TranslationUnit:
    """Compute C = A @ B using multiple output fragments per warp on SM80+.

    Each step loads tiles_m A registers and tiles_n B registers per lane,
    issues tiles_m * tiles_n independent MMAs, and keeps two accumulators
    per fragment live across the entire K loop. Supply disjoint dense
    row-major arrays with the physical shapes specified by the transpose
    flags. This lowering needs full tiles and uses MMA rounding semantics.
    """
    grid, threads = launch(m, n, warps=warps, tiles_m=tiles_m, tiles_n=tiles_n)
    args = cuda._arrays(m, n, k, transpose_a, transpose_b)

    panels = n // (8 * warps * tiles_n)
    rows = [
        f"{8 * tiles_m}*(block//{panels}) + {8 * x} + (tid%32)//4"
        for x in range(tiles_m)
    ]
    cols = [
        f"{8 * tiles_n}*((block%{panels})*{warps} + tid//32) + {8 * y}"
        for y in range(tiles_n)
    ]
    inner = "4*step + tid%4"
    names, loads, zeros, updates, stores = [], [], [], [], []
    for x, row in enumerate(rows):
        ai = f"{inner}, {row}" if transpose_a else f"{row}, {inner}"
        loads.append(f"a_{x} = A[{ai}] {{id=load_a_{x}}}")
        names.append(f"a_{x}")
    for y, col in enumerate(cols):
        bj = f"{col} + (tid%32)//4"
        bi = f"{bj}, {inner}" if transpose_b else f"{inner}, {bj}"
        loads.append(f"b_{y} = B[{bi}] {{id=load_b_{y}}}")
        names.append(f"b_{y}")

    for x, row in enumerate(rows):
        for y, col in enumerate(cols):
            tag = f"{x}_{y}"
            for r in range(2):
                slot = f"{tag}_{r}"
                names.append(f"c_{slot}")
                zeros.append(f"c_{slot} = 0.0 {{id=zero_{slot},inames=block:tid}}")
                stores.append(
                    f"C[{row}, {col} + 2*(tid%4) + {r}] = c_{slot} "
                    f"{{id=store_{slot},dep=mma_{tag}}}"
                )
            updates.append(
                cuda._mma(
                    f"a_{x}",
                    f"b_{y}",
                    f"c_{tag}_0",
                    f"c_{tag}_1",
                    name=f"mma_{tag}",
                    init=(f"zero_{tag}_0", f"zero_{tag}_1"),
                )
            )
    return cuda._unit(
        grid, threads, k, [*zeros, *loads, *updates, *stores], args, names
    )
