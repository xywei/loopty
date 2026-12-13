"""Check the cooperative FP64 copy plan before CUDA emission.

One commit per thread and iteration, including empty groups in the drain.
The CTA barriers publish the completed copies and protect slot reuse. These
are per-thread FIFO guarantees, independent of TMA phases and arrival counts.
The checker assumes disjoint dense buffers with 16-byte aligned A and B, an
aligned shared pool, and uniform execution of commit, wait and barriers.
Checks exclude inline PTX, machine code, arithmetic and forward progress.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .epilogue import Epilogue

if TYPE_CHECKING:
    from .async_program import AsyncProgram


def _copies(program: AsyncProgram, operand: str, rows: int, cols: int, pitch: int):
    """A 128-thread CTA transfers pairs of consecutive doubles."""
    if pitch < cols or pitch % 2:
        raise ValueError(f"{operand} pitch must be even and at least {cols}")
    threads = program.copy_threads(operand)
    if type(threads) is not int or threads != min(128, rows * cols // 2):
        raise ValueError(f"{operand} transfer thread count disagrees with panel size")
    rounds = program.rounds(operand)
    if type(rounds) is not int or threads * rounds * 2 != rows * cols:
        raise ValueError(f"{operand} copy count does not cover one panel")
    # Both row bases are aligned because the global leading dimension, K
    # offset and shared pitch are even. The shared pitch also keeps rows
    # disjoint. An even start in range therefore owns exactly one pair.
    # Independent table of the shared column permutations. The narrow
    # A panel stays in eight columns by exchanging the two four-wide halves.
    masks = (0, 0, 0, 0)
    if operand in program.swizzle:
        masks = (0, 0, 4, 4) if cols == 8 else (0, 4, 8, 12)
    written = set()
    for r in range(rounds):
        for thread in range(threads):
            row, col = program.copy_coords(operand, thread, r)
            if (
                type(row) is not int
                or type(col) is not int
                or not 0 <= row < rows
                or not 0 <= col < cols - 1
                or col % 2
            ):
                raise ValueError(
                    f"{operand} copy by thread {thread} in round {r} needs "
                    f"an aligned in-bounds pair, got ({row}, {col})"
                )
            # cp.async copies 16 contiguous bytes. Both scalar fragment
            # reads must map to the same pair, in order, without touching
            # padding. Unique destinations plus the count give full coverage.
            first = program.shared_col(operand, row, col)
            second = program.shared_col(operand, row, col + 1)
            if (
                type(first) is not int
                or type(second) is not int
                or first % 2
                or second != first + 1
                or not 0 <= first < second < cols
            ):
                raise ValueError(
                    f"{operand} shared layout breaks pair at ({row}, {col})"
                )
            if first != col ^ masks[row % 4]:
                raise ValueError(
                    f"{operand} shared layout disagrees with swizzle at ({row}, {col})"
                )
            address = row * pitch + first
            if address in written:
                raise ValueError(f"duplicate {operand} copy at ({row}, {col})")
            written.add(address)


def _protocol(program: AsyncProgram):
    actions = program.actions
    if (
        not isinstance(actions, tuple)
        or actions[:2] not in (("copy_a", "copy_b"), ("copy_b", "copy_a"))
        or actions[2:4] != ("commit", "wait")
    ):
        raise ValueError("both panel copies must precede one commit and wait")
    if actions[4:] != ("ready", "compute", "release"):
        raise ValueError("CTA barriers must surround compute after the wait")

    stages = program.stages
    steps = program.k // program.depth
    # For every consumed tile t, q = t + stages - 1. Even when q >= steps
    # each thread commits group q (empty). A wait guarantees completion up
    # through q - wait_groups. Subtract t to obtain the same bound for all
    # tiles, including a one-tile K loop and its drain.
    if not 0 <= program.wait_groups < stages:
        raise ValueError(f"wait_groups must be between 0 and {stages - 1}")
    offset = program.slot_offset
    if offset < 0 or steps + stages - 2 + offset >= 2**31:
        raise ValueError("read slot offset exceeds safe signed indexing")
    # Check each occurring residue once. All slot expressions repeat every
    # stages iterations and the consume-to-next-fill distance is always one
    # iteration. Every warp finishes the release barrier for t before any
    # thread can overwrite its slot in iteration t + stages.
    for tile in range(min(steps, stages)):
        q = tile + stages - 1
        if (q + offset) % stages != tile % stages:
            raise ValueError(f"wrong read slot for tile {tile} at iteration {q}")


def _geometry(p: AsyncProgram) -> tuple[str, ...]:
    for name in ("tiles_m", "tiles_n"):
        count = getattr(p, name)
        if type(count) is not int or count not in (2, 4):
            raise ValueError(f"{name} must be 2 or 4")
    # The 16×8 outputs of each m16n8k8 fragment partition a warp tile.
    # Check the row count before querying the derived warp column count.
    if type(p.warp_rows) is not int or p.warp_rows not in (1, 2, 4):
        raise ValueError("warp_rows must be 1, 2 or 4")
    if type(p.warp_cols) is not int or p.warp_cols * p.warp_rows != 4:
        raise ValueError("warp grid must partition four warps")
    if (p.warp_m, p.warp_n) != (16 * p.tiles_m, 8 * p.tiles_n):
        raise ValueError("warp dimensions disagree with the fragment grid")
    if (p.block_m, p.block_n) != (p.warp_rows * p.warp_m, p.warp_cols * p.warp_n):
        raise ValueError("block dimensions disagree with the warp grid")
    if min(p.m, p.n, p.k) <= 0 or p.m % p.block_m or p.n % p.block_n or p.k % p.depth:
        raise ValueError(
            f"need positive full tiles of {p.block_m} rows, {p.block_n} columns "
            f"and K depth {p.depth}"
        )
    # All panels are full, so the final possible global addresses are the
    # last elements of the row-major arrays. Check before code generation.
    if max(p.m * p.k, p.k * p.n, p.m * p.n) >= 2**31:
        raise ValueError("each matrix must fit in signed 32-bit indexing")
    traversal = p.traversal
    if (traversal.rows, traversal.cols) != (p.m // p.block_m, p.n // p.block_n):
        raise ValueError("block traversal does not cover the matrix")
    return traversal.check()


def check(program: AsyncProgram) -> tuple[str, ...]:
    """Validate one dense four-warp CTA with 1–3 cooperative copy slots."""
    p = program
    if any(
        type(x) is not int
        for x in (
            p.m,
            p.n,
            p.k,
            p.depth,
            p.stages,
            p.pitch_a,
            p.pitch_b,
            p.wait_groups,
            p.slot_offset,
        )
    ):
        raise ValueError("panel dimensions and protocol parameters must be integers")
    if p.depth not in (8, 16) or p.stages not in (1, 2, 3):
        raise ValueError("depth must be 8 or 16 and stages must be 1, 2 or 3")

    if (
        type(p.swizzle) is not tuple
        or any(type(x) is not str or x not in ("A", "B") for x in p.swizzle)
        or len(set(p.swizzle)) != len(p.swizzle)
    ):
        raise ValueError("swizzle must be a tuple of distinct names from A and B")

    if type(p.epilogue) is not Epilogue:
        raise ValueError("expected Epilogue(...)")
    if type(p.unroll) is not int or not 1 <= p.unroll <= 8:
        raise ValueError("panel unroll must be an integer from 1 to 8")
    traversal_checks = _geometry(p)
    _protocol(p)
    _copies(p, "A", p.block_m, p.depth, p.pitch_a)
    _copies(p, "B", p.depth, p.block_n, p.pitch_b)
    required = p.stages * (p.block_m * p.pitch_a + p.depth * p.pitch_b) * 8
    if p.shared_bytes != required or required > 96 * 1024:
        raise ValueError("shared allocation must match all panels and fit in 96 KiB")
    return (
        *traversal_checks,
        "one aligned 16-byte copy per A and B panel pair",
        "shared column layouts permute complete pairs without touching padding",
        "per-thread group waits cover every tile including the drain",
        "CTA barriers publish both panels and protect slot reuse",
    )
