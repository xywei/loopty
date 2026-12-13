"""A bounded CUDA copy-group program shared by checking and code generation."""

from __future__ import annotations

from dataclasses import dataclass

from .epilogue import Epilogue


@dataclass(frozen=True)
class AsyncProgram:
    """A four-warp grid with 128 threads issuing paired FP64 transfers.

    Iteration q commits even on the drain path. The consumer starts after
    stages - 1 iterations and releases its slot before the next iteration.
    Pitches are in elements. Each slot stores A and B in separate regions.
    Each warp computes a tiles_m by tiles_n grid of 16×8 output fragments.
    """

    m: int
    n: int
    k: int
    depth: int
    stages: int
    pitch_a: int
    pitch_b: int
    wait_groups: int
    slot_offset: int = 1
    actions: tuple[str, ...] = (
        "copy_a",
        "copy_b",
        "commit",
        "wait",
        "ready",
        "compute",
        "release",
    )

    swizzle: tuple[str, ...] = ()

    group_rows: int = 1
    epilogue: Epilogue = Epilogue()
    tiles_m: int = 4
    tiles_n: int = 4
    warp_rows: int = 2
    unroll: int = 1

    @property
    def warp_cols(self) -> int:
        return 4 // self.warp_rows

    @property
    def warp_m(self) -> int:
        return 16 * self.tiles_m

    @property
    def warp_n(self) -> int:
        return 8 * self.tiles_n

    @property
    def block_m(self) -> int:
        return self.warp_rows * self.warp_m

    @property
    def block_n(self) -> int:
        return self.warp_cols * self.warp_n

    @property
    def traversal(self):
        from .traversal import BlockTraversal

        return BlockTraversal(
            self.m // self.block_m, self.n // self.block_n, self.group_rows
        )

    def _xor_bits(self, operand):
        # Four FP64 columns per lane group. An eight-wide A row has
        # only one spare column bit, so select it with row bit one.
        _, width = self._shape(operand)
        return (2, 1) if width == 8 else (3, 2)

    def shared_col(self, operand, row, col):
        """Physical column used by both the transfer and fragment loads."""
        if operand not in self.swizzle:
            return col
        mask, shift = self._xor_bits(operand)
        return col ^ ((row & mask) << shift)

    def cuda_col(self, operand: str, row: str, col: str) -> str:
        if operand not in self.swizzle:
            return col
        mask, shift = self._xor_bits(operand)
        return f"(({col}) ^ ((({row}) & {mask}) << {shift}))"

    @property
    def shared_bytes(self) -> int:
        return (
            8 * self.stages * (self.block_m * self.pitch_a + self.depth * self.pitch_b)
        )

    def _shape(self, operand):
        if operand == "A":
            return self.block_m, self.depth
        if operand == "B":
            return self.depth, self.block_n
        raise ValueError("expected A or B")

    def copy_threads(self, operand):
        """Two warps copy the 64 pairs in the narrowest B panel."""
        rows, cols = self._shape(operand)
        return min(128, rows * cols // 2)

    def rounds(self, operand):
        rows, cols = self._shape(operand)
        return rows * cols // (2 * self.copy_threads(operand))

    def copy_coords(self, operand, t, r):
        """Map thread and round to the first element of a contiguous pair."""
        _, cols = self._shape(operand)
        pairs = cols // 2
        return (self.copy_threads(operand) * r + t) // pairs, 2 * (t % pairs)

    def cuda_coords(self, operand):
        from pymbolic import var

        from .traversal import IndexMapper

        emit = IndexMapper()
        row, col = self.copy_coords(operand, var("t"), var("r"))
        return emit(row), emit(col)
