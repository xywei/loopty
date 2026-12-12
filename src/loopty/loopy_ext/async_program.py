"""A bounded CUDA copy-group program shared by checking and code generation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AsyncProgram:
    """One 128×64 CTA with 128 threads issuing paired FP64 transfers.

    Iteration q commits even on the drain path. The consumer starts after
    stages - 1 iterations and releases its slot before the next iteration.
    Pitches are in elements. Each slot stores A and B in separate regions.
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
        return 8 * self.stages * (128 * self.pitch_a + self.depth * self.pitch_b)

    def _shape(self, operand):
        if operand == "A":
            return 128, self.depth
        if operand == "B":
            return self.depth, 64
        raise ValueError("expected A or B")

    def rounds(self, operand):
        rows, cols = self._shape(operand)
        return rows * cols // (2 * 128)

    def copy_coords(self, operand, t, r):
        """Map thread and round to the first element of a contiguous pair."""
        _, cols = self._shape(operand)
        pairs = cols // 2
        return (128 * r + t) // pairs, 2 * (t % pairs)

    def cuda_coords(self, operand):
        from pymbolic import var
        from pymbolic.mapper.c_code import CCodeMapper

        # For nonnegative thread indices and rounds C division equals floor.
        class IndexMapper(CCodeMapper):
            def map_remainder(self, expr, enclosing_prec):
                return "(" + super().map_remainder(expr, enclosing_prec) + ")"

        emit = IndexMapper()
        row, col = self.copy_coords(operand, var("t"), var("r"))
        return emit(row), emit(col)
