"""Bijective grouped traversal of a rectangular output grid."""

from __future__ import annotations

from dataclasses import dataclass

import islpy as isl
from pymbolic import var
from pymbolic.mapper.c_code import CCodeMapper


class IndexMapper(CCodeMapper):
    """Emit nonnegative CUDA index arithmetic with explicit remainder grouping."""

    def map_remainder(self, expr, enclosing_prec):
        return "(" + super().map_remainder(expr, enclosing_prec) + ")"


@dataclass(frozen=True)
class BlockTraversal:
    """Visit columns within a band of block rows, then start the next band.

    The default visits blocks in row-major order. The last band can be
    shorter. Setting group_rows >= rows gives column-major order.
    """

    rows: int
    cols: int
    group_rows: int = 1

    def __post_init__(self):
        for name in ("rows", "cols", "group_rows"):
            n = getattr(self, name)
            if type(n) is not int or n <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.rows * self.cols >= 2**31:
            raise ValueError("flat CUDA grid exceeds 2**31 - 1 blocks")

    @property
    def _cut(self):
        """The first row of the short band or the end of the rectangle."""
        return self.rows - self.rows % min(self.group_rows, self.rows)

    def _coords(self, block, tail):
        # Use the same arithmetic on integers, isl expressions and CUDA
        # expression trees. All divisions are on nonnegative operands.
        if tail:
            local = block - self._cut * self.cols
            h = self.rows - self._cut
            return self._cut + local % h, local // h
        h = min(self.group_rows, self.rows)
        if h == 1:
            return block // self.cols, block % self.cols
        return (block // (h * self.cols)) * h + block % h, (block // h) % self.cols

    def coords(self, block: int) -> tuple[int, int]:
        """Return the block row and column for a flat block index."""
        if type(block) is not int or not 0 <= block < self.rows * self.cols:
            raise ValueError("block index outside the flat grid")
        return self._coords(block, block >= self._cut * self.cols)

    def _inverse(self, row, col, tail):
        h = self.rows - self._cut if tail else min(self.group_rows, self.rows)
        start = self._cut if tail else (row // h) * h
        return start * self.cols + col * h + (row - start)

    def inverse(self, row: int, col: int) -> int:
        """Return the flat index that owns (row, col)."""
        if (
            type(row) is not int
            or type(col) is not int
            or not (0 <= row < self.rows and 0 <= col < self.cols)
        ):
            raise ValueError("block coordinates outside the rectangular grid")
        return self._inverse(row, col, row >= self._cut)

    def cuda_coords(self) -> tuple[str, str]:
        """Render parenthesized integer expressions for blockIdx.x."""
        if min(self.rows, self.group_rows) == 1:
            return f"(blockIdx.x / {self.cols})", f"(blockIdx.x % {self.cols})"
        # The grid bound admits this cast and keeps tail subtraction signed.
        block = var("((int)blockIdx.x)")
        emit = IndexMapper()
        i, j = self._coords(block, False)
        if self._cut == self.rows:
            return f"({emit(i)})", f"({emit(j)})"
        ti, tj = self._coords(block, True)
        full = f"blockIdx.x < {self._cut * self.cols}"
        return (
            f"({full} ? {emit(i)} : {emit(ti)})",
            f"({full} ? {emit(j)} : {emit(tj)})",
        )

    def check(self) -> tuple[str, ...]:
        """Check both directions over integer sets without enumerating blocks."""

        def coordinate(domain, pos):
            local = isl.LocalSpace.from_space(domain.get_space())
            return isl.PwAff.var_on_domain(local, isl.dim_type.set, pos)

        for tail, lo, hi in ((False, 0, self._cut), (True, self._cut, self.rows)):
            if lo == hi:
                continue
            flat = isl.Set(f"{{[b]: {lo * self.cols}<=b<{hi * self.cols}}}")
            grid = isl.Set(f"{{[i,j]: {lo}<=i<{hi} and 0<=j<{self.cols}}}")
            i, j = self._coords(coordinate(flat, 0), tail)
            forward = i.as_map().flat_range_product(j.as_map()).intersect_domain(flat)
            inv = self._inverse(coordinate(grid, 0), coordinate(grid, 1), tail)
            inverse = inv.as_map().intersect_domain(grid)
            if not (
                forward.domain().is_equal(flat)
                and forward.range().is_equal(grid)
                and forward.is_bijective()
            ):
                raise ValueError(
                    "block traversal must cover the output grid bijectively"
                )
            if not forward.is_equal(inverse.reverse()):
                raise ValueError("block traversal and its inverse disagree")
        return ("each output block has one flat index and each index one block",)
