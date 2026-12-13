"""Grouped grid enumeration, CUDA arithmetic, and symbolic inverse checks."""

import subprocess
from dataclasses import FrozenInstanceError

import pytest
from benchmarks.kernels.traversal import BlockTraversal


@pytest.mark.parametrize(
    "rows,cols,group",
    [
        (1, 1, 1),
        (8, 3, 1),
        (6, 4, 2),
        (5, 7, 2),
        (11, 3, 4),
        (9, 1, 3),
        (5, 8, 5),
        (4, 5, 20),
    ],
)
def test_row_bands(rows, cols, group):
    order = BlockTraversal(rows, cols, group)
    assert order.check()
    expected = [
        (row, col)
        for start in range(0, rows, group)
        for col in range(cols)
        for row in range(start, min(rows, start + group))
    ]
    assert [order.coords(b) for b in range(rows * cols)] == expected
    assert [order.inverse(i, j) for i, j in expected] == list(range(rows * cols))


def test_large_grid():
    count = 2**31 - 1
    for order in [
        BlockTraversal(count, 1, 157829),
        BlockTraversal(1, count),
        BlockTraversal(45678, 46340, 324),
    ]:
        assert order.check()
        for b in (0, order.rows * order.cols - 1):
            assert order.inverse(*order.coords(b)) == b


def test_emitted_unsigned_coordinates(tmp_path):
    # Compile the exact integer expressions, including multiplication by
    # the CTA footprint and the short-band branch, on a host compiler.
    code = ["struct { unsigned x; } blockIdx;", "int main(void) {"]
    for group in [1, 2, 4, 6, 12]:
        order = BlockTraversal(11, 3, group)
        row, col = order.cuda_coords()
        for b in range(order.rows * order.cols):
            i, j = order.coords(b)
            code.extend(
                [
                    f"blockIdx.x = {b};",
                    f"if (128 * {row} != {128 * i} || "
                    f"64 * {col} != {64 * j}) return 1;",
                ]
            )
    code.append("return 0; }")
    binary = tmp_path / "blocks"
    subprocess.run(
        ["gcc", "-std=c99", "-x", "c", "-o", str(binary), "-"],
        input="\n".join(code),
        text=True,
        check=True,
    )
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize(
    "shape",
    [(False, 2, 1), (1, 0, 1), (3, 3, 0), (4, 4, -2), (3, 4, 2.5), (2**16, 2**15, 1)],
)
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        BlockTraversal(*shape)


def test_bounds_and_immutable_defaults():
    order = BlockTraversal(2, 3)
    assert order.group_rows == 1
    with pytest.raises(FrozenInstanceError):
        order.rows = 1
    for bad in [-1, 6, True, 0.5]:
        with pytest.raises(ValueError):
            order.coords(bad)
    for bad in [(2, 0), (0, 3), (-1, 1), (1, -1), (0, True), (1.0, 0)]:
        with pytest.raises(ValueError):
            order.inverse(*bad)


@pytest.mark.parametrize("tail_only", [False, True])
def test_checker_catches_wrong_coordinate(monkeypatch, tail_only):
    original = BlockTraversal._coords

    def shifted(self, block, tail):
        i, j = original(self, block, tail)
        if tail == tail_only:
            j = (j + 1) % self.cols
        return i, j

    monkeypatch.setattr(BlockTraversal, "_coords", shifted)
    with pytest.raises(ValueError, match="inverse"):
        BlockTraversal(11, 3, 4).check()


def test_checker_rejects_incomplete_image(monkeypatch):
    original = BlockTraversal._coords

    def skip_column(self, block, tail):
        i, j = original(self, block, tail)
        return i, j % 2

    monkeypatch.setattr(BlockTraversal, "_coords", skip_column)
    with pytest.raises(ValueError, match="bijectively"):
        BlockTraversal(11, 3, 4).check()
