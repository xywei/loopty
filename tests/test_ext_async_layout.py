"""Replay shared-memory pair permutations independently of CUDA generation."""

from dataclasses import replace

import pytest
from benchmarks.kernels.async_checks import check
from benchmarks.kernels.async_program import AsyncProgram


def plan(depth=8, swizzle=("A", "B")):
    return AsyncProgram(
        256, 128, depth * 5, depth, 3, depth + 4, 68, 2, swizzle=swizzle
    )


@pytest.mark.parametrize("depth", [8, 16])
@pytest.mark.parametrize("swizzle", [(), ("A",), ("B",), ("A", "B"), ("B", "A")])
def test_every_pair_once(depth, swizzle):
    p = plan(depth, swizzle)
    assert check(p)
    for operand, rows, cols in (("A", 128, depth), ("B", depth, 64)):
        for row in range(rows):
            mask = ((row & 2) << 1) if cols == 8 else ((row & 3) << 2)
            actual = [p.shared_col(operand, row, j) for j in range(cols)]
            expected = [j ^ mask if operand in swizzle else j for j in range(cols)]
            assert actual == expected
            assert sorted(actual) == list(range(cols))


@pytest.mark.parametrize(
    "bad", ["AB", ["A"], None, ("A", "A"), ("B", "A", "B"), ("C",), ("a",), (1,), ([],)]
)
def test_invalid_swizzle(bad):
    with pytest.raises(ValueError, match="swizzle"):
        check(replace(plan(), swizzle=bad))


@pytest.mark.parametrize(
    "bad",
    [
        lambda c: c ^ 1,
        lambda c: c if c % 2 == 0 else c + 2,
        lambda c: c + 8,
        lambda c: float(c),
        lambda c: bool(c),
    ],
)
def test_misaligned_or_split_pair(monkeypatch, bad):
    original = AsyncProgram.shared_col

    def altered(self, operand, row, col):
        result = original(self, operand, row, col)
        if operand == "A" and row == 126:
            return bad(result)
        return result

    monkeypatch.setattr(AsyncProgram, "shared_col", altered)
    with pytest.raises(ValueError, match="A shared layout breaks pair"):
        check(plan())


@pytest.mark.parametrize("depth,operand", [(8, "A"), (16, "A"), (8, "B")])
def test_wrong_but_bijective_mapping(monkeypatch, depth, operand):
    # Pair ownership alone cannot catch a different permutation.
    original = AsyncProgram.shared_col

    def altered(self, name, row, col):
        actual = original(self, name, row, col)
        return actual ^ 2 if name == operand and row == 6 else actual

    monkeypatch.setattr(AsyncProgram, "shared_col", altered)
    with pytest.raises(ValueError, match=f"{operand} shared layout disagrees"):
        check(plan(depth))
