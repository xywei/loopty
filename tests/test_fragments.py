"""Check partition and operand maps without a GPU."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from examples.steps.step_02 import dense, gpu_layout, split_source, two_passes
from lanky.check import import_path
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.schedule import IllegalCast
from loopty.stdlib.fragments import fragment, split_sum


@kernel
def exact(x: Arr[Fin[9], Real.exact], y: Arr[Fin[1], Real.exact]):
    for i in y.dom:
        y[i] = reduce_sum(x[k] for k in x.dom)


def factored():
    return Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))


@pytest.mark.parametrize("order", ["blocked", "cyclic"])
@pytest.mark.parametrize("n", [1, 6, 13, 17])
def test_partial_chunks_and_empty_parts(n, order):
    s = factored()
    div = split_sum(
        s, of=dense.Y, sizes={"m": 4, "n": n}, parts=3, chunk=2, order=order
    )
    assert div.accesses.bijective
    assert div.schedule.reassociated == {"Y"}
    assert not s.reassociated
    pairs = [(k, p) for p in range(div.parts) for k in div.terms(p)]
    assert sorted(k for k, p in pairs) == list(range(n))
    for k, p in pairs:
        assert p == div.owner(k)
        if order == "cyclic":
            assert p == (k // 2) % 3
        else:
            assert p == (k // 2) // div.rounds
    assert div.evaluate(lambda k: k**2) == sum(k**2 for k in range(n))
    with pytest.raises(ValueError, match="one partial"):
        div.combine([0, 1])
    with pytest.raises(ValueError, match="outside"):
        div.owner(n)


def test_refuse_unrelated_exact_and_unspecialized_domains():
    with pytest.raises(IllegalCast, match="exact"):
        split_sum(Schedule(exact), of=exact.y, sizes={}, parts=2)
    with pytest.raises(ValueError, match="single-axis"):
        split_sum(Schedule(dense), of=dense.Y, sizes={"n": 12, "m": 8}, parts=2)
    plan = factored().assume(dense.n % 8 == 0)
    with pytest.raises(ValueError, match="nonempty"):
        split_sum(plan, of=dense.Y, sizes={"n": 12, "m": 8}, parts=2)
    with pytest.raises(ValueError, match="integer sizes"):
        split_sum(plan, of=dense.Y, sizes={"n": 8}, parts=2)
    with pytest.raises(ValueError, match="positive"):
        split_sum(plan, of=dense.Y, sizes={"n": 8, "m": 8}, parts=True)


def test_fragment_requires_exact_coverage():
    with pytest.raises(ValueError, match="one .* owner"):
        fragment((4,), lanes=2, slots=2, at=lambda lane, r: (lane,))
    with pytest.raises(ValueError, match="outside"):
        fragment((4,), lanes=2, slots=2, at=lambda lane, r: (2 * lane + r + 1,))
    with pytest.raises(ValueError, match="integer expression"):
        fragment((4,), lanes=2, slots=2, at=lambda lane, r: (0.0,))


def test_vector_repeated_over_two_dimensions():
    vec = fragment((8,), lanes=4, slots=2, at=lambda lane, r: (4 * r + lane,))
    assert vec.at(3, 1) == (7,)
    assert vec.owners(7) == ((3, 1),)
    with pytest.raises(ValueError, match="outside"):
        vec.at(4, 1)
    with pytest.raises(ValueError, match="distinct"):
        vec.repeat((2, 3), axes=(0, 0))
    tile = vec.repeat((2, 3), axes=(0, None)).repeat((2,), axes=(0,))
    assert tile.shape == (32,)
    assert tile.reuse == 3
    assert tile.owners(31) == tuple((3, 1, 1, t, 1) for t in range(3))
    assert tile.at(3, 1, 1, 2, 1) == (31,)


@pytest.mark.parametrize("h, n", [(1, 128), (2, 256)])
@pytest.mark.parametrize("order", ["blocked", "cyclic"])
def test_step02_reproduces_tensor_fragment_addresses(h, n, order):
    a, b, left, right, out = gpu_layout(factored(), n, h=h, order=order)
    assert a.extent == b.extent == n
    assert b.schedule.reassociated == {"Y", "V"}
    assert (left.reuse, right.reuse, out.reuse) == (2, h, 1)
    assert out.accesses.bijective
    assert left.shape == (16 * h, 8)
    assert right.shape == (16, 8)
    assert out.shape == (16 * h, 16)
    for lane in range(32):
        g, q = divmod(lane, 4)
        for x in range(h):
            for y in range(2):
                for r in range(4):
                    assert left.at(lane, r, x, y) == (
                        16 * x + g + 8 * (r % 2),
                        q + 4 * (r // 2),
                    )
                    assert out.at(lane, r, x, y) == (
                        16 * x + g + 8 * (r // 2),
                        8 * y + 2 * q + r % 2,
                    )
                for r in range(2):
                    assert right.at(lane, r, x, y) == (8 * y + g, q + 4 * r)
    source = split_source(n, b, left, right, out)
    assert f"#define PART_STRIDE {n // 8 if order == 'blocked' else 8}\n" in source
    assert f"#define STEP {8 if order == 'blocked' else 64}\n" in source
    assert "LEFT(i,k,lane,r,x,0)" in source and "RIGHT(j,k,lane,r,0,y)" in source
    assert "OUT(i,j,lane,r,x,y)" in source


def test_guide(tmp_path):
    page = (Path(__file__).parents[1] / "docs/fragments.md").read_text()
    snippets = re.findall(r"^```python\n(.*?)^```$", page, flags=re.M | re.S)
    assert snippets
    script = tmp_path / "guide.py"
    script.write_text("\n".join(snippets))
    import_path(str(script))
