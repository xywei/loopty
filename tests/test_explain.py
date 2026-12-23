"""Concrete explanations must use recorded coordinates and serial storage order."""

import json
import re
from pathlib import Path

import pytest
from examples.fusion import burgers_rhs, fused
from examples.reshape_layouts import transpose
from examples.steps.step_6 import dense, panels, two_passes
from examples.typed_gemm import matmul

from loopty import Schedule
from loopty.schedule.explain import explain
from loopty.stdlib.coordinates import correspondence


@pytest.fixture(scope="module")
def tiled():
    base = Schedule(dense)
    return panels(base.rewrite(dense.Y, by=two_passes, keep=("V",)))


def test_every_prefix_matches_correspondence():
    k = transpose
    base = Schedule(k)
    split = base.split(k.i, 4)
    reordered = split.interchange(k.i.outer, k.j, k.i.inner)
    finish = reordered.simd(k.i.inner)
    sizes = dict(n=5, m=3)
    path = finish.explain(point={"j": 2, "i": 4}, sizes=sizes)
    assert [s.edit for s in path.steps] == ["original", *finish.history]
    for step, plan in zip(path.steps, (base, split, reordered, finish), strict=True):
        assert (
            tuple(step.coordinates.values())
            == correspondence(base, plan).image(4, 2, **sizes)[0]
        )
    assert list(path.steps[-1].coordinates) == ["i.outer", "j", "i.inner"]
    assert path.steps[-1].tags == {"i.inner": "lanes"}
    assert path.lifetime is None
    assert json.loads(json.dumps(path.to_dict())) == path.to_dict()
    copied = path.to_dict()
    copied["steps"][0]["coordinates"].clear()
    assert path.steps[0].coordinates == {"i": 4, "j": 2}


def test_concrete_window_neighbors(tiled):
    path = explain(tiled, of=tiled.V, point=dict(r=2, j=13), sizes=dict(m=4, n=24))
    assert path.steps[0].coordinates is None
    assert path.steps[1].coordinates == {"V.r": 2, "V.j": 13}
    assert path.steps[-1].coordinates == {"j.outer": 1, "V.r": 2, "V.j.inner": 5}
    assert any(kind == "no-clobber" for kind, _ in path.steps[-1].evidence)
    life = path.lifetime
    assert life.cell == [2, 13] and life.slot == [2, 5]
    assert life.previous == [2, 5] and life.next == [2, 21]
    assert life.readers == 4
    assert "i=0, j=13" in life.first_read and "i=3, j=13" in life.last_read
    assert "V[2, 5] → V[2, 13] → V[2, 21]" in str(path)


def test_no_reader_no_neighbor(tiled):
    life = tiled.explain(
        of=tiled.V, point=dict(r=1, j=5), sizes=dict(m=0, n=8)
    ).lifetime
    assert life.readers == 0
    assert life.previous is life.next is life.first_read is life.last_read is None


def test_follow_unchanged_writer_across_rewrite(tiled):
    path = tiled.explain(of=dense.Y, point=dict(i=3, j=13), sizes=dict(m=4, n=16))
    assert path.steps[0].coordinates == path.steps[1].coordinates == {"i": 3, "j": 13}
    assert path.steps[-1].coordinates == {"j.outer": 1, "i": 3, "j.inner": 5}
    assert path.lifetime is None


def test_shifted_fusion_and_ring_buffer():
    plan = fused.contract(burgers_rhs.f)
    for j in range(11):
        trace = plan.explain(of=burgers_rhs.f, point={"j": j}, sizes={"n": 11})
        life = trace.lifetime
        assert life.slot == [j % 3]
        assert life.previous == ([j - 3] if j >= 3 else None)
        assert life.next == ([j + 3] if j + 3 < 11 else None)
        users = [i for i in range(1, 10) if abs(i - j) == 1]
        assert len(users) == life.readers
        assert f"i={users[0]}" in life.first_read
        assert f"i={users[-1]}" in life.last_read


@pytest.mark.parametrize(
    ("point", "sizes", "problem"),
    [
        (dict(i=0, j=0), dict(m=4), "sizes"),
        (dict(i=0, j=0), dict(m=4, n=10), "domain"),
        (dict(i=4, j=0), dict(m=4, n=8), "domain"),
        (dict(i=0, j=-1), dict(m=4, n=8), "domain"),
        (dict(i=True, j=1), dict(m=4, n=8), "integer"),
        (dict(i=0, q=1), dict(m=4, n=8), "coordinates"),
    ],
)
def test_reject_invalid_points(tiled, point, sizes, problem):
    with pytest.raises(ValueError, match=problem):
        tiled.explain(of=dense.Y, point=point, sizes=sizes)


def test_select_explicitly(tiled):
    with pytest.raises(ValueError, match="select one"):
        tiled.explain(point=dict(i=0, j=1), sizes=dict(m=4, n=8))
    with pytest.raises(ValueError, match="serial"):
        tiled.simd(dense.i).explain(
            of=tiled.V, point=dict(r=2, j=3), sizes=dict(m=4, n=8)
        )


def test_reduction_size_is_optional_for_output():
    scope = Schedule(matmul)
    args = dict(point={"i": 0, "j": 0})
    bare = scope.explain(**args, sizes={"m": 2, "n": 3})
    full = scope.explain(**args, sizes={"m": 2, "n": 3, "k": 4})
    assert bare.steps == full.steps
    with pytest.raises(ValueError, match="sizes"):
        scope.explain(**args, sizes={"m": 2, "n": 3, "typo": 4})


def test_guide():
    text = Path("docs/explain.md").read_text()
    for src in re.findall(r"```python\n(.*?)```", text, re.S):
        exec(src, {})
