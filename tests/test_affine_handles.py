"""Checked coordinate maps use source handles, including repeated writes."""

from __future__ import annotations

import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, IllegalCast, Schedule, kernel
from test_window import WINDOWS
from test_work_items import example


@kernel
def copy_twice(x: Arr[Fin[a0], Real], y: Arr[Fin[a0], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = x[i] + 1
        y[i] = y[i] + 2


def test_uniform_affine_handles_and_text_give_the_same_checked_diamond():
    k = example("wavefront_acoustic").acoustic
    original = Schedule(k)
    request = {k.loops.a: k.t + k.i, k.loops.b: k.t - k.i}
    by_handle = original.affine(request)
    by_text = original.affine("{[t,i] -> [a,b] : a=t+i and b=t-i}")
    assert by_handle.kernel == by_text.kernel
    assert by_handle._reindex.is_equal(by_text._reindex)
    assert by_handle.order == ("a", "b")
    assert all(f.term.lean_obligation() is not None for f in by_handle.facts())
    assert "acoustic.loops.a" in repr(by_handle)
    request.clear()
    assert by_handle.retarget("opencl").kernel == by_text.retarget("opencl").kernel


def test_per_statement_maps_use_the_writes_and_show_source_names():
    k = example("wavefront_acoustic").acoustic
    a, b = k.loops.a, k.loops.b
    before = Schedule(k)
    scoped = before.affine(
        {
            k.velocity: {a: k.t + k.i, b: k.t - k.i},
            k.pressure: {a: k.t + k.i, b: k.t - k.i + 1},
        }
    )
    textual = before.affine(
        "{ S0[t,i] -> [a,b]: a=t+i and b=t-i; S1[t,i] -> [a,b]: a=t+i and b=t-i+1 }"
    )
    assert scoped.kernel == textual.kernel
    assert scoped._reindex.is_equal(textual._reindex)
    assert all(f.term.lean_obligation() is not None for f in scoped.facts())
    for visible in (repr(scoped), *(f.statement for f in scoped.facts())):
        assert "S0[" not in visible and "S1[" not in visible


def test_per_call_fusion_accepts_scoped_input_loops():
    burgers = WINDOWS.burgers
    base = Schedule(burgers)
    x = burgers.loops.x
    moved = base.affine(
        {
            burgers.flux: {x: burgers.flux.j},
            burgers.divergence: {x: burgers.divergence.i + 1},
        }
    )
    written = base.affine("{ flux_S0[j] -> [x]: x=j; divergence_S0[i] -> [x]: x=i+1 }")
    assert moved.kernel == written.kernel
    assert "burgers.flux.j" in moved.key and "flux_S0" not in moved.key
    assert moved.retarget("opencl")._reindex.is_equal(written._reindex)


def test_multiple_writes_disambiguate_by_source_line_and_remain_owned():
    k = copy_twice
    i = k.i
    xy = {k.loops.x_coord: i}
    first, second = k.y.writes
    assert first.where != second.where
    with pytest.raises(
        ValueError, match=r"choose one of .*writes\[0\].*writes\[1\]"
    ) as exc:
        Schedule(k).affine({k.y: xy})
    assert first.where in str(exc.value) and second.where in str(exc.value)
    moved = Schedule(k).affine({first: xy, second: xy})
    assert moved.order == ("x_coord",)
    with pytest.raises(ValueError, match="given two maps"):
        burgers = WINDOWS.burgers
        Schedule(burgers).affine(
            {
                burgers.flux: {burgers.loops.a: burgers.flux.j},
                burgers.flux.f.writes[0]: {burgers.loops.a: burgers.flux.j},
            }
        )


def test_input_handle_is_resolved_at_the_current_step_and_a_size_is_distinct():
    k = copy_twice
    z = k.loops.z_coord
    original = Schedule(k)
    for shifted in (k.i + k.a0, k.a0 + k.i):
        moved = original.affine({z: shifted})
        reference = original.affine("[a0] -> {[i]->[z_coord]: z_coord=i+a0}")
        assert moved._reindex.is_equal(reference._reindex)
        assert all(f.term.lean_obligation() is not None for f in moved.facts())
    split = original.split(k.i, 2)
    with pytest.raises(ValueError, match="split"):
        split.affine({z: k.i + 1})
    assert "z_coord" in split.affine({z: k.i.outer + 1}).order
    with pytest.raises(ValueError, match="different kernels"):
        k.i + WINDOWS.burgers.flux.j
    with pytest.raises(ValueError, match="of another|belongs|handle of|schedule"):
        original.affine({z: WINDOWS.burgers.flux.j})


def test_floor_and_remainder_are_written_as_the_authors_independent_constraints():
    k = copy_twice
    original = Schedule(k)
    partitioned = original.affine({k.loops.block: k.i // 4, k.loops.lane: k.i % 4})
    text = original.affine("{[i] -> [block,lane]: i=4*block+lane and 0<=lane<4}")
    assert partitioned._reindex.is_equal(text._reindex)
    assert partitioned.facts()[0].term.lean_obligation() is not None
    with pytest.raises(ValueError, match="quasi-affine"):
        original.affine({k.loops.bad: k.i * k.a0})
    with pytest.raises(ValueError, match="quasi-affine"):
        original.affine({k.loops.bad: k.i // 0})
    with pytest.raises(TypeError, match="scoped loop"):
        original.affine({"coord": k.i})


def test_a_refused_handwritten_map_retains_the_source_dependence_witness():
    k = example("wavefront_acoustic").acoustic
    original = Schedule(k, sizes={"nt": 8, "nx": 8})
    maps = (
        {k.loops.backward: -k.t, k.loops.column: k.i},
        "{[t,i]->[backward,column]: backward=-t and column=i}",
    )
    refutations = []
    for request in maps:
        with pytest.raises(IllegalCast) as caught:
            original.affine(request)
        refutations.append(caught.value)
    scoped, text = refutations
    assert scoped.fact.kind == text.fact.kind == "monotone"
    assert scoped.witness == text.witness
    assert scoped.fact.term.lean_obligation().counterexample is not None


def test_image_tiles_keep_the_source_nest_and_replay_after_input_edits():
    k = example("wavefront_acoustic").acoustic
    p, q = k.loops.p, k.loops.q
    coordinates = {
        k.velocity: {p: k.t + k.i, q: k.t - k.i},
        k.pressure: {p: k.t + k.i, q: k.t - k.i + 1},
    }
    sizes = {p: 4, q: 3}
    source = Schedule(k)
    tiled = source.tile_image(coordinates, sizes, within=(k.t, k.i))
    expected = source.affine(
        "{ S0[t,i] -> [p,q,t2,i2] : "
        "p=floor((t+i)/4) and q=floor((t-i)/3) and t2=t and i2=i; "
        "S1[t,i] -> [p,q,t2,i2] : "
        "p=floor((t+i)/4) and q=floor((t-i+1)/3) and t2=t and i2=i }"
    )
    assert tiled.order == ("p", "q", "t", "i")
    assert tiled._reindex.is_equal(expected._reindex)
    assert [fact.status.value for fact in tiled.facts()] == ["decided", "decided"]
    coordinates[k.pressure].clear()
    sizes.clear()
    assert tiled.retarget("opencl")._reindex.is_equal(expected._reindex)


def test_image_tiles_require_matching_positive_sizes_and_a_distinct_inner_nest():
    k = copy_twice
    sched = Schedule(k)
    p, i = k.loops.p, k.i
    assert sched.tile_image({p: i}, {p: 2}, within=(i,)).order == ("p", "i")
    for factors in ({p: 0}, {p: 1.5}, {p: True}, {k.loops.q: 4}):
        with pytest.raises((TypeError, ValueError), match="positive|matching"):
            sched.tile_image({p: i}, factors, within=(i,))
    for inside in ((), (i, i)):
        with pytest.raises(ValueError, match="within"):
            sched.tile_image({p: i}, {p: 2}, within=inside)
    with pytest.raises(ValueError, match="share a name"):
        sched.tile_image({i: i}, {i: 2}, within=(i,))
    with pytest.raises(TypeError, match="coordinate needs an index"):
        sched.tile_image({p: True}, {p: 2}, within=(i,))
    wave = example("wavefront_acoustic").acoustic
    with pytest.raises(ValueError, match="nest order"):
        Schedule(wave).tile_image(
            {wave.loops.p: wave.t}, {wave.loops.p: 2}, within=(wave.i, wave.t)
        )
    with pytest.raises(IllegalCast) as refused:
        Schedule(wave).tile_image(
            {wave.loops.p: -wave.t}, {wave.loops.p: 2}, within=(wave.t, wave.i)
        )
    assert refused.value.fact.term.lean_obligation().counterexample is not None
