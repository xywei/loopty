"""Ownership and barriers in the hexahedron's released-Loopy schedule."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import loopy as lp
import pytest
from lanky.check import import_path
from loopy.kernel.data import GroupInameTag
from loopy.schedule import Barrier

from loopty.hexahedra_workgroup import InvalidWorkgroup
from loopty.isl_reading import declining


@pytest.fixture(scope="module")
def plan():
    demo = import_path(Path(__file__).resolve().parents[1] / "examples/hexahedra.py")
    return demo.local_rs(n=3, ne=2, nq=2)


def test_scheduled_local_cell_and_source_witnesses(plan):
    plan.verify()
    assert len(plan.witnesses) == len(set(plan.fact.rests_on)) == 2
    assert all(f.kind == "trace-faithful" for f in plan.witnesses)
    with declining():
        code = lp.generate_code_v2(plan.scheduled).device_code()
    assert "__local double tile[9]" in code
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") == 1
    assert plan.fact.provenance["local_bytes_per_group"] == 72
    assert plan.fact.provenance["global_intermediate_bytes"] == 864


@pytest.mark.parametrize("change", ["missing", "fence", "divergent", "owner", "cell"])
def test_bad_final_kernel_is_refused_before_fallback(plan, change):
    from pymbolic import var

    entry = plan.scheduled.default_entrypoint
    if change == "owner":
        inames = dict(entry.inames)
        inames["i"] = inames["i"].copy(tags=frozenset({GroupInameTag(0)}))
        entry = entry.copy(inames=inames)
    elif change == "cell":
        writes = [
            insn.copy(assignee=var("tile")[var("i"), var("j")])
            if "tile" in insn.assignee_var_names()
            else insn
            for insn in entry.instructions
        ]
        entry = entry.copy(instructions=writes)
    else:
        stream = list(entry.linearization)
        pos = next(i for i, event in enumerate(stream) if isinstance(event, Barrier))
        barrier = stream.pop(pos)
        if change == "fence":
            stream.insert(pos, replace(barrier, mem_kind="global"))
        elif change == "divergent":
            stream.insert(pos + 1, barrier)
        entry = entry.copy(linearization=tuple(stream))
    invalid = replace(plan, scheduled=plan.scheduled.with_kernel(entry))
    with pytest.raises(InvalidWorkgroup):
        invalid.fits(SimpleNamespace(max_work_group_size=0))


def test_resource_fallback_retains_two_source_passes(plan):
    device = SimpleNamespace(
        max_work_group_size=8, max_work_item_sizes=(8, 8, 8), local_mem_size=1024
    )
    assert not plan.fits(device)
    assert len(plan.sources) == 2


def test_reduction_body_and_result_bind_different_instances(plan):
    import islpy as isl

    edges = plan.fact.provenance["reduction_dependencies"]
    tile = edges["r-result-to-s-body"]
    reduce = edges["s-body-to-result"]
    assert tile["consumer"] == reduce["producer"] != reduce["consumer"]
    assert edges["r-body-to-result"]["consumer"] == tile["producer"]

    # Each lane reads row b from its producer lane while accumulating a
    # distinct result for j. The sum's b coordinate is absent from its store.
    product = isl.Map(tile["pairs"])
    result = isl.Map(reduce["pairs"])
    good = isl.Map("{ [1,0,0,2,1] -> [1,0,0,0,1,2] }")
    wrong_group = isl.Map("{ [1,0,0,2,1] -> [0,0,0,0,1,2] }")
    wrong_lane = isl.Map("{ [1,0,0,2,1] -> [1,0,0,0,1,1] }")
    assert good.is_subset(product)
    assert wrong_group.intersect(product).is_empty()
    assert wrong_lane.intersect(product).is_empty()
    assert isl.Map("{ [1,0,0,0,1,2] -> [1,0,0,0,1] }").is_subset(result)
    assert isl.Map("{ [1,0,0,0,1,2] -> [1,0,0,2,1] }").intersect(result).is_empty()


@pytest.mark.parametrize(
    "change", ["missing", "reversed", "writer", "pairs", "version"]
)
def test_replay_requires_every_reduction_endpoint(plan, change):
    from copy import deepcopy

    provenance = deepcopy(plan.fact.provenance)
    edges = provenance["reduction_dependencies"]
    tile = edges["r-result-to-s-body"]
    if change == "missing":
        del edges["s-body-to-result"]
    elif change == "reversed":
        tile["producer"], tile["consumer"] = tile["consumer"], tile["producer"]
    elif change == "writer":
        tile["consumer"] = edges["s-body-to-result"]["consumer"]
    elif change == "version":
        provenance["dependency_checker"] = "different checker"
    else:
        tile["pairs"] = "{ [q,e,k,j,i] -> [q,e,k,j,i,b] : false }"
    changed = replace(plan, fact=replace(plan.fact, provenance=provenance))
    with pytest.raises(
        InvalidWorkgroup, match="dependency endpoints or instance pairs"
    ):
        changed.verify()


@pytest.fixture(scope="module")
def rs_source():
    from loopty import Schedule

    demo = import_path(Path(__file__).resolve().parents[1] / "examples/hexahedra.py")
    return demo, Schedule(demo.rs_pair, target="opencl")


def stage_request(demo, schedule, *, route=True, owner=None):
    use = demo.rs_pair.along_s
    plan = schedule.storage(demo.rs_pair.v)
    groups = (use.q, use.e, use.k)
    plane = plan.stage(
        name="plane", memory="local", uses=use, at=groups, per=owner or groups
    )
    lanes = (*groups, use.j, use.i)
    fragment = plan.stage(
        name="lane_value",
        memory="private",
        source=plane,
        uses=use,
        at=(*lanes, use.b),
        per=lanes,
        reuse_over=(use.b,),
    )
    if route:
        plan.serve(use, from_=fragment)
    return plan


@pytest.fixture(scope="module")
def staged(rs_source):
    from loopty.hexahedra_workgroup import materialize_rs

    demo, schedule = rs_source
    return materialize_rs(
        schedule,
        stage_request(demo, schedule),
        demo.along_r,
        demo.along_s,
        n=3,
        ne=2,
        nq=2,
    )


def test_private_stage_schedule_and_native_output(staged, rs_source):
    import numpy as np

    cl = pytest.importorskip("pyopencl")

    from loopty import Arr

    demo, _ = rs_source
    try:
        context = cl.create_some_context(interactive=False)
    except cl.Error as exc:
        pytest.skip(f"OpenCL context unavailable: {exc}")
    queue = cl.CommandQueue(context)
    if not queue.device.double_fp_config:
        pytest.skip("OpenCL device lacks binary64")
    rng = np.random.default_rng(1)
    fields = rng.normal(size=(2, 2, 3, 3, 3))
    fr, fs = rng.normal(size=(2, 2, 3, 3))
    out = Arr.zeros(fields.shape, dtype=np.float64)
    demo.rs_pair(Arr.from_numpy(fr), Arr.from_numpy(fields), Arr.from_numpy(fs), out)
    staged.verify()
    with declining():
        event, (actual,) = staged.scheduled.executor(context)(
            queue, Fr=fr, w=fields, Fs=fs, vs=np.empty_like(fields), out_host=True
        )
    event.wait()
    np.testing.assert_array_equal(actual, np.asarray(out))
    edges = staged.fact.provenance["reduction_dependencies"]
    assert (
        edges["r-result-to-fragment"]["consumer"]
        == edges["fragment-to-s-body"]["producer"]
    )
    assert (
        edges["fragment-to-s-body"]["consumer"] == edges["s-body-to-result"]["producer"]
    )


def test_reject_stale_route_wrong_owner_and_overwritten_source(rs_source):
    from loopty import Arr, Schedule, program
    from loopty.hexahedra_workgroup import materialize_rs
    from loopty.storage import UnsupportedStoragePlan

    demo, s = rs_source

    def lower(sc, p):
        return materialize_rs(sc, p, demo.along_r, demo.along_s, n=3, ne=2, nq=2)

    with pytest.raises(UnsupportedStoragePlan, match="route the s consumer"):
        lower(s, stage_request(demo, s, route=False))
    with pytest.raises(UnsupportedStoragePlan, match="different owner"):
        lower(s, stage_request(demo, s, owner=(demo.rs_pair.along_s.q,)))
    with pytest.raises(ValueError, match="different schedule snapshot"):
        lower(Schedule(demo.rs_pair, target="opencl"), stage_request(demo, s))

    @program
    def overwritten(Fr, w, Fs, vs):
        v = Arr.zeros_like(w)
        demo.along_r(Fr, w, v)
        demo.along_r(Fr, w, v)
        demo.along_s(Fs, v, vs)

    changed = Schedule(overwritten, target="opencl")
    p = changed.storage(overwritten.v)
    tile = p.stage(name="plane", memory="local")
    fragment = p.stage(name="value", memory="private", source=tile)
    p.serve(overwritten.along_s, from_=fragment)
    with pytest.raises(UnsupportedStoragePlan, match="exactly the r and s calls"):
        lower(changed, p)


def test_detect_fragment_source_change_and_premature_overwrite(staged):
    from loopy.schedule import RunInstruction
    from pymbolic import var

    entry = staged.scheduled.default_entrypoint
    fill = "fill_private_fragment"
    changed = entry.copy(
        instructions=[
            s.copy(expression=var("tile")[var("j"), var("i")]) if s.id == fill else s
            for s in entry.instructions
        ]
    )
    with pytest.raises(InvalidWorkgroup, match="wrong source cell"):
        replace(staged, scheduled=staged.scheduled.with_kernel(changed)).verify()
    stream = list(entry.linearization)
    p = stream.index(RunInstruction(fill))
    stream[p], stream[p + 1] = stream[p + 1], stream[p]
    changed = entry.copy(linearization=tuple(stream))
    with pytest.raises(InvalidWorkgroup, match="fragment must be filled"):
        replace(staged, scheduled=staged.scheduled.with_kernel(changed)).verify()
