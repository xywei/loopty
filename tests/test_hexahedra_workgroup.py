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
