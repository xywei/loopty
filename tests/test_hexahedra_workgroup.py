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
