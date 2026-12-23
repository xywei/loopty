"""Alias checks for independent copies of one finite execution plan."""

from dataclasses import replace

import islpy as isl
import pytest
from examples.execution.exchange import direct, scratchpad

from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Group
from loopty.stdlib.physical import View
from loopty.stdlib.symbolic_groups import check_repeated

pair = Group("pair", ("a", "b"))
groups = isl.Set("[n] -> { [g] : 0 <= g < n }")


def views():
    return {
        f"{pool}/{member}": (View(pool, lane), isl.Map("{ [g] -> [2g] }"))
        for pool in ("x", "slot", "y")
        for lane, member in enumerate(pair.members)
    }


@pytest.mark.parametrize("instruction", [scratchpad, direct])
def test_parametric_pair_exchange(instruction):
    plan = instruction(pair)
    layout = views()
    # All instances may read the same inputs.
    layout["x/a"] = layout["x/b"] = (View("input"), isl.Map("{ [g] -> [0] }"))
    assert check_repeated(pair, plan, groups, bindings=layout).ok
    # Tuple names are not allocation identities.
    layout["slot/b"] = View("slot", 2), isl.Map("{ [g] -> other[2g] }")
    result = check_repeated(pair, plan, groups, bindings=layout)
    assert not result.ok
    (a,), (b,) = result.witness
    assert 0 <= b < a < result.parameters["n"]
    assert 2 * a == 2 * b + 2
    assert "slot/a and slot/b" in result.detail


def test_new_alias_between_two_names_within_one_instance():
    layout = views()
    layout["x/a"] = layout["y/b"]
    result = check_repeated(pair, direct(pair), groups, bindings=layout)
    assert not result.ok
    assert result.witness[0] == result.witness[1]


def test_two_banks_and_partial_tile_overlap():
    fill = ExecutionPlan((Event("fill", "a", writes=("tile",)),))
    bank = isl.Map("{ [g] -> [i] : 8*(g % 2) <= i < 8*(g % 2)+8 }")
    layout = {"tile": (View("sram"), bank)}
    two = isl.Set("[n] -> { [g] : 0 <= g < n <= 2 }")
    assert check_repeated(pair, fill, two, bindings=layout).ok
    result = check_repeated(pair, fill, groups, bindings=layout)
    assert not result.ok
    (g,), (h,) = result.witness
    assert g != h and g % 2 == h % 2 and result.parameters["n"] >= 3
    layout["tile"] = View("sram"), isl.Map("{ [g] -> [i] : 7g <= i < 7g+8 }")
    assert not check_repeated(pair, fill, two, bindings=layout).ok


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("{ [g] -> [g] : g > 0 }", "every group"),
        ("{ [g] -> [g-1] }", "nonnegative"),
        ("{ [g] -> [i] : i >= 0 }", "bounded"),
        ("{ [g] -> [g,0] }", "one element"),
        ("{ [g,h] -> [g] }", "group coordinates"),
        ("[m] -> { [g] -> [m] }", "parameters"),
    ],
)
def test_refuse_invalid_offsets(bad, reason):
    layout = views()
    layout["slot/a"] = View("slot"), isl.Map(bad)
    with pytest.raises(ValueError, match=reason):
        check_repeated(pair, direct(pair), groups, bindings=layout)


def test_finite_requirements_still_apply():
    plan = direct(pair)
    with pytest.raises(ValueError, match="outside"):
        check_repeated(pair.subgroup("one", ("a",)), plan, groups, bindings=views())
    with pytest.raises(ValueError, match="unordered"):
        check_repeated(pair, replace(plan, syncs=()), groups, bindings=views())
    with pytest.raises(ValueError, match="exactly"):
        check_repeated(pair, plan, groups, bindings={})
    with pytest.raises(ValueError, match="bounded"):
        check_repeated(pair, plan, isl.Set("{[g]}"), bindings=views())


def test_pipeline_reuse_needs_the_right_bank_and_complete_chain():
    fill = ExecutionPlan((Event("fill", "a", writes=("tile",)),))
    tile = {"tile": (View("sram"), isl.Map("{ [g] -> [g%2] }"))}

    def run(edges, domain=groups):
        return check_repeated(
            pair, fill, domain, bindings=tile, handoffs={"sram": isl.Map(edges)}
        )

    assert run("{ [g] -> [g+2] }").ok
    assert not run("{ [g] -> [g+4] }").ok
    # Never infer a path through an absent intermediate group.
    assert not run("{ [g] -> [g+1] }", isl.Set("{ [g] : g = 0 or g = 2 }")).ok
    assert not run("{ [g] -> [g+2] : g != 2 }").ok
    for edge in ("{ [g] -> [g-1] }", "{ [g] -> [g] }"):
        with pytest.raises(ValueError, match="advance"):
            run(edge)
    with pytest.raises(ValueError, match="parameters"):
        run("[m] -> { [g] -> [g+m] }")
    with pytest.raises(ValueError, match="coordinates"):
        run("{ [g] -> [g,1] }")


def test_handoffs_are_allocation_scoped_and_do_not_hide_local_aliases():
    plan = direct(pair)
    layout = views()
    layout["slot/a"] = (View("sram"), isl.Map("{ [g] -> [0] }"))
    layout["y/a"] = (View("out"), isl.Map("{ [g] -> [0] }"))
    order = {"sram": isl.Map("{ [g] -> [g+1] }")}

    def verify():
        return check_repeated(pair, plan, groups, bindings=layout, handoffs=order)

    assert not verify().ok
    order["out"] = order["sram"]
    assert verify().ok
    layout["slot/b"] = layout["slot/a"]
    assert not verify().ok
    order["typo"] = order["sram"]
    with pytest.raises(ValueError, match="unknown allocation"):
        verify()
