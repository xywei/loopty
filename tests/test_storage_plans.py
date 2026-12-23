"""Scoped storage requests preserve contraction and refuse unsupported controls."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.schedule import IllegalCast
from loopty.schedule.storage import UnsupportedStoragePlan
from test_window import WINDOWS


def test_single_window_matches_contract_and_keeps_the_call_site():
    schedule = WINDOWS.fused
    plan = schedule.storage(WINDOWS.burgers.f)
    plan.stage(name="window", placement=lambda j: j % 3, registers=False)
    result = schedule.materialize(plan)
    expected = schedule.contract(WINDOWS.burgers.f, lambda j: j % 3, registers=False)
    assert result.key == expected.key
    assert result._steps_at[-1].startswith("test_storage_plans.py:")
    assert schedule.windows == {}
    assert plan.inspect()["lowering_limit"] is None


def test_illegal_window_leaves_source_and_plan_usable():
    schedule = WINDOWS.fused
    plan = schedule.storage(WINDOWS.burgers.f)
    plan.stage(name="short", placement=lambda j: j % 2)
    with pytest.raises(IllegalCast, match="stored in slot"):
        schedule.materialize(plan)
    assert schedule.windows == {}
    assert len(plan.stages) == 1
    assert schedule.contract(WINDOWS.burgers.f).windows["f"].extents == (3,)


def test_stage_routing_is_explicit_and_cross_plan_handles_are_rejected():
    schedule = WINDOWS.fused
    plan = schedule.storage(WINDOWS.burgers.f)
    use = WINDOWS.burgers.divergence
    tile = plan.stage(name="tile", uses=use, memory="local")
    fragment = plan.stage(name="fragment", source=tile, uses=use, memory="private")
    plan.serve(use, from_=fragment)
    assert plan.inspect()["routes"] == {repr(use): "fragment"}
    with pytest.raises(ValueError, match="different supplying stage"):
        plan.serve(use, from_=tile)
    other = schedule.storage(WINDOWS.burgers.f)
    with pytest.raises(ValueError, match="another plan"):
        other.stage(name="foreign", source=tile)
    assert other.stages == ()
    with pytest.raises(UnsupportedStoragePlan, match="exactly one"):
        schedule.materialize(plan)
    assert schedule.windows == {}


def test_stale_schedule_and_unsupported_memory_do_not_fall_back():
    schedule = WINDOWS.fused
    plan = schedule.storage(WINDOWS.burgers.f)
    plan.stage(name="window", memory="local")
    with pytest.raises(ValueError, match="different schedule snapshot"):
        schedule.retarget("opencl").materialize(plan)
    with pytest.raises(UnsupportedStoragePlan, match="explicit memory"):
        schedule.materialize(plan)


def test_owner_and_reuse_cannot_name_the_same_coordinate():
    plan = WINDOWS.fused.storage(WINDOWS.burgers.f)
    loop = WINDOWS.burgers.flux.j
    with pytest.raises(ValueError, match="both distinguish owners"):
        plan.stage(name="window", at=(loop,), per=(loop,), reuse_over=(loop,))
    assert plan.stages == ()


def test_routed_window_proves_every_read_has_its_selected_supplier():
    schedule = WINDOWS.fused
    plan = schedule.storage(WINDOWS.burgers.f)
    consumer = WINDOWS.burgers.divergence
    stage = plan.stage(
        name="flux_window", uses=consumer, placement=lambda j: j % 3, registers=False
    )
    with pytest.raises(UnsupportedStoragePlan, match="explicit route"):
        schedule.materialize(plan)
    plan.serve(consumer, from_=stage)
    assert plan.inspect()["lowering_limit"] is None
    assert (
        schedule.materialize(plan).kernel
        == schedule.contract(WINDOWS.burgers.f, lambda j: j % 3, registers=False).kernel
    )

    invalid = schedule.storage(WINDOWS.burgers.f)
    stage = invalid.stage(name="wrong")
    invalid.serve(WINDOWS.burgers.flux, from_=stage)
    with pytest.raises(UnsupportedStoragePlan, match="reads no f"):
        schedule.materialize(invalid)
    assert schedule.windows == {}


@kernel
def weighted(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    w: Arr[Fin[k], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Fin[k], Real],  # noqa: F821
):
    for i, t, j in y.dom:
        y[i, t, j] = (x[i, t] * x[i, t] + x[i, t]) * w[j]


@pytest.mark.parametrize("depth", (1, 2))
def test_scoped_part_replays_checked_steps_at_the_call_site(depth):
    s = Schedule(weighted, target="c")
    axes = (weighted.i, weighted.t)
    plan = s.storage(s.part(weighted.y, over=axes))
    plan.stage(name="T", at=axes[:depth], memory="private")
    assert plan.inspect()["lowering_limit"] is None
    windowed = s.materialize(plan)
    table = s.precompute(weighted.y, over=axes, name="T")
    fill = table.T.i if depth == 1 else table.T.t
    fused = table.fuse(fill, axes[depth - 1])
    direct = fused.contract(fused.T, memory="private")
    assert windowed.key == direct.key
    assert windowed.history == direct.history
    assert len(set(windowed._steps_at)) == 1
    assert windowed._steps_at[0].startswith("test_storage_plans.py:")
    decided = {f.kind for f in windowed.facts() if f.status is Status.DECIDED}
    assert {"rewrite", "definedness", "no-clobber"} <= decided
    assert windowed.windows["T"].private
    assert tuple(map(str, windowed.windows["T"].extents)) == (
        ("n",) if depth == 1 else ("1",)
    )
    run = windowed.compiled()
    for m, n, k in ((3, 5, 2), (1, 2, 4)):
        x = np.arange(m * n, dtype=float).reshape(m, n) - 2.0
        w = np.arange(k, dtype=float) + 1.0
        y = np.full((m, n, k), np.nan)
        run(x=x, w=w, y=y)
        np.testing.assert_array_equal(y, (x * x + x)[:, :, None] * w)
    assert not s.history and not s.windows


def test_scoped_part_checks_explicit_slots_and_preserves_snapshot():
    s = Schedule(weighted)
    part = s.part(weighted.y, over=(weighted.i, weighted.t))
    plan = s.storage(part)
    plan.stage(name="T", at=(weighted.i,), placement=lambda i, t: t % 2)
    with pytest.raises(IllegalCast, match="stored in slot"):
        s.materialize(plan)
    assert not s.precomputed and not s.history
    repaired = s.storage(part)
    repaired.stage(name="T", at=(weighted.i,), placement=lambda i, t: t)
    assert s.materialize(repaired).windows["T"].extents
    with pytest.raises(ValueError, match="different schedule snapshot"):
        s.split(weighted.j, 2).materialize(repaired)


@pytest.mark.parametrize(
    "options, reason",
    [
        (dict(at=(weighted.t,)), "part's over axes"),
        (dict(at=(weighted.i,), memory="local"), "scoped table"),
        (dict(at=(weighted.i,), per=(weighted.i,)), "owners"),
        (dict(at=(weighted.i,), reuse_over=(weighted.i,)), "reuse"),
        (dict(registers=True), "registers"),
    ],
)
def test_part_refuses_controls_it_cannot_honor(options, reason):
    s = Schedule(weighted)
    plan = s.storage(s.part(weighted.y, over=(weighted.i, weighted.t)))
    plan.stage(name="T", **options)
    assert reason in plan.inspect()["lowering_limit"]
    with pytest.raises(UnsupportedStoragePlan, match=reason):
        s.materialize(plan)
    assert not s.history


def test_scoped_part_requires_the_readers_prefix_too():
    s = Schedule(weighted)
    plan = s.storage(s.part(weighted.y, over=(weighted.t, weighted.i)))
    plan.stage(name="T", at=(weighted.t,))
    with pytest.raises(UnsupportedStoragePlan, match="loops writing weighted.y"):
        s.materialize(plan)
