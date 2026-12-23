"""A selected read can acquire a private residence without changing its value."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.schedule import IllegalCast
from loopty.schedule.storage import UnsupportedStoragePlan


@kernel
def scale(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    w: Arr[Fin[k], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Fin[k], Real],  # noqa: F821
):
    for i, t, j in y.dom:
        y[i, t, j] = x[i, t] * w[j]


@pytest.mark.parametrize("depth", (1, 2))
def test_move_input_to_private_window(depth):
    s = Schedule(scale, target="c")
    axes = (scale.i, scale.t)
    read = s.part(scale.y.read(scale.x), over=axes)
    plan = s.storage(read)
    source = plan.stage(name="input", memory="global")
    plan.stage(name="cache", source=source, memory="private", at=axes[:depth])
    assert plan.inspect()["stages"][1]["source"] == "input"
    assert plan.inspect()["lowering_limit"] is None
    staged = s.materialize(plan)

    implicit = s.storage(read)
    implicit.stage(name="cache", memory="private", at=axes[:depth])
    assert staged.key == s.materialize(implicit).key
    assert len(staged.precomputed) == 1
    assert staged.precomputed[0].fill.aggregate.name == "x"
    assert staged.windows["cache"].private
    assert tuple(map(str, staged.windows["cache"].extents)) == (
        ("n",) if depth == 1 else ("1",)
    )
    decided = {f.kind for f in staged.facts() if f.status is Status.DECIDED}
    assert {"rewrite", "in-bounds", "definedness", "no-clobber"} <= decided
    run = staged.compiled()
    for m, n, k in ((3, 5, 2), (1, 2, 4)):
        x = np.arange(m * n, dtype=float).reshape(m, n) - 2.0
        w = np.arange(k, dtype=float) + 1.0
        y = np.full((m, n, k), np.nan)
        run(x=x, w=w, y=y)
        np.testing.assert_array_equal(y, x[:, :, None] * w)
    assert not s.history and not s.windows


@pytest.mark.parametrize(
    "source_options, destination_options, reason",
    [
        (dict(memory="local"), {}, "unscoped global"),
        (dict(memory="global", at=(scale.i,)), {}, "unscoped global"),
        (dict(memory="global", registers=False), {}, "unscoped global"),
        ({}, dict(memory="local"), "private destination"),
        ({}, dict(at=()), "private destination"),
        ({}, dict(source=None), "connect the destination"),
        ({}, dict(per=(scale.i,)), "owners"),
    ],
)
def test_unsupported_transfers_never_drop_controls(
    source_options, destination_options, reason
):
    s = Schedule(scale)
    read = s.part(scale.y.read(scale.x), over=(scale.i, scale.t))
    plan = s.storage(read)
    source = plan.stage(name="input", **({"memory": "global"} | source_options))
    options = dict(memory="private", at=(scale.i,), source=source)
    plan.stage(name="cache", **(options | destination_options))
    assert reason in plan.inspect()["lowering_limit"]
    with pytest.raises(UnsupportedStoragePlan, match=reason):
        s.materialize(plan)
    assert not s.history


def test_copy_checks_window_slots_and_snapshot():
    s = Schedule(scale)
    plan = s.storage(s.part(scale.y.read(scale.x), over=(scale.i, scale.t)))
    source = plan.stage(name="input", memory="global")
    plan.stage(
        name="cache",
        source=source,
        memory="private",
        at=(scale.i,),
        placement=lambda i, t: t % 2,
    )
    with pytest.raises(IllegalCast, match="stored in slot"):
        s.materialize(plan)
    with pytest.raises(ValueError, match="different schedule snapshot"):
        s.split(scale.j, 2).materialize(plan)
    assert not s.history


def test_copy_requires_bounds_for_whole_fill():
    from loopty.schedule.precompute import IllegalPrecompute

    @kernel
    def previous(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            if i > 0:
                y[i] = x[i - 1]

    s = Schedule(previous)
    with pytest.raises(IllegalPrecompute, match="bounds for the fill"):
        s.part(previous.y.read(previous.x), over=(previous.i,))
    assert not s.history


def test_one_copy_serves_repeated_cells_without_changing_automatic_selection():
    from test_storage_plans import weighted

    s = Schedule(weighted, target="c")
    axes = (weighted.i, weighted.t)
    automatic = s.part(weighted.y, over=axes)
    read = s.part(weighted.y.read(weighted.x), over=axes)

    def move(value):
        plan = s.storage(value)
        source = plan.stage(name="input", memory="global")
        plan.stage(name="cache", source=source, at=axes, memory="private")
        return s.materialize(plan)

    with pytest.raises(UnsupportedStoragePlan, match="selected input read"):
        move(automatic)
    copied = move(read)
    assert copied.precomputed[0].reads == 3
    assert copied.retarget("c").key == copied.key
    assert copied.precomputed[0].fill.aggregate.name == "x"
    assert "rewrite" in {f.kind for f in copied.facts() if f.status is Status.DECIDED}


def test_copy_tracks_the_read_map_and_leaves_other_readers_alone():
    @kernel
    def both(
        x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
        y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        z: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    ):
        for i, j in y.dom:
            y[i, j] = x[j, i]
        for a, b in z.dom:
            z[a, b] = x[a, b]

    s = Schedule(both, target="c")
    plan = s.storage(s.part(both.y.read(both.x), over=(both.i, both.j)))
    source = plan.stage(name="input", memory="global")
    plan.stage(name="cache", source=source, at=(both.i,), memory="private")
    staged = s.materialize(plan)
    statements = {stmt.assignee.array: stmt.expr for stmt in staged.term.stmts}
    assert statements["y"].aggregate.name == "cache"
    assert statements["z"].aggregate.name == "x"
    x = np.arange(15, dtype=float).reshape(3, 5)
    y = np.empty((5, 3))
    z = np.empty_like(x)
    staged.compiled()(x=x, y=y, z=z)
    np.testing.assert_array_equal(y, x.T)
    np.testing.assert_array_equal(z, x)
