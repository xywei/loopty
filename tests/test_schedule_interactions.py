from dataclasses import replace

import pytest
from examples.reshape_layouts import transpose as k
from examples.stencil_skew import jacobi
from lanky.ledger import Fact, Ledger, Status

from loopty import IllegalCast, Schedule
from loopty.schedule.order import compare_order
from loopty.stdlib.observations import SupportIndex
from loopty.stdlib.transforms import (
    Changed,
    at,
    compare_transforms,
    compose,
    preserving,
)


def test_at_and_preserve_work_on_whole_recipes_or_each_step():
    base = Schedule(k)
    rows = at(k.i, lambda s, i: s.split(i, 4))
    columns = at(k.j, lambda s, j: s.split(j, 8))
    pair = compare_transforms(
        base, preserving(rows, order=compare_order), columns, order=compare_order
    )
    assert pair.commutes and pair.individually_valid
    assert pair.forward.result.history != pair.reverse.result.history
    assert pair.report.results["order"].equal
    swap = at(k.j, lambda s, j: s.interchange(j, k.i))
    undo = at(k.i, lambda s, i: s.interchange(i, k.j))
    with pytest.raises(Changed) as error:
        preserving(swap, order=compare_order)(base)
    assert error.value.report.results["order"].witness
    preserving(compose(swap, undo), order=compare_order)(base)
    opposite = compare_transforms(base, swap, undo, order=compare_order)
    assert not opposite.commutes and opposite.report.results["order"].witness


def test_interference_and_invalid_regions():
    base = Schedule(k)
    rows = at(k.i, lambda s, i: s.split(i, 4))
    failed = compare_transforms(base, rows, rows, order=compare_order)
    assert failed.individually_valid and not failed.commutes
    assert failed.report is None and failed.forward.failed_step == 2
    assert "replaced" in failed.forward.refusal
    with pytest.raises(ValueError, match="schedule is of"):
        at(jacobi.i, lambda s, i: s)(base)
    with pytest.raises(TypeError, match="handle"):
        at("i", lambda s, i: s)
    with pytest.raises(TypeError, match="must return"):
        compare_transforms(base, lambda s: None, rows, order=compare_order)
    with pytest.raises(ValueError, match="at least one"):
        compare_transforms(base, rows, rows)
    with pytest.raises(ValueError, match="at least one"):
        preserving(rows)


def test_rejected_schedule_keeps_its_witness():
    base = Schedule(jacobi, sizes={"nt": 16, "nx": 16})
    pair = compare_transforms(
        base,
        lambda s: s.tile(jacobi.t, jacobi.i, 8, 8),
        lambda s: s.skew(jacobi.i, by=jacobi.t),
        order=compare_order,
    )
    assert pair.forward.failed_step == 1
    assert isinstance(pair.forward.error, IllegalCast)
    assert pair.forward.error.witness
    assert pair.reverse.result is not None


def test_incremental_support_matches_fresh_ledger():
    a = Fact("a", "claim", "A", status=Status.PROVED, rests_on=("b",))
    b = replace(a, id="b", rests_on=("c",), provenance={})
    c = replace(
        a,
        id="c",
        rests_on=(),
        status=Status.ASSUMED,
        provenance={"runtime_check": True},
    )
    d = replace(a, id="d", rests_on=(), provenance={})
    initial = SupportIndex([a, b, d])
    refresh = initial.refresh([a, b, c, d])
    assert refresh.invalidated == {"a", "b"}
    assert refresh.reused == {"d"}
    assert refresh.support["d"] is initial.support["d"]
    a.provenance["passed_runtime_checks"] = ["c"]
    scoped = refresh.refresh([a, b, c, d])
    assert scoped.invalidated == {"a"}
    assert scoped.support["a"] == Ledger([a, b, c, d]).support("a")
    c.provenance["runtime_check"] = False
    updated = scoped.refresh([a, b, c, d])
    assert updated.invalidated == {"a", "b", "c"}
    assert updated.support["a"].effective == Status.ASSUMED
    for facts in (
        [a, b, d],
        [a, b, replace(c, rests_on=("a",)), d],
        [a, b, replace(c, status=Status.REFUTED), d],
    ):
        updated = updated.refresh(facts)
        ledger = Ledger(facts)
        assert updated.support == {f.id: ledger.support(f) for f in ledger}
        assert updated.reused == {"d"}


def test_prefix_support_is_reused():
    first = Schedule(k).split(k.i, 4)
    index = SupportIndex(first.facts())
    next_index = index.refresh(first.split(k.j, 8).facts())
    assert next_index.reused == set(index.support)
    assert not next_index.invalidated
    assert len(next_index.support) > len(index.support)


def test_unified_shrink_private_axes_hw_and_local_modes():
    """Unified shrink_private_axes handles both hw-constant and local-sliced axes."""
    import loopy as lp
    import numpy as np

    from loopty.schedule.private_axes import (
        _collapse_private_hw_axes,
        _shrink_private_local_axes,
        shrink_private_axes,
    )

    # 1. Work-item-constant hw axis collapses (8,) -> (1,)
    knl_hw = lp.make_kernel(
        "{[i, j]: 0 <= i < 8 and 0 <= j < 4}",
        """
        tmp[i, j] = a[i, j] + 1.0
        out[i, j] = tmp[i, j] * 2.0
        """,
        [
            lp.GlobalArg("a", np.float32, shape=(8, 4)),
            lp.GlobalArg("out", np.float32, shape=(8, 4)),
            lp.TemporaryVariable(
                "tmp",
                dtype=np.float32,
                shape=(8, 4),
                address_space=lp.AddressSpace.PRIVATE,
            ),
        ],
        lang_version=(2018, 2),
    )
    knl_hw = lp.tag_inames(knl_hw, {"i": "l.0"})
    shrunk_hw = shrink_private_axes(knl_hw)
    assert shrunk_hw.default_entrypoint.temporary_variables["tmp"].shape == (1, 4)
    compat_hw = _collapse_private_hw_axes(knl_hw)
    assert compat_hw.default_entrypoint.temporary_variables["tmp"].shape == (1, 4)

    # 2. Block-sliced local axis projects (2 * lid + r) -> (r,) shrinking 16 -> 2
    knl_loc = lp.make_kernel(
        "{[lid, r]: 0 <= lid < 8 and 0 <= r < 2}",
        """
        buf[2 * lid + r] = a[2 * lid + r]
        out[2 * lid + r] = buf[2 * lid + r] + 1.0
        """,
        [
            lp.GlobalArg("a", np.float32, shape=(16,)),
            lp.GlobalArg("out", np.float32, shape=(16,)),
            lp.TemporaryVariable(
                "buf",
                dtype=np.float32,
                shape=(16,),
                address_space=lp.AddressSpace.PRIVATE,
            ),
        ],
        lang_version=(2018, 2),
    )
    knl_loc = lp.tag_inames(knl_loc, {"lid": "l.0"})
    shrunk_loc = shrink_private_axes(knl_loc)
    assert shrunk_loc.default_entrypoint.temporary_variables["buf"].shape == (2,)
    compat_loc = _shrink_private_local_axes(knl_loc)
    assert compat_loc.default_entrypoint.temporary_variables["buf"].shape == (2,)
    with pytest.raises(ValueError, match="mode"):
        shrink_private_axes(knl_loc, mode="invalid")
