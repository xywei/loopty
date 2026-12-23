"""Transformations as casts: what is accepted, what is rejected, and why.

The stencil is the case worth reading. Tiling ``(t, i)`` is rejected with a
concrete pair of instances, the same pair a person would find by hand; skewing
the space axis by the time axis and then tiling is accepted, and the tiled code
computes what the untiled code computes. Everything else here is the surrounding
contract: bijectivity is a real question for a reindexing, tagging a loop that
carries a dependence is not allowed, and reassociating an exact accumulation is
not allowed either.
"""

from __future__ import annotations

import dataclasses
import functools
import sys

import islpy as isl
import numpy as np
import pytest
from lanky.prelude import Nat, Real

import hand_terms as ht
from lines import where
from loopty import Arr, Fin, kernel, reduce_sum
from loopty.backends.executor import emit_code
from loopty.backends.lower import reductions_of
from loopty.ir.handles import scope
from loopty.schedule import IllegalCast, Schedule, parallel_tag
from loopty.verify.isl_reading import declining
from loopty.verify.named import NAMEDISL, as_isl_set, domains_of

#: The handles of the hand-built terms (tests/hand_terms.py).
JACOBI = scope(ht.jacobi_term())
SPMV = scope(ht.spmv_term())
SPMV_EXACT = scope(ht.spmv_term(exactness="exact"))
SPMV_REASSOC = scope(ht.spmv_term(exactness="reassoc"))
TRANSPOSE = scope(ht.transpose_term())
TWO_REDUCTIONS = scope(ht.two_reductions_term())

pytest.importorskip("loopy")


def run(schedule, **arguments):
    """Run a schedule on the C target, or skip if the toolchain is unusable."""
    from loopty.backends.executor import LoopyExecutor

    try:
        return LoopyExecutor().run(schedule, **arguments)
    except Exception as exc:  # pragma: no cover - depends on the local toolchain
        if "compil" in str(exc).lower() or isinstance(exc, OSError):
            pytest.skip(f"the C toolchain path is unusable here: {exc}")
        raise


# {{{ the stencil


def test_tiling_the_stencil_is_rejected_with_a_witness() -> None:
    schedule = Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16})
    with pytest.raises(IllegalCast) as caught:
        schedule.tile(JACOBI.t, JACOBI.i, 8, 8)

    message = str(caught.value)
    # a term written by hand has no source text: its instances are by id
    assert message.startswith("tile(jacobi.t, jacobi.i, 8, 8) illegal: S0[")
    assert "writes u[" in message
    assert ", read by S0[" in message
    # The sizes the witness was read off at are part of the message: the pair
    # isl picks depends on them, and on whether the hint could be honoured.
    assert message.splitlines()[0].endswith(
        "scheduled earlier (at nt=16, nx=16, as hinted)"
    )

    # The witness is a pair of real instances of the term, not a set difference.
    (source_id, source), (sink_id, sink), params = caught.value.witness
    assert source_id == sink_id == "S0"
    assert sink["t"] == source["t"] + 1
    assert abs(sink["i"] - source["i"]) == 1
    assert params["nt"] > 0

    # The refuted fact is on the exception, since no schedule was built.
    assert caught.value.fact.status.value == "refuted"
    assert caught.value.fact.kind == "monotone"


def test_skewing_first_makes_the_tiling_legal_and_it_still_computes() -> None:
    schedule = Schedule(ht.jacobi_term(), sizes={"nt": 6, "nx": 6})
    skewed = schedule.skew(JACOBI.i, by=JACOBI.t)
    tiled = skewed.tile(JACOBI.t, JACOBI.i, 8, 8)

    assert tiled.history == (
        "skew(jacobi.i, by=jacobi.t)",
        "tile(jacobi.t, jacobi.i, 8, 8)",
    )
    assert tiled.order == ("t_outer", "i_outer", "t_inner", "i_inner")
    assert [fact.status.value for fact in tiled.facts()] == ["decided"] * 4

    u = np.zeros((6, 6))
    u[0] = np.arange(6.0)
    out = run(tiled, u=u.copy())
    assert np.allclose(out["u"], ht.jacobi_reference(u))


def test_tiling_two_loops_named_in_the_other_order_is_a_tiling_too() -> None:
    # The second loop named first puts its tiles outside. Both splits used to
    # be written against the positions the coordinates had before either of
    # them, and the second one read the first one's position: the tiling came
    # out "not single-valued" and was refused although it is a bijection.
    tiled = (
        Schedule(ht.jacobi_term(), sizes={"nt": 8, "nx": 8})
        .skew(JACOBI.i, by=JACOBI.t)
        .tile(JACOBI.i, JACOBI.t, 4, 4)
    )
    assert tiled.order == ("i_outer", "t_outer", "i_inner", "t_inner")
    assert [fact.status.value for fact in tiled.facts()] == ["decided"] * 4
    for nt, nx in [(3, 3), (7, 9), (13, 4), (16, 16)]:
        u = np.zeros((nt, nx))
        u[0] = np.random.default_rng(nt * nx).standard_normal(nx)
        out = run(tiled, u=u.copy())
        assert np.array_equal(out["u"], ht.jacobi_reference(u)), (nt, nx)

    transposed = Schedule(ht.transpose_term()).tile(TRANSPOSE.j, TRANSPOSE.i, 2, 2)
    assert transposed.order == ("j_outer", "i_outer", "j_inner", "i_inner")
    a = np.arange(15, dtype=np.float64).reshape(3, 5)
    out = run(transposed, a=a, b=np.zeros((5, 3)))
    assert np.array_equal(out["b"], a.T)


def test_a_rejected_step_leaves_the_schedule_it_came_from_intact() -> None:
    schedule = Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16})
    with pytest.raises(IllegalCast):
        schedule.tile(JACOBI.t, JACOBI.i, 8, 8)
    assert schedule.history == ()
    assert schedule.order == ("t", "i")


def test_running_a_loop_that_carries_a_dependence_in_parallel_is_rejected() -> None:
    schedule = Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16})
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(JACOBI.t, "g.0")
    assert "illegal" in str(caught.value)
    assert caught.value.fact.kind == "monotone"


def test_a_parallel_tag_is_what_makes_an_iname_unordered() -> None:
    assert parallel_tag("g.0")
    assert parallel_tag("l.1")
    assert parallel_tag("ilp")
    assert parallel_tag("vec")
    assert not parallel_tag("unr")


def carried_across_statements(
    y: Arr[Fin[9], Real],
    z: Arr[Fin[8], Real],
):
    """``S0`` of iteration ``i + 1`` reads what ``S1`` of iteration ``i`` wrote."""
    for i in z.dom:
        z[i] = y[i]
        y[i + 1] = z[i] + 1.0


def test_a_vectorized_loop_that_carries_a_dependence_is_rejected() -> None:
    # loopy runs a vec loop around each instruction separately, as it runs an
    # ilp loop, so S0 runs for every i before S1 runs for any. vec kept its
    # place in the order, the cast was decided, and the compiled y and z
    # disagreed with the body's (#57).
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(
        carried_across_statements, evaluate_annotations(carried_across_statements)
    )
    for tag in ("vec", "ilp"):
        with pytest.raises(IllegalCast) as caught:
            Schedule(term).tag(scope(term).i, tag)
        message = str(caught.value)
        writes = where(carried_across_statements, "y[i + 1] = z[i] + 1.0")
        reads = where(carried_across_statements, "z[i] = y[i]")
        assert message.startswith(
            f"tag(carried_across_statements.i, '{tag}') illegal: y[i + 1] = "
            f"z[i] + 1.0 ({writes}) at i="
        )
        assert f"read by z[i] = y[i] ({reads}) at i=" in message
    unrolled = Schedule(term).tag(scope(term).i, "unr")
    y = np.zeros(9)
    out = run(unrolled, y=y, z=np.zeros(8))
    assert np.array_equal(out["y"], np.arange(9.0))


def gated_by_the_next(
    flag: Arr[Fin[n + 1], Nat],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``S0`` writes ``flag[i]``; ``S1`` is guarded on ``flag[i + 1]``.

    The only reference to ``flag`` in ``S1`` is in its guard, so the whole
    dependence between the two statements rests on the guard being collected as
    a read.
    """
    for i in y.dom:
        flag[i] = 1
        if flag[i + 1] != 0:
            y[i] = 2.0


def test_a_parallel_tag_that_would_reorder_a_guard_read_is_rejected() -> None:
    # ``S1[i]`` reads the cell ``S0[i + 1]`` overwrites, which the sequential
    # loop runs in that order and a parallel loop does not. The access lives
    # only in ``stmt.guard``, so before the collectors were unified the schedule
    # checker saw no dependence here at all and accepted the tag.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(gated_by_the_next, evaluate_annotations(gated_by_the_next))
    schedule = Schedule(term)
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(scope(term).i, "g.0")
    message = str(caught.value)
    assert "reads flag[" in message
    assert caught.value.fact.kind == "monotone"
    assert caught.value.fact.status.value == "refuted"


def row_sums_then_next_offset(
    ends: Arr[Fin[n], Nat],  # noqa: F821
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    off: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``S0`` sums row ``r`` through ``off[r]``; ``S1`` then stores ``off[r + 1]``.

    ``S1[r]`` writes the offset ``S0[r + 1]`` indexes through, and the loop runs
    them in that order. ``S0`` never names ``off``: its only reference to it is
    the flat index lowering gives ``val[r, j]``, so the whole dependence rests on
    the collector listing the layout's reads.
    """
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])
        off[r + 1] = ends[r]


def test_a_parallel_tag_that_would_read_through_stale_offsets_is_rejected() -> None:
    # Run in parallel, row ``r + 1`` is summed before ``off[r + 1]``, where it
    # starts, is stored. The schedule checker used to see no dependence between
    # the two statements and accepted the tag.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(
        row_sums_then_next_offset, evaluate_annotations(row_sums_then_next_offset)
    )
    schedule = Schedule(term, sizes={"n": 4})
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(scope(term).r, "l.0")
    message = str(caught.value)
    stores = where(row_sums_then_next_offset, "off[r + 1] = ends[r]")
    sums = where(row_sums_then_next_offset, "y[r] = reduce_sum(")
    assert message.startswith(
        f"tag(row_sums_then_next_offset.r, 'l.0') illegal: off[r + 1] = ends[r] "
        f"({stores}) at r="
    )
    assert "writes off[" in message
    assert (
        f"read by y[r] = reduce_sum(val[r, j] for j in val.dom[r]) ({sums}) at r="
    ) in message
    (source_id, source), (sink_id, sink), params = caught.value.witness
    assert (source_id, sink_id) == ("S1", "S0")
    assert sink["r"] == source["r"] + 1
    assert params["n"] == 4
    assert caught.value.fact.kind == "monotone"
    assert caught.value.fact.status.value == "refuted"


def row_sums_then_next_count(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``S0`` sums row ``r``, ``cnt[r]`` long; ``S1`` then clears ``cnt[r + 1]``.

    ``S1[r]`` writes the length of the row ``S0[r + 1]`` sums. ``S0`` never
    names ``cnt``: its only reference to it is the bound of its reduction,
    which lowering reads once per row, so the whole dependence rests on the
    collector listing that read.
    """
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])
        if r + 1 < y.dom.size:
            cnt[r + 1] = 0


def counts_rewritten_ahead(
    cnt: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The kernel of the issue: counts of ``n + 1`` cells, the write unguarded."""
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])
        cnt[r + 1] = 0


@pytest.mark.parametrize("fn", [row_sums_then_next_count, counts_rewritten_ahead])
def test_a_parallel_tag_that_would_read_a_stale_row_length_is_rejected(fn) -> None:
    # Run in parallel, row ``r + 1`` may be summed before its length is
    # cleared. The schedule checker used to see no dependence between the two
    # statements and accepted the tag.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(fn, evaluate_annotations(fn))
    schedule = Schedule(term, sizes={"n": 4})
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(scope(term).r, "l.0")
    message = str(caught.value)
    clears = where(fn, "cnt[r + 1] = 0")
    sums = where(fn, "y[r] = reduce_sum(")
    assert message.startswith(
        f"tag({fn.__name__}.r, 'l.0') illegal: cnt[r + 1] = 0 ({clears}) at r="
    )
    assert "writes cnt[" in message
    assert (
        f"read by y[r] = reduce_sum(val[r, j] for j in val.dom[r]) ({sums}) at r="
    ) in message
    (source_id, source), (sink_id, sink), _params = caught.value.witness
    assert (source_id, sink_id) == ("S1", "S0")
    assert sink["r"] == source["r"] + 1
    assert caught.value.fact.kind == "monotone"
    assert caught.value.fact.status.value == "refuted"


def sums_at_i_then_next_count(
    x: Arr[Fin[m], Real],  # noqa: F821
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Each ``i`` sums entry ``i`` of row ``r``; the next row's length cleared."""
    for r in y.dom:
        for i in x.dom:
            y[r] = y[r] + x[i] * reduce_sum(val[r, t] for t in val.dom[r] if t == i)
        if r + 1 < y.dom.size:
            cnt[r + 1] = 0


def test_a_tag_that_would_read_a_sums_bound_before_it_is_written_is_rejected() -> None:
    # The sum reads the length of row ``r``, and ``S1[r - 1]`` clears it. Its
    # clause ``t == i`` leaves no constraint of its own bound in its domain,
    # ``t = i, i < nl_cnt_r``, and no loop of the statement is bounded by
    # it, so the read was in no footprint, and the tag was accepted, its
    # ``monotone`` fact decided (#111). The bound is read over the sum's
    # domain before the clause narrowed it.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(
        sums_at_i_then_next_count, evaluate_annotations(sums_at_i_then_next_count)
    )
    schedule = Schedule(term, sizes={"n": 4, "m": 3})
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(scope(term).r, "l.0")
    message = str(caught.value)
    # a long statement keeps what it writes and shortens the calls it makes
    clears = where(sums_at_i_then_next_count, "cnt[r + 1] = 0")
    sums = where(sums_at_i_then_next_count, "y[r] = y[r] + x[i]")
    assert message.startswith(
        f"tag(sums_at_i_then_next_count.r, 'l.0') illegal: cnt[r + 1] = 0 "
        f"({clears}) at r="
    )
    assert "writes cnt[" in message
    assert (
        f"read by y[r] = y[r] + x[i] * reduce_sum(...) ({sums}) at r="
    ) in message
    (source_id, source), (sink_id, sink), _params = caught.value.witness
    assert (source_id, sink_id) == ("S1", "S0")
    assert sink["r"] == source["r"] + 1
    assert caught.value.fact.kind == "monotone"


def offsets_stored_then_row_sums(
    s: Arr[Fin[n], Nat],  # noqa: F821
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    off: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``S0`` stores where row ``r`` starts; ``S1`` then sums that row.

    The lowered code reads ``off[r]``, the start, and takes the row's length
    from ``cnt[r]``; it never reads ``off[r + 1]``.
    """
    for r in y.dom:
        off[r] = s[r]
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])


def test_a_row_that_stores_its_own_start_first_can_still_run_in_parallel() -> None:
    # Each row reads only the offset it stored itself. The collector used to
    # list ``off[r + 1]`` too, a read the lowered code does not make, and the
    # tag was refused with "S1[r=2] reads off[3] overwritten by S0[r=3]".
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(
        offsets_stored_then_row_sums,
        evaluate_annotations(offsets_stored_then_row_sums),
    )
    tagged = Schedule(term, sizes={"n": 4}).tag(scope(term).r, "l.0")
    casts = [fact for fact in tagged.facts() if fact.kind != "buildable"]
    assert [fact.status.value for fact in casts] == ["decided"] * 2
    # Legal, and not for the C target, which has no hardware axes (#47).
    assert "the C target has none" in tagged.buildable[1]


def scan_then_row_sums(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    off: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The scan of the counts, then row sums through the offsets it stored."""
    off[0] = 0
    for r in cnt.dom:
        off[r + 1] = off[r] + cnt[r]
    for i in y.dom:
        y[i] = reduce_sum(val[i, j] for j in val.dom[i])


def test_the_rows_read_after_the_scan_are_ordered_and_not_on_one_work_item() -> None:
    # The offsets reads add dependences from the scan to the rows, and every
    # one of them runs from the first loop to the second: none is carried by
    # the row loop, so the order lets the rows run in any order. On a local
    # axis that is not enough. The scan has no loop on the rows' axis, so it
    # runs on every work item of it, and the offsets every row reads are
    # written by all of them, with nothing ordering one work item's writes
    # before another's reads (#63). The scan's own loop carries its
    # recurrence and is refused by the order, as it always was.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(scan_then_row_sums, evaluate_annotations(scan_then_row_sums))
    schedule = Schedule(term, sizes={"n": 6})
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(scope(term).i, "l.0")
    message = str(caught.value)
    assert "writes off[" in message and "on another work item" in message
    assert "in no loop on l.0, so on every work item of it" in message
    assert "scheduled earlier" not in message
    with pytest.raises(
        IllegalCast,
        match=r"writes off\[.*, read by the same statement at r=.*scheduled earlier",
    ):
        schedule.tag(scope(term).r, "l.0")


# }}}


# {{{ reindexings that are not bijections


def test_a_reindexing_that_collapses_instances_is_rejected() -> None:
    # loopty ships no transformation that collapses an index space, which is
    # exactly why the checker has to be asked: ``affine`` takes any map, and
    # the bijection is decided about the map, not about who wrote it.
    schedule = Schedule(ht.jacobi_term())
    with pytest.raises(IllegalCast) as caught:
        schedule.affine("{ [t, i] -> [t2, i2] : t2 = t and i2 = 0 }")
    assert "not a bijection" in str(caught.value)
    assert "not injective" in str(caught.value)
    assert caught.value.fact.kind == "bijective"
    assert caught.value.fact.status.value == "refuted"


def test_a_reindexing_that_misses_instances_is_rejected() -> None:
    # One for one on the instances it reaches, and none at all for the rest:
    # the map would drop every step after the third from the program, which a
    # bijectivity check on the map's own domain cannot see.
    schedule = Schedule(ht.jacobi_term(), sizes={"nt": 8, "nx": 8})
    with pytest.raises(IllegalCast) as caught:
        schedule.affine("{ [t, i] -> [t2, i2] : t2 = t and i2 = i and t <= 2 }")
    assert "not total" in str(caught.value)
    fact = caught.value.fact
    assert (fact.kind, fact.status.value) == ("bijective", "refuted")
    # The witness is an instance of the statement the map does not reach.
    statement, t, _i = fact.provenance["witness"]
    assert statement == 0 and t > 2


# }}}


# {{{ splitting, tagging and reassociating


def test_split_then_tag_is_accepted_when_nothing_depends_on_the_order() -> None:
    schedule = Schedule(ht.transpose_term())
    split = schedule.split(TRANSPOSE.i, 4)
    assert split.order == ("i_outer", "i_inner", "j")
    assert split.nest == ("transpose.i.outer", "transpose.i.inner", "transpose.j")
    tagged = split.tag(TRANSPOSE.i.outer, "g.0")
    assert tagged.tags == {"i_outer": "g.0"}
    casts = [fact for fact in tagged.facts() if fact.kind != "buildable"]
    assert [fact.status.value for fact in casts] == ["decided"] * 4
    # The casts are about meaning; the target is another question, and on C,
    # which has no hardware axes, the answer is no (#47).
    (buildable,) = [fact for fact in tagged.facts() if fact.kind == "buildable"]
    assert buildable.status.value == "refuted"
    assert "the C target has none" in buildable.provenance["reason"]

    a = np.arange(8, dtype=np.float64).reshape(2, 4)
    b = np.zeros((4, 2))
    out = run(split, a=a, b=b)
    assert np.array_equal(out["b"], a.T)


def test_interchange_is_checked_even_though_it_renames_nothing() -> None:
    schedule = Schedule(ht.transpose_term()).interchange(TRANSPOSE.j, TRANSPOSE.i)
    assert schedule.order == ("j", "i")
    kinds = [fact.kind for fact in schedule.facts()]
    assert kinds == ["bijective", "monotone"]


def test_realizing_a_reduction_as_a_tree_marks_it_reassociated() -> None:
    schedule = Schedule(ht.spmv_term(exactness="reassoc")).realize(
        SPMV_REASSOC.y, tree=True
    )
    assert schedule.reassociated == frozenset({"y"})
    exactness = [fact for fact in schedule.facts() if fact.kind == "exactness"]
    assert len(exactness) == 1
    assert exactness[0].status.value == "decided"


def test_realize_moves_no_instance_and_records_no_cast_of_its_own() -> None:
    # A reduction tree changes how the sum is added up, not which instance
    # runs when, so its one fact is the reassociation, as atomic's is; a
    # step after it is a cast as before (#203).
    schedule = Schedule(ht.spmv_term(exactness="reassoc"))
    tree = schedule.realize(SPMV_REASSOC.y, tree=True)
    assert [fact.statement for fact in tree.facts()] == [
        "the accumulation into spmv.y is reassociated by "
        "realize(spmv.y, tree=True), so its result is compared at 'reassoc'"
    ]
    assert list(schedule.realize(SPMV_REASSOC.y, tree=False).facts()) == []
    split = tree.split(SPMV_REASSOC.j, 2)
    assert [fact.kind for fact in split.facts()] == [
        "exactness",
        "bijective",
        "monotone",
    ]


def test_a_tree_over_an_exact_accumulation_is_rejected() -> None:
    schedule = Schedule(ht.spmv_term(exactness="exact"))
    with pytest.raises(IllegalCast) as caught:
        schedule.realize(SPMV_EXACT.y, tree=True)
    assert "exact" in str(caught.value)
    assert caught.value.fact.kind == "exactness"


def test_a_reduction_iname_splits_without_touching_the_instances() -> None:
    schedule = Schedule(ht.spmv_term(exactness="reassoc"))
    split = schedule.split(SPMV_REASSOC.j, 2)
    # The statement instances are the rows, before and after.
    assert split.order == ("r",)
    tagged = split.tag(SPMV_REASSOC.j.inner, "l.0")
    assert tagged.reassociated == frozenset({"y"})


def test_tagging_a_piece_of_an_exact_reduction_in_parallel_is_rejected() -> None:
    schedule = Schedule(ht.spmv_term(exactness="exact")).split(SPMV_EXACT.j, 2)
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(SPMV_EXACT.j.inner, "l.0")
    assert "reassociates an exact reduction" in str(caught.value)


def test_vectorizing_a_piece_of_an_exact_reduction_is_rejected() -> None:
    # vec runs no order, as ilp runs none (#57), so a vec tag on the loop of a
    # reduction asks the accumulation's permission to be reassociated, as an
    # ilp tag does. loopy cannot build this one in any case (a vec loop in a
    # ragged fiber, and a reduction over a vec loop); the cast is asked first.
    exact = Schedule(ht.spmv_term(exactness="exact")).split(SPMV_EXACT.j, 2)
    for tag in ("vec", "ilp"):
        with pytest.raises(IllegalCast) as caught:
            exact.tag(SPMV_EXACT.j.inner, tag)
        assert "reassociates an exact reduction" in str(caught.value)
    loose = Schedule(ht.spmv_term(exactness="reassoc")).split(SPMV_REASSOC.j, 2)
    tagged = loose.tag(SPMV_REASSOC.j.inner, "vec")
    assert tagged.reassociated == frozenset({"y"})
    assert not tagged.buildable[0]


@kernel
def potential(
    z: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
    w: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    """Each target's sum over every source: a layer potential, in one line."""
    for t in out.dom:
        out[t] = reduce_sum(w[s] * (z[t] - y[s]) * (z[t] - y[s]) for s in y.dom)


@kernel
def running(x: Arr[Fin[m], Real], out: Arr[Fin[n], Real]):  # noqa: F821
    """Each cell the one before it plus a sum: a dependence along ``t``."""
    for t in out.dom:
        if t > 0:
            out[t] = out[t - 1] + reduce_sum(x[s] for s in x.dom)


@kernel
def total(x: Arr[Fin[m], Real], out: Arr[Fin[1], Real]):  # noqa: F821
    """The sum of every cell."""
    out[0] = reduce_sum(x[s] for s in x.dom)


def potential_inputs(targets: int = 9, sources: int = 11) -> dict:
    rng = np.random.default_rng(targets + sources)
    return {
        "z": rng.random(targets),
        "y": rng.random(sources),
        "w": rng.random(sources),
        "out": np.zeros(targets),
    }


def test_a_split_sum_adds_its_terms_in_order() -> None:
    # loopy chose the order of a split sum's two loops, and ran the inner one
    # outside: x[0], x[2], x[1] for three terms split by 2. That is another
    # sum in floating point, 2**53 against 2**53 + 2 here, where the native
    # run adds 1 + 1 first. The priority now runs them outer first.
    schedule = Schedule(total, target="c").split(total.s, 2)
    code = emit_code(schedule)
    assert code.index("for (int64_t s_outer") < code.index("for (int64_t s_inner")
    x = np.array([1.0, 1.0, 2.0**53])
    out = run(schedule, x=x, out=np.zeros(1))["out"]
    native = Arr.zeros(1)
    total(Arr.from_numpy(x), native)
    assert native.numpy()[0] == 2.0**53 + 2
    assert out[0] == native.numpy()[0]


def test_a_sum_runs_outside_a_loop_of_its_statement_when_prioritized() -> None:
    # sumpy's CPU tile of a layer potential: 256 sources at a time, for each
    # of 16 targets. On C the target loop is ilp, so that each target keeps an
    # accumulator of its own while the sources run outside it.
    schedule = (
        Schedule(potential, target="c")
        .split(potential.t, 4)
        .tag(potential.t.inner, "ilp")
        .split(potential.s, 4)
        .prioritize(potential.s.outer, potential.t.inner)
    )
    assert schedule.history[-1] == (
        "prioritize(potential.s.outer, potential.t.inner)"
    )
    assert schedule.buildable == (True, "")
    assert [fact.status.value for fact in schedule.facts()][-2:] == [
        "decided",
        "decided",
    ]
    code = emit_code(schedule)
    assert "acc_s_outer_s_inner[4]" in code
    inputs = potential_inputs()
    native = {name: Arr.from_numpy(value.copy()) for name, value in inputs.items()}
    potential(**native)
    out = run(schedule, **inputs)["out"]
    assert np.array_equal(out, native["out"].numpy())
    # In either order of the steps, and put back with the statement loop first.
    assert (
        Schedule(potential, target="c")
        .split(potential.t, 4)
        .split(potential.s, 4)
        .prioritize(potential.s.outer, potential.t.inner)
        .tag(potential.t.inner, "ilp")
        .buildable
        == (True, "")
    )
    assert ("s_outer", "t_inner") in schedule.kernel.default_entrypoint.loop_priority
    back = schedule.prioritize(potential.t.inner, potential.s.outer)
    assert ("s_outer", "t_inner") not in back.kernel.default_entrypoint.loop_priority


def test_a_sum_outside_a_sequential_loop_is_not_buildable() -> None:
    # loopy keeps one accumulator for the sum and drops the priority; the
    # reason names the tag that keeps one per iteration.
    schedule = (
        Schedule(potential, target="c")
        .split(potential.t, 4)
        .split(potential.s, 4)
        .prioritize(potential.s.outer, potential.t.inner)
    )
    ok, reason = schedule.buildable
    assert not ok
    statement = where(potential, "out[t] = reduce_sum(")
    assert reason.startswith(
        "the loop potential.s.outer of the sum over potential.s.outer, "
        f"potential.s.inner in out[t] = reduce_sum(...) ({statement}) is ordered "
        "outside potential.t.inner, which runs in sequence"
    )
    assert "Tag potential.t.inner 'ilp', tag(potential.t.inner, 'ilp')" in reason
    (fact,) = [fact for fact in schedule.facts() if fact.kind == "buildable"]
    assert fact.status.value == "refuted"


def test_a_loop_a_sum_runs_outside_of_orders_none_of_its_instances() -> None:
    # running[t] reads what running[t - 1] stored: with the sum's loop
    # outside t, every sum is computed before any cell is stored, so the
    # dependence is refused with its pair, as an ilp tag on t refuses it.
    schedule = Schedule(running, target="c").split(running.s, 2)
    with pytest.raises(IllegalCast) as caught:
        schedule.prioritize(running.s.outer, running.t)
    assert caught.value.fact.kind == "monotone"
    (source, source_at), (sink, sink_at), _ = caught.value.witness
    assert (source, sink) == ("S0", "S0")
    assert sink_at["t"] == source_at["t"] + 1


def test_a_sum_keeps_the_order_of_its_own_loops() -> None:
    # Putting an inner loop of a sum outside a statement loop without its
    # outer loop is still refused.
    schedule = (
        Schedule(potential, target="c").split(potential.t, 2).split(potential.s, 2)
    )
    with pytest.raises(ValueError) as caught:
        schedule.prioritize(potential.s.inner, potential.t.inner)
    statement = where(potential, "out[t] = reduce_sum(")
    assert str(caught.value).endswith(
        "potential.s.inner runs inside potential.s.outer in the sum over "
        "potential.s.outer, potential.s.inner in out[t] = reduce_sum(...) "
        f"({statement}), so it can run outside potential.t.inner only where "
        "potential.s.outer does; name potential.s.outer first"
    )

    # Reordering two loops of an approx sum is allowed and marks it reassociated.
    reordered = (
        Schedule(potential, target="c")
        .split(potential.s, 2)
        .prioritize(potential.s.inner, potential.s.outer)
    )
    assert reordered.reassociated == frozenset({"out"})
    assert ("s_inner", "s_outer") in reordered.kernel.default_entrypoint.loop_priority
    exactness_facts = [f for f in reordered.facts() if f.kind == "exactness"]
    assert exactness_facts and exactness_facts[-1].status.value == "decided"

    # Reordering two loops of an exact floating-point sum is refused with an
    # exactness fact.
    @kernel
    def potential_exact(
        z: Arr[Fin[n], Real.exact],  # noqa: F821
        y: Arr[Fin[m], Real.exact],  # noqa: F821
        w: Arr[Fin[m], Real.exact],  # noqa: F821
        out: Arr[Fin[n], Real.exact],  # noqa: F821
    ):
        for t in out.dom:
            out[t] = reduce_sum(
                w[s] * (z[t] - y[s]) * (z[t] - y[s]) for s in y.dom
            )

    exact_sched = Schedule(potential_exact, target="c").split(potential_exact.s, 2)
    with pytest.raises(IllegalCast) as refused:
        exact_sched.prioritize(potential_exact.s.inner, potential_exact.s.outer)
    assert refused.value.fact.kind == "exactness"
    assert refused.value.fact.status.value == "refuted"
    assert "reassociates an exact reduction" in str(refused.value)


def test_a_loop_a_kernel_does_not_have_is_refused_naming_what_it_has() -> None:
    with pytest.raises(AttributeError) as caught:
        potential.q  # noqa: B018
    assert str(caught.value) == (
        "potential has no loop, array, call or size named q; its loops are t "
        "and s; its arrays z, y, w and out; its sizes m and n"
    )


def test_exactness_is_read_off_the_reduction_being_transformed() -> None:
    # Two reductions write ``y``: one exact, one approx. Asking the array what
    # its exactness is has two answers, and the one that matters is the one
    # belonging to the iname being tagged.
    schedule = Schedule(ht.two_reductions_term())

    with pytest.raises(IllegalCast) as caught:
        schedule.tag(TWO_REDUCTIONS.j, "l.0")
    assert "reassociates an exact reduction" in str(caught.value)
    assert "into two_reductions.y" in str(caught.value)

    # ``k`` belongs to the approx reduction, so tagging it is a reassociation
    # the type permits. It used to be refused, because the first reduction
    # found for ``y`` was the exact one. (On ``l.0`` the cast is refused now
    # for another reason: S0 has no loop or sum on the axis, so it runs on
    # every work item of it, and writes the ``y[r]`` S1 adds to, #63. ``ilp``
    # asks the same permission and runs in one work item.)
    tagged = schedule.tag(TWO_REDUCTIONS.k, "ilp")
    assert tagged.reassociated == frozenset({"y"})
    with pytest.raises(IllegalCast, match="is in no loop on l.0"):
        schedule.tag(TWO_REDUCTIONS.k, "l.0")


def test_realize_answers_for_every_reduction_writing_the_array() -> None:
    # ``realize`` is a claim about the whole accumulation into ``y``, and one
    # exact reduction among them forbids a tree.
    schedule = Schedule(ht.two_reductions_term())
    with pytest.raises(IllegalCast) as caught:
        schedule.realize(TWO_REDUCTIONS.y, tree=True)
    assert "is exact" in caught.value.fact.provenance["detail"]


# }}}


def test_the_facts_name_the_term_the_oracle_and_the_dependence_source() -> None:
    schedule = Schedule(ht.transpose_term()).split(TRANSPOSE.i, 4)
    facts = schedule.facts()
    split = "split(transpose.i, 4)"
    assert schedule.key == f"transpose[c].{split}"
    # A term has no definition behind it, and is named by its name; a cast by
    # its steps, which mean the same on every target.
    assert [fact.id for fact in facts] == [
        f"cast:transpose:{split}:bijective",
        f"cast:transpose:{split}:monotone",
    ]
    for fact in facts:
        assert fact.decided_by == "isl"
        assert fact.owner == "transpose"
        assert "dependences" in fact.provenance


# {{{ fact ids across schedules of one kernel (#36)


def test_two_schedules_of_one_kernel_keep_their_facts_apart() -> None:
    # The ids used to name the step by its position, so the first step of any
    # two schedules of a kernel had one id, and a ledger holding both kept the
    # later fact in place of the earlier one.
    from lanky.ledger import Ledger

    term = ht.transpose_term()
    by_four = Schedule(term).split(scope(term).i, 4)
    by_two = Schedule(term).split(scope(term).i, 2)
    assert len({by_four.key, by_two.key}) == 2

    ledger = Ledger()
    for schedule in (by_four, by_two):
        for fact in schedule.facts():
            ledger.add(fact)
    assert len(ledger) == 4

    # A schedule that begins as another does shares the facts about those
    # steps, which are the same claims, and adds its own.
    longer = by_four.interchange(scope(term).j, scope(term).i.inner)
    assert [fact.id for fact in longer.facts()][:2] == [
        fact.id for fact in by_four.facts()
    ]
    for fact in longer.facts():
        ledger.add(fact)
    assert len(ledger) == 6


def test_the_target_is_part_of_the_key_and_not_of_a_casts_facts(
    plain_opencl,
) -> None:
    term = ht.transpose_term()
    assert Schedule(term).key == "transpose[c]"
    on_c = Schedule(term).split(scope(term).i, 4)
    on_device = Schedule(term, target="opencl").split(scope(term).i, 4)
    assert on_device.key.startswith("transpose[opencl].split(")
    assert on_c.fact_id("agreement") != on_device.fact_id("agreement")
    # What the split means is the same on both targets: one claim, one id,
    # so a file with both lists it once, as it lists a retargeted schedule's.
    assert [f.id for f in on_c.facts()] == [f.id for f in on_device.facts()]
    assert [f.id for f in on_c.retarget("opencl").facts()] == [
        f.id for f in on_c.facts()
    ]
    # What the target builds is not: a work group on C is a fact of C's.
    grouped = on_c.tag(scope(term).i.outer, "g.0")
    (buildable,) = [f for f in grouped.facts() if f.kind == "buildable"]
    assert "[c]." in buildable.id
    assert not [
        f
        for f in on_device.tag(scope(term).i.outer, "g.0").facts()
        if f.kind == "buildable"
    ]


def two_accumulations(
    x: Arr[Fin[8], Real],
    s: Arr[Fin[1], Real],
    t: Arr[Fin[1], Real],
):
    """Two sums into two arrays, which one tag can reassociate together."""
    s[0] = reduce_sum(x[j] for j in x.dom)
    t[0] = reduce_sum(x[k] for k in x.dom)


def test_two_accumulations_one_step_reassociates_keep_two_facts() -> None:
    from lanky.ledger import Ledger
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(two_accumulations, evaluate_annotations(two_accumulations))
    tagged = Schedule(term).tag({scope(term).j: "l.0", scope(term).k: "l.0"})
    exactness = [fact for fact in tagged.facts() if fact.kind == "exactness"]
    assert [fact.id.rsplit(":", 1)[-1] for fact in exactness] == ["s", "t"]
    ledger = Ledger()
    for fact in exactness:
        ledger.add(fact)
    assert len(ledger) == 2


# }}}


def test_a_schedule_carries_its_example_inputs() -> None:
    arrays = ht.csr_example()
    schedule = Schedule(ht.spmv_term()).example(**arrays)
    assert set(schedule.examples) == set(arrays)
    # example() returns a new schedule, like every other method.
    assert Schedule(ht.spmv_term()).examples is None


def test_the_loops_a_split_makes_are_its_handles_children() -> None:
    # The two loops a split makes are named by its handle, h.outer and
    # h.inner, and no step names a new loop a string, so none can take the
    # name of another. A child of a loop no split made, and a loop a split
    # replaced, are refused with what the steps did.
    split = Schedule(ht.transpose_term()).split(TRANSPOSE.i, 4)
    assert split.nest == ("transpose.i.outer", "transpose.i.inner", "transpose.j")
    with pytest.raises(TypeError) as caught:
        Schedule(ht.transpose_term()).split("i", 4)
    assert str(caught.value) == (
        "split() takes a loop handle such as transpose.i, not the string 'i'"
    )
    with pytest.raises(ValueError) as caught:
        Schedule(ht.transpose_term()).tag(TRANSPOSE.i.outer, "g.0")
    assert str(caught.value) == (
        "tag(transpose.i.outer, 'g.0'): transpose.i.outer is a loop a split of "
        "transpose.i makes, and transpose.i is not split; split it first, "
        "split(transpose.i, ...)"
    )
    with pytest.raises(ValueError) as caught:
        split.tag(TRANSPOSE.i, "g.0")
    assert str(caught.value) == (
        "tag(transpose.i, 'g.0'): split(transpose.i, 4) replaced transpose.i by "
        "transpose.i.outer and transpose.i.inner"
    )
    twice = split.split(TRANSPOSE.i.inner, 2)
    assert twice.nest == (
        "transpose.i.outer",
        "transpose.i.inner.outer",
        "transpose.i.inner.inner",
        "transpose.j",
    )


def test_a_split_reduction_loop_is_named_by_its_handles_children_too() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        Schedule(ht.spmv_term()).split(SPMV.j, 0)
    split = Schedule(ht.spmv_term()).split(SPMV.j, 4)
    assert split.tag(SPMV.j.inner, "l.0").tags == {"j_inner": "l.0"}


def test_skewing_or_tiling_a_loop_by_itself_is_refused() -> None:
    schedule = Schedule(ht.jacobi_term())
    with pytest.raises(ValueError, match="two different loops"):
        schedule.skew(JACOBI.i, by=JACOBI.i)
    with pytest.raises(ValueError, match="two different loops"):
        schedule.tile(JACOBI.t, JACOBI.t, 4, 4)


def test_unknown_loops_are_refused_before_loopy_sees_them() -> None:
    # A loop the term does not have is no handle: the scope says what it has.
    with pytest.raises(AttributeError) as caught:
        TRANSPOSE.k  # noqa: B018
    assert str(caught.value) == (
        "transpose has no loop, array, call or size named k; its loops are i "
        "and j; its arrays a and b; its sizes n and m"
    )
    # and a handle of another kernel names the handle to write
    schedule = Schedule(ht.transpose_term())
    with pytest.raises(ValueError, match="this schedule is of transpose"):
        schedule.split(JACOBI.i, 4)


def test_the_dependences_are_reconciled_with_the_flow_module() -> None:
    # Two independent computations of the same relation: this module's, which
    # keeps each dependence separately so that a rejection can name the array
    # cell, and ``loopty.ir.flow``'s, which is the definition. A schedule is checked
    # against the union, and every cast fact carries the comparison.
    schedule = Schedule(ht.jacobi_term()).skew(JACOBI.i, by=JACOBI.t)
    notes = {fact.provenance["dependences"] for fact in schedule.facts()}
    assert notes == {"agree with loopty.ir.flow"}


def test_a_term_with_no_dependences_says_so_on_both_sides() -> None:
    schedule = Schedule(ht.transpose_term()).split(TRANSPOSE.i, 4)
    note = schedule.facts()[0].provenance["dependences"]
    assert "none either" in note


# {{{ affine maps

#: The diamond coordinates, ``a = t + i`` and ``b = t - i``. The map has
#: determinant -2, so its image is only the points of equal parity.
DIAMOND = "{ [t, i] -> [a, b] : a = t + i and b = t - i }"

#: Sizes that include a single interior point, an odd and an even extent, and
#: more time levels than points and the other way round.
STENCIL_SIZES = [(2, 3), (3, 3), (6, 6), (7, 9), (13, 4), (16, 16)]


def _jacobi_input(nt: int, nx: int) -> np.ndarray:
    u = np.zeros((nt, nx))
    u[0] = np.random.default_rng(100 * nt + nx).standard_normal(nx)
    return u


def test_the_diamond_is_accepted_and_the_stencil_still_computes() -> None:
    schedule = Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16}).affine(
        DIAMOND
    )
    assert schedule.history == ("affine({ [t, i] -> [a = t + i, b = t - i] })",)
    assert schedule.order == ("a", "b")
    assert [(f.kind, f.status.value) for f in schedule.facts()] == [
        ("bijective", "decided"),
        ("monotone", "decided"),
    ]
    assert schedule.buildable == (True, "")

    # The image has holes: it is the points where a + b is even. The kernel
    # loops over a and over a count of b's steps, b = 2*b_step - a, so its
    # domain has none left, and the code tests no parity: loopy alone looped
    # over every b and tested (a + b) mod 2 at each, wasting half of them.
    assert schedule.strides == {"b": "2*b_step - a"}
    (domain,) = domains_of(schedule.kernel.default_entrypoint)
    assert domain.get_var_names(isl.dim_type.set) == ["a", "b_step"]
    assert _divs(domain) == 0
    assert "== 0" not in emit_code(schedule)

    # loopy generates correct code for it, bit for bit, at every size.
    for nt, nx in STENCIL_SIZES:
        u = _jacobi_input(nt, nx)
        out = run(schedule, u=u.copy())
        assert np.array_equal(out["u"], ht.jacobi_reference(u)), (nt, nx)


@pytest.mark.parametrize(
    ("equations", "factors"),
    [
        ("a=3t+2i-7 and b=t+2i", (2, 4)),
        ("a=3t-i and b=t+3i+5", (3, 4)),
    ],
)
def test_counted_high_index_tiles_generate_without_redundant_divs(equations, factors):
    step = Schedule(ht.jacobi_term()).affine("{[t,i] -> [a,b]: " + equations + "}")
    tiled = step.tile(step.loops.a, step.loops.b, *factors)
    (domain,) = domains_of(tiled.kernel.default_entrypoint)
    assert tiled.strides and _divs(domain) == 0
    assert tiled.buildable == (True, "") and emit_code(tiled)
    for nt, nx in ((5, 8), (6, 9)):
        u = _jacobi_input(nt, nx)
        assert np.array_equal(run(tiled, u=u.copy())["u"], ht.jacobi_reference(u))


def test_counting_one_axis_preserves_the_other_axis_essential_congruence():
    from pymbolic import var

    from loopty.schedule import _counted

    original = isl.BasicSet("{[x,y]: 0<=x,y<12 and x mod 2=0 and y mod 3=0}")
    counted = _counted(original, "x", "counter", 2 * var("counter"))
    expected = isl.BasicSet("{[counter,y]: 0<=counter<6 and 0<=y<12 and y mod 3=0}")
    assert counted.is_equal(expected)
    assert not counted.is_equal(counted.remove_divs())


@pytest.mark.skipif(NAMEDISL, reason="loopy main maps the diamond (next test)")
def test_loopy_itself_refuses_the_diamond() -> None:
    # Why the rewrite is loopty's: both of loopy 2025.2's own affine
    # transforms solve for each old iname with a unit coefficient, and
    # t = (a + b) / 2 has none. loopy main's map_domain takes it (next test).
    import warnings

    import loopy as lp
    from loopy.diagnostic import LoopyError

    kernel = Schedule(ht.jacobi_term()).kernel
    kernel = kernel.with_kernel(
        kernel.default_entrypoint.copy(loop_priority=frozenset())
    )
    with (
        pytest.raises(LoopyError, match="No suitable equation"),
        warnings.catch_warnings(),
    ):
        # map_domain asks the BasicMap whether it is bijective, which islpy
        # 2025 answers with a deprecation warning; loopty no longer calls it,
        # so the exemption lives here and not in the suite's filters.
        warnings.filterwarnings(
            "ignore",
            message="BasicMap.is_bijective with implicit conversion",
            category=DeprecationWarning,
        )
        lp.map_domain(kernel, isl.BasicMap(DIAMOND))
    with pytest.raises(RuntimeError, match="division with remainder"):
        lp.affine_map_inames(kernel, "t, i", "a, b", ["a = t + i", "b = t - i"])


@pytest.mark.skipif(not NAMEDISL, reason="loopy 2025.2 refuses the diamond (above)")
def test_loopy_itself_maps_the_diamond_and_tests_its_parity() -> None:
    # loopy 2025.2's two affine transforms solved for each old iname with a
    # unit coefficient, and t = (a + b) / 2 has none, so both refused the
    # diamond, and the rewrite is loopty's. loopy main's map_domain takes it,
    # and loops over every b with the parity test in the innermost loop, which
    # loopty's counted loops leave out (see the test above); and
    # affine_map_inames is gone. The rewrite stays loopty's: its map is the
    # one the checker decided.
    import loopy as lp
    import namedisl as nisl

    kernel = Schedule(ht.jacobi_term()).kernel
    kernel = kernel.with_kernel(
        kernel.default_entrypoint.copy(loop_priority=frozenset())
    )
    with declining():
        mapped = lp.map_domain(kernel, nisl.make_map(DIAMOND))
        code = lp.generate_code_v2(mapped).device_code()
    assert "if (-1 * a + -1 * b + 2 * ((a + b) / 2) == 0)" in code, code
    assert "== 0" not in emit_code(Schedule(ht.jacobi_term()).affine(DIAMOND))
    assert not hasattr(lp, "affine_map_inames")


def test_tiling_the_diamond_is_legal_for_the_stencil_and_computes() -> None:
    # The stencil's two dependences, (1, 1) and (1, -1), become (2, 0) and
    # (0, 2): both non-negative, so rectangles in (a, b), which are diamonds
    # in (t, i), are legal. loopy splits the image's loops as it would any.
    schedule = (
        Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16})
        .affine(DIAMOND)
        .tile(JACOBI.loops.a, JACOBI.loops.b, 4, 4)
    )
    assert schedule.order == ("a_outer", "b_outer", "a_inner", "b_inner")
    assert [fact.status.value for fact in schedule.facts()] == ["decided"] * 4
    # The tile splits the loops the checker knows, and the loop that is left
    # with the holes is the innermost one, which steps by two from a_inner.
    assert schedule.strides == {"b_inner": "2*b_inner_step - a_inner"}
    domains = domains_of(schedule.kernel.default_entrypoint)
    assert all(_divs(domain) == 0 for domain in domains)
    for nt, nx in [*STENCIL_SIZES, (17, 23), (32, 32)]:
        u = _jacobi_input(nt, nx)
        out = run(schedule, u=u.copy())
        assert np.array_equal(out["u"], ht.jacobi_reference(u)), (nt, nx)


def test_a_diamond_that_runs_a_dependence_backwards_is_refused() -> None:
    # With the space axis first, a = i + t and b = i - t: the dependence
    # S0[t, i] -> S0[t + 1, i - 1] keeps a and lowers b by two, so the new
    # order runs it the wrong way round, and the witness says so.
    schedule = Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16})
    with pytest.raises(IllegalCast) as caught:
        schedule.affine("{ [t, i] -> [a, b] : a = i + t and b = i - t }")
    (source_id, source), (sink_id, sink), _params = caught.value.witness
    assert source_id == sink_id == "S0"
    assert (sink["t"] - source["t"], sink["i"] - source["i"]) == (1, -1)
    assert caught.value.fact.kind == "monotone"
    assert "scheduled earlier" in str(caught.value)


def test_skew_is_the_affine_map_that_keeps_the_loop_names(monkeypatch) -> None:
    import loopy as lp

    # A skew goes through the same rewrite as any affine map, not through
    # lp.map_domain, which it used to call.
    def refuse(*args, **kwargs):  # pragma: no cover - reached only on regression
        raise AssertionError("skew called lp.map_domain")

    monkeypatch.setattr(lp, "map_domain", refuse)
    skewed = Schedule(ht.jacobi_term()).skew(JACOBI.i, by=JACOBI.t)

    # The same map written out, with the names put back on the outputs.
    mapping = isl.Map("{ [t, i] -> [t2, i2] : t2 = t and i2 = i + t }")
    mapping = mapping.set_dim_name(isl.dim_type.out, 0, "t")
    mapping = mapping.set_dim_name(isl.dim_type.out, 1, "i")
    affine = Schedule(ht.jacobi_term()).affine(mapping)

    assert skewed.order == affine.order == ("t", "i")
    assert [f.status.value for f in skewed.facts()] == [
        f.status.value for f in affine.facts()
    ]
    (mine,) = domains_of(skewed.kernel.default_entrypoint)
    (theirs,) = domains_of(affine.kernel.default_entrypoint)
    assert mine.is_equal(theirs)
    assert "t < i" in str(mine)
    # A unimodular map leaves no holes, so there is nothing to step over.
    assert skewed.strides == affine.strides == {}


def test_a_skewed_loop_keeps_its_tag_in_the_kernel() -> None:
    # The skew keeps the loop's name, so it keeps the loop's tag: the schedule
    # says i is a local axis, and so does the kernel it builds. Through
    # lp.map_domain and back the tag was lost, and the kernel ran the loop
    # the schedule had checked as parallel one iteration at a time. (The
    # stencil this was measured on is refused now: with i on l.0 each work
    # item reads what its neighbour wrote a step before, #63. The transpose
    # has no dependence for the skew to move between work items.)
    schedule = (
        Schedule(ht.transpose_term())
        .tag(TRANSPOSE.i, "l.0")
        .skew(TRANSPOSE.i, by=TRANSPOSE.j)
    )
    assert schedule.tags == {"i": "l.0"}
    (tag,) = schedule.kernel.default_entrypoint.inames["i"].tags
    assert type(tag).__name__ == "LocalInameTag"


def test_a_permutation_that_keeps_the_names_is_an_interchange() -> None:
    mapping = isl.Map("{ [i, j] -> [j2, i2] : j2 = j and i2 = i }")
    mapping = mapping.set_dim_name(isl.dim_type.out, 0, "j")
    mapping = mapping.set_dim_name(isl.dim_type.out, 1, "i")
    schedule = Schedule(ht.transpose_term()).affine(mapping)
    assert (
        schedule.order
        == Schedule(ht.transpose_term()).interchange(TRANSPOSE.j, TRANSPOSE.i).order
    )
    assert [fact.status.value for fact in schedule.facts()] == ["decided"] * 2

    a = np.arange(8, dtype=np.float64).reshape(2, 4)
    out = run(schedule, a=a, b=np.zeros((4, 2)))
    assert np.array_equal(out["b"], a.T)


def test_a_map_over_a_ragged_row_loop_moves_the_fiber_with_it() -> None:
    # Reversing the rows of a CSR product. The fiber's domain names the row as
    # a parameter, which is how loopy nests it, so it is rewritten too, with
    # the new row loop in its place.
    arrays = ht.csr_example()
    schedule = Schedule(ht.spmv_term(), sizes={"n": 4, "m": 5}).affine(
        "[n] -> { [r] -> [q] : q = n - 1 - r }"
    )
    assert [fact.status.value for fact in schedule.facts()] == ["decided"] * 2
    domains = [str(d) for d in domains_of(schedule.kernel.default_entrypoint)]
    assert any("[j]" in text and "q" in text.split("->")[0] for text in domains)

    def fresh() -> dict:
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in arrays.items()}

    reversed_rows = run(schedule, **fresh())
    in_order = run(Schedule(ht.spmv_term()), **fresh())
    assert np.array_equal(reversed_rows["y"], in_order["y"])


def ragged_row_sums(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Row sums written as a loop over the fiber, not as a reduction."""
    for r in y.dom:
        for j in val.dom[r]:
            y[r] = y[r] + val[r, j]


def test_a_triangular_map_rewrites_the_row_bound_and_its_fiber() -> None:
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_sums, evaluate_annotations(ragged_row_sums))
    scheduled = Schedule(term, sizes={"n": 4}).affine(
        "{ [r, j] -> [q, k] : q = r + 2 and k = j + r }"
    )
    result = np.zeros(4)
    run(
        scheduled, cnt=np.array([1, 0, 3, 1]), off_cnt=np.array([0, 1, 1, 4, 5]),
        val=np.arange(1.0, 6.0), y=result,
    )
    np.testing.assert_array_equal(result, [1, 0, 9, 5])


def test_a_triangular_map_moves_a_ragged_fiber_and_its_length_lookup() -> None:
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_sums, evaluate_annotations(ragged_row_sums))
    # Both guards hold on the actual backend domains; the new fiber keeps
    # its source name, as it does in a skew written with loop handles.
    mapping = isl.Map(
        "{ [r, j] -> [q, k] : r >= 0 and j >= 0 and q = r + 3 and k = j + r }"
    )
    schedule = Schedule(term).affine(mapping.set_dim_name(isl.dim_type.out, 1, "j"))
    assert schedule.buildable == (True, "")
    result = run(
        schedule,
        cnt=np.array([0, 2, 1, 0], dtype=np.int64),
        off_cnt=np.array([0, 0, 2, 3, 3], dtype=np.int32),
        val=np.array([2.0, 3.0, 7.0]),
        y=np.array([10.0, 20.0, 30.0, 40.0]),
    )
    np.testing.assert_array_equal(result["y"], [10.0, 25.0, 37.0, 40.0])


def test_a_map_the_kernel_rewrite_cannot_write_is_reported_not_thrown() -> None:
    # The row and the fiber are two loopy domains, one nested in the other,
    # and this map leaves a gap in the fiber image. It is legal on every
    # traced instance, so the casts are decided; what is refuted is buildability, and
    # the schedule has no kernel from then on.
    from lanky.terms import evaluate_annotations

    from loopty.backends.executor import LoopyExecutor
    from loopty.ir.trace import trace
    from loopty.schedule import UnbuildableSchedule

    term = trace(ragged_row_sums, evaluate_annotations(ragged_row_sums))
    schedule = Schedule(term, sizes={"n": 4}).affine(ht.RAGGED_FIBER_WITH_GAP)
    assert [f.status.value for f in schedule.facts() if f.kind != "buildable"] == [
        "decided",
        "decided",
    ]
    ok, reason = schedule.buildable
    assert not ok
    assert "not one basic set" in reason
    (fact,) = [f for f in schedule.facts() if f.kind == "buildable"]
    assert (fact.status.value, fact.decided_by) == ("refuted", "loopy-target")
    assert schedule.kernel is None

    # Later steps are still checked, and still unbuildable.
    later = schedule.split(scope(term).loops.q, 2)
    assert later.kernel is None
    assert later.buildable == (False, reason)
    assert [f.status.value for f in later.facts()][-2:] == ["decided", "decided"]
    with pytest.raises(UnbuildableSchedule, match="not one basic set"):
        LoopyExecutor().run(later, cnt=np.array([1, 2]), val=np.ones(3), y=np.zeros(2))


def test_a_tag_names_a_loop_with_or_without_a_kernel() -> None:
    # loopy's tag_inames was the only check that a tagged loop exists, and it
    # is not asked once a step has left the schedule with no kernel: the tag
    # was accepted, with a decided bijective and monotone fact (#43).
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_sums, evaluate_annotations(ragged_row_sums))
    unbuildable = Schedule(term, sizes={"n": 4}).affine(ht.RAGGED_FIBER_WITH_GAP)
    assert unbuildable.kernel is None
    buildable = Schedule(term, sizes={"n": 4})
    loops = scope(term).loops
    for schedule, row in ((unbuildable, loops.q), (buildable, scope(term).r)):
        with pytest.raises(ValueError, match="has no loop no_such_loop"):
            schedule.tag(loops.no_such_loop, "g.0")
        with pytest.raises(ValueError, match="loopy cannot read the tag"):
            schedule.tag(row, "g.zero")
    # A reduction's loop is a loop a tag may name.
    Schedule(ht.spmv_term()).tag(SPMV.j, "l.0")
    # And a kernel-less schedule still takes a tag on a loop it has.
    assert unbuildable.tag(scope(term).loops.q, "g.0").tags == {"q": "g.0"}


@pytest.mark.parametrize("tag", ["g.0", "l.0", "unr", "for"])
def test_a_tagged_loop_is_not_split_or_tiled_with_or_without_a_kernel(tag) -> None:
    # loopy refuses to split a loop with any tag but "for", with a LoopyError
    # that named no fix, and drops "for" from both halves; with no kernel to
    # ask, nothing refused. Either way the tag stayed on a loop the schedule
    # no longer had, so the loops that replaced it were read as untagged: the
    # monotone fact of a split loop on g.0 no longer said "within one work
    # item" (#93). Refused before loopy is asked, any tag, either way.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_sums, evaluate_annotations(ragged_row_sums))
    with pytest.raises(ValueError) as caught:
        Schedule(term, sizes={"n": 4}).tag(scope(term).r, tag).split(scope(term).r, 2)
    assert str(caught.value) == (
        f"split(ragged_row_sums.r, 2): ragged_row_sums.r carries the tag {tag!r}; "
        "split it before tagging the loops it makes"
    )
    unwritten = Schedule(term, sizes={"n": 4}).affine(ht.RAGGED_FIBER_WITH_GAP)
    assert unwritten.kernel is None
    tagged = unwritten.tag(scope(term).loops.q, tag)
    with pytest.raises(
        ValueError,
        match=rf"split\(ragged_row_sums.loops.q, 2\): ragged_row_sums.loops.q "
        f"carries the tag '{tag}'",
    ):
        tagged.split(scope(term).loops.q, 2)
    with pytest.raises(ValueError) as caught:
        tagged.tile(scope(term).loops.q, scope(term).loops.k, 2, 2)
    assert str(caught.value) == (
        "tile(ragged_row_sums.loops.q, ragged_row_sums.loops.k, 2, 2): "
        f"ragged_row_sums.loops.q carries the tag {tag!r}; tile before tagging "
        "the loops the tiling makes"
    )
    # Split first and tag what the split makes, and the tag is on a loop the
    # schedule has.
    split = unwritten.split(scope(term).loops.q, 2).tag(scope(term).loops.q.outer, tag)
    assert split.tags == {"q_outer": tag}
    assert split.order == ("q_outer", "q_inner", "k")
    if tag == "g.0":
        assert split.facts()[-1].statement.endswith("within one work item")


def test_a_sums_tagged_loop_and_two_tagged_tiled_loops_are_refused_too() -> None:
    # A sum's loop is split by loopy too, and refused by it the same way.
    with pytest.raises(ValueError) as caught:
        Schedule(ht.spmv_term(exactness="reassoc")).tag(SPMV_REASSOC.j, "l.0").split(
            SPMV_REASSOC.j, 2
        )
    assert str(caught.value) == (
        "split(spmv.j, 2): spmv.j carries the tag 'l.0'; split it before tagging "
        "the loops it makes"
    )
    with pytest.raises(ValueError) as caught:
        Schedule(ht.transpose_term()).tag(
            {TRANSPOSE.i: "g.0", TRANSPOSE.j: "l.0"}
        ).tile(TRANSPOSE.i, TRANSPOSE.j, 2, 2)
    assert str(caught.value) == (
        "tile(transpose.i, transpose.j, 2, 2): transpose.i carries the tag 'g.0' "
        "and transpose.j carries the tag 'l.0'; tile before tagging the loops the "
        "tiling makes"
    )
    # A loop beside a tagged one is split and tiled as before.
    beside = Schedule(ht.transpose_term()).tag(TRANSPOSE.i, "g.0").split(TRANSPOSE.j, 2)
    assert beside.tags == {"i": "g.0"}
    assert beside.order == ("i", "j_outer", "j_inner")
    summed = Schedule(ht.spmv_term(exactness="reassoc")).tag(SPMV_REASSOC.j, "l.0")
    assert summed.split(SPMV_REASSOC.r, 2).tags == {"j": "l.0"}


def test_only_the_loops_a_ragged_loop_becomes_keep_its_extent_from_data() -> None:
    # What a hardware axis may not sit inside is a loop whose extent is read
    # from an array. Tiling the ragged fiber with the dense row loop makes the
    # fiber's halves such loops and leaves the row's halves alone; skewing the
    # fiber by the row leaves the row alone.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_sums, evaluate_annotations(ragged_row_sums))
    schedule = Schedule(term, sizes={"n": 4})
    assert schedule._data_dependent == {"j"}
    tiled = schedule.tile(scope(term).r, scope(term).j, 2, 2)
    assert tiled._data_dependent == {"j_outer", "j_inner"}
    assert schedule.skew(scope(term).j, by=scope(term).r)._data_dependent == {"j"}
    diamond = schedule.affine("{ [r, j] -> [a, b] : a = r + j and b = r - j }")
    assert diamond._data_dependent == {"a", "b"}


def ragged_row_totals(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Row sums with the row cleared first: one statement outside the fiber."""
    for r in y.dom:
        y[r] = 0.0
        for j in val.dom[r]:
            y[r] = y[r] + val[r, j]


def _row_totals_run(schedule: Schedule) -> np.ndarray:
    from loopty.ir.arr import Arr as RuntimeArr

    counts = [2, 0, 3, 1, 4]
    out = run(
        schedule,
        cnt=RuntimeArr.from_numpy(np.array(counts, dtype=np.int64)),
        val=RuntimeArr.ragged(counts, values=np.arange(1.0, 11.0)),
        y=np.full(5, 99.0),
    )
    return out["y"]


def test_a_projected_map_keeps_its_original_bounds_and_bindings() -> None:
    from loopty.ir.description import MapText, map_text_of
    from loopty.schedule import _part, _reindexing

    values = ["a0 = 2 * b0 + b1", "0 <= b1 < 2", "a1 = 5 * b2 + b3", "0 <= b3 < 5"]
    tile = _reindexing(("i", "j"), ("io", "ii", "jo", "ji"), values)
    second = map_text_of(_part(tile, ("j",)))
    assert second == MapText(("j",), ("jo", "ji"), ("a0 = 5 * b0 + b1", "0 <= b1 < 5"))
    # A condition on dropped coordinates can still exclude parameter values.
    # Independent text for the first axis must preserve that obligation.
    guarded = MapText(("i", "j"), ("io", "jo"), ("b0 = a0", "b1 = a1", "n = a1"))
    assert guarded.part(("i",), ("io",)) is None
    mixed = MapText(("i", "j"), ("io", "jo"), ("b0 = a0 + a1", "b1 = a1"))
    assert mixed.part(("i",), ("io",)) is None


def test_a_statement_in_one_of_two_tiled_loops_is_split_by_its_own_loop() -> None:
    # S0 clears the row and runs in r only; S1 runs in r and in the fiber. A
    # tile is two splits side by side, so S0 takes the split of r and S1 the
    # whole tile, which is what loopy's split_iname does to the two
    # instructions.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_totals, evaluate_annotations(ragged_row_totals))
    want = np.array([3.0, 0.0, 3.0 + 4.0 + 5.0, 6.0, 7.0 + 8.0 + 9.0 + 10.0])
    tiled = Schedule(term, sizes={"n": 5}).tile(scope(term).r, scope(term).j, 2, 2)
    assert tiled.order == ("r_outer", "j_outer", "r_inner", "j_inner")
    assert [fact.status.value for fact in tiled.facts()] == [
        "decided",
        "decided",
        "refuted",
    ]
    assert tiled._layout.coords["S0"] == ("r_outer", "r_inner")
    written = tiled._records[-1].maps["S0"]
    assert written is not None
    assert written.inputs == ("r",)
    assert written.outputs == ("r_outer", "r_inner")
    assert written.constraints == ("a0 = 2 * b0 + b1", "0 <= b1 < 2")
    # The fiber's bound is read in the row loop, so loopy cannot run j_outer
    # outside r_inner and would pick a nest of its own (#41), which the tile
    # is refused as unbuildable for. Run the tiles with both halves of the
    # row outside, an order it can keep.
    rows_first = tiled.interchange(scope(term).r.inner, scope(term).j.outer)
    assert rows_first.order == ("r_outer", "r_inner", "j_outer", "j_inner")
    assert rows_first.buildable == (True, "")
    assert [fact.status.value for fact in rows_first.facts()] == ["decided"] * 4
    assert np.array_equal(_row_totals_run(rows_first), want)

    # The outer and inner maps lower independently. Reversing the row
    # preserves its fiber, including rows with no entries.
    apart = Schedule(term, sizes={"n": 5}).affine(
        "[n] -> { [r, j] -> [q, k] : q = n - 1 - r and k = j }"
    )
    assert apart._layout.coords["S0"] == ("q",)
    assert [f.status.value for f in apart.facts()] == ["decided", "decided"]
    assert apart.buildable == (True, "")
    np.testing.assert_array_equal(_row_totals_run(apart), want)

    # A skew mixes the two loops: S0 has no j to shift, and the skew has no
    # part over r alone that means anything for it.
    with pytest.raises(ValueError, match="not in j, and the map mixes them"):
        Schedule(term, sizes={"n": 5}).skew(scope(term).j, by=scope(term).r)
    # one map for every statement: the statement by its text and line
    with pytest.raises(ValueError, match=r"y\[r\] = 0\.0 \(test_schedule\.py:\d+\) "
                       "runs in r but not in j"):
        Schedule(term, sizes={"n": 5}).affine(
            "{ [r, j] -> [a, b] : a = r + j and b = r - j }"
        )


# {{{ orders loopy cannot keep (#41)


def ragged_shift(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    w: Arr[Fin[n + 1], Fin[q], Real],  # noqa: F821
    z: Arr[Fin[q], Real],  # noqa: F821
):
    """A ragged recurrence down the rows: ``(r, j)`` feeds ``(r + 1, j)``."""
    for k in z.dom:
        z[k] = 0.0
    for r in val.dom:
        for j in val.dom[r]:
            w[r + 1, j] = w[r, j] + val[r, j]


SHIFT_COUNTS = np.array([2, 1, 3, 1, 2, 2])


def _shift_inputs() -> dict:
    from loopty.ir.arr import Arr as RuntimeArr

    counts = SHIFT_COUNTS
    w = np.zeros((len(counts) + 1, 3))
    w[0] = [1.0, 2.0, 3.0]
    return {
        "cnt": RuntimeArr.from_numpy(counts.astype(np.int64)),
        "val": RuntimeArr.ragged(counts, values=np.arange(1.0, counts.sum() + 1.0)),
        "w": w,
        "z": np.zeros(3),
    }


def _shift_reference() -> np.ndarray:
    """``w`` after the recurrence, row by row, in numpy."""
    inputs = _shift_inputs()
    w, flat = inputs["w"], inputs["val"].numpy()
    offsets = np.concatenate([[0], np.cumsum(SHIFT_COUNTS)])
    for r, count in enumerate(SHIFT_COUNTS):
        for j in range(count):
            w[r + 1, j] = w[r, j] + flat[offsets[r] + j]
    return w


@functools.cache
def _shift_term():
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    return trace(ragged_shift, evaluate_annotations(ragged_shift))


def _loopy_warnings(schedule: Schedule) -> list[str]:
    """What loopy warns while it generates the code of ``schedule``.

    With loopy's caches off, because code it finds there comes back without
    the warnings it was generated with.
    """
    import warnings

    import loopy as lp

    with (
        warnings.catch_warnings(record=True) as caught,
        lp.CacheMode(False),
        declining(),
    ):
        warnings.simplefilter("always")
        lp.generate_code_v2(schedule.kernel)
    return [str(warning.message) for warning in caught]


def test_a_tile_that_orders_a_fiber_outside_its_row_is_not_buildable() -> None:
    # The casts are decided: the order they check runs (r, j) -> (r + 1, j)
    # forward. loopy cannot run it, because the fiber's domain is nested in
    # the row's: it ran r_inner outside r_outer and the fiber's halves the
    # other way round, and the compiled w disagreed with the body's.
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import UnbuildableSchedule

    tiled = Schedule(_shift_term(), sizes={"n": 6, "q": 3}).tile(
        scope(_shift_term()).r, scope(_shift_term()).j, 2, 2
    )
    assert [f.status.value for f in tiled.facts() if f.kind != "buildable"] == [
        "decided",
        "decided",
    ]
    ok, reason = tiled.buildable
    assert not ok
    assert reason.startswith(
        "the loop ragged_shift.j.outer is ordered outside ragged_shift.r.inner, "
        "but loopy nests it inside ragged_shift.r.inner: the domain of "
        "ragged_shift.j.outer names ragged_shift.r.inner, as a ragged fiber's "
        "names its row. "
    )
    assert "interchange(ragged_shift.r.inner, ragged_shift.j.outer)" in reason
    (fact,) = [f for f in tiled.facts() if f.kind == "buildable"]
    assert (fact.status.value, fact.decided_by) == ("refuted", "loopy-target")
    assert fact.provenance["reason"] == reason
    # What the refusal stands for, measured: loopy drops the priority.
    assert any("Cannot satisfy constraint" in w for w in _loopy_warnings(tiled))
    with pytest.raises(
        UnbuildableSchedule, match="ragged_shift.j.outer is ordered outside"
    ):
        LoopyExecutor().run(tiled, **_shift_inputs())

    # Putting the row back outside the fiber is an order loopy keeps, the
    # schedule is buildable again and carries no buildable fact, and the
    # tiles compute what the body does.
    repaired = tiled.interchange(
        scope(_shift_term()).r.inner, scope(_shift_term()).j.outer
    )
    assert repaired.buildable == (True, "")
    assert not [f for f in repaired.facts() if f.kind == "buildable"]
    assert not any("Cannot satisfy" in w for w in _loopy_warnings(repaired))
    out = run(repaired, **_shift_inputs())
    assert np.array_equal(out["w"], _shift_reference())


def test_an_interchange_that_puts_a_fiber_before_its_row_is_not_buildable() -> None:
    swapped = Schedule(_shift_term()).interchange(
        scope(_shift_term()).j, scope(_shift_term()).r
    )
    assert [f.status.value for f in swapped.facts()] == [
        "decided",
        "decided",
        "refuted",
    ]
    assert swapped.buildable[1].startswith(
        "the loop ragged_shift.j is ordered outside ragged_shift.r"
    )
    assert any("Cannot satisfy constraint" in w for w in _loopy_warnings(swapped))


def rows_then_totals(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """A dense inner loop below a statement at the depth of the row."""
    for r in y.dom:
        z[r] = 1.0
        for j in a.dom[r]:
            y[r] = y[r] + a[r, j]


def test_a_dense_loop_below_another_statement_is_nested_in_its_row_too() -> None:
    # A domain cut after r (note 10 of docs/loopy-notes.md) names r, and loopy
    # nests the inner loop in r for it, dense as the loop is.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(rows_then_totals, evaluate_annotations(rows_then_totals))
    swapped = Schedule(term).interchange(scope(term).j, scope(term).r)
    assert swapped.buildable[1].startswith(
        "the loop rows_then_totals.j is ordered outside rows_then_totals.r"
    )
    assert any("Cannot satisfy constraint" in w for w in _loopy_warnings(swapped))
    # One domain over both loops, as a lone dense nest is, is loopy's to order.
    transposed = Schedule(ht.transpose_term()).interchange(TRANSPOSE.j, TRANSPOSE.i)
    assert transposed.buildable == (True, "")
    assert not any("Cannot satisfy" in w for w in _loopy_warnings(transposed))


def ragged_scan(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    w: Arr[Fin[n + 1], Fin[q], Real],  # noqa: F821
):
    """Each row's total added down the columns: ``(r, k)`` feeds ``(r + 1, k)``."""
    for r in val.dom:
        for k in w.dom[r]:
            w[r + 1, k] = w[r, k] + reduce_sum(val[r, j] for j in val.dom[r])


def _scan_inputs() -> dict:
    inputs = _shift_inputs()
    del inputs["z"]
    return inputs


def _scan_reference() -> np.ndarray:
    """``w`` after the scan, row by row, in numpy."""
    inputs = _scan_inputs()
    w, flat = inputs["w"], inputs["val"].numpy()
    offsets = np.concatenate([[0], np.cumsum(SHIFT_COUNTS)])
    for r in range(len(SHIFT_COUNTS)):
        w[r + 1] = w[r] + flat[offsets[r] : offsets[r + 1]].sum()
    return w


def test_a_loop_nested_in_its_row_by_instructions_alone_stays_inside() -> None:
    # k shares one domain with r, and loopy still nests it inside r: the
    # length of row r, which the reduction reads, is assigned in r and outside
    # k. Read off the domains alone, the tile was buildable, loopy ran r_inner
    # outside r_outer, and the compiled w disagreed with the body's.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_scan, evaluate_annotations(ragged_scan))
    base = Schedule(term, sizes={"n": 6, "q": 3})
    (domain,) = [
        domain
        for domain in domains_of(base.kernel.default_entrypoint)
        if "k" in domain.get_var_names(isl.dim_type.set)
    ]
    assert "r" in domain.get_var_names(isl.dim_type.set)

    tiled = base.tile(scope(term).r, scope(term).k, 2, 2)
    assert [f.status.value for f in tiled.facts() if f.kind != "buildable"] == [
        "decided",
        "decided",
    ]
    ok, reason = tiled.buildable
    assert not ok
    assert reason.startswith(
        "the loop ragged_scan.k.outer is ordered outside ragged_scan.r.inner, but "
        "loopy nests it inside ragged_scan.r.inner: ragged_scan.r.inner runs "
        "every instruction ragged_scan.k.outer runs, and "
    )
    assert "interchange(ragged_scan.r.inner, ragged_scan.k.outer)" in reason
    assert any("Cannot satisfy constraint" in w for w in _loopy_warnings(tiled))
    swapped = base.interchange(scope(term).k, scope(term).r)
    assert swapped.buildable[1].startswith(
        "the loop ragged_scan.k is ordered outside ragged_scan.r,"
    )
    assert any("Cannot satisfy constraint" in w for w in _loopy_warnings(swapped))

    repaired = tiled.interchange(scope(term).r.inner, scope(term).k.outer)
    assert repaired.buildable == (True, "")
    assert not any("Cannot satisfy" in w for w in _loopy_warnings(repaired))
    out = run(repaired, **_scan_inputs())
    assert np.array_equal(out["w"], _scan_reference())


# }}}


def test_a_new_loop_cannot_take_a_name_the_lowering_added() -> None:
    # The offsets of a ragged array are an argument the lowering adds, not one
    # of the term's names; a loop called that would be one name for two things.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_totals, evaluate_annotations(ragged_row_totals))
    schedule = Schedule(term, sizes={"n": 5})
    (offsets,) = schedule.lowering.ragged.values()
    with pytest.raises(ValueError, match="share its name"):
        schedule.affine(f"{{ [r] -> [{offsets}] : {offsets} = r }}")


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ("{ [t, k] -> [a, b] : a = t and b = k }", "not loops of jacobi: k"),
        ("{ [t] -> [i] : i = t }", "share its name"),
        ("{ [t] -> [nx] : nx = t }", "share its name"),
        ("{ [t] -> [u] : u = t }", "share its name"),
        ("{ [t] -> [int] : int = t }", "cannot name a loop"),
        ("[p] -> { [t] -> [a] : a = t + p }", "not sizes of jacobi"),
        ("{ S9[t, i] -> [a, b] : a = t and b = i }", "S9 is not a statement"),
        ("{ [t, i] -> T[a, b] : a = t and b = i }", "output tuple T is named"),
        ("{ [t, i] -> [a, b] : a = t and b = i", "is not an isl map"),
    ],
)
def test_affine_refuses_a_map_it_cannot_give_a_meaning(
    mapping: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Schedule(ht.jacobi_term()).affine(mapping)


def test_affine_refuses_reduction_loops_tagged_loops_and_non_maps() -> None:
    with pytest.raises(ValueError, match="j is the loop of a reduction"):
        Schedule(ht.spmv_term()).affine("{ [j] -> [k] : k = j }")
    doubled = isl.Map("{ [t, i] -> [a, b] : a = t and b = i }")
    doubled = doubled.set_dim_name(isl.dim_type.out, 1, "a")
    with pytest.raises(ValueError, match="a is named twice"):
        Schedule(ht.jacobi_term()).affine(doubled)
    with pytest.raises(ValueError, match="carries a tag"):
        Schedule(ht.transpose_term()).tag(TRANSPOSE.i, "g.0").affine(
            "{ [i] -> [k] : k = i }"
        )
    with pytest.raises(TypeError, match="takes an isl map"):
        Schedule(ht.jacobi_term()).affine(isl.Set("{ [t, i] }"))
    with pytest.raises(ValueError, match="has to be named"):
        Schedule(ht.jacobi_term()).affine("{ [t, i] -> [t + i, t - i] }")


def test_retargeting_replays_an_affine_step() -> None:
    schedule = Schedule(ht.jacobi_term(), sizes={"nt": 6, "nx": 6}).affine(DIAMOND)
    other = schedule.retarget("c-source")
    assert other.history == schedule.history
    assert other.order == ("a", "b")
    assert all(fact.provenance["target"] == "c-source" for fact in other.facts())


def test_only_a_loop_the_kernel_steps_through_is_counted() -> None:
    # A tagged loop is not a loop loopy steps through (a hardware axis, or a
    # loop it unrolls), so it keeps its holes; a loop inside a tagged one
    # still steps, from an offset the tagged loop gives.
    diamond = Schedule(ht.jacobi_term()).affine(DIAMOND)
    assert diamond.tag(JACOBI.loops.b, "unr").strides == {}
    assert diamond.tag(JACOBI.loops.a, "unr").strides == {"b": "2*b_step - a"}
    # The schedule's own loops are still a and b; only the kernel counts.
    assert diamond.order == ("a", "b")
    assert "b_step" in diamond.kernel.default_entrypoint.all_inames()


def every_other(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Double the even cells: a guard whose congruence narrows the domain."""
    for i in x.dom:
        if i % 2 == 0:
            y[i] = 2.0 * x[i]


def test_a_loop_a_guard_narrows_to_a_congruence_steps_over_it_too() -> None:
    # The counting is about the domain, not about affine: a guard that keeps
    # the even i puts (i) mod 2 = 0 in the domain, and once a step has set the
    # nest, the loop left with the holes counts its steps. The identity
    # schedule leaves loopy its own nest, so it is left alone.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(every_other, evaluate_annotations(every_other))
    assert Schedule(term).strides == {}
    split = Schedule(term, sizes={"n": 10}).split(scope(term).i, 4)
    assert split.strides == {"i_inner": "2*i_inner_step"}
    for n in (1, 2, 7, 10):
        x = np.arange(n, dtype=np.float64)
        out = run(split, x=x, y=np.full(n, -1.0))
        want = np.full(n, -1.0)
        want[::2] = 2.0 * x[::2]
        assert np.array_equal(out["y"], want), n


def _as_loopy_had_it(schedule: Schedule) -> Schedule:
    """The schedule with the kernel before its loops were counted."""
    other = schedule._clone()
    other._code = other._kernel
    return other


def _divs(domain: isl.Set | isl.BasicSet) -> int:
    """How many existential variables the pieces of a domain have.

    Counted per basic set: loopy main keeps a domain as a set, and a set's
    own count of them is zero; loopy 2025.2 keeps one basic set.
    """
    pieces = as_isl_set(domain).get_basic_sets()
    return sum(piece.dim(isl.dim_type.div) for piece in pieces)


def _points(domain: isl.Set | isl.BasicSet, **sizes: int) -> int:
    """How many points a domain has at these sizes."""
    out = as_isl_set(domain)
    for name, value in sizes.items():
        position = out.get_var_names(isl.dim_type.param).index(name)
        out = out.fix_val(
            isl.dim_type.param, position, isl.Val.int_from_si(out.get_ctx(), value)
        )
    return out.count_val().to_python()


@pytest.mark.parametrize(
    ("mapping", "then", "strides"),
    [
        (DIAMOND, (), {"b": "2*b_step - a"}),
        # A cut by an odd factor leaves the counted loop an offset that
        # depends on the loop outside it too.
        (
            DIAMOND,
            ("split", JACOBI.loops.b, 3),
            {"b_inner": "2*b_inner_step - a - b_outer"},
        ),
        (
            DIAMOND,
            ("tile", JACOBI.loops.a, JACOBI.loops.b, 3, 5),
            {"b_inner": "2*b_inner_step - a_outer - b_outer - a_inner"},
        ),
        (
            "{ [t, i] -> [a, b] : a = t + i - 7 and b = t - i - 13 }",
            (),
            {"b": "2*b_step - a"},
        ),
        # Determinant 6: b steps by six.
        ("{ [t, i] -> [a, b] : a = 2t + i and b = 3i }", (), {"b": "6*b_step - 3*a"}),
        # Both loops over a lattice, the inner one from the outer's counter.
        (
            "{ [t, i] -> [a, b] : a = 3t and b = t + 2i }",
            (),
            {"a": "3*a_step", "b": "2*b_step - a_step"},
        ),
    ],
)
def test_counted_loops_meet_each_instance_once_and_compute_the_same(
    mapping: str, then: tuple, strides: dict[str, str]
) -> None:
    # The differential test of the counting: the kernel loopy was given before
    # (a loop over every b, with the lattice tested inside it) and the one
    # with the loop over a lattice counted compute the same, bit for bit, and
    # match the reference. The counted domain, less anything loopy would test,
    # has exactly one point per instance, where the other has more.
    schedule = Schedule(ht.jacobi_term()).affine(mapping)
    if then:
        method, *arguments = then
        schedule = getattr(schedule, method)(*arguments)
    assert schedule.strides == strides
    (counted,) = domains_of(schedule.kernel.default_entrypoint)
    (tested,) = domains_of(_as_loopy_had_it(schedule).kernel.default_entrypoint)
    assert _divs(counted) == 0
    assert _divs(tested) > 0
    nt, nx = 7, 9
    instances = (nt - 1) * (nx - 2)
    assert _points(counted, nt=nt, nx=nx) == instances
    assert _points(tested.remove_divs(), nt=nt, nx=nx) > instances
    # One kernel's runs together: loopy's C compiler writes every source to
    # one file, so going back and forth between two kernels makes codepy
    # rebuild each time, with a warning that its cache has a collision.
    for built in (schedule, _as_loopy_had_it(schedule)):
        for nt, nx in [*STENCIL_SIZES, (8, 5)]:
            u = _jacobi_input(nt, nx)
            out = run(built, u=u.copy())["u"]
            assert np.array_equal(out, ht.jacobi_reference(u)), (nt, nx)


def test_a_congruence_cut_by_an_odd_factor_steps_from_its_outer_loop() -> None:
    # i even, cut by 3: i_inner = i - 3*i_outer has the parity of i_outer,
    # so the counted loop starts from a remainder of the loop outside it.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(every_other, evaluate_annotations(every_other))
    split = Schedule(term, sizes={"n": 10}).split(scope(term).i, 3)
    ((name, _expression),) = split.strides.items()
    assert name == "i_inner"
    for built in (split, _as_loopy_had_it(split)):
        for n in range(1, 12):
            x = np.arange(n, dtype=np.float64)
            want = np.full(n, -1.0)
            want[::2] = 2.0 * x[::2]
            out = run(built, x=x, y=np.full(n, -1.0))
            assert np.array_equal(out["y"], want), n


# {{{ a map per statement (#46)

#: The coupled pair's two statements, interleaved: S0 at the even points of
#: k and S1 at the odd ones, as the source runs them.
INTERLEAVED = "{ S0[t] -> [k] : k = 2t; S1[t] -> [k] : k = 2t + 1 }"


def _coupled_run(schedule: Schedule, n: int) -> None:
    x = np.random.default_rng(n).standard_normal(n)
    v = np.random.default_rng(n + 1).standard_normal(n)
    out = run(schedule, x=x.copy(), v=v.copy())
    want_x, want_v = ht.coupled_pair_reference(x, v)
    assert np.array_equal(out["x"], want_x), n
    assert np.array_equal(out["v"], want_v), n


def test_a_map_per_statement_moves_each_statement_by_its_own() -> None:
    # affine() refused a union of maps: loopy gives the statements of a loop
    # one domain. The statements keep sharing it, over the union of their
    # images, and each is predicated on its own points and reads its own
    # loop variable back from its own inverse.
    schedule = Schedule(ht.coupled_pair_term(), sizes={"n": 8}).affine(INTERLEAVED)
    assert schedule.history == (
        "affine({ S0[t] -> [k = 2t]; S1[t] -> [k = 1 + 2t] })",
    )
    assert schedule.order == ("k",)
    assert schedule._layout.coords == {"S0": ("k",), "S1": ("k",)}
    assert [(f.kind, f.status.value) for f in schedule.facts()] == [
        ("bijective", "decided"),
        ("monotone", "decided"),
    ]
    (domain,) = domains_of(schedule.kernel.default_entrypoint)
    assert as_isl_set(domain).is_equal(isl.Set("[n] -> { [k] : 0 <= k <= 2n - 3 }"))
    insns = {insn.id: insn for insn in schedule.kernel.default_entrypoint.instructions}
    assert all(len(insns[name].predicates) == 1 for name in ("S0", "S1"))
    for n in (2, 3, 8, 13):
        _coupled_run(Schedule(ht.coupled_pair_term()).affine(INTERLEAVED), n)

    # The step is recorded as the union map's text, which affine() takes
    # back, and retargeting replays it.
    assert schedule.key == (
        "coupled_pair[c].affine('{ S0[t] -> [k = 2t]; S1[t] -> [k = 1 + 2t] }')"
    )
    again = Schedule(ht.coupled_pair_term()).affine(
        "{ S0[t] -> [k = 2t]; S1[t] -> [k = 1 + 2t] }"
    )
    assert again.key == schedule.key
    assert schedule.retarget("c-source").history == schedule.history


def test_a_schedules_facts_are_at_the_lines_of_its_steps() -> None:
    # Each step's facts are at the line of the step, written over several
    # lines as a chain is; the assumption at its .assume(...); the schedule,
    # whose run is placed there, at its last step. They were all at the
    # term's first statement, the callee's line for a kernel that calls one
    # first (#259). Replayed on another target, they stay where they were.
    here = sys._getframe().f_lineno
    schedule = (
        Schedule(ht.jacobi_term(), sizes={"nt": 8, "nx": 8})
        .assume(JACOBI.nx >= 4)
        .split(JACOBI.i, 2)
        .tag(JACOBI.i.inner, "unr")
    )
    at = [f"test_schedule.py:{here + line}" for line in (3, 4, 5)]
    expected = [at[0], at[1], at[1], at[2], at[2]]
    assert [fact.where for fact in schedule.facts()] == expected
    assert schedule.where == at[2]
    again = schedule.retarget("c-source")
    assert [fact.where for fact in again.facts()] == expected
    assert again.where == at[2]
    # with no step, the schedule is where it is made
    assert Schedule(ht.jacobi_term()).where == f"test_schedule.py:{here + 15}"


def test_maps_per_statement_are_checked_together_across_the_statements() -> None:
    # S1 reads the v that S0 writes at the same t, so S1 may not come first.
    schedule = Schedule(ht.coupled_pair_term(), sizes={"n": 8})
    with pytest.raises(IllegalCast) as caught:
        schedule.affine("{ S0[t] -> [k] : k = 2t + 1; S1[t] -> [k] : k = 2t }")
    assert caught.value.witness == (("S0", {"t": 0}), ("S1", {"t": 0}), {"n": 8})
    assert caught.value.fact.kind == "monotone"
    assert "S0[t=0] writes v[1], read by S1[t=0], scheduled earlier" in str(
        caught.value
    )
    # One statement's map that merges its instances, or misses one, is refused
    # like any map that does, whatever the other statement's does.
    for merging in (
        "{ S0[t] -> [k] : k = 0; S1[t] -> [k] : k = 2t + 1 }",
        "{ S0[t] -> [k] : k = 2t and t < 3; S1[t] -> [k] : k = 2t + 1 }",
    ):
        with pytest.raises(IllegalCast) as caught:
            schedule.affine(merging)
        assert caught.value.fact.kind == "bijective"


def test_maps_per_statement_that_are_one_map_build_that_map_s_kernel() -> None:
    per_statement = Schedule(ht.coupled_pair_term()).affine(
        "{ S0[t] -> [k] : k = 2t; S1[t] -> [k] : k = 2t }"
    )
    one = Schedule(ht.coupled_pair_term()).affine("{ [t] -> [k] : k = 2t }")
    assert per_statement.strides == one.strides == {"k": "2*k_step"}
    (mine,) = domains_of(per_statement.kernel.default_entrypoint)
    (theirs,) = domains_of(one.kernel.default_entrypoint)
    assert mine.is_equal(theirs)
    assert not any(
        insn.predicates for insn in per_statement.kernel.default_entrypoint.instructions
    )


def test_a_statement_s_own_map_keeps_its_own_narrower_domain() -> None:
    # S1 runs over one point fewer than S0, which the lowering cuts back with
    # a predicate; moving S1 one step later adds its image to that.
    term = ht.narrowed_second_statement_term()
    shift = "{ S0[i] -> [j] : j = i; S1[i] -> [j] : j = i + 1 }"
    assert [f.status.value for f in Schedule(term).affine(shift).facts()] == [
        "decided",
        "decided",
    ]
    for n in (1, 2, 5):
        a = np.arange(1.0, n + 1.0)
        out = run(Schedule(term).affine(shift), a=a.copy(), b=np.zeros(n))
        assert np.array_equal(out["b"], ht.narrowed_reference(a)), n


def test_a_row_statement_moves_apart_from_its_fiber_statement() -> None:
    # The row's length is computed once per row, by an instruction no
    # statement owns; it moves with the statement whose fiber it bounds.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_totals, evaluate_annotations(ragged_row_totals))
    apart = Schedule(term, sizes={"n": 5}).affine(
        "{ S0[r] -> [q] : q = 2r; S1[r] -> [q] : q = 2r + 1 }"
    )
    assert [f.status.value for f in apart.facts()] == ["decided", "decided"]
    assert apart.buildable == (True, "")
    want = np.array([3.0, 0.0, 3.0 + 4.0 + 5.0, 6.0, 7.0 + 8.0 + 9.0 + 10.0])
    assert np.array_equal(_row_totals_run(apart), want)


def masked_then_shifted(
    mask: Arr[Fin[n], Nat],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """Two independent statements, the first under a guard that reads."""
    for i in x.dom:
        if mask[i] > 0:
            y[i] = 2.0 * x[i]
        z[i] = x[i] + 1.0


def test_a_statement_s_guard_is_read_only_at_its_own_points() -> None:
    # S1 runs after every S0, so the shared loop runs over 2n points and S0's
    # inverse names i = j at the last n, past the end of mask. Its image is
    # tested before the guard, in one condition, so the guard's read never
    # gets there: loopy joins separate predicates in no particular order. The
    # image stays a predicate of its own too, which loopy's bounds check reads.
    import pymbolic.primitives as prim
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(masked_then_shifted, evaluate_annotations(masked_then_shifted))
    schedule = Schedule(term).affine(
        "[n] -> { S0[i] -> [j] : j = i; S1[i] -> [j] : j = i + n }"
    )
    assert [f.status.value for f in schedule.facts()] == ["decided", "decided"]
    insns = {insn.id: insn for insn in schedule.kernel.default_entrypoint.instructions}
    image, guarded = sorted(insns["S0"].predicates, key=lambda p: "mask" in str(p))
    assert "mask" not in str(image)
    assert isinstance(guarded, prim.LogicalAnd)
    assert guarded.children[0] == image
    assert "mask" in str(guarded.children[1])
    for n in (1, 4, 7):
        mask = np.arange(n) % 2
        x = np.arange(1.0, n + 1.0)
        out = run(schedule, mask=mask, x=x, y=np.zeros(n), z=np.zeros(n))
        assert np.array_equal(out["y"], np.where(mask > 0, 2.0 * x, 0.0)), n
        assert np.array_equal(out["z"], x + 1.0), n


def triangle_then_scaled(
    a: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """A sum over a triangle's row, then the sum scaled."""
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in Fin[i + 1])
        z[i] = 2.0 * y[i]


def test_a_reduction_nested_in_the_loop_moves_with_its_statement() -> None:
    # The sum's domain names i as its bound, so it is nested in the loop and
    # moves along the map of the statement it belongs to, S0's, and not S1's.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(triangle_then_scaled, evaluate_annotations(triangle_then_scaled))
    schedule = Schedule(term).affine(
        "{ S0[i] -> [k] : k = 2i; S1[i] -> [k] : k = 2i + 1 }"
    )
    assert [f.status.value for f in schedule.facts()] == ["decided", "decided"]
    for n in (1, 3, 6):
        a = np.random.default_rng(n).standard_normal((n, n))
        want = np.array([sum(a[i, j] for j in range(i + 1)) for i in range(n)])
        out = run(schedule, a=a, y=np.zeros(n), z=np.zeros(n))
        assert np.array_equal(out["y"], want), n
        assert np.array_equal(out["z"], 2.0 * want), n


def ragged_two_in_fiber(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """Two row sums in one fiber loop."""
    for r in y.dom:
        for j in val.dom[r]:
            y[r] = y[r] + val[r, j]
            z[r] = z[r] + 2.0 * val[r, j]


def test_two_statements_of_one_fiber_cannot_move_by_different_maps() -> None:
    # The fiber is one loopy domain nested in the row, and the statements in
    # it would each need one of their own. The casts are decided; the kernel
    # is out of reach, and says why.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_two_in_fiber, evaluate_annotations(ragged_two_in_fiber))
    schedule = Schedule(term).affine(
        "{ S0[r] -> [q] : q = 2r; S1[r] -> [q] : q = 2r + 1 }"
    )
    assert [f.status.value for f in schedule.facts()] == [
        "decided",
        "decided",
        "refuted",
    ]
    ok, reason = schedule.buildable
    assert not ok
    assert "holds S0, S1, which move by different maps" in reason
    assert schedule.kernel is None


def ragged_two_fibers(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """Two row sums, each in a fiber of its own."""
    for r in y.dom:
        for j in val.dom[r]:
            y[r] = y[r] + val[r, j]
        for k in val.dom[r]:
            z[r] = z[r] + 2.0 * val[r, k]


def test_two_fibers_of_one_row_cannot_move_by_different_maps() -> None:
    # Each fiber is a domain of its own, but one instruction computes the
    # row's length for both, once per row, and it cannot run at the points of
    # two maps. Moved alike, the two are one map, and the kernel computes.
    from lanky.terms import evaluate_annotations

    from loopty.ir.arr import Arr as RuntimeArr
    from loopty.ir.trace import trace

    term = trace(ragged_two_fibers, evaluate_annotations(ragged_two_fibers))
    apart = Schedule(term).affine(
        "{ S0[r] -> [q] : q = 2r; S1[r] -> [q] : q = 2r + 1 }"
    )
    assert [f.status.value for f in apart.facts()] == ["decided"] * 2 + ["refuted"]
    ok, reason = apart.buildable
    assert not ok
    assert "bounds loops whose statements move by different maps" in reason
    assert apart.kernel is None

    alike = Schedule(term).affine("{ S0[r] -> [q] : q = r; S1[r] -> [q] : q = r }")
    assert alike.buildable == (True, "")
    counts = [2, 0, 3, 1, 4]
    out = run(
        alike,
        cnt=RuntimeArr.from_numpy(np.array(counts, dtype=np.int64)),
        val=RuntimeArr.ragged(counts, values=np.arange(1.0, 11.0)),
        y=np.zeros(5),
        z=np.zeros(5),
    )
    want = np.array([3.0, 0.0, 3.0 + 4.0 + 5.0, 6.0, 7.0 + 8.0 + 9.0 + 10.0])
    assert np.array_equal(out["y"], want)
    assert np.array_equal(out["z"], 2.0 * want)


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ("{ S0[t] -> [k] : k = 2t }", "S1 runs in t and is given no map"),
        (
            "{ S0[t] -> [k] : k = 2t; S1[t] -> [m] : m = 2t + 1 }",
            r"the map of S1 takes \[t\] to \[m\] and the map of S0 takes \[t\]",
        ),
        (
            "{ S0[t] -> [k] : k = 2t; [t] -> [k] : k = 2t + 1 }",
            "some maps name a statement and some do not",
        ),
        ("{ S0[t] -> [k] : k = 2t; S2[t] -> [k] : k = 1 }", "S2 is not a statement"),
        # isl keeps these two maps of S0 apart, since their spaces differ; one
        # of them used to be dropped without a word, and the step recorded
        # both.
        (
            "{ S0[t] -> [k] : k = 2t; S0[t] -> [k, m, o] : k = t; "
            "S1[t] -> [k] : k = 2t + 1 }",
            "S0 is given two maps",
        ),
        (
            "{ [t] -> [k] : k = 2t; [t, u] -> [k] : k = t }",
            "take or make different numbers of loops",
        ),
    ],
)
def test_maps_per_statement_have_to_cover_the_loop_alike(
    mapping: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Schedule(ht.coupled_pair_term()).affine(mapping)


def test_maps_per_statement_move_statements_that_run_in_all_their_loops() -> None:
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(ragged_row_totals, evaluate_annotations(ragged_row_totals))
    # a map per statement names it by its id, and the message by both
    with pytest.raises(
        ValueError, match=r"S0 \(y\[r\] = 0\.0, test_schedule\.py:\d+\) runs in r but"
    ):
        Schedule(term).affine(
            "{ S0[r, j] -> [q, k] : q = r and k = j; "
            "S1[r, j] -> [q, k] : q = r and k = j }"
        )
    with pytest.raises(ValueError, match=r"S0 \(y\[r\] = 0\.0, .*\) does not run in j"):
        Schedule(term).affine("{ S0[j] -> [k] : k = j; S1[j] -> [k] : k = j }")
    with pytest.raises(ValueError, match="have to take the same loops"):
        Schedule(term).affine(
            "{ S0[r] -> [q] : q = r; S1[r, j] -> [q, k] : q = r and k = j }"
        )


# }}}


# }}}


# {{{ retargeting


def test_retargeting_to_the_same_target_is_the_same_schedule() -> None:
    schedule = Schedule(ht.transpose_term()).split(TRANSPOSE.i, 4)
    assert schedule.retarget("c") is schedule


def test_retargeting_replays_every_step_and_checks_it_again() -> None:
    # The casts are about meaning, so they answer the same way; what changes is
    # the lowering they are checked against, and the buildability question.
    schedule = (
        Schedule(ht.transpose_term(), sizes={"n": 4, "m": 4})
        .split(TRANSPOSE.i, 4)
        .interchange(TRANSPOSE.j, TRANSPOSE.i.outer)
    )
    other = schedule.retarget("c-source")

    assert other is not schedule
    assert other.target == "c-source"
    assert other.history == schedule.history
    assert other.order == schedule.order
    assert other.sizes == schedule.sizes
    assert [fact.kind for fact in other.facts()] == [
        fact.kind for fact in schedule.facts()
    ]
    assert all(fact.status.value == "decided" for fact in other.facts())
    assert all(fact.provenance["target"] == "c-source" for fact in other.facts())


def test_retargeting_carries_the_example_inputs() -> None:
    arrays = ht.csr_example()
    schedule = Schedule(ht.spmv_term()).example(**arrays)
    assert set(schedule.retarget("c-source").examples) == set(arrays)


def test_a_schedule_of_a_schedule_starts_from_its_steps_and_target() -> None:
    # Schedule(source) read a schedule for its term and nothing else, so the
    # split was dropped without a word, a further split split the original
    # loop, and loopty run compared the outer schedule, a schedule of the
    # kernel alone, with the kernel (#135). It is the inner one, built again:
    # its steps replayed and checked again, its target, sizes and examples.
    arrays = {"a": np.arange(12.0).reshape(3, 4), "b": np.zeros((4, 3))}
    inner = (
        Schedule(ht.transpose_term(), sizes={"n": 4, "m": 4})
        .split(TRANSPOSE.i, 4)
        .interchange(TRANSPOSE.j, TRANSPOSE.i.outer)
        .example(**arrays)
    )
    outer = Schedule(inner)
    assert outer is not inner
    assert outer.key == inner.key
    assert outer.history == inner.history
    assert outer.order == inner.order == ("j", "i_inner", "i_outer")
    assert outer.sizes == inner.sizes
    assert set(outer.examples) == set(arrays)
    assert [(fact.id, fact.status.value) for fact in outer.facts()] == [
        (fact.id, fact.status.value) for fact in inner.facts()
    ]
    assert emit_code(outer) == emit_code(inner)
    # A step after it acts on the inner schedule's loops.
    with pytest.raises(ValueError, match="split\\(transpose.i, 4\\) replaced"):
        outer.split(TRANSPOSE.i, 2)
    again = outer.split(TRANSPOSE.i.inner, 2)
    assert again.key == inner.split(TRANSPOSE.i.inner, 2).key
    # Its target is the inner one's, unless another is given, which replays
    # the steps there as retarget does.
    other = Schedule(ht.transpose_term(), target="c-source").split(TRANSPOSE.i, 4)
    assert Schedule(other).target == "c-source"
    assert Schedule(other).key == other.key
    assert Schedule(inner, target="c-source").key == inner.retarget("c-source").key
    # With no steps it is a schedule of the kernel, as #75 and #98 have it.
    assert Schedule(Schedule(ht.transpose_term())).key == (
        Schedule(ht.transpose_term()).key
    )


# }}}


# {{{ what the target can build


def test_a_hardware_axis_inside_a_ragged_fiber_is_reported_not_thrown() -> None:
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import UnbuildableSchedule

    schedule = (
        Schedule(ht.spmv_term())
        .split(SPMV.j, 32)
        .tag(SPMV.j.inner, "l.0")
    )
    ok, reason = schedule.buildable
    assert not ok
    assert "ragged fiber" in reason and "hardware axis" in reason

    (fact,) = [f for f in schedule.facts() if f.kind == "buildable"]
    assert fact.status.value == "refuted"
    assert fact.decided_by == "loopy-target"
    assert fact.provenance["detail"] == reason

    with pytest.raises(UnbuildableSchedule, match="ragged fiber"):
        LoopyExecutor().run(schedule, **ht.csr_example())


def test_a_reduction_split_across_parallel_and_sequential_inames_is_reported():
    # A dense reduction, so the ragged rule cannot be what refuses it: what is
    # wrong is that half the reduction is parallel and half is not, which loopy
    # refuses in code generation.
    term = ht.spmv_term()
    dense_domain = isl.Set("[n, k] -> { [r, j] : 0 <= r < n and 0 <= j < k }")
    reduction = dataclasses.replace(
        reductions_of(term.stmts[0].expr)[0], domain=dense_domain
    )
    stmt = dataclasses.replace(term.stmts[0], expr=reduction)
    # ``k`` is a size of the term, so the fiber is *not* data dependent and the
    # ragged rule cannot fire.
    dense = dataclasses.replace(
        term, name="spmv_dense", stmts=(stmt,), sizes=("n", "m", "k")
    )

    schedule = Schedule(dense).split(scope(dense).j, 8).tag(scope(dense).j.inner, "l.0")
    ok, reason = schedule.buildable
    assert not ok
    assert "in parallel" in reason and "in sequence" in reason


def test_a_schedule_the_target_can_build_says_so_and_carries_no_extra_fact(
    plain_opencl,
):
    schedule = Schedule(ht.spmv_term(), target="opencl").tag(SPMV.r, "g.0")
    assert schedule.buildable == (True, "")
    assert not [f for f in schedule.facts() if f.kind == "buildable"]
    schedule.require_buildable()


# }}}


# {{{ what a refuted cast fact says


def refused(step) -> IllegalCast:
    """The refusal ``step()`` raises."""
    with pytest.raises(IllegalCast) as caught:
        step()
    return caught.value


def collapsed() -> IllegalCast:
    """The refusal of a map that sends every ``i`` to 0."""
    schedule = Schedule(ht.jacobi_term())
    return refused(
        lambda: schedule.affine("{ [t, i] -> [t2, i2] : t2 = t and i2 = 0 }")
    )


def test_a_refused_cast_carries_its_message_as_the_reason() -> None:
    # lanky prints a refuted fact's ``reason`` under its REFUTED line, and a
    # cast fact used to carry its explanation as ``detail`` alone, which only
    # the JSON ledger shows. The reason is the message of the IllegalCast, so
    # the fact and the exception say the same thing.
    stencil = Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16})
    exact = Schedule(ht.spmv_term(exactness="exact"))
    refusals = {
        "monotone": refused(lambda: stencil.tile(JACOBI.t, JACOBI.i, 8, 8)),
        "bijective": collapsed(),
        "realize": refused(lambda: exact.realize(SPMV_EXACT.y, tree=True)),
        "tag": refused(
            lambda: exact.split(SPMV_EXACT.j, 2).tag(SPMV_EXACT.j.inner, "l.0")
        ),
    }
    for exc in refusals.values():
        assert exc.fact.status.value == "refuted"
        assert exc.fact.provenance["reason"] == exc.summary
        assert str(exc).splitlines()[0] == exc.summary
        # ``detail`` stays, in the oracle's own words.
        assert exc.fact.provenance["detail"]
    assert refusals["monotone"].fact.provenance["reason"].endswith(
        "scheduled earlier (at nt=16, nx=16, as hinted)"
    )


def test_a_refused_cast_carries_a_witness_exactly_when_isl_gave_one() -> None:
    stencil = Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16})
    backwards = refused(lambda: stencil.tile(JACOBI.t, JACOBI.i, 8, 8))
    assert backwards.fact.provenance["witness"] == backwards.witness
    (source_id, _), (sink_id, _), params = backwards.fact.provenance["witness"]
    assert source_id == sink_id == "S0"
    assert params == {"nt": 16, "nx": 16}

    flattened = collapsed()
    first, second = flattened.fact.provenance["witness"]
    assert first != second
    assert flattened.fact.provenance["witness"] == flattened.witness

    # Exactness is not a question for isl, so there is no point to show.
    exact = Schedule(ht.spmv_term(exactness="exact"))
    tree = refused(lambda: exact.realize(SPMV_EXACT.y, tree=True))
    assert tree.witness is None
    assert "witness" not in tree.fact.provenance


def test_a_schedule_the_target_cannot_build_gives_the_limit_as_the_reason() -> None:
    schedule = (
        Schedule(ht.spmv_term())
        .split(SPMV.j, 32)
        .tag(SPMV.j.inner, "l.0")
    )
    (fact,) = [f for f in schedule.facts() if f.kind == "buildable"]
    assert fact.provenance["reason"] == schedule.buildable[1]
    assert "witness" not in fact.provenance
    # A decided fact is explained by nothing, because nothing needs explaining.
    assert all(
        "reason" not in f.provenance for f in schedule.facts() if f is not fact
    )


def test_lanky_prints_the_reason_of_every_refuted_cast_fact() -> None:
    # What ``lanky check`` and ``loopty run`` print under a REFUTED line. The
    # exactness and buildable facts used to come out as ``no witness
    # recorded``, and the others with nothing under them at all.
    from lanky.cli import refutation_lines

    stencil = Schedule(ht.jacobi_term(), sizes={"nt": 16, "nx": 16})
    exact = Schedule(ht.spmv_term(exactness="exact"))
    unbuildable = (
        Schedule(ht.spmv_term())
        .split(SPMV.j, 32)
        .tag(SPMV.j.inner, "l.0")
    )
    facts = [
        refused(lambda: stencil.tile(JACOBI.t, JACOBI.i, 8, 8)).fact,
        collapsed().fact,
        refused(lambda: exact.realize(SPMV_EXACT.y, tree=True)).fact,
        *[f for f in unbuildable.facts() if f.kind == "buildable"],
    ]
    assert len(facts) == 4
    for fact in facts:
        lines = refutation_lines(fact)
        assert fact.provenance["reason"] in lines
        assert "no witness recorded" not in lines


# }}}


# {{{ an access indexed by a size (#110)


def last_then_all(x: Arr[Fin[n], Real]):  # noqa: F821
    """The kernel of #110: the last cell, then every cell."""
    x[x.dom.size - 1] = 0.0
    for i in x.dom:
        x[i] = x[i] + 1.0


def into_the_last(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """Every iteration adds into the last cell of ``y``."""
    for i in x.dom:
        y[y.dom.size - 1] = y[y.dom.size - 1] + x[i]


def last_offset_beside_rows(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    off: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The last offset, which starts no row, stored before the rows are summed."""
    off[cnt.dom.size] = off[cnt.dom.size - 1] + cnt[cnt.dom.size - 1]
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])


def test_a_schedule_of_an_access_indexed_by_a_size_is_built() -> None:
    # The pairs of instances that touch one cell named the size n, which the
    # map did not declare, and isl read the text as a syntax error (#110).
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(last_then_all, evaluate_annotations(last_then_all))
    schedule = Schedule(term, sizes={"n": 6}).split(scope(term).i, 2)
    assert {fact.kind: fact.status.value for fact in schedule.facts()} == {
        "bijective": "decided",
        "monotone": "decided",
    }


def test_a_dependence_through_a_cell_a_size_names_is_found() -> None:
    # Every instance adds into y[n - 1]: run in parallel, the sums race. The
    # additions are updates, which need no order, so the refusal is of two of
    # them on two work items, with the fix.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(into_the_last, evaluate_annotations(into_the_last))
    schedule = Schedule(term, sizes={"n": 4})
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(scope(term).i, "g.0")
    message = str(caught.value)
    assert message.startswith(
        "tag(into_the_last.i, 'g.0') illegal: y[y.dom.size - 1] = "
        f"y[y.dom.size - 1] + x[i] ({where(into_the_last, 'y[y.dom.size - 1] =')}) "
        "at i="
    )
    assert "both update y[3]" in message
    assert message.splitlines()[0].endswith(
        "with atomic(into_the_last.y) before this step"
    )
    assert caught.value.fact.kind == "disjoint-writes"
    assert caught.value.fact.status.value == "refuted"


def test_a_write_of_the_last_offset_beside_a_ragged_read_is_scheduled() -> None:
    # off[n] starts no row, so the rows read no cell it writes, and the loop
    # over them is parallel; the map of the write named n, as above.
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(last_offset_beside_rows, evaluate_annotations(last_offset_beside_rows))
    schedule = Schedule(term, sizes={"n": 3}).tag(scope(term).r, "g.0")
    casts = {
        fact.kind: fact.status.value
        for fact in schedule.facts()
        if fact.kind in ("bijective", "monotone")
    }
    assert casts == {"bijective": "decided", "monotone": "decided"}


def chain_over_s(x: Arr[Fin[s], Real]):  # noqa: F821
    """Each cell adds the one before it, over a size named like a dimension."""
    for i in x.dom:
        x[i] = x[i] + x[i - 1]


def into_the_last_of_x0(x: Arr[Fin[x0], Real], y: Arr[Fin[x0], Real]):  # noqa: F821
    """Every iteration adds into the last cell of ``y``, of a size named x0."""
    for i in x.dom:
        y[y.dom.size - 1] = y[y.dom.size - 1] + x[i]


@pytest.mark.parametrize(
    ("fn", "size", "cell", "start", "end"),
    [
        (
            chain_over_s,
            "s",
            "x[2]",
            f"x[i] = x[i] + x[i - 1] ({where(chain_over_s, 'x[i] = ')}) at i=",
            "scheduled earlier (at s=4, as hinted)",
        ),
        (
            into_the_last_of_x0,
            "x0",
            "y[3]",
            "y[y.dom.size - 1] = y[y.dom.size - 1] + x[i] "
            f"({where(into_the_last_of_x0, 'y[y.dom.size - 1] =')}) at i=",
            "(at x0=4, as hinted), and the loop into_the_last_of_x0.i on g.0 runs "
            "them on two work items, so one can overwrite what the other added; "
            "make the updates atomic, with atomic(into_the_last_of_x0.y) before "
            "this step",
        ),
    ],
)
def test_a_size_named_like_a_dimension_keeps_its_dependences(
    fn, size, cell, start, end
) -> None:
    # The map of the pairs that touch one cell declares the sizes, and isl
    # reads a dimension named like one as that parameter: the statement's
    # index ``s = 0`` became a constraint on the size, and every dependence of
    # a kernel over Fin[s] was empty. The tag was refused only by flow's
    # dependences, with no pair of instances to name. The dimensions are
    # primed now, which no size can be (#110).
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    term = trace(fn, evaluate_annotations(fn))
    schedule = Schedule(term, sizes={size: 4})
    with pytest.raises(IllegalCast) as caught:
        schedule.tag(scope(term).i, "g.0")
    message = str(caught.value)
    assert message.startswith(f"tag({fn.__name__}.i, 'g.0') illegal: {start}")
    assert cell in message
    assert message.splitlines()[0].endswith(end)
    (source_id, _source), (sink_id, _sink), params = caught.value.witness
    assert source_id == sink_id == "S0"
    assert params == {size: 4}


# }}}
