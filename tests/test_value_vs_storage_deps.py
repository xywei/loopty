"""Tests for #828: separate value dependences from storage-reuse dependences."""
# ruff: noqa: F821 - kernel annotations bind symbolic size parameters

from __future__ import annotations

import dataclasses
import random
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
import pytest

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.ir.interpret import interpret
from loopty.schedule import rewrites
from loopty.schedule.helpers import IllegalCast
from loopty.schedule.nest import settled_nest_of

F = np.float64


# {{{ 1. Same minimal order for reused scratch vs two arrays


def test_reused_scratch_has_same_minimal_order_as_two_arrays() -> None:
    @kernel
    def reused(
        x: Arr[Fin[n], F], u: Arr[Fin[n], F], v: Arr[Fin[n], F]
    ):
        t: Arr[Fin[n], F]
        for i in x.dom:
            t[i] = 2.0 * x[i]
        for i in u.dom:
            u[i] = t[i] + 1.0
        for i in x.dom:
            t[i] = 3.0 * x[i]
        for i in v.dom:
            v[i] = t[i] + 2.0

    @kernel
    def separate(
        x: Arr[Fin[n], F], u: Arr[Fin[n], F], v: Arr[Fin[n], F]
    ):
        t0: Arr[Fin[n], F]
        t1: Arr[Fin[n], F]
        for i in x.dom:
            t0[i] = 2.0 * x[i]
        for i in u.dom:
            u[i] = t0[i] + 1.0
        for i in x.dom:
            t1[i] = 3.0 * x[i]
        for i in v.dom:
            v[i] = t1[i] + 2.0

    s_reused = Schedule(reused)
    s_separate = Schedule(separate)
    m_reused = s_reused.minimal_order()
    m_separate = s_separate.minimal_order()

    assert m_reused.value_relation is not None
    assert m_separate.value_relation is not None
    assert m_reused.value_relation.is_equal(m_separate.value_relation)
    # Reused has storage-only WAR/WAW edges; separate has none.
    assert m_reused.storage
    assert not m_separate.storage
    assert all(edge.renamable for edge in m_reused.storage)


def test_loop_carried_scratch_has_same_minimal_order_as_expanded_array() -> None:
    @kernel
    def scalar_scratch(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[1], F]
        for i in y.dom:
            t[0] = 2.0 * x[i]
            y[i] = t[0] + 1.0

    @kernel
    def expanded_scratch(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            t[i] = 2.0 * x[i]
            y[i] = t[i] + 1.0

    m_scalar = Schedule(scalar_scratch).minimal_order()
    m_expanded = Schedule(expanded_scratch).minimal_order()

    assert m_scalar.value_relation is not None
    assert m_expanded.value_relation is not None
    assert m_scalar.value_relation.is_equal(m_expanded.value_relation)
    assert m_scalar.storage
    assert not m_expanded.storage
    # In the minimal order, loop `i` is free in both kernels!
    assert "i" in m_scalar.free_loops
    assert "i" in m_expanded.free_loops
    assert m_scalar.storage_blocked_loops == {"i": ("t",)}


# }}}


# {{{ 2. Storage-only refusals name storage reuse, and succeed after rename


def test_storage_only_refusal_reports_reason_and_succeeds_after_rename() -> None:
    @kernel
    def scalar_scratch(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[1], F]
        for i in y.dom:
            t[0] = 2.0 * x[i]
            y[i] = t[0] + 1.0

    sched = Schedule(scalar_scratch)

    # Reversing `i` is forbidden ONLY by storage reuse of `t`.
    i_loop = scalar_scratch.loops.i
    n_size = scalar_scratch.sizes.n
    with pytest.raises(IllegalCast) as excinfo:
        sched.affine({i_loop: n_size - 1 - i_loop})
    msg = str(excinfo.value)
    assert "only the reuse of" in msg
    assert "sched.rename(" in msg
    assert "bytes" in msg

    # Parallelizing `i` is also forbidden ONLY by storage reuse of `t`.
    with pytest.raises(IllegalCast) as par_exc:
        sched.parallel(scalar_scratch.loops.i)
    par_msg = str(par_exc.value)
    assert "only the reuse of" in par_msg
    assert "sched.rename(" in par_msg

    # After renaming `t`, both reversing and parallelizing succeed and match!
    renamed = sched.rename(scalar_scratch.t)
    rev = renamed.affine({i_loop: n_size - 1 - i_loop})
    par = renamed.parallel(scalar_scratch.loops.i)

    x = np.arange(1.0, 9.0)
    y_ref = np.zeros_like(x)
    y_rev = np.zeros_like(x)
    y_par = np.zeros_like(x)
    sched.compiled()(x=x, y=y_ref)
    rev.compiled()(x=x, y=y_rev)
    par.compiled()(x=x, y=y_par)
    np.testing.assert_array_equal(y_rev, y_ref)
    np.testing.assert_array_equal(y_par, y_ref)


def test_multi_writer_scratch_reuse_unlocked_by_rename() -> None:
    @kernel
    def two_epochs(
        x: Arr[Fin[n], F], u: Arr[Fin[n], F], v: Arr[Fin[n], F]
    ):
        t: Arr[Fin[n], F]
        for i in x.dom:
            t[i] = 2.0 * x[i]
            u[i] = t[i] + 1.0
        for j in x.dom:
            t[j] = 3.0 * x[j]
            v[j] = t[j] + 2.0

    sched = Schedule(two_epochs)
    # Fusing with shift=-1 puts j=k ahead of i=k+1, overwriting t[k] before
    # loop i reads it: forbidden ONLY by storage reuse of t.
    with pytest.raises(IllegalCast) as excinfo:
        sched.fuse(two_epochs.loops.i, two_epochs.loops.j, shift=-1)
    msg = str(excinfo.value)
    assert "only the reuse of" in msg
    assert "sched.rename(" in msg

    # Rename gives the second epoch of `t` its own array -> fuse succeeds!
    renamed = sched.rename(two_epochs.t, name="t_second")
    fused = renamed.fuse(two_epochs.loops.i, two_epochs.loops.j, shift=-1)

    x = np.arange(1.0, 9.0)
    u_ref, v_ref = np.zeros_like(x), np.zeros_like(x)
    u_got, v_got = np.zeros_like(x), np.zeros_like(x)
    sched.compiled()(x=x, u=u_ref, v=v_ref)
    fused.compiled()(x=x, u=u_got, v=v_got)
    np.testing.assert_array_equal(u_got, u_ref)
    np.testing.assert_array_equal(v_got, v_ref)


def test_true_value_dependence_is_still_refused_and_not_blamed_on_storage() -> None:
    @kernel
    def recurrence(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        for i in y.dom:
            if i == 0:
                y[i] = x[i]
            if i > 0:
                y[i] = y[i - 1] + x[i]

    sched = Schedule(recurrence)
    with pytest.raises(IllegalCast) as excinfo:
        sched.parallel(recurrence.loops.i)
    assert "only the reuse of" not in str(excinfo.value)

    with pytest.raises(IllegalCast) as rev_exc:
        sched.affine({recurrence.loops.i: recurrence.sizes.n - 1 - recurrence.loops.i})
    assert "only the reuse of" not in str(rev_exc.value)


# }}}


# {{{ 3. Output parameter whose earlier values are only used inside


def test_rename_output_parameter_keeps_final_values_in_caller_array() -> None:
    @kernel
    def reuse_output(
        x: Arr[Fin[n], F], y: Arr[Fin[n], F], z: Arr[Fin[n], F]
    ):
        for i in y.dom:
            y[i] = 2.0 * x[i]
            z[i] = y[i] + 1.0
        for j in y.dom:
            y[j] = 3.0 * x[j]

    sched = Schedule(reuse_output)
    with pytest.raises(IllegalCast) as excinfo:
        sched.fuse(reuse_output.loops.i, reuse_output.loops.j, shift=-1)
    assert "only the reuse of" in str(excinfo.value)
    assert "sched.rename(" in str(excinfo.value)

    renamed = sched.rename(reuse_output.y, name="y_early")
    # `y` remains a caller parameter; `y_early` is a new scratch temporary.
    assert "y" in dict(renamed.term.params)
    assert "y_early" in dict(renamed.term.temporaries)

    fused = renamed.fuse(reuse_output.loops.i, reuse_output.loops.j, shift=-1)
    x = np.arange(1.0, 9.0)
    y_ref, z_ref = np.zeros_like(x), np.zeros_like(x)
    y_got, z_got = np.zeros_like(x), np.zeros_like(x)
    sched.compiled()(x=x, y=y_ref, z=z_ref)
    fused.compiled()(x=x, y=y_got, z=z_got)
    np.testing.assert_array_equal(y_got, y_ref)
    np.testing.assert_array_equal(z_got, z_ref)


def test_rename_refuses_caller_parameter_when_every_write_is_live_out() -> None:
    @kernel
    def inout_overwrite(
        x: Arr[Fin[n], F], y: Arr[Fin[n], F], z: Arr[Fin[n], F]
    ):
        for i in z.dom:
            z[i] = 2.0 * y[i]
        for j in y.dom:
            y[j] = 3.0 * x[j]

    sched = Schedule(inout_overwrite)
    with pytest.raises(IllegalCast, match="illegal"):
        sched.rename(inout_overwrite.y)


def test_rewrite_gate_refuses_buggy_rename_that_loses_parameter_final_values() -> None:
    """S1 gate: planting a bug that renames a parameter's final write fails."""
    @kernel
    def reuse_output(
        x: Arr[Fin[n], F], y: Arr[Fin[n], F], z: Arr[Fin[n], F]
    ):
        for i in y.dom:
            y[i] = 2.0 * x[i]
            z[i] = y[i] + 1.0
        for j in y.dom:
            y[j] = 3.0 * x[j]

    old = reuse_output.term
    y_type = dict(old.params)["y"]
    # Bug: rename the FINAL writer (S2) to y_bug instead of the earlier writer!
    bad_stmts = tuple(
        dataclasses.replace(
            s, assignee=dataclasses.replace(s.assignee, array="y_bug")
        )
        if idx == 2
        else s
        for idx, s in enumerate(old.stmts)
    )
    bad = dataclasses.replace(
        old,
        temporaries=(*old.temporaries, ("y_bug", y_type)),
        stmts=bad_stmts,
    )
    origins = tuple(
        (
            s.id,
            (rewrites.Origin(s.id, tuple((n, prim.Variable(n)) for n in s.inames)),),
        )
        for s in old.stmts
    )
    record = rewrites.Rewrite(
        step="rename(y)",
        stmts=origins,
        renamed=(("y", ("y", "y_bug")),),
    )
    with pytest.raises(IllegalCast, match="final values"):
        rewrites.rewritten(old, bad, record)


# }}}


# {{{ 4. Plain-words minimal_order() and #829 invariance under loop transforms


def test_minimal_order_prints_plain_words_and_is_invariant_under_skew() -> None:
    @kernel
    def rows(
        x: Arr[Fin[n], Fin[4], F],
        y: Arr[Fin[n], Fin[4], F],
        z: Arr[Fin[n], Fin[4], F],
    ):
        f: Arr[Fin[n], Fin[4], F]
        for i, a in f.dom:
            f[i, a] = 2.0 * y[i, a]
        for j, b in y.dom:
            if j > 0:
                y[j, b] = 3.0 * x[j, b]
        for k, c in z.dom:
            z[k, c] = f[k, c] + x[k, c] * y[k, c]

    s0 = Schedule(rows)
    s1 = s0.skew(rows.y.b, rows.y.j, 4)

    m0 = s0.minimal_order()
    m1 = s1.minimal_order()
    text = str(m0)
    assert "Minimal order of rows:" in text
    assert "Required by values (mathematics):" in text
    assert "Added only by storage reuse:" in text
    assert "Loops free in the minimal order:" in text

    # Value order MUST be computed on the original kernel as written (#829).
    assert m0.value_relation is not None and m1.value_relation is not None
    assert m0.value_relation.is_equal(m1.value_relation)


# }}}


# {{{ 5. Brute-force comparison on random kernels at small sizes


def _enumerate_isl_pairs(
    rel: isl.Map | None, layout: Any, sizes: dict[str, int]
) -> set[tuple[tuple[str, tuple[int, ...]], tuple[str, tuple[int, ...]]]]:
    """Enumerate concrete ``(src_inst, sink_inst)`` pairs in ``rel`` at ``sizes``."""
    if rel is None or rel.is_empty():
        return set()
    fixed = rel
    for name, val in sizes.items():
        pos = fixed.find_dim_by_name(isl.dim_type.param, name)
        if pos >= 0:
            fixed = fixed.fix_val(isl.dim_type.param, pos, val)
    if fixed.is_empty():
        return set()
    n_in = fixed.dim(isl.dim_type.in_)
    wrapped = fixed.wrap()
    pairs: set[tuple[tuple[str, tuple[int, ...]], tuple[str, tuple[int, ...]]]] = set()

    def collect(pt: isl.Point) -> None:
        coords = [
            pt.get_coordinate_val(isl.dim_type.set, k).to_python()
            for k in range(2 * n_in)
        ]
        src_sid = layout.stmt_ids[coords[0]]
        sink_sid = layout.stmt_ids[coords[n_in]]
        src_len = len(layout.coords[src_sid])
        sink_len = len(layout.coords[sink_sid])
        pairs.add(
            (
                (src_sid, tuple(coords[1 : 1 + src_len])),
                (sink_sid, tuple(coords[n_in + 1 : n_in + 1 + sink_len])),
            )
        )

    wrapped.foreach_point(collect)
    return pairs


def _brute_force_value_pairs(
    term: Any, inputs: dict[str, np.ndarray]
) -> set[tuple[tuple[str, tuple[int, ...]], tuple[str, tuple[int, ...]]]]:
    """Compute exact minimal value-flow pairs by interpreting ``term``."""
    from loopty.ir.term import commutes

    log: list[Any] = []
    copies = {k: v.copy() for k, v in inputs.items()}
    interpret(term, copies, log=log)
    comm_stmts = {s.id for s in term.stmts if commutes(s, term)}

    # Track per cell: (last_overwrite_instance | None, list_of_commuting_updates_since)
    state: dict[tuple[str, tuple[int, ...]], tuple[Any, list[Any]]] = {}
    edges: set[tuple[tuple[str, tuple[int, ...]], tuple[str, tuple[int, ...]]]] = set()

    for ev in log:
        inst = (ev.stmt, tuple(int(v) for v in ev.coords))
        cell = (ev.array, tuple(int(v) for v in ev.cell))
        if ev.kind == "read":
            if cell in state:
                last_ow, updates = state[cell]
                is_own_comm = (
                    ev.stmt in comm_stmts
                    and ev.array == term.stmt(ev.stmt).assignee.array
                )
                if is_own_comm:
                    # Commuting update's self-read depends only on last overwrite.
                    if last_ow is not None and last_ow != inst:
                        edges.add((last_ow, inst))
                else:
                    if updates:
                        for u in updates:
                            if u != inst:
                                edges.add((u, inst))
                    elif last_ow is not None and last_ow != inst:
                        edges.add((last_ow, inst))
        elif ev.kind == "write":
            if ev.stmt in comm_stmts:
                last_ow, updates = state.get(cell, (None, []))
                state[cell] = (last_ow, [*updates, inst])
            else:
                state[cell] = (inst, [])
    return edges


def _make_random_kernel(seed: int) -> tuple[Any, list[dict[str, int]]]:
    """Generate a random kernel with scratch reuse, guards, shifts, and reductions."""
    rng = random.Random(seed)
    variant = seed % 5

    if variant == 0:
        # 2-epoch scratch reuse with random shift/guard on the second write
        guard_cut = rng.choice([0, 1, 2])

        @kernel
        def k0(x: Arr[Fin[n], F], u: Arr[Fin[n], F], v: Arr[Fin[n], F]):
            t: Arr[Fin[n], F]
            for i in x.dom:
                t[i] = 2.0 * x[i]
            for i in u.dom:
                u[i] = t[i] + 1.0
            for i in x.dom:
                if i >= guard_cut:
                    t[i] = 3.0 * x[i]
            for i in v.dom:
                v[i] = t[i] + 2.0

        return k0, [{"n": 1}, {"n": 3}, {"n": 4}]

    if variant == 1:
        # Scalar scratch reused across a 1D loop, plus a second stage reading y
        shift = rng.choice([0, 1])

        @kernel
        def k1(x: Arr[Fin[n], F], y: Arr[Fin[n], F], z: Arr[Fin[n], F]):
            t: Arr[Fin[1], F]
            for i in y.dom:
                t[0] = 2.0 * x[i]
                y[i] = t[0] + 1.0
            for j in z.dom:
                if j >= shift:
                    z[j] = y[j - shift] * 2.0

        return k1, [{"n": 2}, {"n": 4}]

    if variant == 2:
        # 2D kernel with a 1D row scratch reused across outer loop `i`
        @kernel
        def k2(A: Arr[Fin[n], Fin[m], F], B: Arr[Fin[n], Fin[m], F]):
            row: Arr[Fin[m], F]
            for i in Fin[n]:
                for j in Fin[m]:
                    row[j] = 2.0 * A[i, j]
                for j in Fin[m]:
                    B[i, j] = row[j] + 1.0

        return k2, [{"n": 2, "m": 2}, {"n": 3, "m": 2}]

    if variant == 3:
        # Commuting accumulation followed by read, then overwrite and second read
        @kernel
        def k3(A: Arr[Fin[n], Fin[m], F], y: Arr[Fin[n], F], z: Arr[Fin[n], F]):
            t: Arr[Fin[n], F]
            for i in Fin[n]:
                t[i] = 0.0
                for j in Fin[m]:
                    t[i] += A[i, j]
                y[i] = t[i] + 1.0
            for i in Fin[n]:
                t[i] = 5.0
                z[i] = t[i] * 2.0

        return k3, [{"n": 2, "m": 0}, {"n": 2, "m": 3}]

    # variant == 4: output parameter overwritten + read inside + reduce_sum
    @kernel
    def k4(A: Arr[Fin[n], Fin[m], F], y: Arr[Fin[n], F], z: Arr[Fin[n], F]):
        for i in y.dom:
            y[i] = reduce_sum(A[i, j] for j in A.dom[i])
        for i in z.dom:
            z[i] = y[i] + 1.0
        for i in y.dom:
            y[i] = 2.0 * z[i]

    return k4, [{"n": 2, "m": 2}, {"n": 3, "m": 2}]


@pytest.mark.parametrize("seed", range(15))
def test_minimal_order_matches_brute_force_on_random_kernels(seed: int) -> None:
    knl, size_cases = _make_random_kernel(seed)
    term = knl.term
    nest = settled_nest_of(term)
    val_rel = nest.value_order

    for sizes in size_cases:
        inputs: dict[str, np.ndarray] = {}
        for name, typ in term.params:
            shape = tuple(
                int(sizes[str(ax)]) if str(ax) in sizes else int(ax)
                for ax in typ.axes
            )
            inputs[name] = np.ones(shape, dtype=np.float64)
        isl_pairs = _enumerate_isl_pairs(val_rel, nest.layout, sizes)
        bf_pairs = _brute_force_value_pairs(term, inputs)
        assert isl_pairs == bf_pairs, (
            f"seed={seed}, sizes={sizes}: ISL={isl_pairs - bf_pairs}, "
            f"BF={bf_pairs - isl_pairs}"
        )


# }}}
