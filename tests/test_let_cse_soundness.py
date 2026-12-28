"""Regression tests for ``loopty.let(...)`` CSE soundness and ``_find_probes`` quota."""

# ruff: noqa: F821
from __future__ import annotations

import gc
import time

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
import pytest

from loopty import (
    Arr,
    Fin,
    Int,
    Real,
    Schedule,
    kernel,
    let,
    reduce_max,
    reduce_sum,
)
from loopty.backends.executor import emit_code
from loopty.backends.lower import _Keys, _ReplaceExprByKey
from loopty.math import where
from loopty.verify.isl_quota import ENV_ISL_MAX_OPS

pytest.importorskip("loopy")


def test_keys_survives_intermediate_gc_and_id_reuse() -> None:
    """``_Keys`` must never return a stale key when CPython reuses freed ``id()``s."""
    key = _Keys()
    keys_seen: set[int] = set()
    # Repeatedly build and discard short-lived subscript ASTs so CPython reuses
    # memory addresses; every distinct array name must still receive a fresh key.
    for idx in range(200):
        ephemeral = prim.Subscript(
            prim.Variable(f"arr_{idx}"),
            (prim.Variable("qi"),),
        )
        k = key(ephemeral)
        assert k not in keys_seen, f"stale id() collision at idx={idx}: key={k}"
        keys_seen.add(k)
        del ephemeral
    gc.collect()

    # Exact pattern from ``_hoist_lets``: replace one expression by key, then key
    # newly constructed expressions referencing the replacement variable.
    k_b = key(prim.Subscript(prim.Variable("query_boxes"), (prim.Variable("qi"),)))
    s2 = prim.Sum(
        (
            prim.Subscript(
                prim.Variable("box_levels"),
                (prim.Subscript(prim.Variable("query_boxes"), (prim.Variable("qi"),)),),
            ),
            prim.Subscript(prim.Variable("query_boxes"), (prim.Variable("qi"),)),
        )
    )
    rewritten = _ReplaceExprByKey(k_b, "let_S0_0", key)(s2)
    lev_sub = rewritten.children[0]
    assert key(lev_sub) != k_b
    assert key(rewritten) != key(lev_sub)
    assert key(prim.Variable("let_S0_0")) != key(lev_sub)


def test_sibling_lets_indexing_different_arrays_with_same_let_index() -> None:
    """Sibling ``let``s sharing one index ``let`` (Morton traversal pattern)."""

    @kernel(non_polyhedral=True)
    def sibling_lets(
        query_boxes: Arr[Fin[m], Int],
        box_cx: Arr[Fin[n], Real],
        box_cy: Arr[Fin[n], Real],
        box_levels: Arr[Fin[n], Int],
        out_x: Arr[Fin[m], Real],
        out_y: Arr[Fin[m], Real],
        out_l: Arr[Fin[m], Int],
    ):
        for qi in out_x.dom:
            b = let(query_boxes[qi])
            cx = let(box_cx[b])
            cy = let(box_cy[b])
            lev = let(box_levels[b])
            out_x[qi] = cx + cy + lev
            out_y[qi] = cy * 2.0 + cx
            out_l[qi] = lev + b

    code = emit_code(Schedule(sibling_lets, target="c"))
    assert "let_S0_0 = query_boxes[qi];" in code, code
    assert "box_cx[let_S0_0]" in code, code
    assert "box_cy[let_S0_0]" in code, code
    assert "box_levels[let_S0_0]" in code, code
    # None of the array reads may be indexed by another sibling's temporary.
    assert "box_cy[let_S0_1]" not in code, code
    assert "box_cy[let_S0_2]" not in code, code
    assert "box_cy[let_S0_3]" not in code, code

    query_boxes = np.array([3, 1, 4, 0, 2, 5], dtype=np.int64)
    box_cx = np.array([10.5, 20.25, 30.75, 40.125, 50.5, 60.0], dtype=np.float64)
    box_cy = np.array([-1.0, -2.5, -3.25, -4.75, -5.5, -6.125], dtype=np.float64)
    # Deliberately distinct from ``query_boxes`` (while still in-bounds)
    # so substituting ``lev`` for ``b`` immediately produces wrong values.
    box_levels = np.array([2, 0, 5, 1, 3, 4], dtype=np.int64)

    ox_nat = np.zeros_like(query_boxes, dtype=np.float64)
    oy_nat = np.zeros_like(query_boxes, dtype=np.float64)
    ol_nat = np.zeros_like(query_boxes, dtype=np.int64)
    sibling_lets(query_boxes, box_cx, box_cy, box_levels, ox_nat, oy_nat, ol_nat)

    ox_c = np.zeros_like(ox_nat)
    oy_c = np.zeros_like(oy_nat)
    ol_c = np.zeros_like(ol_nat)
    Schedule(sibling_lets, target="c").compiled()(
        query_boxes=query_boxes,
        box_cx=box_cx,
        box_cy=box_cy,
        box_levels=box_levels,
        out_x=ox_c,
        out_y=oy_c,
        out_l=ol_c,
    )

    np.testing.assert_allclose(ox_c, ox_nat, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(oy_c, oy_nat, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(ol_c, ol_nat)

    # Also cross-check directly against NumPy indexing.
    np.testing.assert_allclose(
        ox_c, box_cx[query_boxes] + box_cy[query_boxes] + box_levels[query_boxes]
    )
    np.testing.assert_allclose(oy_c, box_cy[query_boxes] * 2.0 + box_cx[query_boxes])
    np.testing.assert_array_equal(ol_c, box_levels[query_boxes] + query_boxes)


def test_chained_and_duplicate_lets_across_statements() -> None:
    """Multi-level chained ``let``s and duplicate ``let``s stay in bottom-up order."""

    @kernel(non_polyhedral=True)
    def chained_lets(
        idx1: Arr[Fin[m], Int],
        idx2: Arr[Fin[n], Int],
        vals: Arr[Fin[n], Real],
        scale: Arr[Fin[n], Real],
        out1: Arr[Fin[m], Real],
        out2: Arr[Fin[m], Real],
        out3: Arr[Fin[m], Real],
    ):
        for i in out1.dom:
            a = let(idx1[i])
            b = let(idx2[a])
            c = let(vals[b] + scale[a])
            d = let(c * c + vals[a])
            # Duplicate let with a fresh Python AST node after parent ``d``.
            c_dup = let(vals[b] + scale[a])
            out1[i] = d + c_dup
            out2[i] = c * 3.0 - vals[a]
            out3[i] = d - c + b

    idx1 = np.array([2, 0, 4, 1, 3], dtype=np.int64)
    idx2 = np.array([4, 3, 2, 1, 0], dtype=np.int64)
    vals = np.array([1.25, -2.5, 3.75, 0.5, -4.0], dtype=np.float64)
    scale = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)

    o1_nat, o2_nat, o3_nat = (np.zeros(5) for _ in range(3))
    chained_lets(idx1, idx2, vals, scale, o1_nat, o2_nat, o3_nat)

    o1_c, o2_c, o3_c = (np.zeros(5) for _ in range(3))
    Schedule(chained_lets, target="c").compiled()(
        idx1=idx1, idx2=idx2, vals=vals, scale=scale, out1=o1_c, out2=o2_c, out3=o3_c
    )
    np.testing.assert_allclose(o1_c, o1_nat, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(o2_c, o2_nat, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(o3_c, o3_nat, rtol=1e-13, atol=1e-13)


def test_let_hoisted_outside_reduce_max_and_reduce_sum() -> None:
    """Loop-invariant ``let`` bindings used inside reductions hoist out cleanly."""

    @kernel(non_polyhedral=True)
    def lets_in_reductions(
        query_boxes: Arr[Fin[m], Int],
        box_cx: Arr[Fin[n + 1], Real],
        box_cy: Arr[Fin[n + 1], Real],
        out_max: Arr[Fin[m], Real],
        out_sum: Arr[Fin[m], Real],
    ):
        for qi in out_max.dom:
            b = let(query_boxes[qi])
            cx = let(box_cx[b])
            cy = let(box_cy[b])
            out_max[qi] = reduce_max(
                abs(cx - box_cx[j]) + abs(cy - box_cy[j]) for j in box_cx.dom
            )
            out_sum[qi] = reduce_sum(
                (cx - box_cx[j]) * (cy - box_cy[j]) for j in box_cx.dom
            )

    code = emit_code(Schedule(lets_in_reductions, target="c"))
    assert "let_S0_0 = query_boxes[qi];" in code, code
    assert "box_cx[let_S0_0]" in code, code
    assert "box_cy[let_S0_0]" in code, code
    # Both reductions should reference hoisted temporaries instead of re-indexing.
    assert code.count("query_boxes[qi]") == 1, code

    query_boxes = np.array([2, 0, 3, 1], dtype=np.int64)
    box_cx = np.array([0.0, 1.5, -2.0, 4.25], dtype=np.float64)
    box_cy = np.array([1.0, -3.5, 2.25, 0.5], dtype=np.float64)

    m_nat, s_nat = np.zeros(4), np.zeros(4)
    lets_in_reductions(query_boxes, box_cx, box_cy, m_nat, s_nat)

    m_c, s_c = np.zeros(4), np.zeros(4)
    Schedule(lets_in_reductions, target="c").compiled()(
        query_boxes=query_boxes,
        box_cx=box_cx,
        box_cy=box_cy,
        out_max=m_c,
        out_sum=s_c,
    )
    np.testing.assert_allclose(m_c, m_nat, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(s_c, s_nat, rtol=1e-13, atol=1e-13)


def test_let_in_where_and_reduce_max_never_reads_uninitialized_temp() -> None:
    """A ``let`` in both a ``where`` arm and a reduction must hoist unconditionally."""

    @kernel(non_polyhedral=True)
    def where_plus_reduce(
        query_boxes: Arr[Fin[m], Int],
        box_cx: Arr[Fin[n + 1], Real],
        cond: Arr[Fin[m], Int],
        out: Arr[Fin[m], Real],
    ):
        for qi in out.dom:
            b = let(query_boxes[qi])
            cx = let(box_cx[b])
            out[qi] = where(cond[qi] > 0, cx, 0.0) + reduce_max(
                cx + box_cx[j] for j in box_cx.dom
            )

    code = emit_code(Schedule(where_plus_reduce, target="c"))
    assert "let_S0_0 = query_boxes[qi];" in code, code
    # Hoisted let must NOT be gated by ``cond[qi] > 0`` since reduce_max reads it too.
    assert "if (cond[qi] > 0)\n      let_S0_0" not in code, code

    query_boxes = np.array([3, 1, 0, 2, 3], dtype=np.int64)
    box_cx = np.array([1.0, 10.0, 100.0, 1000.0], dtype=np.float64)
    # First entry has cond <= 0, which previously read uninitialized stack memory!
    cond = np.array([0, 1, 0, 1, 0], dtype=np.int64)

    out_nat = np.zeros(5)
    where_plus_reduce(query_boxes, box_cx, cond, out_nat)
    out_c = np.zeros(5)
    Schedule(where_plus_reduce, target="c").compiled()(
        query_boxes=query_boxes, box_cx=box_cx, cond=cond, out=out_c
    )
    np.testing.assert_allclose(out_c, out_nat, rtol=1e-13, atol=1e-13)


def test_let_referencing_reduction_iname_is_not_mis_hoisted() -> None:
    """A ``let`` depending on a reduction binder must stay inside the reduction."""

    @kernel
    def inner_let(
        x: Arr[Fin[m], Fin[n + 1], Real],
        out: Arr[Fin[m], Real],
    ):
        for i in out.dom:
            out[i] = reduce_sum(
                let(x[i, j] * x[i, j]) + let(x[i, j] * x[i, j]) for j in x.dom[i]
            )

    x = np.arange(1.0, 13.0).reshape(3, 4)
    out_nat = np.zeros(3)
    inner_let(x, out_nat)
    out_c = np.zeros(3)
    Schedule(inner_let, target="c").compiled()(x=x, out=out_c)
    np.testing.assert_allclose(out_c, out_nat, rtol=1e-13, atol=1e-13)


def test_let_in_where_condition_and_guarded_branch_and_widened_index() -> None:
    """Guarded ``let`` under ``if b >= 0`` ternary and widened subscript ``let``."""

    @kernel(non_polyhedral=True)
    def guarded_and_widened(
        query_boxes: Arr[Fin[m], Int],
        box_cx: Arr[Fin[n + 1], Real],
        out_guard: Arr[Fin[m], Real],
        out_mod: Arr[Fin[m], Real],
    ):
        for qi in out_guard.dom:
            b = let(query_boxes[qi])
            out_guard[qi] = let(box_cx[b]) if b >= 0 else -1.0
            idx = let((qi * qi) % box_cx.dom.size)
            out_mod[qi] = box_cx[idx] + idx

    query_boxes = np.array([-1, 2, -1, 0, 3], dtype=np.int64)
    box_cx = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64)

    code = emit_code(Schedule(guarded_and_widened, target="c"))
    assert "let_S0_0 = query_boxes[qi];" in code, code
    assert "if (let_S0_0 >= 0)" in code, code

    og_nat, om_nat = np.zeros(5), np.zeros(5)
    guarded_and_widened(query_boxes, box_cx, og_nat, om_nat)
    og_c, om_c = np.zeros(5), np.zeros(5)
    Schedule(guarded_and_widened, target="c").compiled()(
        query_boxes=query_boxes, box_cx=box_cx, out_guard=og_c, out_mod=om_c
    )
    np.testing.assert_allclose(og_c, og_nat, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(om_c, om_nat, rtol=1e-13, atol=1e-13)


def test_find_probes_respects_isl_quota_on_nested_hash_subscript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``Compiled._find_probes()`` must not hang on nested floor-div/mod subscripts."""

    @kernel
    def nested_hash_subscript(
        table: Arr[Fin[64], Real],
        out: Arr[Fin[n], Real],
    ):
        for i in out.dom:
            h1 = (i * 17) // 13 + (i % 7) * 19
            h2 = ((h1 // 5) % 11 + (h1 % 17) * 3) // 2
            h3 = ((h2 // 3) % 23 + (h1 // 29) % 31) % 64
            out[i] = table[h3]

    monkeypatch.setenv(ENV_ISL_MAX_OPS, "50")
    t0 = time.perf_counter()
    comp = Schedule(nested_hash_subscript, target="c").compiled()
    elapsed = time.perf_counter() - t0

    assert elapsed < 10.0, f"compiled() took {elapsed:.2f}s under tiny ISL quota"
    # Quota exhaustion must degrade cleanly to conservative runtime checks (None).
    assert comp._term.access_check_sizes is None
    # Default ISL context must remain clean and usable afterward.
    assert isl.DEFAULT_CONTEXT.get_max_operations() == 0
    s = isl.Set.read_from_str(isl.DEFAULT_CONTEXT, "{ [k] : 0 <= k < 4 }")
    assert s.count_val().to_python() == 4

    # Compiled kernel still executes accurately against native Python.
    table = np.arange(64, dtype=np.float64) * 1.25
    out_nat = np.zeros(16, dtype=np.float64)
    out_c = np.zeros(16, dtype=np.float64)
    nested_hash_subscript(table, out_nat)
    with pytest.warns(UserWarning):
        comp(table=table, out=out_c)
    np.testing.assert_allclose(out_c, out_nat, rtol=1e-13, atol=1e-13)
