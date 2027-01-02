# SPDX-License-Identifier: MIT
"""End-to-end regression tests for Loopty v0.20 Pilot 1 dogfooding bugfixes.

Covers all 5 downstream bugs discovered during Pilot 1 dogfooding:

1. ``StageBundle`` + ``Ragged`` (``Rows`` / ragged ``Arr``) shape validation,
   auto/explicit offsets unpacking, layout-hit re-validation, ``.bind(...)``,
   and zero user-array retention.
2. ``Schedule.scale_output`` / ``with_epilogue`` / ``with_prologue`` and
   ``Schedule.batch`` propagating and ISL-verifying ``.assume(...)`` size
   assumptions (while still rejecting invalid/insufficient assumptions and
   violated runtime calls).
3. ``Schedule(k, sizes={'par': 0})`` binding fixed size hints in
   ``StageBundle``'s ``CachedLIRCKernel`` ``CallPlan`` without overriding
   shape-inferred or explicitly passed sizes.
4. ``Schedule.scale_output(..., axis=(1, 2))`` (and 2-axis int tuples in
   ``extra_params``) parsed as 2D axis selections rather than
   ``(axis_spec, dtype)``.
5. Indirect indexing into multi-D arrays (e.g. ``pw_in_re[bs, pre, k, post]``
   with ``bs = let(s_idx[b])``) inside ``StageBundle`` / ``lower_loopy_to_lir``.
"""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from loopty import (
    Arr,
    Distinct,
    Fin,
    IllegalCast,
    Nat,
    Ragged,
    Rows,
    Schedule,
    StageBundle,
    dims,
    kernel,
    let,
    reduce_sum,
)

# ---------------------------------------------------------------------------
# Bug 1: StageBundle + Ragged (Rows / ragged Arr)
# ---------------------------------------------------------------------------


def test_stage_bundle_ragged_rows_and_arr_execution_and_checks() -> None:
    """StageBundle executes Ragged['csr'] with Rows/Arr and enforces CallContract."""
    m, n = dims("m n")

    @kernel
    def rag_gather(
        w: Arr[Fin[n], np.float64],
        idx: Arr[Fin[m], Ragged["csr"], Fin[n]],  # noqa: F821, UP037
        out: Arr[Fin[m], np.float64],
    ) -> None:
        for i in Fin[m]:
            out[i] = reduce_sum(w[idx[i, k]] for k in idx[i].dom)

    sched = Schedule(rag_gather, target="c")
    csb = StageBundle({"rag": sched}, name="bug1_rag").compile(
        openmp=False, native=False, cache=False
    )
    assert csb.cc_invocations == 1

    w = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    data_i32 = np.array([0, 2, 1, 3, 4], dtype=np.int32)
    offs_i64 = np.array([0, 2, 3, 5], dtype=np.int64)
    out = np.zeros(3, dtype=np.float64)
    csb.rag(w, Rows(data_i32, offsets=offs_i64), out)
    np.testing.assert_allclose(out, [40.0, 20.0, 90.0], rtol=0.0, atol=1e-14)

    # Layout HIT (same shapes, different values) + int64 data conversion.
    data2_i32 = np.array([4, 3, 0, 1, 2], dtype=np.int32)
    out2 = np.zeros(3, dtype=np.float64)
    csb.rag(w, Rows(data2_i32, offsets=offs_i64), out2)
    np.testing.assert_allclose(out2, [90.0, 10.0, 50.0], rtol=0.0, atol=1e-14)

    data_i64 = np.array([1, 4, 2, 0, 3], dtype=np.int64)
    out3 = np.zeros(3, dtype=np.float64)
    csb.rag(w, Rows(data_i64, offsets=offs_i64), out3)
    np.testing.assert_allclose(out3, [70.0, 30.0, 50.0], rtol=0.0, atol=1e-14)

    # Ragged Arr wrapper also works cleanly.
    out_arr = np.zeros(3, dtype=np.float64)
    csb.rag(w, Arr(data_i32, offs_i64), out_arr)
    np.testing.assert_allclose(out_arr, [40.0, 20.0, 90.0], rtol=0.0, atol=1e-14)

    # Empty interior rows and zero-row ragged inputs.
    offs_empty = np.array([0, 0, 2, 2], dtype=np.int64)
    data_empty = np.array([1, 3], dtype=np.int32)
    out_empty = np.full(3, -1.0, dtype=np.float64)
    csb.rag(w, Rows(data_empty, offsets=offs_empty), out_empty)
    np.testing.assert_allclose(out_empty, [0.0, 60.0, 0.0], rtol=0.0, atol=1e-14)

    # Soundness checks on layout HIT: OOB Fin[n] index must fail!
    bad_oob = np.array([0, 5, 1, 3, 4], dtype=np.int32)
    with pytest.raises(ValueError):
        csb.rag(w, Rows(bad_oob, offsets=offs_i64), out2)

    # Non-monotonic offsets must fail!
    bad_mono = np.array([0, 3, 2, 5], dtype=np.int64)
    with pytest.raises(ValueError):
        csb.rag(w, Rows(data_i32, offsets=bad_mono), out2)

    # Offsets not starting at 0 or ending at len(data) must fail!
    with pytest.raises(ValueError):
        csb.rag(w, Rows(data_i32, offsets=np.array([1, 2, 3, 5], dtype=np.int64)), out2)
    with pytest.raises(ValueError):
        csb.rag(w, Rows(data_i32, offsets=np.array([0, 2, 3, 4], dtype=np.int64)), out2)

    # Written output aliasing ragged offsets must fail!
    aliased_out = offs_i64[:3].view(np.float64)
    with pytest.raises(ValueError):
        csb.rag(w, Rows(data_i32, offsets=offs_i64), aliased_out)

    # Plain ndarray instead of Rows / ragged Arr must fail cleanly with TypeError!
    with pytest.raises(TypeError):
        csb.rag(w, data_i32, out2)

    # .bind(...) with Rows works and executes cleanly.
    out_b = np.zeros(3, dtype=np.float64)
    bound = csb.rag.bind(w, Rows(data_i32, offsets=offs_i64), out_b)
    bound()
    np.testing.assert_allclose(out_b, [40.0, 20.0, 90.0], rtol=0.0, atol=1e-14)
    del bound

    # Zero user-array retention on CompiledStageBundle / LayoutTable.
    tmp_w = np.arange(5.0, dtype=np.float64)
    tmp_d = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    tmp_o = np.array([0, 2, 3, 5], dtype=np.int64)
    tmp_rows = Rows(tmp_d, offsets=tmp_o)
    tmp_out = np.zeros(3, dtype=np.float64)
    refs = [weakref.ref(obj) for obj in (tmp_w, tmp_d, tmp_o, tmp_rows, tmp_out)]
    csb.rag(tmp_w, tmp_rows, tmp_out)
    del tmp_w, tmp_d, tmp_o, tmp_rows, tmp_out
    gc.collect()
    assert all(r() is None for r in refs)


def test_stage_bundle_ragged_spmv_sibling_and_explicit_offsets() -> None:
    """Multiple Ragged['csr'] siblings and explicit Ragged[off] validate offsets."""
    m, n = dims("m n")

    @kernel
    def spmv_csr(
        col: Arr[Fin[m], Ragged["csr"], Fin[n]],  # noqa: F821, UP037
        val: Arr[Fin[m], Ragged["csr"], np.float64],  # noqa: F821, UP037
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[m], np.float64],
    ) -> None:
        for i in Fin[m]:
            y[i] = reduce_sum(val[i, k] * x[col[i, k]] for k in col[i].dom)

    @kernel
    def rag_explicit(
        off: Arr[Fin[m + 1], Nat],
        val: Arr[Fin[m], Ragged[off], np.float64],  # noqa: F821
        out: Arr[Fin[m], np.float64],
    ) -> None:
        for i in Fin[m]:
            out[i] = reduce_sum(val[i, k] for k in val[i].dom)

    csb = StageBundle(
        {"spmv": Schedule(spmv_csr), "explicit_rag": Schedule(rag_explicit)},
        name="bug1_spmv_expl",
    ).compile(openmp=False, native=False, cache=False)
    assert csb.cc_invocations == 1

    offs = np.array([0, 2, 3, 5], dtype=np.int64)
    cols = np.array([0, 3, 1, 2, 4], dtype=np.int32)
    vals = np.array([1.5, -2.0, 3.0, 0.5, 4.0], dtype=np.float64)
    x = np.array([2.0, 5.0, 7.0, 11.0, 13.0], dtype=np.float64)
    y = np.zeros(3, dtype=np.float64)
    csb.spmv(Rows(cols, offsets=offs), Rows(vals, offsets=offs), x, y)
    np.testing.assert_allclose(
        y, [1.5 * 2.0 - 2.0 * 11.0, 3.0 * 5.0, 0.5 * 7.0 + 4.0 * 13.0], atol=1e-14
    )

    # Mismatched sibling offsets in Ragged["csr"] must be refused!
    bad_offs = np.array([0, 1, 3, 5], dtype=np.int64)
    with pytest.raises(ValueError):
        csb.spmv(Rows(cols, offsets=offs), Rows(vals, offsets=bad_offs), x, y)

    # Explicit Ragged[off]: matching offsets succeed, mismatched fail.
    out_e = np.zeros(3, dtype=np.float64)
    csb.explicit_rag(offs, Rows(vals, offsets=offs), out_e)
    np.testing.assert_allclose(out_e, [-0.5, 3.0, 4.5], atol=1e-14)
    with pytest.raises(ValueError):
        csb.explicit_rag(offs, Rows(vals, offsets=bad_offs), out_e)


# ---------------------------------------------------------------------------
# Bug 2: .assume(...) propagated through scale_output/epilogue/prologue & batch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["leading", "trailing"])
def test_assume_propagates_through_batch_epilogue_and_prologue(layout: str) -> None:
    """Assumptions propagate through batch(), scale_output(), with_epilogue/prologue."""
    n, k_len = dims("n k_len")

    @kernel
    def slice_copy(
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[k_len], np.float64],
    ) -> None:
        for i in Fin[k_len]:
            y[i] = x[i]

    sched = (
        Schedule(slice_copy, target="c")
        .assume(slice_copy.k_len <= slice_copy.n)
        .batch("r", 4, layout=layout)
        .with_prologue("x", lambda v: v + 1.5)
        .scale_output(2.0)
        .with_epilogue(
            lambda v, bias: v - bias,
            extra_params={"bias": 1 if layout == "leading" else 0},
        )
    )

    # Lowered loopy kernel must retain the .assume(k_len <= n) constraint across
    # lazy materialization after batch/prologue/scale/epilogue (loopy main checks
    # array bounds strictly against entry.assumptions).
    entry_assumptions = str(sched.kernel.default_entrypoint.assumptions)
    assert "k_len" in entry_assumptions and "n" in entry_assumptions

    csb = StageBundle({"f": sched}, name=f"bug2_{layout}").compile(
        openmp=False, native=False, cache=False
    )
    rng = np.random.default_rng(2026)
    if layout == "leading":
        x = rng.standard_normal((4, 7))
        y = np.zeros((4, 5), dtype=np.float64)
        bias = rng.standard_normal(5)
        expected = 2.0 * (x[:, :5] + 1.5) - bias[None, :]
    else:
        x = rng.standard_normal((7, 4))
        y = np.zeros((5, 4), dtype=np.float64)
        bias = rng.standard_normal(5)
        expected = 2.0 * (x[:5, :] + 1.5) - bias[:, None]

    csb.f(x, y, bias)
    np.testing.assert_allclose(y, expected, rtol=0.0, atol=1e-13)

    # Standalone Schedule.compile("c") also matches and preserves assumption.
    fn_standalone = sched.compile("c", openmp=False, native=False)
    y_st = np.zeros_like(y)
    fn_standalone(x, y_st, bias)
    np.testing.assert_allclose(y_st, expected, rtol=0.0, atol=1e-13)

    # Runtime violation (k_len > n) must be rejected by StageBundle & compile("c")!
    bad_x = np.zeros((4, 3) if layout == "leading" else (3, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        csb.f(bad_x, y, bias)
    with pytest.raises(ValueError):
        fn_standalone(bad_x, y_st, bias)


def test_assume_before_epilogue_and_batch_still_rejects_invalid_bounds() -> None:
    """ISL still rejects out-of-bounds kernels when .assume(...) is insufficient."""
    n, k_len = dims("n k_len")

    @kernel
    def shifted_oob(
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[k_len], np.float64],
    ) -> None:
        for i in Fin[k_len]:
            y[i] = x[i + 1]

    s_insufficient = Schedule(shifted_oob, target="c").assume(
        shifted_oob.k_len <= shifted_oob.n
    )
    with pytest.raises(IllegalCast):
        s_insufficient.scale_output(2.0)
    with pytest.raises(IllegalCast):
        s_insufficient.with_epilogue(lambda v: v * 2.0)
    with pytest.raises(IllegalCast):
        s_insufficient.with_prologue("x", lambda v: v + 1.0)
    with pytest.raises(IllegalCast):
        s_insufficient.batch("r", 3)

    # Sufficient assumption (k_len + 1 <= n) discharges ISL cleanly for all of them.
    s_ok = Schedule(shifted_oob, target="c").assume(
        shifted_oob.k_len + 1 <= shifted_oob.n
    )
    s_ok_b = s_ok.batch("r", "K", layout="leading").scale_output(0.5)
    csb = StageBundle({"ok": s_ok_b}, name="bug2_ok").compile(
        openmp=False, native=False, cache=False
    )
    x = np.arange(18.0, dtype=np.float64).reshape(3, 6)
    y = np.zeros((3, 5), dtype=np.float64)
    csb.ok(x, y)
    np.testing.assert_allclose(y, 0.5 * x[:, 1:6], atol=1e-14)

    # Non-assume loop transform before batch() is still refused.
    @kernel
    def copy1d(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]) -> None:
        for i in Fin[n]:
            y[i] = x[i]

    with pytest.raises(IllegalCast, match="before loop transforms"):
        Schedule(copy1d, target="c").assume(copy1d.n >= 4).tile(copy1d.i, 2).batch(
            "r", 2
        )


# ---------------------------------------------------------------------------
# Bug 3: Schedule(k, sizes={'par': 0}) bound in StageBundle CallPlan
# ---------------------------------------------------------------------------


def test_stage_bundle_respects_schedule_size_hints_without_overriding_shapes() -> None:
    """Schedule(k, sizes={'par': 0}) binds 'par' in StageBundle CallPlan."""
    qo, par = dims("qo par")

    @kernel
    def parity_vec(
        x: Arr[Fin[2 * qo + par], np.float64],
        y: Arr[Fin[qo + par], np.float64],
    ) -> None:
        for i in Fin[qo + par]:
            y[i] = x[i] + x[i + qo]

    # Case 3a: sizes={'par': 0} solves qo from (qo + par) and verifies (2*qo + par).
    s_even = Schedule(parity_vec, sizes={"par": 0}, target="c")
    s_odd = Schedule(parity_vec, sizes={"par": 1}, target="c")
    csb = StageBundle(
        {"even": s_even, "odd": s_odd}, name="bug3_parity_sizes"
    ).compile(openmp=False, native=False, cache=False)
    assert csb.cc_invocations == 1

    x_even = np.arange(1.0, 9.0, dtype=np.float64)  # 2*4 + 0 = 8
    y_even = np.zeros(4, dtype=np.float64)  # 4 + 0 = 4
    csb.even(x_even, y_even)
    np.testing.assert_allclose(y_even, x_even[:4] + x_even[4:8], atol=1e-14)

    # Layout HIT (second call with same shapes) also succeeds via cached_scalars.
    y_even2 = np.zeros(4, dtype=np.float64)
    csb.even(x_even * 2.0, y_even2)
    np.testing.assert_allclose(y_even2, 2.0 * (x_even[:4] + x_even[4:8]), atol=1e-14)

    # Odd parity hint par=1: 2*4 + 1 = 9, 4 + 1 = 5.
    x_odd = np.arange(1.0, 10.0, dtype=np.float64)
    y_odd = np.zeros(5, dtype=np.float64)
    csb.odd(x_odd, y_odd)
    np.testing.assert_allclose(y_odd, x_odd[:5] + x_odd[4:9], atol=1e-14)

    # Explicit scalar par=1 overrides hint par=0 on s_even!
    y_override = np.zeros(5, dtype=np.float64)
    csb.even(x_odd, y_override, par=1)
    np.testing.assert_allclose(y_override, x_odd[:5] + x_odd[4:9], atol=1e-14)

    # Mismatched shapes contradicting par=0 must still fail with ValueError!
    with pytest.raises(ValueError):
        csb.even(np.zeros(9, dtype=np.float64), np.zeros(4, dtype=np.float64))

    # .bind(...) with bound size hints works cleanly.
    y_bind = np.zeros(4, dtype=np.float64)
    bound = csb.even.bind(x_even, y_bind)
    bound()
    np.testing.assert_allclose(y_bind, x_even[:4] + x_even[4:8], atol=1e-14)

    # Shape-inferred sizes MUST always take precedence over Schedule size hints.
    m, n = dims("m n")

    @kernel
    def scale2d(
        a: Arr[Fin[m], Fin[n], np.float64],
        b: Arr[Fin[m], Fin[n], np.float64],
    ) -> None:
        for i, j in b.dom:
            b[i, j] = 3.0 * a[i, j]

    csb_hint = StageBundle(
        {"s": Schedule(scale2d, sizes={"m": 2, "n": 2}, target="c")},
        name="bug3_hint_no_override",
    ).compile(openmp=False, native=False, cache=False)
    a_big = np.arange(30.0, dtype=np.float64).reshape(5, 6)
    b_big = np.zeros((5, 6), dtype=np.float64)
    csb_hint.s(a_big, b_big)
    np.testing.assert_allclose(b_big, 3.0 * a_big, atol=1e-14)


# ---------------------------------------------------------------------------
# Bug 4: scale_output(..., axis=(1, 2)) 2-axis tuple parsing
# ---------------------------------------------------------------------------


def test_scale_output_and_epilogue_two_axis_int_tuples() -> None:
    """2-tuples of axis ints like (1, 2) / (-2, -1) are parsed as 2D axes."""
    m, n, p = dims("m n p")

    @kernel
    def copy3d(
        x: Arr[Fin[m], Fin[n], Fin[p], np.float64],
        y: Arr[Fin[m], Fin[n], Fin[p], np.float64],
    ) -> None:
        for i, j, k in y.dom:
            y[i, j, k] = x[i, j, k]

    s_pos = Schedule(copy3d, target="c").scale_output("sc", axis=(1, 2))
    s_neg = Schedule(copy3d, target="c").scale_output("sc", axis=(-2, -1))
    s_dtype = Schedule(copy3d, target="c").scale_output(("sc", ((1, 2), np.float32)))
    s_ep = Schedule(copy3d, target="c").with_epilogue(
        lambda val, bias: val + bias,
        extra_params={"bias": (1, 2)},
    )

    csb = StageBundle(
        {"pos": s_pos, "neg": s_neg, "dt": s_dtype, "ep": s_ep},
        name="bug4_axis_tuples",
    ).compile(openmp=False, native=False, cache=False)
    assert csb.cc_invocations == 1

    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 3, 4))
    sc = rng.standard_normal((3, 4))
    sc_f32 = sc.astype(np.float32)

    y_pos = np.zeros_like(x)
    y_neg = np.zeros_like(x)
    y_dt = np.zeros_like(x)
    y_ep = np.zeros_like(x)

    csb.pos(x, y_pos, sc)
    csb.neg(x, y_neg, sc)
    csb.dt(x, y_dt, sc_f32)
    csb.ep(x, y_ep, sc)

    np.testing.assert_allclose(y_pos, x * sc[None, :, :], atol=1e-14)
    np.testing.assert_allclose(y_neg, x * sc[None, :, :], atol=1e-14)
    np.testing.assert_allclose(
        y_dt, x * sc_f32.astype(np.float64)[None, :, :], atol=1e-14
    )
    np.testing.assert_allclose(y_ep, x + sc[None, :, :], atol=1e-14)


# ---------------------------------------------------------------------------
# Bug 5: Indirect indexing into multi-D arrays in StageBundle
# ---------------------------------------------------------------------------


def test_stage_bundle_indirect_multidim_gather_and_scatter() -> None:
    """Indirect loads and stores into 4D arrays execute cleanly in StageBundle."""
    b_dim, n_src, p_pre, k_dim, p_post = dims("b_dim n_src p_pre k_dim p_post")

    @kernel
    def pw_gather_4d(
        s_idx: Arr[Fin[b_dim], Fin[n_src]],
        pw_in_re: Arr[Fin[n_src], Fin[p_pre], Fin[k_dim], Fin[p_post], np.float64],
        out: Arr[Fin[b_dim], Fin[p_pre], Fin[k_dim], Fin[p_post], np.float64],
    ) -> None:
        for b, pre, k, post in out.dom:
            bs = let(s_idx[b])
            out[b, pre, k, post] = pw_in_re[bs, pre, k, post]

    @kernel
    def pw_scatter_4d(
        t_idx: Arr[Fin[b_dim], Distinct[Fin[n_src]]],
        src: Arr[Fin[b_dim], Fin[p_pre], Fin[k_dim], Fin[p_post], np.float64],
        pw_out: Arr[Fin[n_src], Fin[p_pre], Fin[k_dim], Fin[p_post], np.float64],
    ) -> None:
        for b, pre, k, post in src.dom:
            bt = let(t_idx[b])
            pw_out[bt, pre, k, post] = src[b, pre, k, post]

    csb = StageBundle(
        {"gather4d": Schedule(pw_gather_4d), "scatter4d": Schedule(pw_scatter_4d)},
        name="bug5_indirect_4d",
    ).compile(openmp=False, native=False, cache=False)
    assert csb.cc_invocations == 1

    rng = np.random.default_rng(7)
    s_idx = np.array([3, 0, 2, 0], dtype=np.int32)
    pw_in = rng.standard_normal((5, 2, 4, 3))
    out_g = np.zeros((4, 2, 4, 3), dtype=np.float64)
    csb.gather4d(s_idx, pw_in, out_g)
    np.testing.assert_allclose(out_g, pw_in[s_idx], atol=1e-14)

    # OOB indirect index must still be caught by CallContract!
    with pytest.raises(ValueError):
        csb.gather4d(np.array([0, 5, 1, 2], dtype=np.int32), pw_in, out_g)

    t_idx = np.array([4, 1, 3, 0], dtype=np.int32)
    pw_out = np.zeros((5, 2, 4, 3), dtype=np.float64)
    csb.scatter4d(t_idx, out_g, pw_out)
    expected_scatter = np.zeros_like(pw_out)
    expected_scatter[t_idx] = out_g
    np.testing.assert_allclose(pw_out, expected_scatter, atol=1e-14)
