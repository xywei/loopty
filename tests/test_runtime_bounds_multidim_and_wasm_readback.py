# SPDX-License-Identifier: MIT
"""Regression & performance tests for multi-D/ragged/guarded RuntimeBoundsChecker
and Proof L3 plain-C99 readback on 2D copy kernels (WASM AOT & term_readback).
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import loopty
from loopty import (
    Arr,
    Distinct,
    Fin,
    Int,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    reduce_max,
    reduce_min,
    reduce_sum,
    scratch,
)
from loopty import math as lm
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.ir.lir import emit_c
from loopty.verify.c_readback import verify_c_readback
from loopty.verify.refusal import driver as refusal_driver

_n_lam, _n_exp, _n_ch, _n_boxes = dims("n_lam n_exp n_ch n_boxes")
_n_i, _n_j, _n_k, _n_a, _n_b, _n_p = dims("n_i n_j n_k n_a n_b n_p")
_nrows = dims("nrows")[0]
_rm = Ragged("rm")


def _poison_concrete_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if RuntimeBoundsChecker falls back to Python interpretation."""

    def _forbidden(*_args, **_kwargs):
        raise AssertionError(
            "RuntimeBoundsChecker unexpectedly fell back to _check_concrete_values "
            "(pure-Python kernel interpreter)"
        )

    monkeypatch.setattr(refusal_driver, "_check_concrete_values", _forbidden)


# ---------------------------------------------------------------------------
# Issue 1: Fast vectorized multi-D / multi-iname / ragged / guarded bounds
# ---------------------------------------------------------------------------


@kernel
def _ring_mode_guarded_accum(
    ring_mode_idx: Arr[Fin[_n_lam], _rm, Distinct[Fin[_n_exp]]],
    az_re: Arr[Fin[_n_ch], Fin[_n_exp], np.float64],
    w_re: Arr[Fin[_n_boxes], Fin[_n_exp], np.float64],
) -> None:
    for b in w_re.dom:
        for j in ring_mode_idx.dom:
            rl = ring_mode_idx.dom[j].size
            if rl > 0:
                st = ring_mode_idx[j, 0]
                if st + rl <= w_re.dom[b].size:
                    for r0 in ring_mode_idx.dom[j]:
                        w_re[b, st + r0] = 0.0
                    for ce in az_re.dom:
                        for r in ring_mode_idx.dom[j]:
                            w_re[b, st + r] += az_re[ce, st + r]


@kernel(non_polyhedral=True)
def _ring_mode_unguarded_write(
    ring_mode_idx: Arr[Fin[_n_lam], _rm, Int],
    w_re: Arr[Fin[_n_boxes], Fin[_n_exp], np.float64],
) -> None:
    for b in w_re.dom:
        for j in ring_mode_idx.dom:
            rl = ring_mode_idx.dom[j].size
            if rl > 0:
                st = ring_mode_idx[j, 0]
                for r0 in ring_mode_idx.dom[j]:
                    w_re[b, st + r0] = 1.0


@kernel
def _ring_mode_reduction(
    v_re: Arr[Fin[_n_boxes], Fin[_n_exp], np.float64],
    ring_mode_idx: Arr[Fin[_n_lam], _rm, Distinct[Fin[_n_exp]]],
    az_adj_re: Arr[Fin[_n_ch], Fin[_n_exp], np.float64],
    d_ring: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch], np.float64],
) -> None:
    for b in d_ring.dom:
        for j in ring_mode_idx.dom:
            rl = ring_mode_idx.dom[j].size
            if rl > 0:
                st = ring_mode_idx[j, 0]
                if st + rl <= v_re.dom[b].size:
                    for ce in az_adj_re.dom:
                        d_ring[b, j, ce] = reduce_sum(
                            az_adj_re[ce, st + r] * v_re[b, st + r]
                            for r in ring_mode_idx.dom[j]
                        )


@kernel(non_polyhedral=True)
def _offset_plus_k_2d(
    offsets: Arr[Fin[_n_i], Int],
    arr: Arr[Fin[_n_a], Real],
    out: Arr[Fin[_n_i], Fin[_n_k], Real],
) -> None:
    for i in out.dom:
        for k in out.dom[i]:
            out[i, k] = arr[offsets[i] + k]


@kernel(non_polyhedral=True)
def _dense_2d_scaled_indirect(
    idx: Arr[Fin[_n_i], Fin[_n_j], Int],
    src: Arr[Fin[_n_b], Fin[_n_a], Real],
    out: Arr[Fin[_n_b], Fin[_n_i], Fin[_n_j], Real],
) -> None:
    for b in out.dom:
        for i in out.dom[b]:
            for j in out.dom[b, i]:
                out[b, i, j] = src[b, 2 * idx[i, j] + 1]


@kernel(non_polyhedral=True)
def _nested_indirection_p_of_q(
    q: Arr[Fin[_n_i], Int],
    p: Arr[Fin[_n_p], Int],
    x: Arr[Fin[_n_a], Real],
    y: Arr[Fin[_n_i], Real],
) -> None:
    for i in y.dom:
        y[i] = x[p[q[i]]]


@kernel(non_polyhedral=True)
def _guarded_2d_scatter(
    mask: Arr[Fin[_n_i], Fin[_n_j], Int],
    idx: Arr[Fin[_n_i], Fin[_n_j], Int],
    out: Arr[Fin[_n_b], Fin[_n_a], Real],
) -> None:
    for b in out.dom:
        for i in idx.dom:
            for j in idx.dom[i]:
                if mask[i, j] > 0:
                    out[b, idx[i, j]] += 1.0


@kernel(non_polyhedral=True)
def _domain_bounded_indirect(
    p: Arr[Fin[_n_p], Int],
    x: Arr[Fin[_n_a], Real],
    y: Arr[Fin[_n_i], Real],
) -> None:
    for i in y.dom:
        y[i] = x[p[i]]


@kernel(non_polyhedral=True)
def _scaled_overflow_indirect(
    idx: Arr[Fin[_n_i], Int],
    x: Arr[Fin[_n_a], Real],
    y: Arr[Fin[_n_i], Real],
) -> None:
    for i in y.dom:
        y[i] = x[10 * idx[i]]


@kernel(non_polyhedral=True)
def _guard_read_indirect(
    p: Arr[Fin[_n_i], Int],
    mask: Arr[Fin[_n_p], Int],
    y: Arr[Fin[_n_i], Real],
) -> None:
    for i in y.dom:
        if mask[p[i]] > 0:
            y[i] = 1.0


@kernel(non_polyhedral=True)
def _scratch_target_ragged_indirect(
    col_idx: Arr[Fin[_n_i], _rm, Int],
    src: Arr[Fin[_n_b], Fin[_n_i], Fin[4], Real],
    out: Arr[Fin[_n_b], Fin[_n_i], Fin[4], Real],
) -> None:
    for b in out.dom:
        if _n_i <= 64:
            tmp = scratch((Fin[64], Fin[4]), dtype=Real)
            for i0 in src.dom[b]:
                for d0 in Fin.loop(4):
                    tmp[i0, d0] = src[b, i0, d0]
            for r in col_idx.dom:
                for d in Fin.loop(4):
                    out[b, r, d] = 0.0
                for j in col_idx.dom[r]:
                    for d in Fin.loop(4):
                        out[b, r, d] += tmp[col_idx[r, j], d]


@kernel(non_polyhedral=True)
def _reduce_where_clamped_p2p(
    starts: Arr[Fin[_n_i], Fin[_n_j], Int],
    ends: Arr[Fin[_n_i], Fin[_n_j], Int],
    charges: Arr[Fin[_n_a], np.float64],
    out_sum: Arr[Fin[_n_i], np.float64],
    out_max: Arr[Fin[_n_i], np.float64],
    out_min: Arr[Fin[_n_i], np.float64],
    max_ppl: Nat,
    fb_idx: Int,
) -> None:
    for i in out_sum.dom:
        for j in starts.dom[i]:
            s0 = starts[i, j]
            s1 = ends[i, j]
            out_sum[i] = out_sum[i] + reduce_sum(
                lm.where(
                    s0 + si < s1,
                    charges[
                        lm.where((s0 + si >= 0) & (s0 + si < _n_a), s0 + si, fb_idx)
                    ],
                    0.0,
                )
                for si in Fin[max_ppl]
            )
            if max_ppl > 0:
                out_max[i] = out_max[i] + reduce_max(
                    lm.where(
                        s0 + si < s1,
                        charges[
                            lm.where(
                                (s0 + si >= 0) & (s0 + si < _n_a), s0 + si, fb_idx
                            )
                        ],
                        -1e30,
                    )
                    for si in Fin[max_ppl]
                )
                out_min[i] = out_min[i] + reduce_min(
                    lm.where(
                        s0 + si < s1,
                        charges[
                            lm.where(
                                (s0 + si >= 0) & (s0 + si < _n_a), s0 + si, fb_idx
                            )
                        ],
                        1e30,
                    )
                    for si in Fin[max_ppl]
                )


@kernel(non_polyhedral=True)
def _scratch_self_clamped_reduce(
    raw_idx: Arr[Fin[_n_i], Fin[_n_j], Int],
    vals: Arr[Fin[_n_a], np.float64],
    out: Arr[Fin[_n_i], np.float64],
    fb_idx: Int,
) -> None:
    cand = scratch((raw_idx.dom, Fin[_n_j]), dtype=np.int64)
    for i in raw_idx.dom:
        for j in raw_idx.dom[i]:
            cand[i, j] = raw_idx[i, j]
        out[i] = reduce_sum(
            vals[
                lm.where((cand[i, j] >= 0) & (cand[i, j] < _n_a), cand[i, j], fb_idx)
            ]
            * lm.where((cand[i, j] >= 0) & (cand[i, j] < _n_a), 1.0, 0.0)
            for j in raw_idx.dom[i]
        )


@kernel(non_polyhedral=True)
def _self_guarded_and_bitwise_index(
    keys: Arr[Fin[_n_i], np.uint64],
    coords: Arr[Fin[_n_i], np.float64],
    lut: Arr[Fin[_n_a], np.float64],
    out: Arr[Fin[_n_i], np.float64],
    shift_bits: np.uint64,
) -> None:
    for i in out.dom:
        b = lm.cast(
            lm.bit_and(lm.rshift(keys[i], shift_bits), np.uint64(255)),
            np.int64,
        )
        c = lm.cast(lm.floor(coords[i]), np.int64)
        c_clamped = lm.where(c < 0, 0, lm.where(c > 255, 255, c))
        if (b >= 0) & (b < _n_a):
            out[i] = lut[b] + lut[c_clamped % 256]


class TestRuntimeBoundsMultiDimAndPerf:
    def test_fmm_style_ragged_ring_mode_fast_and_no_interpreter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_concrete_interpreter(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn_guarded = Schedule(_ring_mode_guarded_accum, target="c").compile_c()
            fn_unguarded = Schedule(_ring_mode_unguarded_write, target="c").compile_c()

        bc_guarded = fn_guarded._call_gate.bounds_checker
        assert bc_guarded is not None
        assert bc_guarded._vec_plan is not None

        n_lam, rl_each, n_ch, n_boxes = 32, 20, 16, 1500
        n_exp = n_lam * rl_each
        rm_rows = Rows(
            np.arange(n_exp, dtype=np.int64),
            offsets=np.arange(0, n_exp + 1, rl_each, dtype=np.int64),
        )
        az = np.ones((n_ch, n_exp), dtype=np.float64)
        w = np.zeros((n_boxes, n_exp), dtype=np.float64)

        # Warmup and time bounds check alone (< 5 ms for 1500*32*16*20 = 15.36M iters).
        sup = {"ring_mode_idx": rm_rows, "az_re": az, "w_re": w}
        sz = {"n_lam": n_lam, "n_exp": n_exp, "n_ch": n_ch, "n_boxes": n_boxes}
        bc_guarded.check(sup, sz)
        t0 = time.perf_counter()
        bc_guarded.check(sup, sz)
        dt_ms = (time.perf_counter() - t0) * 1e3
        assert dt_ms < 5.0, f"bounds check too slow: {dt_ms:.2f} ms"

        # Full execution & bound call both succeed with exact numerical output.
        fn_guarded(ring_mode_idx=rm_rows, az_re=az, w_re=w)
        np.testing.assert_allclose(w, float(n_ch))

        w.fill(-1.0)
        bound = fn_guarded.bind(ring_mode_idx=rm_rows, az_re=az, w_re=w)
        bound()
        np.testing.assert_allclose(w, float(n_ch))

        # Unguarded variant: valid call succeeds, single OOB entry raises IndexError
        # BEFORE writing a single byte to w_re.
        w_ok = np.zeros((100, n_exp), dtype=np.float64)
        fn_unguarded(ring_mode_idx=rm_rows, w_re=w_ok)
        np.testing.assert_allclose(w_ok, 1.0)

        bad_vals = np.arange(n_exp, dtype=np.int64)
        bad_vals[15 * rl_each] = n_exp - rl_each + 1  # st + rl - 1 == n_exp (OOB)
        rm_bad = Rows(
            bad_vals, offsets=np.arange(0, n_exp + 1, rl_each, dtype=np.int64)
        )
        w_bad = np.zeros((100, n_exp), dtype=np.float64)
        with pytest.raises(IndexError):
            fn_unguarded(ring_mode_idx=rm_bad, w_re=w_bad)
        assert np.all(w_bad == 0.0)

        neg_vals = np.arange(n_exp, dtype=np.int64)
        neg_vals[7 * rl_each] = -1
        rm_neg = Rows(
            neg_vals, offsets=np.arange(0, n_exp + 1, rl_each, dtype=np.int64)
        )
        with pytest.raises(IndexError):
            fn_unguarded(ring_mode_idx=rm_neg, w_re=w_bad)
        assert np.all(w_bad == 0.0)

    def test_fmm_style_reduction_ragged_indirect_no_interpreter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_concrete_interpreter(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn = Schedule(_ring_mode_reduction, target="c").compile_c()

        n_lam, rl_each, n_ch, n_boxes = 24, 16, 8, 200
        n_exp = n_lam * rl_each
        rm_rows = Rows(
            np.arange(n_exp, dtype=np.int64),
            offsets=np.arange(0, n_exp + 1, rl_each, dtype=np.int64),
        )
        v_re = np.ones((n_boxes, n_exp), dtype=np.float64)
        az = np.full((n_ch, n_exp), 2.0, dtype=np.float64)
        d_ring = np.zeros((n_boxes, n_lam, n_ch), dtype=np.float64)

        bc = fn._call_gate.bounds_checker
        assert bc is not None and bc._vec_plan is not None
        t0 = time.perf_counter()
        bc.check(
            {
                "v_re": v_re,
                "ring_mode_idx": rm_rows,
                "az_adj_re": az,
                "d_ring": d_ring,
            },
            {"n_boxes": n_boxes, "n_exp": n_exp, "n_lam": n_lam, "n_ch": n_ch},
        )
        assert (time.perf_counter() - t0) * 1e3 < 5.0

        fn(v_re=v_re, ring_mode_idx=rm_rows, az_adj_re=az, d_ring=d_ring)
        np.testing.assert_allclose(d_ring, float(2 * rl_each))

    def test_2d_offset_plus_k_fast_and_catches_single_oob(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_concrete_interpreter(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fns = [
                Schedule(_offset_plus_k_2d, target="c").compile_c(),
                Schedule(_offset_plus_k_2d, target="c").compile(backend="lir"),
            ]

        n_i, n_k = 2000, 64
        offsets = np.arange(n_i, dtype=np.int64)
        arr = np.arange(n_i + n_k + 4, dtype=np.float64)

        for fn in fns:
            bc = fn._call_gate.bounds_checker
            assert bc is not None and bc._vec_plan is not None
            out = np.zeros((n_i, n_k), dtype=np.float64)

            t0 = time.perf_counter()
            bc.check(
                {"offsets": offsets, "arr": arr, "out": out},
                {"n_i": n_i, "n_k": n_k, "n_a": arr.size},
            )
            assert (time.perf_counter() - t0) * 1e3 < 5.0

            fn(offsets=offsets, arr=arr, out=out)
            np.testing.assert_allclose(out[17, 13], 30.0)

            # Single high OOB entry -> IndexError before writing out.
            off_hi = offsets.copy()
            off_hi[1337] = arr.size - n_k + 1
            out_bad = np.zeros((n_i, n_k), dtype=np.float64)
            with pytest.raises(IndexError):
                fn(offsets=off_hi, arr=arr, out=out_bad)
            assert np.all(out_bad == 0.0)

            # Single negative OOB entry -> IndexError before writing out.
            off_neg = offsets.copy()
            off_neg[42] = -1
            with pytest.raises(IndexError):
                fn(offsets=off_neg, arr=arr, out=out_bad)
            assert np.all(out_bad == 0.0)

            # Empty inner loop (n_k == 0) must NOT falsely reject OOB offsets.
            out_empty = np.zeros((n_i, 0), dtype=np.float64)
            fn(offsets=off_hi, arr=arr, out=out_empty)

    def test_2d_dense_indirect_slice_and_single_oob(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_concrete_interpreter(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn = Schedule(_dense_2d_scaled_indirect, target="c").compile_c()

        n_b, n_i, n_j, n_a = 400, 64, 32, 100
        rng = np.random.default_rng(7)
        idx = rng.integers(0, 49, size=(n_i, n_j), dtype=np.int64)
        src = np.arange(n_b * n_a, dtype=np.float64).reshape(n_b, n_a)
        out = np.zeros((n_b, n_i, n_j), dtype=np.float64)

        bc = fn._call_gate.bounds_checker
        assert bc is not None and bc._vec_plan is not None
        t0 = time.perf_counter()
        bc.check(
            {"idx": idx, "src": src, "out": out},
            {"n_b": n_b, "n_i": n_i, "n_j": n_j, "n_a": n_a},
        )
        assert (time.perf_counter() - t0) * 1e3 < 5.0

        fn(idx=idx, src=src, out=out)
        assert out[3, 5, 7] == src[3, 2 * idx[5, 7] + 1]

        # Single OOB cell in 2D index array: 2 * 50 + 1 = 101 >= 100.
        idx_bad = idx.copy()
        idx_bad[63, 31] = 50
        out_bad = np.zeros_like(out)
        with pytest.raises(IndexError):
            fn(idx=idx_bad, src=src, out=out_bad)
        assert np.all(out_bad == 0.0)

    def test_nested_indirection_guarded_domain_bounded_and_overflow_safety(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_concrete_interpreter(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn_nested = Schedule(_nested_indirection_p_of_q, target="c").compile_c()
            fn_guarded = Schedule(_guarded_2d_scatter, target="c").compile_c()
            fn_bounded = (
                Schedule(_domain_bounded_indirect, target="c")
                .assume(_domain_bounded_indirect.n_i <= _domain_bounded_indirect.n_p)
                .compile_c()
            )
            fn_overflow = Schedule(_scaled_overflow_indirect, target="c").compile_c()
            fn_guard_rd = Schedule(_guard_read_indirect, target="c").compile_c()

        # 1. Nested p[q[i]]: valid, OOB in q, and OOB in p.
        x = np.arange(10.0)
        p = np.array([1, 3, 5, 7], dtype=np.int64)
        q = np.array([0, 2, 3, 1], dtype=np.int64)
        y = np.zeros(4)
        fn_nested(q=q, p=p, x=x, y=y)
        np.testing.assert_allclose(y, [1.0, 5.0, 7.0, 3.0])

        y_bad = np.zeros(4)
        with pytest.raises(IndexError):
            fn_nested(q=np.array([0, 4, 1, 2], dtype=np.int64), p=p, x=x, y=y_bad)
        assert np.all(y_bad == 0.0)

        p_bad = np.array([1, 99, 5, 7], dtype=np.int64)
        with pytest.raises(IndexError):
            fn_nested(q=q, p=p_bad, x=x, y=y_bad)
        assert np.all(y_bad == 0.0)

        # 2. 2D guarded scatter: masked sentinel allowed, active OOB refused.
        mask = np.array([[1, 0], [0, 1]], dtype=np.int64)
        idx = np.array([[0, 9999], [-9999, 2]], dtype=np.int64)
        out = np.zeros((4, 4))
        fn_guarded(mask=mask, idx=idx, out=out)
        np.testing.assert_allclose(out[:, 0], 1.0)
        np.testing.assert_allclose(out[:, 2], 1.0)
        np.testing.assert_allclose(out[:, 1], 0.0)

        mask_bad = np.array([[1, 1], [0, 1]], dtype=np.int64)
        out_bad = np.zeros((4, 4))
        with pytest.raises(IndexError):
            fn_guarded(mask=mask_bad, idx=idx, out=out_bad)
        assert np.all(out_bad == 0.0)

        # 3. Domain-bounded loop: OOB sentinel beyond len(y) in p is NOT checked.
        p_long = np.array([0, 1, 2, 9999, -9999], dtype=np.int64)
        y_short = np.zeros(3)
        fn_bounded(p=p_long, x=x, y=y_short)
        np.testing.assert_allclose(y_short, [0.0, 1.0, 2.0])

        y_longer = np.zeros(4)
        with pytest.raises(IndexError):
            fn_bounded(p=p_long, x=x, y=y_longer)
        assert np.all(y_longer == 0.0)

        # 4. int64 wraparound attack: 10 * (2**62) must NOT wrap into [0, n_a).
        huge = np.array([1 << 62], dtype=np.int64)
        y_ovf = np.zeros(1)
        with pytest.raises(IndexError):
            fn_overflow(idx=huge, x=x, y=y_ovf)
        assert np.all(y_ovf == 0.0)

        # 5. OOB read inside guard expression itself -> IndexError.
        y_gr = np.zeros(3)
        with pytest.raises(IndexError):
            fn_guard_rd(
                p=np.array([0, 99, 1], dtype=np.int64),
                mask=np.array([1, 1, 1], dtype=np.int64),
                y=y_gr,
            )
        assert np.all(y_gr == 0.0)

    def test_scratch_temp_target_ragged_indirect_no_interpreter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_concrete_interpreter(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn = Schedule(_scratch_target_ragged_indirect, target="c").compile_c()

        bc = fn._call_gate.bounds_checker
        assert bc is not None and bc._vec_plan is not None

        n_b, n_i = 64, 16
        col_rows = Rows(
            np.array([r % n_i for r in range(n_i) for _ in range(3)], dtype=np.int64),
            offsets=np.arange(0, 3 * n_i + 1, 3, dtype=np.int64),
        )
        src = np.ones((n_b, n_i, 4), dtype=np.float64)
        out = np.zeros((n_b, n_i, 4), dtype=np.float64)
        fn(col_idx=col_rows, src=src, out=out)
        np.testing.assert_allclose(out, 3.0)

        # OOB index into scratch(64, 4) -> IndexError BEFORE writing out!
        bad_vals = col_rows.values.copy()
        bad_vals[5] = 64  # out of bounds for scratch axis 0 (size 64)
        bad_rows = Rows(bad_vals, offsets=col_rows.offsets)
        out_bad = np.zeros_like(out)
        with pytest.raises(IndexError):
            fn(col_idx=bad_rows, src=src, out=out_bad)
        assert np.all(out_bad == 0.0)

    def test_reduce_where_clamped_indirect_fast_and_oob_sound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_concrete_interpreter(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn = Schedule(_reduce_where_clamped_p2p, target="c").compile_c()

        bc = fn._call_gate.bounds_checker
        assert bc is not None and bc._vec_plan is not None

        # 512 * 32 * 16 = 262,144 reduction iterations -> must complete < 50 ms!
        n_i, n_j, n_a, max_ppl = 512, 32, 64, 16
        starts = np.full((n_i, n_j), 4, dtype=np.int64)
        ends = np.full((n_i, n_j), 12, dtype=np.int64)
        charges = np.arange(1, n_a + 1, dtype=np.float64)
        out_sum = np.zeros(n_i, dtype=np.float64)
        out_max = np.zeros(n_i, dtype=np.float64)
        out_min = np.zeros(n_i, dtype=np.float64)

        sup = {
            "starts": starts,
            "ends": ends,
            "charges": charges,
            "out_sum": out_sum,
            "out_max": out_max,
            "out_min": out_min,
            "max_ppl": max_ppl,
            "fb_idx": 0,
        }
        sz = {"n_i": n_i, "n_j": n_j, "n_a": n_a, "max_ppl": max_ppl}
        bc.check(sup, sz)
        t0 = time.perf_counter()
        bc.check(sup, sz)
        dt_ms = (time.perf_counter() - t0) * 1e3
        assert dt_ms < 50.0, f"reduce+where bounds check too slow: {dt_ms:.2f} ms"

        fn(**sup)
        # charges[4..11] = [5..12], sum=68, max=12, min=5, summed over n_j=32 boxes
        np.testing.assert_allclose(out_sum, 32.0 * 68.0)
        np.testing.assert_allclose(out_max, 32.0 * 12.0)
        np.testing.assert_allclose(out_min, 32.0 * 5.0)

        # Invalid fallback (fb_idx = n_a) when an iteration clamps (s0 + si >= n_a)
        # MUST raise IndexError BEFORE writing a single byte to output (still 0
        # Python-interpreter fallbacks!).
        starts_clamp = np.full((8, 4), n_a - 2, dtype=np.int64)
        ends_clamp = np.full((8, 4), n_a + 4, dtype=np.int64)
        out_s_bad = np.zeros(8, dtype=np.float64)
        out_mx_bad = np.zeros(8, dtype=np.float64)
        out_mn_bad = np.zeros(8, dtype=np.float64)
        with pytest.raises(IndexError):
            fn(
                starts=starts_clamp,
                ends=ends_clamp,
                charges=charges,
                out_sum=out_s_bad,
                out_max=out_mx_bad,
                out_min=out_mn_bad,
                max_ppl=8,
                fb_idx=n_a,
            )
        assert np.all(out_s_bad == 0.0)
        assert np.all(out_mx_bad == 0.0)
        assert np.all(out_mn_bad == 0.0)

        # Negative fallback when an iteration clamps MUST also raise IndexError!
        with pytest.raises(IndexError):
            fn(
                starts=starts_clamp,
                ends=ends_clamp,
                charges=charges,
                out_sum=out_s_bad,
                out_max=out_mx_bad,
                out_min=out_mn_bad,
                max_ppl=8,
                fb_idx=-1,
            )
        assert np.all(out_s_bad == 0.0)

    def test_self_clamped_written_scratch_and_bitwise_index(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_concrete_interpreter(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn_sc = Schedule(_scratch_self_clamped_reduce, target="c").compile_c()
            fn_bw = Schedule(_self_guarded_and_bitwise_index, target="c").compile_c()

        assert fn_sc._call_gate.bounds_checker._vec_plan is not None
        assert fn_bw._call_gate.bounds_checker._vec_plan is not None

        # 4096 * 32 = 131,072 iterations over self-clamped written scratch array!
        n_i, n_j, n_a = 4096, 32, 16
        raw_idx = np.full((n_i, n_j), 3, dtype=np.int64)
        raw_idx[:, -1] = -5  # clamped to fallback 0 and masked out
        vals = np.arange(1, n_a + 1, dtype=np.float64)
        out = np.zeros(n_i, dtype=np.float64)

        t0 = time.perf_counter()
        fn_sc._call_gate.bounds_checker.check(
            {"raw_idx": raw_idx, "vals": vals, "out": out, "fb_idx": 0},
            {"n_i": n_i, "n_j": n_j, "n_a": n_a},
        )
        assert (time.perf_counter() - t0) * 1e3 < 50.0
        fn_sc(raw_idx=raw_idx, vals=vals, out=out, fb_idx=0)
        np.testing.assert_allclose(out, 31.0 * 4.0)

        # Empty outer loop with empty target array still succeeds without fallback.
        fn_sc(
            raw_idx=np.zeros((0, 4), dtype=np.int64),
            vals=np.zeros(0, dtype=np.float64),
            out=np.zeros(0, dtype=np.float64),
            fb_idx=0,
        )

        # Bitwise/rshift/floor/cast + self-guarded index: valid + OOB refusal!
        keys = np.array(
            [0x123456789ABCDEF0, 0xFEDCBA9876543210, 42, 7], dtype=np.uint64
        )
        coords = np.array([-3.5, 0.2, 12.9, 500.0], dtype=np.float64)
        lut = np.arange(256, dtype=np.float64)
        out_bw = np.zeros(4, dtype=np.float64)
        fn_bw(keys=keys, coords=coords, lut=lut, out=out_bw, shift_bits=np.uint64(8))
        expected_b = (keys >> np.uint64(8)) & np.uint64(255)
        expected_c = np.clip(np.floor(coords).astype(np.int64), 0, 255)
        np.testing.assert_allclose(out_bw, lut[expected_b] + lut[expected_c])

        # lut smaller than 256 -> c_clamped % 256 = 255 is OOB -> IndexError!
        out_bw_bad = np.zeros(4, dtype=np.float64)
        with pytest.raises(IndexError):
            fn_bw(
                keys=keys,
                coords=coords,
                lut=np.arange(100, dtype=np.float64),
                out=out_bw_bad,
                shift_bits=np.uint64(8),
            )
        assert np.all(out_bw_bad == 0.0)

        # Unpoison concrete fallback and verify invalid fallback on written scratch
        # STILL raises IndexError without mutating output!
        monkeypatch.undo()
        out_sc_bad = np.zeros(4, dtype=np.float64)
        with pytest.raises(IndexError):
            fn_sc(
                raw_idx=np.full((4, 2), -1, dtype=np.int64),
                vals=vals,
                out=out_sc_bad,
                fb_idx=n_a,
            )
        assert np.all(out_sc_bad == 0.0)


# ---------------------------------------------------------------------------
# Issue 2: Proof L3 plain-C99 readback on 2D copy kernel (WASM AOT & term_readback)
# ---------------------------------------------------------------------------


@kernel
def _copy_2d_nat_f32(
    ncols: Nat,
    src: Arr[Fin[_nrows], Fin[ncols], np.float32],  # noqa: F821
    out: Arr[Fin[_nrows], Fin[ncols], np.float32],  # noqa: F821
) -> None:
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = src[i, j]


@kernel
def _copy_2d_nat_f64(
    ncols: Nat,
    src: Arr[Fin[_nrows], Fin[ncols], np.float64],  # noqa: F821
    out: Arr[Fin[_nrows], Fin[ncols], np.float64],  # noqa: F821
) -> None:
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = src[i, j]


class TestProofL3Wasm2DCopyReadback:
    def test_wasm_2d_copy_plain_c99_readback_and_aot_bundle(
        self, tmp_path: Path
    ) -> None:
        s_f32 = Schedule(_copy_2d_nat_f32, target="wasm")
        s_f64 = Schedule(_copy_2d_nat_f64, target="wasm")

        for knl, sched in ((_copy_2d_nat_f32, s_f32), (_copy_2d_nat_f64, s_f64)):
            lir_k = lower_schedule_to_lir(sched)
            plain_c = emit_c(lir_k)

            # Both schedule-backed and zero-loopy term-only readback must accept.
            rep_sched = verify_c_readback(
                lir_k, code=plain_c, original_term=knl.term, schedule=sched
            )
            assert rep_sched.accepted, str(rep_sched)
            assert rep_sched.evidence_label == "readback-checked"

            rep_term = verify_c_readback(
                lir_k, code=plain_c, original_term=knl.term, schedule=None
            )
            assert rep_term.accepted, str(rep_term)
            assert rep_term.evidence_label == "readback-checked"

        # Full AOT WASM bundle build + manifest verification must succeed.
        art = loopty.aot.build_library(
            {"copy_2d_f32": s_f32, "copy_2d_f64": s_f64},
            name="copy2d_wasm_bundle",
            output_dir=tmp_path / "wasm_out",
            target="wasm",
        )
        assert Path(art.manifest_path).is_file()
        assert Path(art.wasm_c_path).is_file()
        for k_ev in art.manifest.kernels:
            assert k_ev.plain_c99_readback_verdict == "accepted"

    def test_non_redundant_guard_tamper_still_refused(self) -> None:
        s_f32 = Schedule(_copy_2d_nat_f32, target="wasm")
        lir_k = lower_schedule_to_lir(s_f32)
        plain_c = emit_c(lir_k)

        # Strengthening ``(-1 + ncols) >= 0`` to ``(-4 + ncols) >= 0`` changes
        # semantics for ncols in {1, 2, 3} -> MUST be refused!
        assert "(-1LL + ncols) >= 0LL" in plain_c
        tampered = plain_c.replace("(-1LL + ncols) >= 0LL", "(-4LL + ncols) >= 0LL", 1)
        rep = verify_c_readback(
            lir_k, code=tampered, original_term=_copy_2d_nat_f32.term, schedule=None
        )
        assert rep.refused, str(rep)
        assert rep.evidence_label == "refused"

    @pytest.mark.parametrize("dt", [np.int8, np.uint8, np.int16, np.uint16])
    def test_c_readback_subint_ternary_select_promotion(self, dt: type) -> None:
        @kernel
        def _subint_sel(
            a: Arr[Fin[_n_i], dt],  # type: ignore[valid-type]
            b: Arr[Fin[_n_i], dt],  # type: ignore[valid-type]
            out: Arr[Fin[_n_i], dt],  # type: ignore[valid-type]
        ) -> None:
            for i in out.dom:
                out[i] = lm.where(a[i] > b[i], a[i], b[i])

        sched = Schedule(_subint_sel, target="c")
        lir_k = lower_schedule_to_lir(sched)
        plain_c = emit_c(lir_k)
        rep = verify_c_readback(
            lir_k, code=plain_c, original_term=_subint_sel.term, schedule=sched
        )
        assert rep.accepted, str(rep)
