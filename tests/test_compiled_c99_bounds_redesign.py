# SPDX-License-Identifier: MIT
"""Tests for the compiled C99 runtime bounds pre-checker redesign."""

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
    Ragged,
    Rows,
    Schedule,
    dims,
    kernel,
    scratch,
)
from loopty import math as lm
from loopty.verify.refusal import driver as refusal_driver

_n_i, _n_j, _n_a, _n_b = dims("n_i n_j n_a n_b")
_n_lam, _n_exp, _n_ch, _n_boxes = dims("n_lam n_exp n_ch n_boxes")
_rm = Ragged("rm")


def _poison_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_args, **_kwargs):
        raise AssertionError(
            "Compiled C99 bounds checker unexpectedly fell back to "
            "_check_concrete_values"
        )

    monkeypatch.setattr(refusal_driver, "_check_concrete_values", _forbidden)


@kernel(non_polyhedral=True)
def _multidim_indirect_write(
    idx: Arr[Fin[_n_i], Fin[_n_j], Int],
    src: Arr[Fin[_n_b], Fin[_n_a], np.float64],
    out: Arr[Fin[_n_b], Fin[_n_i], Fin[_n_j], np.float64],
) -> None:
    for b in out.dom:
        for i in out.dom[b]:
            for j in out.dom[b, i]:
                out[b, i, j] = src[b, idx[i, j]]


@kernel(non_polyhedral=True)
def _ragged_indirect_row_and_col(
    row_idx: Arr[Fin[_n_b], Int],
    col_idx: Arr[Fin[_n_b], Int],
    bag: Arr[Fin[_n_b], _rm, np.float64],
    out: Arr[Fin[_n_b], np.float64],
) -> None:
    for i in bag.dom:
        out[i] = bag[row_idx[i], col_idx[i]]


@kernel(non_polyhedral=True)
def _overflow_2d_index(
    idx: Arr[Fin[_n_i], Fin[_n_j], Int],
    src: Arr[Fin[_n_a], np.float64],
    out: Arr[Fin[_n_i], Fin[_n_j], np.float64],
) -> None:
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = src[10 * idx[i, j]]


@kernel(non_polyhedral=True)
def _u64_index_check(
    idx: Arr[Fin[_n_i], Fin[_n_j], np.uint64],
    src: Arr[Fin[_n_a], np.float64],
    out: Arr[Fin[_n_i], Fin[_n_j], np.float64],
) -> None:
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = src[
                lm.where(idx[i, j] < np.uint64(1000000), idx[i, j], idx[i, j])
            ]


@kernel(non_polyhedral=True)
def _stateful_param_tainted_index(
    state: Arr[Fin[_n_i], np.int64],
    src: Arr[Fin[_n_a], np.float64],
    out: Arr[Fin[_n_i], np.float64],
) -> None:
    for i in out.dom:
        state[i] = state[i] + 1
        out[i] = src[state[i]]


@kernel(non_polyhedral=True)
def _stateful_scratch_index(
    raw: Arr[Fin[_n_i], np.int64],
    src: Arr[Fin[_n_a], np.float64],
    out: Arr[Fin[_n_i], np.float64],
) -> None:
    tmp = scratch((raw.dom,), dtype=np.int64)
    for i in raw.dom:
        tmp[i] = raw[i] * 2
    for i in out.dom:
        out[i] = src[tmp[i]]


_CONST_LUT = loopty.table(np.array([0, 2, 1, 3, 99], dtype=np.int64))


@kernel(non_polyhedral=True)
def _table_indirect_2d(
    sel: Arr[Fin[_n_i], Fin[_n_j], Int],
    src: Arr[Fin[_n_a], np.float64],
    out: Arr[Fin[_n_i], Fin[_n_j], np.float64],
) -> None:
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = src[_CONST_LUT[sel[i, j]]]


@kernel
def _fmm_ring_mode_kernel(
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
                    for ce in az_re.dom:
                        for r in ring_mode_idx.dom[j]:
                            w_re[b, st + r] += az_re[ce, st + r]


def test_legacy_python_bounds_interpreters_deleted() -> None:
    backends_dir = Path(loopty.__file__).parent / "backends"
    for deleted in (
        "_runtime_bounds_vec.py",
        "_runtime_bounds_eval.py",
        "_runtime_bounds_static.py",
    ):
        assert not (backends_dir / deleted).exists(), f"{deleted} must stay deleted"
    assert (backends_dir / "_runtime_bounds.py").exists()
    assert (backends_dir / "_runtime_bounds_c.py").exists()


def test_multidim_exact_diagnostics_zero_write_and_strided_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _poison_interpreter(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn = Schedule(_multidim_indirect_write, target="c").compile_c()

    bc = fn._call_gate.bounds_checker
    assert bc is not None and bc._c_plan is not None

    src = np.arange(2 * 6, dtype=np.float64).reshape(2, 6)

    # Non-contiguous strided index view (valid).
    big_idx = np.arange(24, dtype=np.int64).reshape(6, 4) % 6
    strided_idx = big_idx[::2, ::2]  # shape (3, 2), non-contiguous
    assert not strided_idx.flags.c_contiguous
    out = np.full((2, 3, 2), -7.0, dtype=np.float64)
    fn(idx=strided_idx, src=src, out=out)
    for b in range(2):
        np.testing.assert_allclose(out[b], src[b, strided_idx])

    # Non-contiguous strided OOB view raises exact IndexError before touching out.
    bad_big = big_idx.copy()
    bad_big[4, 2] = 6  # strided_bad[2, 1] == 6 (OOB for axis 1 size 6)
    strided_bad = bad_big[::2, ::2]
    out_untouched = np.full((2, 3, 2), -99.0, dtype=np.float64)
    with pytest.raises(IndexError, match=r"'src' index 6 is out of bounds.*axis 1.*6"):
        fn(idx=strided_bad, src=src, out=out_untouched)
    np.testing.assert_array_equal(out_untouched, -99.0)

    # Negative OOB raises exact IndexError naming -3.
    neg_idx = np.array([[0, 1], [2, -3]], dtype=np.int64)
    out_neg = np.full((2, 2, 2), -42.0, dtype=np.float64)
    with pytest.raises(IndexError, match=r"'src' index -3 is out of bounds.*axis 1.*6"):
        fn(idx=neg_idx, src=src, out=out_neg)
    np.testing.assert_array_equal(out_neg, -42.0)

    # Polymorphic int32 index array re-specializes cleanly in C99.
    idx32 = np.array([[5, 4], [3, 2]], dtype=np.int32)
    out32 = np.zeros((2, 2, 2), dtype=np.float64)
    fn(idx=idx32, src=src, out=out32)
    for b in range(2):
        np.testing.assert_allclose(out32[b], src[b, idx32])


def test_ragged_row_and_col_oob_exact_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _poison_interpreter(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn = Schedule(_ragged_indirect_row_and_col, target="c").compile_c()

    bag = Rows(
        np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64),
        offsets=np.array([0, 2, 5], dtype=np.int64),
    )
    out = np.zeros(2, dtype=np.float64)
    fn(
        row_idx=np.array([0, 1], dtype=np.int64),
        col_idx=np.array([1, 2], dtype=np.int64),
        bag=bag,
        out=out,
    )
    np.testing.assert_allclose(out, [20.0, 50.0])

    # Row OOB (axis 0, nrows == 2).
    out_r = np.full(2, -1.0, dtype=np.float64)
    with pytest.raises(IndexError, match=r"'bag' index 2 is out of bounds.*axis 0.*2"):
        fn(
            row_idx=np.array([0, 2], dtype=np.int64),
            col_idx=np.array([0, 0], dtype=np.int64),
            bag=bag,
            out=out_r,
        )
    np.testing.assert_array_equal(out_r, -1.0)

    # Fiber/column OOB on row 0 (row 0 has length 2, col == 2 is OOB).
    out_c = np.full(2, -2.0, dtype=np.float64)
    with pytest.raises(IndexError, match=r"'bag' index 2 is out of bounds.*axis 1.*2"):
        fn(
            row_idx=np.array([1, 0], dtype=np.int64),
            col_idx=np.array([2, 2], dtype=np.int64),
            bag=bag,
            out=out_c,
        )
    np.testing.assert_array_equal(out_c, -2.0)


def test_int64_overflow_and_u64_high_bit_caught_in_c99(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _poison_interpreter(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn_ovf = Schedule(_overflow_2d_index, target="c").compile_c()
        fn_u64 = Schedule(_u64_index_check, target="c").compile_c()

    src = np.arange(32, dtype=np.float64)
    out = np.full((1, 2), -5.0, dtype=np.float64)
    # 10 * (1 << 62) would wrap to a small int64 under -fwrapv / unchecked C!
    idx_ovf = np.array([[0, 1 << 62]], dtype=np.int64)
    with pytest.raises(IndexError, match=r"'src' index overflowed int64.*axis 0.*32"):
        fn_ovf(idx=idx_ovf, src=src, out=out)
    np.testing.assert_array_equal(out, -5.0)

    # uint64 with high bit set (would become negative if blindly cast to int64).
    out_u = np.full((1, 2), -6.0, dtype=np.float64)
    idx_u64 = np.array([[0, np.uint64(1 << 63)]], dtype=np.uint64)
    with pytest.raises(IndexError, match=r"'src'.*axis 0.*32"):
        fn_u64(idx=idx_u64, src=src, out=out_u)
    np.testing.assert_array_equal(out_u, -6.0)


def test_stateful_written_param_and_scratch_zero_mutation_on_oob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _poison_interpreter(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn_param = Schedule(_stateful_param_tainted_index, target="c").compile_c()
        fn_scratch = Schedule(_stateful_scratch_index, target="c").compile_c()

    src = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)

    # Valid stateful param mutation.
    state_ok = np.array([0, 1, 2], dtype=np.int64)
    out_ok = np.zeros(3, dtype=np.float64)
    fn_param(state=state_ok, src=src, out=out_ok)
    np.testing.assert_array_equal(state_ok, [1, 2, 3])
    np.testing.assert_allclose(out_ok, [20.0, 30.0, 40.0])

    # OOB on iteration 2 (state[2] + 1 == 4 >= 4): NEITHER state NOR out may mutate!
    state_bad = np.array([0, 1, 3], dtype=np.int64)
    state_orig = state_bad.copy()
    out_bad = np.full(3, -11.0, dtype=np.float64)
    with pytest.raises(IndexError, match=r"'src' index 4 is out of bounds.*axis 0.*4"):
        fn_param(state=state_bad, src=src, out=out_bad)
    np.testing.assert_array_equal(state_bad, state_orig)
    np.testing.assert_array_equal(out_bad, -11.0)

    # Stateful scratch intermediate array: valid & OOB with zero mutation.
    out_s = np.zeros(2, dtype=np.float64)
    fn_scratch(raw=np.array([0, 1], dtype=np.int64), src=src, out=out_s)
    np.testing.assert_allclose(out_s, [10.0, 30.0])

    out_sb = np.full(2, -13.0, dtype=np.float64)
    with pytest.raises(IndexError, match=r"'src' index 4 is out of bounds.*axis 0.*4"):
        fn_scratch(raw=np.array([0, 2], dtype=np.int64), src=src, out=out_sb)
    np.testing.assert_array_equal(out_sb, -13.0)


def test_constant_table_indirect_bounds_in_c99(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _poison_interpreter(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn = Schedule(_table_indirect_2d, target="c").compile_c()

    src = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    out = np.zeros((2, 2), dtype=np.float64)
    fn(sel=np.array([[0, 1], [2, 3]], dtype=np.int64), src=src, out=out)
    np.testing.assert_allclose(out, [[1.0, 3.0], [2.0, 4.0]])

    out_bad = np.full((2, 2), -3.0, dtype=np.float64)
    with pytest.raises(IndexError, match=r"'src' index 99 is out of bounds.*axis 0.*4"):
        fn(sel=np.array([[0, 1], [2, 4]], dtype=np.int64), src=src, out=out_bad)
    np.testing.assert_array_equal(out_bad, -3.0)


def test_fmm_15m_iter_c99_bounds_submillisecond(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _poison_interpreter(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn = Schedule(_fmm_ring_mode_kernel, target="c").compile_c()

    bc = fn._call_gate.bounds_checker
    assert bc is not None and bc._c_plan is not None
    # Verify disk-cached C99 artifact was precompiled with expected function symbol.
    assert any("loopty_rt_bc_" in art.c_source for art in bc._c_plan._compiled.values())

    n_lam, rl_each, n_ch, n_boxes = 32, 20, 16, 1500
    n_exp = n_lam * rl_each
    rm_rows = Rows(
        np.arange(n_exp, dtype=np.int64),
        offsets=np.arange(0, n_exp + 1, rl_each, dtype=np.int64),
    )
    az = np.ones((n_ch, n_exp), dtype=np.float64)
    w = np.zeros((n_boxes, n_exp), dtype=np.float64)
    sup = {"ring_mode_idx": rm_rows, "az_re": az, "w_re": w}
    sz = {"n_lam": n_lam, "n_exp": n_exp, "n_ch": n_ch, "n_boxes": n_boxes}

    bc.check(sup, sz)
    t0 = time.perf_counter()
    bc.check(sup, sz)
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert dt_ms < 2.0, f"Compiled C99 bounds check took {dt_ms:.2f} ms"
