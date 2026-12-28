# SPDX-License-Identifier: MIT
"""Soundness, differential fuzz, mutation, concurrency, weakref, AOT, and timing
tests for the shared ``CallPlan`` + compiled entry checks.
"""

from __future__ import annotations

import ctypes
import gc
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loopty import Arr, Bool, Distinct, Fin, Nat, Schedule, dims, kernel
from loopty.backends.c_cache import compile_lir_c_cached
from loopty.backends.call_plan import (
    BoundCallPlan,
    CheckClass,
    LayoutTable,
    handle_entry_check_failure,
)
from loopty.backends.entry_check import (
    EntryCheckErrorCode,
    EntryCheckParamSpec,
    emit_entry_check_c,
)


def _compile_route(sched: Schedule, route: str) -> Any:
    if route == "loopy_cache":
        return sched.compile(openmp=False, cache=False)
    if route == "lir":
        return compile_lir_c_cached(sched, openmp=False, cache=False)
    if route == "native_c":
        return sched.compile_c(openmp=False, checking_once=False)
    raise ValueError(f"unknown route {route!r}")


# ---------------------------------------------------------------------------
# Test Kernels
# ---------------------------------------------------------------------------

(n, m) = dims("n m")


@kernel
def _scale1d(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = x[i] * 2.0 + 1.0


@kernel
def _add2d(
    a: Arr[Fin[n], Fin[m], np.float64],
    b: Arr[Fin[n], Fin[m], np.float64],
    out: Arr[Fin[n], Fin[m], np.float64],
):
    for i, j in out.dom:
        out[i, j] = a[i, j] + b[i, j]


@kernel
def _axpy_scalar(
    alpha: np.float64,
    x: Arr[Fin[n], np.float64],
    y: Arr[Fin[n], np.float64],
):
    for i in y.dom:
        y[i] = alpha * x[i]


@kernel
def _gather1d(
    src: Arr[Fin[n], np.float64],
    idx: Arr[Fin[m], Fin[n]],
    out: Arr[Fin[m], np.float64],
):
    for i in out.dom:
        out[i] = src[idx[i]]


@kernel
def _scatter_distinct(
    src: Arr[Fin[m], np.float64],
    idx: Arr[Fin[m], Distinct[Fin[n]]],
    out: Arr[Fin[n], np.float64],
):
    for i in src.dom:
        out[idx[i]] = src[i]


@kernel
def _bool_select(
    mask: Arr[Fin[n], Bool],
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = x[i] if mask[i] else 0.0


@kernel
def _nat_copy(
    vals: Arr[Fin[n], Nat],
    out: Arr[Fin[n], np.int64],
):
    for i in out.dom:
        out[i] = vals[i] + 1


# Near-empty benchmark kernels with 3, 10, and 25 array arguments
@kernel
def _noop3(
    a0: Arr[Fin[n], np.float64],
    a1: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = a0[i] + a1[i]


@kernel
def _noop10(
    a0: Arr[Fin[n], np.float64],
    a1: Arr[Fin[n], np.float64],
    a2: Arr[Fin[n], np.float64],
    a3: Arr[Fin[n], np.float64],
    a4: Arr[Fin[n], np.float64],
    a5: Arr[Fin[n], np.float64],
    a6: Arr[Fin[n], np.float64],
    a7: Arr[Fin[n], np.float64],
    a8: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = a0[i] + a1[i] + a2[i] + a3[i] + a4[i] + a5[i] + a6[i] + a7[i] + a8[i]


@kernel
def _noop25(
    a0: Arr[Fin[n], np.float64],
    a1: Arr[Fin[n], np.float64],
    a2: Arr[Fin[n], np.float64],
    a3: Arr[Fin[n], np.float64],
    a4: Arr[Fin[n], np.float64],
    a5: Arr[Fin[n], np.float64],
    a6: Arr[Fin[n], np.float64],
    a7: Arr[Fin[n], np.float64],
    a8: Arr[Fin[n], np.float64],
    a9: Arr[Fin[n], np.float64],
    a10: Arr[Fin[n], np.float64],
    a11: Arr[Fin[n], np.float64],
    a12: Arr[Fin[n], np.float64],
    a13: Arr[Fin[n], np.float64],
    a14: Arr[Fin[n], np.float64],
    a15: Arr[Fin[n], np.float64],
    a16: Arr[Fin[n], np.float64],
    a17: Arr[Fin[n], np.float64],
    a18: Arr[Fin[n], np.float64],
    a19: Arr[Fin[n], np.float64],
    a20: Arr[Fin[n], np.float64],
    a21: Arr[Fin[n], np.float64],
    a22: Arr[Fin[n], np.float64],
    a23: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = (
            a0[i]
            + a1[i]
            + a2[i]
            + a3[i]
            + a4[i]
            + a5[i]
            + a6[i]
            + a7[i]
            + a8[i]
            + a9[i]
            + a10[i]
            + a11[i]
            + a12[i]
            + a13[i]
            + a14[i]
            + a15[i]
            + a16[i]
            + a17[i]
            + a18[i]
            + a19[i]
            + a20[i]
            + a21[i]
            + a22[i]
            + a23[i]
        )


# ---------------------------------------------------------------------------
# 1. Explicit 4-Class Contract Split (Section 4.1)
# ---------------------------------------------------------------------------


def test_contract_check_classification_and_conservative_default() -> None:
    knl_lir = Schedule(_gather1d, target="c").compile(openmp=False, cache=False)
    assert knl_lir.contract is not None
    split = knl_lir.contract.classify(
        written=("out",),
        extra_checks=(("mystery_future_check", "unknown_class", "idx", "unclear"),),
    )
    assert any(c.check_class is CheckClass.COMPILE_TIME for c in split.compile_time)
    assert any(c.check_class is CheckClass.LAYOUT for c in split.layout)
    assert any(c.check_class is CheckClass.ADDRESS for c in split.address)
    # Unknown class defaults conservatively to VALUE!
    val_names = {c.name for c in split.value}
    assert "index_bounds:idx" in val_names
    assert "mystery_future_check" in val_names
    assert split.report()["all_checks_active"] is True

    # Marking a parameter static / checking_once is explicitly reported!
    knl_once = knl_lir.checking_once("idx")
    rep = knl_once.check_report()
    assert rep["checks"]["all_checks_active"] is False
    assert any(d["param"] == "idx" for d in rep["checks"]["disabled"])


# ---------------------------------------------------------------------------
# 2. Warm-Table Mutation Tests & Short-Output Reproducer (Rules 1-5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["loopy_cache", "lir", "native_c"])
def test_warm_table_single_mutations_all_refused_with_zero_writes(route: str) -> None:
    sched = Schedule(_scale1d, target="c")
    knl = _compile_route(sched, route)

    # Warm the layout table with a valid call
    x_ok = np.arange(8, dtype=np.float64)
    y_ok = np.zeros(8, dtype=np.float64)
    knl(x=x_ok, y=y_ok)
    np.testing.assert_allclose(y_ok, x_ok * 2.0 + 1.0)
    warm_table_len = len(knl.call_plan.layout_table)
    assert warm_table_len == 1

    # (a) Short output array (with canary guard cells past the end!)
    backing = np.full(12, -999.0, dtype=np.float64)
    y_short = backing[:4]
    with pytest.raises((ValueError, TypeError)):
        knl(x=x_ok, y=y_short)
    np.testing.assert_array_equal(backing, np.full(12, -999.0))
    assert len(knl.call_plan.layout_table) == warm_table_len

    # (b) Wrong output dtype (float32 instead of float64)
    y_f32 = np.full(8, -7.0, dtype=np.float32)
    with pytest.raises((ValueError, TypeError)):
        knl(x=x_ok, y=y_f32)
    np.testing.assert_array_equal(y_f32, np.full(8, -7.0, dtype=np.float32))
    assert len(knl.call_plan.layout_table) == warm_table_len

    # (c) Wrong output byte order (big-endian >f8 instead of native <f8)
    y_be = np.full(8, -5.0, dtype=">f8")
    with pytest.raises((ValueError, TypeError)):
        knl(x=x_ok, y=y_be)
    np.testing.assert_array_equal(y_be, np.full(8, -5.0, dtype=">f8"))
    assert len(knl.call_plan.layout_table) == warm_table_len

    # (d) Overlapping memory views (exact alias AND partial slice overlap!)
    shared = np.arange(16, dtype=np.float64)
    snap = shared.copy()
    with pytest.raises(ValueError, match="share storage"):
        knl(x=shared[:8], y=shared[:8])
    np.testing.assert_array_equal(shared, snap)
    with pytest.raises(ValueError, match="share storage"):
        knl(x=shared[:8], y=shared[4:12])
    np.testing.assert_array_equal(shared, snap)
    assert len(knl.call_plan.layout_table) == warm_table_len

    # (e) Read-only output array
    y_ro = np.full(8, -3.0, dtype=np.float64)
    y_ro.flags.writeable = False
    with pytest.raises(ValueError, match="read-only|writeable"):
        knl(x=x_ok, y=y_ro)
    np.testing.assert_array_equal(y_ro, np.full(8, -3.0, dtype=np.float64))
    assert len(knl.call_plan.layout_table) == warm_table_len

    # (f) Non-contiguous output array
    y_strided_backing = np.full(16, -11.0, dtype=np.float64)
    y_strided = y_strided_backing[::2]
    with pytest.raises(ValueError):
        knl(x=x_ok, y=y_strided)
    np.testing.assert_array_equal(y_strided_backing, np.full(16, -11.0))
    assert len(knl.call_plan.layout_table) == warm_table_len


@pytest.mark.parametrize("route", ["loopy_cache", "lir", "native_c"])
def test_warm_table_index_mutation_and_readonly_not_static(route: str) -> None:
    """Rule 3: mutating index in-place is caught; read-only flag alone is NOT static."""
    sched = Schedule(_gather1d, target="c")
    knl = _compile_route(sched, route)

    src = np.arange(10, dtype=np.float64) * 3.0
    idx = np.array([0, 9, 4, 2], dtype=np.int32)
    out = np.full(4, -1.0, dtype=np.float64)

    # Warm the table
    knl(src=src, idx=idx, out=out)
    np.testing.assert_array_equal(out, src[idx])

    # Mutate index in-place out of bounds (upper) -> MUST refuse with zero writes!
    out.fill(-42.0)
    idx[2] = 10
    with pytest.raises(ValueError, match="Fin"):
        knl(src=src, idx=idx, out=out)
    np.testing.assert_array_equal(out, np.full(4, -42.0))

    # Mutate index in-place negative -> MUST refuse with zero writes!
    idx[2] = -1
    with pytest.raises(ValueError, match="Fin"):
        knl(src=src, idx=idx, out=out)
    np.testing.assert_array_equal(out, np.full(4, -42.0))

    # Rule 3: read-only view over writable backing mutated via another view!
    backing_idx = np.array([1, 2, 3, 4], dtype=np.int32)
    ro_view = backing_idx.view()
    ro_view.flags.writeable = False
    knl(src=src, idx=ro_view, out=out)
    np.testing.assert_array_equal(out, src[ro_view])

    # Mutate backing through original writable handle -> read-only view now invalid!
    out.fill(-77.0)
    backing_idx[1] = 99
    with pytest.raises(ValueError, match="Fin"):
        knl(src=src, idx=ro_view, out=out)
    np.testing.assert_array_equal(out, np.full(4, -77.0))


def test_interleaved_non_overlapping_views_accepted_and_aliased_refused() -> None:
    """Section 4.3: simple byte-range check falls back to exact shares_memory."""
    sched = Schedule(_scale1d, target="c")
    knl_strided = sched.compile_c(openmp=False, strided=True, checking_once=False)
    buf = np.arange(16, dtype=np.float64)

    # Warm with non-overlapping interleaved views: even indices -> odd indices
    even = buf[0::2]
    odd = buf[1::2]
    assert not np.shares_memory(even, odd)
    knl_strided(x=even, y=odd)
    np.testing.assert_allclose(odd, even * 2.0 + 1.0)

    # Second call (warm layout hit!) with interleaved views must STILL succeed!
    buf2 = np.arange(16, dtype=np.float64) + 10.0
    knl_strided(x=buf2[0::2], y=buf2[1::2])
    np.testing.assert_allclose(buf2[1::2], buf2[0::2] * 2.0 + 1.0)

    # True strided overlap (buf[0::2] vs buf[0::4]) MUST be refused!
    buf3 = np.arange(32, dtype=np.float64)
    snap = buf3.copy()
    with pytest.raises(ValueError, match="share storage"):
        knl_strided(x=buf3[0:16:2], y=buf3[0:32:4])
    np.testing.assert_array_equal(buf3, snap)


def test_changed_size_scalar_on_warm_table() -> None:
    """Scalar changes (both Real value changes and explicit size mismatches)."""
    sched = Schedule(_axpy_scalar, target="c")
    knl_lir = sched.compile(openmp=False, cache=False)
    knl_nc = sched.compile_c(openmp=False, checking_once=False)

    for knl in (knl_lir, knl_nc):
        x = np.arange(6, dtype=np.float64)
        y = np.zeros(6, dtype=np.float64)
        knl(alpha=2.0, x=x, y=y)
        np.testing.assert_allclose(y, 2.0 * x)
        # Real scalar change hits layout cache and computes new value accurately
        knl(alpha=-3.5, x=x, y=y)
        np.testing.assert_allclose(y, -3.5 * x)
        assert len(knl.call_plan.layout_table) == 1
        # Passing wrong explicit size scalar n=99 must be refused with zero writes
        y.fill(-1.0)
        with pytest.raises((ValueError, TypeError)):
            knl(alpha=1.0, x=x, y=y, n=99)
        np.testing.assert_array_equal(y, np.full(6, -1.0))


# ---------------------------------------------------------------------------
# 3. Differential Fuzz Test: LIR & NativeC vs Slow Reference (Section 6)
# ---------------------------------------------------------------------------


def _call_accepts(fn: Any, kwargs: dict[str, Any]) -> tuple[bool, Any]:
    try:
        fn(**kwargs)
        return True, None
    except (ValueError, TypeError, IndexError) as exc:
        return False, type(exc).__name__


def test_differential_fuzz_plan_vs_slow_reference_100pct_agreement() -> None:
    """Fuzz random valid and broken calls across dense, 2D, and Fin kernels.

    Asserts 100% accept/refuse agreement across:
    - slow reference ``compiled()``,
    - LIR route ``Schedule.compile()``,
    - NativeC route ``Schedule.compile_c(checking_once=False)``.
    """
    rng = np.random.default_rng(20261228)

    # Suite A: _add2d (2D shared sizes, overlap, dtype, writeable, rank)
    s_add = Schedule(_add2d, target="c")
    ref_add = s_add.compiled()
    lpy_add = s_add.compile(openmp=False, cache=False)
    lir_add = compile_lir_c_cached(s_add, openmp=False, cache=False)
    nc_add = s_add.compile_c(openmp=False, checking_once=False)

    total_cases = 0
    for trial in range(80):
        n0 = int(rng.integers(1, 9))
        m0 = int(rng.integers(1, 9))
        mode = trial % 10
        a = rng.standard_normal((n0, m0))
        b = rng.standard_normal((n0, m0))
        out = np.full((n0, m0), -123.0)

        if mode == 1:
            # Short output along axis 0
            out = np.full((max(0, n0 - 1), m0), -123.0)
        elif mode == 2:
            # Mismatched b along axis 1
            b = rng.standard_normal((n0, m0 + 1))
        elif mode == 3:
            # Overlapping out and a
            out = a
        elif mode == 4:
            # Read-only output
            out.flags.writeable = False
        elif mode == 5:
            # Wrong output dtype
            out = np.full((n0, m0), -123.0, dtype=np.float32)
        elif mode == 6:
            # Big-endian output
            out = np.full((n0, m0), -123.0, dtype=">f8")
        elif mode == 7:
            # Wrong rank
            out = np.full((n0 * m0,), -123.0)
        elif mode == 8:
            # Non-contiguous output (Fortran order)
            if n0 > 1 and m0 > 1:
                out = np.asfortranarray(out)

        def _clone_args() -> dict[str, Any]:
            aa = a.copy()
            bb = b.copy()
            if out is a:
                oo = aa
            else:
                oo = out.copy(order="K")
                if not out.flags.writeable:
                    oo.flags.writeable = False
            return {"a": aa, "b": bb, "out": oo}

        ka, kl, kb, kc = _clone_args(), _clone_args(), _clone_args(), _clone_args()
        ok_ref, err_ref = _call_accepts(ref_add, ka)
        ok_lpy, err_lpy = _call_accepts(lpy_add, kl)
        ok_lir, err_lir = _call_accepts(lir_add, kb)
        ok_nc, err_nc = _call_accepts(nc_add, kc)
        assert ok_lpy == ok_ref, (
            f"add2d trial={trial} mode={mode}: "
            f"loopy_cache={ok_lpy}({err_lpy}) vs ref={ok_ref}({err_ref})"
        )
        assert ok_lir == ok_ref, (
            f"add2d trial={trial} mode={mode}: "
            f"lir={ok_lir}({err_lir}) vs ref={ok_ref}({err_ref})"
        )
        assert ok_nc == ok_ref, (
            f"add2d trial={trial} mode={mode}: "
            f"nc={ok_nc}({err_nc}) vs ref={ok_ref}({err_ref})"
        )
        if ok_ref:
            np.testing.assert_allclose(kl["out"], ka["out"])
            np.testing.assert_allclose(kb["out"], ka["out"])
            np.testing.assert_allclose(kc["out"], ka["out"])
        total_cases += 1

    # Suite B: _gather1d (Fin[n] index bounds, negative, overlap, read-only, short out)
    s_g = Schedule(_gather1d, target="c")
    ref_g = s_g.compiled()
    lpy_g = s_g.compile(openmp=False, cache=False)
    lir_g = compile_lir_c_cached(s_g, openmp=False, cache=False)
    nc_g = s_g.compile_c(openmp=False, checking_once=False)

    for trial in range(80):
        n0 = int(rng.integers(2, 16))
        m0 = int(rng.integers(1, 12))
        mode = trial % 8
        src = rng.standard_normal(n0)
        idx = rng.integers(0, n0, size=m0, dtype=np.int32)
        out = np.full(m0, -55.0)

        if mode == 1:
            idx[int(rng.integers(0, m0))] = n0  # upper OOB
        elif mode == 2:
            idx[int(rng.integers(0, m0))] = -1  # negative OOB
        elif mode == 3:
            out = np.full(max(0, m0 - 1), -55.0)  # short output
        elif mode == 4:
            out.flags.writeable = False
        elif mode == 5:
            out = src[:m0] if m0 <= n0 else out  # alias with src
        elif mode == 6:
            # Read-only idx with OOB element
            idx[0] = n0 + 3
            idx.flags.writeable = False

        def _clone_g() -> dict[str, Any]:
            ss = src.copy()
            ii = idx.copy()
            if not idx.flags.writeable:
                ii.flags.writeable = False
            if np.shares_memory(out, src):
                oo = ss[: len(out)]
            else:
                oo = out.copy()
                if not out.flags.writeable:
                    oo.flags.writeable = False
            return {"src": ss, "idx": ii, "out": oo}

        ka, kl, kb, kc = _clone_g(), _clone_g(), _clone_g(), _clone_g()
        ok_ref, err_ref = _call_accepts(ref_g, ka)
        ok_lpy, err_lpy = _call_accepts(lpy_g, kl)
        ok_lir, err_lir = _call_accepts(lir_g, kb)
        ok_nc, err_nc = _call_accepts(nc_g, kc)
        assert ok_lpy == ok_ref, (
            f"gather trial={trial} mode={mode}: "
            f"loopy_cache={ok_lpy}({err_lpy}) vs ref={ok_ref}({err_ref})"
        )
        assert ok_lir == ok_ref, (
            f"gather trial={trial} mode={mode}: "
            f"lir={ok_lir}({err_lir}) vs ref={ok_ref}({err_ref})"
        )
        assert ok_nc == ok_ref, (
            f"gather trial={trial} mode={mode}: "
            f"nc={ok_nc}({err_nc}) vs ref={ok_ref}({err_ref})"
        )
        if ok_ref:
            np.testing.assert_allclose(kl["out"], ka["out"])
            np.testing.assert_allclose(kb["out"], ka["out"])
            np.testing.assert_allclose(kc["out"], ka["out"])
        total_cases += 1

    # Suite C: _scatter_distinct, _bool_select, _nat_copy (40+ cases)
    s_d = Schedule(_scatter_distinct, target="c")
    ref_d = s_d.compiled()
    lir_d = s_d.compile(openmp=False, cache=False)
    nc_d = s_d.compile_c(openmp=False, checking_once=False)
    for trial in range(20):
        n0 = 8
        m0 = 5
        src = rng.standard_normal(m0)
        if trial % 2 == 0:
            idx = rng.choice(n0, size=m0, replace=False).astype(np.int32)
        else:
            idx = np.array([1, 2, 1, 4, 5], dtype=np.int32)  # duplicate!
        ka = {"src": src.copy(), "idx": idx.copy(), "out": np.zeros(n0)}
        kb = {"src": src.copy(), "idx": idx.copy(), "out": np.zeros(n0)}
        kc = {"src": src.copy(), "idx": idx.copy(), "out": np.zeros(n0)}
        ok_ref, _ = _call_accepts(ref_d, ka)
        ok_lir, _ = _call_accepts(lir_d, kb)
        ok_nc, _ = _call_accepts(nc_d, kc)
        assert ok_lir == ok_ref and ok_nc == ok_ref
        total_cases += 1

    s_b = Schedule(_bool_select, target="c")
    ref_b = s_b.compiled()
    lir_b = s_b.compile(openmp=False, cache=False)
    nc_b = s_b.compile_c(openmp=False, checking_once=False)
    for trial in range(20):
        n0 = 6
        x = rng.standard_normal(n0)
        mask = np.array([0, 1, 0, 1, 1, 0], dtype=np.int8)
        if trial % 2 == 1:
            mask[3] = 2  # invalid truth value!
        ka = {"mask": mask.copy(), "x": x.copy(), "out": np.zeros(n0)}
        kb = {"mask": mask.copy(), "x": x.copy(), "out": np.zeros(n0)}
        kc = {"mask": mask.copy(), "x": x.copy(), "out": np.zeros(n0)}
        ok_ref, _ = _call_accepts(ref_b, ka)
        ok_lir, _ = _call_accepts(lir_b, kb)
        ok_nc, _ = _call_accepts(nc_b, kc)
        assert ok_lir == ok_ref and ok_nc == ok_ref
        total_cases += 1

    s_nat = Schedule(_nat_copy, target="c")
    ref_nat = s_nat.compiled()
    lir_nat = s_nat.compile(openmp=False, cache=False)
    nc_nat = s_nat.compile_c(openmp=False, checking_once=False)
    for trial in range(20):
        vals = np.array([0, 5, 10, 2], dtype=np.int64)
        if trial % 2 == 1:
            vals[2] = -3  # invalid Nat!
        ka = {"vals": vals.copy(), "out": np.zeros(4, dtype=np.int64)}
        kb = {"vals": vals.copy(), "out": np.zeros(4, dtype=np.int64)}
        kc = {"vals": vals.copy(), "out": np.zeros(4, dtype=np.int64)}
        ok_ref, _ = _call_accepts(ref_nat, ka)
        ok_lir, _ = _call_accepts(lir_nat, kb)
        ok_nc, _ = _call_accepts(nc_nat, kc)
        assert ok_lir == ok_ref and ok_nc == ok_ref
        total_cases += 1

    assert total_cases == 220
    print(
        f"\n[differential-fuzz] {total_cases}/{total_cases} cases 100% agreed "
        "across ref/loopy_cache/LIR/NativeC"
    )


# ---------------------------------------------------------------------------
# 4. Alternating Layouts + LRU Capacity Bound (Section 6 & Rule 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["loopy_cache", "lir", "native_c"])
def test_alternating_layouts_no_cross_contamination_and_bounded_lru(route: str) -> None:
    sched = Schedule(_add2d, target="c")
    knl = _compile_route(sched, route)

    shapes = [(3, 5), (7, 4), (2, 11)]
    for _round in range(5):
        for sh in shapes:
            a = np.ones(sh, dtype=np.float64) * (sh[0] + 0.5)
            b = np.ones(sh, dtype=np.float64) * (sh[1] + 0.25)
            out = np.zeros(sh, dtype=np.float64)
            knl(a=a, b=b, out=out)
            np.testing.assert_allclose(out, a + b)

    assert len(knl.call_plan.layout_table) == len(shapes)
    assert knl.call_plan.layout_table.hits >= (len(shapes) * 4)

    # Verify bounded LRU eviction respects max_entries
    tbl = LayoutTable(max_entries=4)
    from loopty.backends.call_plan import LayoutEntry

    for i in range(20):
        key = (i,)
        tbl.store(
            key,
            LayoutEntry(
                key=key,
                sizes={"n": i},
                cached_scalars={},
                buf_spans=(),
                direct_buffers_ok=True,
            ),
        )
        assert len(tbl) <= 4
    assert len(tbl) == 4


# ---------------------------------------------------------------------------
# 5. Bind on LIR & NativeC + Same-Layout Swap (Step 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["loopy_cache", "lir", "native_c"])
def test_bind_and_same_layout_swap(route: str) -> None:
    sched = Schedule(_scale1d, target="c")
    knl = _compile_route(sched, route)

    x1 = np.arange(10, dtype=np.float64)
    y1 = np.zeros(10, dtype=np.float64)
    bound = knl.bind(x=x1, y=y1)
    if route in ("loopy_cache", "lir"):
        assert isinstance(bound, BoundCallPlan)

    bound()
    np.testing.assert_allclose(y1, x1 * 2.0 + 1.0)

    # Same-layout swap via call override (zero-copy!)
    x2 = np.arange(10, dtype=np.float64) * 5.0
    bound(x=x2)
    np.testing.assert_allclose(y1, x2 * 2.0 + 1.0)

    # Same-layout swap via .replace() returning a new bound callable
    y2 = np.zeros(10, dtype=np.float64)
    bound2 = bound.replace(x=x2, y=y2)
    bound2()
    np.testing.assert_allclose(y2, x2 * 2.0 + 1.0)

    # Refuses wrong-layout swap without copying
    x_bad_shape = np.arange(8, dtype=np.float64)
    with pytest.raises(ValueError, match="layout"):
        bound(x=x_bad_shape)
    x_bad_dtype = np.arange(10, dtype=np.float32)
    with pytest.raises(ValueError, match="layout"):
        bound.replace(x=x_bad_dtype)

    # Refuses overlapping swap (x swapped with y1!)
    snap = y1.copy()
    with pytest.raises(ValueError, match="share storage"):
        bound(x=y1)
    np.testing.assert_array_equal(y1, snap)

    # Detects mutated metadata on bound buffer
    x1.flags.writeable = False
    with pytest.raises(ValueError, match="prepared buffer changed layout"):
        bound()


@pytest.mark.parametrize("route", ["loopy_cache", "lir", "native_c"])
def test_bind_rechecks_non_static_index_values_and_swap(route: str) -> None:
    sched = Schedule(_gather1d, target="c")
    knl = _compile_route(sched, route)

    src = np.arange(8, dtype=np.float64) * 10.0
    idx = np.array([0, 3, 7, 1], dtype=np.int32)
    out = np.zeros(4, dtype=np.float64)
    bound = knl.bind(src=src, idx=idx, out=out)
    bound()
    np.testing.assert_array_equal(out, src[idx])

    # Swap in bad index array with same layout -> MUST refuse!
    bad_idx = np.array([0, 8, 1, 2], dtype=np.int32)
    out.fill(-9.0)
    with pytest.raises(ValueError, match="Fin"):
        bound(idx=bad_idx)
    np.testing.assert_array_equal(out, np.full(4, -9.0))

    # Mutate bound index array in-place -> MUST refuse on bound()!
    idx[2] = 99
    with pytest.raises(ValueError, match="Fin"):
        bound()
    np.testing.assert_array_equal(out, np.full(4, -9.0))


# ---------------------------------------------------------------------------
# 6. Compiled Entry Check (Python, Fail-Closed, AOT .so, WASM) (Step 4)
# ---------------------------------------------------------------------------


def test_compiled_entry_check_codes_and_fail_closed(tmp_path: Path) -> None:
    from loopty.backends.aot import build_library
    from loopty.backends.c_cache import compile_c_source_cached
    from loopty.backends.call_plan import run_compiled_entry_check_py

    # Direct C entry-check verification for every error code
    knl = Schedule(_gather1d, target="c").compile(openmp=False, cache=False)
    ec_fn = knl.call_plan._ec_ctypes_fn
    assert ec_fn is not None

    src = np.arange(6, dtype=np.float64)
    idx = np.array([0, 5, 2, 1], dtype=np.int32)
    out = np.zeros(4, dtype=np.float64)
    ptrs = (int(src.ctypes.data), int(idx.ctypes.data), int(out.ctypes.data))
    exts = (6, 4, 4)
    strs = (8, 4, 8)
    art = knl.call_plan.entry_check_artifact
    assert art is not None
    sz_map = {"n": 6, "m": 4}
    sizes = tuple(sz_map[nm] for nm in art.size_scalar_names)
    neg_sizes = tuple(-1 if i == 0 else s for i, s in enumerate(sizes))

    assert run_compiled_entry_check_py(ec_fn, ptrs, exts, strs, sizes) == int(
        EntryCheckErrorCode.OK
    )
    assert run_compiled_entry_check_py(ec_fn, ptrs, exts, strs, neg_sizes) == int(
        EntryCheckErrorCode.NEGATIVE_SIZE
    )
    assert run_compiled_entry_check_py(ec_fn, ptrs, (6, 4, 3), strs, sizes) == int(
        EntryCheckErrorCode.EXTENT_MISMATCH
    )
    assert run_compiled_entry_check_py(
        ec_fn, (ptrs[0], ptrs[1], ptrs[0]), exts, strs, sizes
    ) == int(EntryCheckErrorCode.POSSIBLE_OVERLAP)
    assert run_compiled_entry_check_py(
        ec_fn, (ptrs[0], ptrs[1], 0), exts, strs, sizes
    ) == int(EntryCheckErrorCode.NULL_POINTER)

    bad_idx = np.array([0, 6, 2, 1], dtype=np.int32)
    assert run_compiled_entry_check_py(
        ec_fn, (ptrs[0], int(bad_idx.ctypes.data), ptrs[2]), exts, strs, sizes
    ) == int(EntryCheckErrorCode.VALUE_OUT_OF_BOUNDS)

    # Fail-closed on disagreement: compiled check fails while slow check accepts!
    with pytest.raises(ValueError, match="fail-closed"):
        handle_entry_check_failure(
            "demo_kernel",
            int(EntryCheckErrorCode.EXTENT_MISMATCH),
            slow_check=lambda: None,
        )

    # AOT .so build exports <name>__loopty_entry_check in header AND shared library!
    art = build_library(
        Schedule(_scale1d, target="c"),
        name="ec_aot_demo",
        output_dir=tmp_path / "aot_out",
        openmp=False,
    )
    hdr = art.header_path.read_text(encoding="utf-8")
    assert "_scale1d__loopty_entry_check(" in hdr
    assert art.shared_lib_path is not None
    lib = ctypes.CDLL(str(art.shared_lib_path))
    aot_ec = getattr(lib, "_scale1d__loopty_entry_check")
    aot_ec.restype = ctypes.c_int32
    aot_ec.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    x = np.arange(5, dtype=np.float64)
    y = np.zeros(5, dtype=np.float64)
    assert (
        run_compiled_entry_check_py(
            aot_ec, (int(x.ctypes.data), int(y.ctypes.data)), (5, 5), (8, 8), (5,)
        )
        == 0
    )
    # Short output caught inside standalone AOT .so without Python!
    assert run_compiled_entry_check_py(
        aot_ec, (int(x.ctypes.data), int(y.ctypes.data)), (5, 3), (8, 8), (5,)
    ) == int(EntryCheckErrorCode.EXTENT_MISMATCH)
    # Overlap caught inside standalone AOT .so without Python!
    assert run_compiled_entry_check_py(
        aot_ec, (int(x.ctypes.data), int(x.ctypes.data)), (5, 5), (8, 8), (5,)
    ) == int(EntryCheckErrorCode.POSSIBLE_OVERLAP)

    # WASM freestanding entry-check C99 emission check
    wasm_art = emit_entry_check_c(
        "wasm_demo",
        (
            EntryCheckParamSpec("x", "float64", "double", 8, True, True, 1, ("n",)),
            EntryCheckParamSpec("y", "float64", "double", 8, True, False, 1, ("n",)),
        ),
        written_names=frozenset({"y"}),
        size_scalar_names=("n",),
        emit_trampoline=False,
        wasm_compat=True,
    )
    assert 'export_name("wasm_demo__loopty_entry_check")' in wasm_art.c_source
    assert "#include" not in wasm_art.c_source
    # Also confirm freestanding C compiles cleanly with host C99 compiler
    test_src = (
        "#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n"
        + wasm_art.c_source.replace(
            '__attribute__((export_name("wasm_demo__loopty_entry_check"))) ', ""
        )
    )
    compiled = compile_c_source_cached(
        test_src, entry_name="wasm_demo__loopty_entry_check", openmp=False, cache=False
    )
    assert compiled.fn is not None


# ---------------------------------------------------------------------------
# 7. Multi-Thread Safety & Weakref GC Test (Rule 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["loopy_cache", "lir", "native_c"])
def test_multithread_safety_and_weakref_no_array_retention(route: str) -> None:
    sched = Schedule(_scale1d, target="c")
    knl = _compile_route(sched, route)

    # Weakref test: layout table MUST NOT keep user arrays alive!
    refs: list[weakref.ref[Any]] = []
    for sz in (5, 9, 13, 21):
        x_tmp = np.arange(sz, dtype=np.float64)
        y_tmp = np.zeros(sz, dtype=np.float64)
        refs.append(weakref.ref(x_tmp))
        refs.append(weakref.ref(y_tmp))
        knl(x=x_tmp, y=y_tmp)
        np.testing.assert_allclose(y_tmp, x_tmp * 2.0 + 1.0)
        del x_tmp, y_tmp
    gc.collect()
    assert all(r() is None for r in refs), (
        "layout table leaked a reference to user arrays!"
    )

    # 4-thread concurrent stress test with alternating layouts
    barrier = threading.Barrier(4)
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            barrier.wait()
            for it in range(60):
                sz = (8, 16, 24, 32)[(tid + it) % 4]
                x = np.arange(sz, dtype=np.float64) + float(tid * 100 + it)
                y = np.zeros(sz, dtype=np.float64)
                knl(x=x, y=y)
                np.testing.assert_allclose(y, x * 2.0 + 1.0)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(worker, t) for t in range(4)]
        for f in futs:
            f.result()
    assert not errors, f"Concurrent errors: {errors}"


# ---------------------------------------------------------------------------
# 8. Measured Timings (3, 10, 25 args; 1t & 4t; Section 6)
# ---------------------------------------------------------------------------


def _bench_us(fn: Any, iters: int = 5000) -> float:
    for _ in range(min(200, iters // 10)):
        fn()
    t0 = time.process_time()
    for _ in range(iters):
        fn()
    return (time.process_time() - t0) * 1e6 / iters


def _bench_4t_us(make_fn: Any, iters_per_thread: int = 2000) -> float:
    barrier = threading.Barrier(4)

    def run_one(tid: int) -> float:
        fn = make_fn(tid)
        for _ in range(100):
            fn()
        barrier.wait()
        t0 = time.perf_counter()
        for _ in range(iters_per_thread):
            fn()
        return (time.perf_counter() - t0) * 1e6 / iters_per_thread

    with ThreadPoolExecutor(max_workers=4) as pool:
        vals = list(pool.map(run_one, range(4)))
    return sum(vals) / len(vals)


def test_measured_call_overhead_timings() -> None:
    """Measure and report 3/10/25-arg timings on 1t and 4t (LIR & NativeC)."""
    kernels = [
        ("3-arg", _noop3, 3),
        ("10-arg", _noop10, 10),
        ("25-arg", _noop25, 25),
    ]
    print("\n=== CallPlan Timing Report (us/call, small N=8 body) ===")
    print(
        f"{'Route':10s} {'Args':7s} {'First':>9s} {'Known1t':>9s} "
        f"{'Alt1t':>9s} {'Bound1t':>9s} {'Known4t':>9s} {'Bound4t':>9s}"
    )

    for route in ("loopy_cache", "lir", "native_c"):
        for label, kfn, n_args in kernels:
            sched = Schedule(kfn, target="c")
            knl = _compile_route(sched, route)
            a_set1 = [np.ones(8, dtype=np.float64) * (i + 1) for i in range(n_args)]
            a_set2 = [np.ones(8, dtype=np.float64) * (i + 2) for i in range(n_args)]
            b_set1 = [np.ones(12, dtype=np.float64) * (i + 1) for i in range(n_args)]

            t0 = time.perf_counter()
            knl(*a_set1)
            first_us = (time.perf_counter() - t0) * 1e6

            # Warm second layout for alternating benchmark
            knl(*b_set1)

            # Known layout with distinct array objects (a_set2)
            known_1t = _bench_us(lambda: knl(*a_set2), iters=5000)

            # Alternating 2 layouts
            def _alt() -> None:
                knl(*a_set2)
                knl(*b_set1)

            alt_1t = _bench_us(_alt, iters=2500) / 2.0

            # Bound call
            bound = knl.bind(*a_set2)
            bound_1t = _bench_us(bound, iters=10000)

            # 4-thread measurements
            def _make_known(tid: int) -> Any:
                arrs = [
                    np.ones(8, dtype=np.float64) * (tid + i + 1) for i in range(n_args)
                ]
                return lambda: knl(*arrs)

            def _make_bound(tid: int) -> Any:
                arrs = [
                    np.ones(8, dtype=np.float64) * (tid + i + 1) for i in range(n_args)
                ]
                return knl.bind(*arrs)

            known_4t = _bench_4t_us(_make_known, iters_per_thread=1500)
            bound_4t = _bench_4t_us(_make_bound, iters_per_thread=3000)

            print(
                f"{route:10s} {label:7s} {first_us:9.2f} {known_1t:9.2f} "
                f"{alt_1t:9.2f} {bound_1t:9.2f} {known_4t:9.2f} {bound_4t:9.2f}"
            )

            # Loose CI sanity guards (targets <= 10 us known-10, <= 3 us bound)
            if n_args == 10:
                assert known_1t < 50.0, (
                    f"10-arg known-layout too slow: {known_1t:.2f} us"
                )
                assert bound_1t < 20.0, f"10-arg bound too slow: {bound_1t:.2f} us"

    # Value-checked index array timing reported separately (Section 6)
    g_lir = Schedule(_gather1d, target="c").compile(openmp=False, cache=False)
    src = np.arange(1024, dtype=np.float64)
    idx = np.arange(1024, dtype=np.int32)
    out = np.zeros(1024, dtype=np.float64)
    g_lir(src=src, idx=idx, out=out)
    val_checked_us = _bench_us(lambda: g_lir(src=src, idx=idx, out=out), iters=5000)
    print(
        f"value-checked gather (1024 int32 indices, C scan every call): "
        f"{val_checked_us:.2f} us"
    )
