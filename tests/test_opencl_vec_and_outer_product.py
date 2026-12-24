# ruff: noqa: F821
"""Tests for Py3.12 FOR_ITER_GEN fix, OpenCL float4/double2 vec, outer_product_tile."""

from __future__ import annotations

import dis
import re
import warnings
from collections import Counter

import numpy as np
import pytest

from loopty import Arr, Fin, Nat, Schedule, Scratch, emit_code, kernel, reduce_sum
from loopty.backends.executor import LoopyExecutor
from loopty.ir.bytecode import for_targets, normalize_offset, overwritten_before_read
from loopty.perf.cost_model import analyze_schedule
from loopty.perf.roofline import analyze_roofline
from loopty.stdlib.transforms import outer_product_tile
from loopty.verify.contracts import assert_zero_spills, enforce_contracts

# {{{ 1. CPython 3.12 PEP 659 FOR_ITER_GEN +2 f_lasti normalization


def test_py312_for_iter_gen_offset_normalization_unit():
    """normalize_offset maps inline CACHE (+2) offsets back to FOR_ITER."""

    def sample_loop(dom, out):
        for c0 in dom:
            tmp = 1
            out[c0] = tmp

    code = sample_loop.__code__
    insns = list(dis.get_instructions(code))
    for_iter_insns = [ins for ins in insns if ins.opname == "FOR_ITER"]
    assert for_iter_insns, "expected a FOR_ITER instruction"
    for_ins = for_iter_insns[0]
    off = for_ins.offset

    # Exact offset stays unchanged.
    assert normalize_offset(code, off) == off
    assert for_targets(code, off) == ("c0",)

    # Simulated CPython 3.12 FOR_ITER_GEN +2 byte shift onto inline CACHE slot.
    next_idx = insns.index(for_ins) + 1
    next_off = insns[next_idx].offset
    if next_off - off > 2:
        shifted = off + 2
        assert normalize_offset(code, shifted) == off
        assert for_targets(code, shifted) == ("c0",)
        assert overwritten_before_read(code, shifted, "tmp") == overwritten_before_read(
            code, off, "tmp"
        )


def test_py312_for_iter_gen_branched_fin_loop_no_trace_error():
    """Tracing a Fin[n] loop with an inner branch keeps stable loop keys across runs."""

    @kernel
    def _branched_fin_accum(
        n_c0: Nat,
        x: Arr[Fin[n_c0], np.float64],
        mask: Arr[Fin[n_c0], np.int32],
        acc: Scratch[Fin[n_c0], np.float64],
        out: Arr[Fin[n_c0], np.float64],
    ):
        for c0 in Fin[n_c0]:
            if mask[c0] > 0:
                acc[c0] = 2.0 * x[c0]
            else:
                acc[c0] = -x[c0]
            out[c0] = acc[c0] + 1.0

    term = _branched_fin_accum.trace()
    # Every statement must use the canonical loop variable 'c0', never 'c0_0'.
    all_inames = {name for stmt in term.stmts for name in stmt.inames}
    assert "c0" in all_inames
    assert "c0_0" not in all_inames

    sched = Schedule(_branched_fin_accum, target="c")
    assert sched.buildable[0], sched.buildable[1]
    assert Counter(f.status.value for f in sched.facts()).get("refuted", 0) == 0

    rng = np.random.default_rng(123)
    n = 16
    x = rng.normal(size=n)
    mask = rng.integers(0, 2, size=n, dtype=np.int32)
    out = np.zeros(n)
    LoopyExecutor(target="c").run(sched, n_c0=n, x=x, mask=mask, out=out)
    expected = np.where(mask > 0, 2.0 * x, -x) + 1.0
    assert np.allclose(out, expected, atol=1e-12, rtol=1e-12)


def test_site_key_invariant_under_simulated_for_iter_cache_shift(monkeypatch):
    """Tracer.site produces identical keys even if f_lasti shifts +2 between runs."""
    import loopty.ir.bytecode as bc

    # Verify normalize_offset collapses every inline CACHE slot in a real kernel
    # body back to its owning instruction's start offset.
    @kernel
    def _multi_branch(
        n: Nat,
        a: Arr[Fin[n], np.float64],
        b: Arr[Fin[n], np.float64],
        c: Arr[Fin[n], np.float64],
    ):
        for c0 in Fin[n]:
            if a[c0] > 0.0:
                c[c0] = a[c0] + b[c0]
            else:
                c[c0] = a[c0] - b[c0]

    code = _multi_branch.fn.__code__
    insns = list(dis.get_instructions(code))
    for i, ins in enumerate(insns[:-1]):
        gap = insns[i + 1].offset - ins.offset
        for delta in range(0, gap, 2):
            assert bc.normalize_offset(code, ins.offset + delta) == ins.offset

    # Simulate Run 1 reporting FOR_ITER's inline CACHE offset (+2) while Run 0
    # reported FOR_ITER's exact start offset: normalize_offset must collapse
    # both to the exact same site key (zero TraceError, zero c0_0 renaming).
    import importlib

    trace_mod = importlib.import_module("loopty.ir.trace")
    for_offs = {ins.offset for ins in insns if ins.opname == "FOR_ITER"}
    seen_for_calls = {"n": 0, "shifted": 0}
    real_norm = bc.normalize_offset

    def _simulating_py312_norm(c, offset):
        base = real_norm(c, offset)
        if c is code and base in for_offs:
            seen_for_calls["n"] += 1
            if seen_for_calls["n"] >= 2:
                # Ensure Run 1+ exercises the +2 FOR_ITER_GEN inline CACHE slot
                # (on CPython 3.12 f_lasti may already be base + 2 after quickening).
                seen_for_calls["shifted"] += 1
                offset = base + 2
        return real_norm(c, offset)

    monkeypatch.setattr(trace_mod, "normalize_offset", _simulating_py312_norm)
    term = _multi_branch.trace()
    assert seen_for_calls["n"] >= 2
    assert seen_for_calls["shifted"] >= 1
    all_inames = {name for stmt in term.stmts for name in stmt.inames}
    assert all_inames == {"c0"}


# }}}


# {{{ 2. OpenCL GPU float4 / double2 vectorization


@kernel
def _saxpy_f32(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    c: Arr[Fin[n], np.float32],
):
    for i in c.dom:
        c[i] = 2.0 * a[i] + b[i]


@kernel
def _daxpy_f64(
    a: Arr[Fin[n], np.float64],
    b: Arr[Fin[n], np.float64],
    c: Arr[Fin[n], np.float64],
):
    for i in c.dom:
        c[i] = 2.0 * a[i] + b[i]


@kernel
def _gemm_f32(
    a: Arr[Fin[m], Fin[k], np.float32],
    b: Arr[Fin[k], Fin[n], np.float32],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f64(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[k], Fin[n], np.float64],
    c: Arr[Fin[m], Fin[n], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _batched_gemm_f64(
    a: Arr[Fin[nb], Fin[m], Fin[k], np.float64],
    b: Arr[Fin[nb], Fin[k], Fin[n], np.float64],
    c: Arr[Fin[nb], Fin[m], Fin[n], np.float64],
):
    for batch, i, j in c.dom:
        c[batch, i, j] = reduce_sum(
            a[batch, i, r] * b[batch, r, j] for r in a.dom[batch, i]
        )


def _opencl_queue_or_none():
    try:
        import pyopencl as cl
    except ImportError:
        return None
    try:
        ctx = cl.create_some_context(interactive=False)
        return cl.CommandQueue(ctx)
    except Exception:
        return None


def test_opencl_float4_and_double2_vectorization_codegen_and_parity():
    """OpenCL .vectorize() emits float4/double2 types, 0 REFUTED, and live parity."""
    # 1. FP32 1D -> float4
    s32 = (
        Schedule(_saxpy_f32, target="opencl")
        .assume(_saxpy_f32.n % 4 == 0)
        .vectorize(_saxpy_f32.c.i, width=4)
    )
    assert s32.buildable[0], s32.buildable[1]
    assert Counter(f.status.value for f in s32.facts()).get("refuted", 0) == 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code32 = emit_code(s32)
    assert "__global float4 const *__restrict__ a" in code32
    assert "__global float4 *__restrict__ c" in code32
    assert not any("Vectorization of" in str(w.message) for w in caught)

    # 2. FP64 1D -> double2
    s64 = (
        Schedule(_daxpy_f64, target="opencl")
        .assume(_daxpy_f64.n % 2 == 0)
        .vectorize(_daxpy_f64.c.i, width=2)
    )
    assert s64.buildable[0], s64.buildable[1]
    assert Counter(f.status.value for f in s64.facts()).get("refuted", 0) == 0
    with warnings.catch_warnings(record=True) as caught64:
        warnings.simplefilter("always")
        code64 = emit_code(s64)
    assert "__global double2 const *__restrict__ a" in code64
    assert "__global double2 *__restrict__ c" in code64
    assert not any("Vectorization of" in str(w.message) for w in caught64)

    # 3. Safety: without divisibility assumption, do NOT emit misaligned float4*
    s_unaligned = Schedule(_saxpy_f32, target="opencl").vectorize(
        _saxpy_f32.c.i, width=4
    )
    assert s_unaligned.buildable[0], s_unaligned.buildable[1]
    code_unaligned = emit_code(s_unaligned)
    assert "__global float4" not in code_unaligned

    # 4. 2D tiled FP64 GEMM -> double2 vector accumulator & coalesced loads
    sg64 = (
        Schedule(_gemm_f64, target="opencl")
        .assume(_gemm_f64.n % 16 == 0)
        .tile(_gemm_f64.c.i, _gemm_f64.c.j, 8, 16)
        .vectorize(_gemm_f64.c.j.inner, width=2)
        .tag(
            {
                _gemm_f64.c.j.outer: "g.0",
                _gemm_f64.c.i.outer: "g.1",
                _gemm_f64.c.j.inner.outer: "l.0",
                _gemm_f64.c.i.inner: "l.1",
            }
        )
    )
    assert sg64.buildable[0], sg64.buildable[1]
    assert Counter(f.status.value for f in sg64.facts()).get("refuted", 0) == 0
    rep64 = analyze_schedule(sg64)
    assert not any(w.code == "UNCOALESCED_GLOBAL_ACCESS" for w in rep64.warnings)
    code_g64 = emit_code(sg64)
    assert "__global double2 const *__restrict__ b" in code_g64
    assert "__global double2 *__restrict__ c" in code_g64
    assert "double2 acc_r" in code_g64

    # 5. 2D tiled FP32 GEMM -> float4 vector accumulator & coalesced loads
    sg32 = (
        Schedule(_gemm_f32, target="opencl")
        .assume(_gemm_f32.n % 32 == 0)
        .tile(_gemm_f32.c.i, _gemm_f32.c.j, 8, 32)
        .vectorize(_gemm_f32.c.j.inner, width=4)
        .tag(
            {
                _gemm_f32.c.j.outer: "g.0",
                _gemm_f32.c.i.outer: "g.1",
                _gemm_f32.c.j.inner.outer: "l.0",
                _gemm_f32.c.i.inner: "l.1",
            }
        )
    )
    assert sg32.buildable[0], sg32.buildable[1]
    assert Counter(f.status.value for f in sg32.facts()).get("refuted", 0) == 0
    rep32 = analyze_schedule(sg32)
    assert not any(w.code == "UNCOALESCED_GLOBAL_ACCESS" for w in rep32.warnings)
    code_g32 = emit_code(sg32)
    assert "__global float4 const *__restrict__ b" in code_g32
    assert "__global float4 *__restrict__ c" in code_g32
    assert "float4 acc_r" in code_g32

    # 6. Live OpenCL execution parity if pyopencl + device is available
    queue = _opencl_queue_or_none()
    if queue is not None:
        import pyopencl.array as cla

        rng = np.random.default_rng(7)
        a32 = rng.normal(size=128).astype(np.float32)
        b32 = rng.normal(size=128).astype(np.float32)
        out32 = np.zeros(128, dtype=np.float32)
        LoopyExecutor(target="opencl", queue=queue).run(s32, a=a32, b=b32, c=out32)
        assert np.allclose(out32, 2.0 * a32 + b32, atol=1e-6)

        a32_d = cla.to_device(queue, a32)
        b32_d = cla.to_device(queue, b32)
        c32_d = cla.zeros(queue, (128,), np.float32)
        s32.compiled(queue)(a=a32_d, b=b32_d, c=c32_d)
        assert np.allclose(c32_d.get(), 2.0 * a32 + b32, atol=1e-6)

        if "cl_khr_fp64" in queue.device.extensions:
            a64 = rng.normal(size=128)
            b64 = rng.normal(size=128)
            out64 = np.zeros(128)
            LoopyExecutor(target="opencl", queue=queue).run(s64, a=a64, b=b64, c=out64)
            assert np.allclose(out64, 2.0 * a64 + b64, atol=1e-12)

            A = rng.normal(size=(16, 24))
            B = rng.normal(size=(24, 32))
            A_d = cla.to_device(queue, A)
            B_d = cla.to_device(queue, B)
            C_d = cla.zeros(queue, (16, 32), np.float64)
            sg64.compiled(queue)(a=A_d, b=B_d, c=C_d)
            assert np.allclose(C_d.get(), A @ B, atol=1e-12)


# }}}


# {{{ 3. Checked outer_product_tile recipe (OpenCL + CUDA, FP32 + FP64)


@pytest.mark.parametrize("target", ["opencl", "cuda"])
@pytest.mark.parametrize(
    ("kern", "tile_m", "tile_n", "tile_k"),
    [
        (_gemm_f32, 4, 2, 1),
        (_gemm_f64, 4, 2, 1),
        (_gemm_f32, 4, 4, 2),
        (_gemm_f64, 4, 4, 2),
    ],
)
def test_outer_product_tile_zero_spill_and_roofline_gain(
    target: str, kern, tile_m: int, tile_n: int, tile_k: int
):
    """outer_product_tile emits spill-free constant-index registers & cuts traffic."""
    wg_m, wg_n = 8, 8
    block_m, block_n = wg_m * tile_m, wg_n * tile_n

    base_1x1 = outer_product_tile(
        Schedule(kern, target=target),
        row=kern.c.i,
        col=kern.c.j,
        reduce=kern.c.r,
        tile_m=1,
        tile_n=1,
        tile_k=1,
        wg_m=wg_m,
        wg_n=wg_n,
    )
    base_1x1 = base_1x1.assume(kern.m % wg_m == 0).assume(kern.n % wg_n == 0)

    tiled = outer_product_tile(
        Schedule(kern, target=target),
        row=kern.c.i,
        col=kern.c.j,
        reduce=kern.c.r,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        wg_m=wg_m,
        wg_n=wg_n,
    )
    tiled = tiled.assume(kern.m % block_m == 0).assume(kern.n % block_n == 0)
    if tile_k > 1:
        tiled = tiled.assume(kern.k % tile_k == 0)

    assert tiled.buildable[0], tiled.buildable[1]
    assert Counter(f.status.value for f in tiled.facts()).get("refuted", 0) == 0

    rep = analyze_schedule(tiled)
    assert rep.wg_size == wg_m * wg_n
    assert not any(w.code == "DYNAMIC_PRIVATE_ARRAY_INDEX" for w in rep.warnings)
    assert not any(w.code == "UNCOALESCED_GLOBAL_ACCESS" for w in rep.warnings)
    enforce_contracts(tiled, [assert_zero_spills()])

    code = emit_code(tiled)
    # Single outer-product reduction loop with compile-time constant accumulator slots.
    if tile_k == 1:
        assert len(re.findall(r"for \((?:int|long|int64_t) r =", code)) == 1
    acc_slots = tile_m * tile_n
    assert any(
        pat in code
        for pat in (
            f"acc_r[{acc_slots}]",
            f"acc_r[{tile_m} * {tile_n}]",
            f"acc_r[{tile_n} * {tile_m}]",
            f"acc_t[{acc_slots}]",
            f"acc_t[{tile_m} * {tile_n}]",
            f"acc_t[{tile_n} * {tile_m}]",
        )
    )

    # Roofline confirms lower global/L1 traffic and higher arithmetic intensity vs 1x1.
    shapes = {"m": 256, "n": 256, "k": 256}
    rf_base = analyze_roofline(base_1x1, shapes=shapes)
    rf_tiled = analyze_roofline(tiled, shapes=shapes)
    assert (
        rf_tiled.scheduled_ceiling.scheduled_global_bytes
        < rf_base.scheduled_ceiling.scheduled_global_bytes
    )
    assert (
        rf_tiled.scheduled_ceiling.scheduled_arithmetic_intensity
        > rf_base.scheduled_ceiling.scheduled_arithmetic_intensity
    )


def test_outer_product_tile_batched_and_opencl_vec_parity():
    """outer_product_tile handles batched GEMM and OpenCL vec_width=2 double2."""
    # Batched 3D GEMM on CUDA & OpenCL
    for target in ("opencl", "cuda"):
        sb = outer_product_tile(
            Schedule(_batched_gemm_f64, target=target),
            row=_batched_gemm_f64.c.i,
            col=_batched_gemm_f64.c.j,
            reduce=_batched_gemm_f64.c.r,
            batch=_batched_gemm_f64.c.batch,
            tile_m=4,
            tile_n=2,
            wg_m=8,
            wg_n=8,
        ).assume(_batched_gemm_f64.m % 32 == 0).assume(_batched_gemm_f64.n % 16 == 0)
        assert sb.buildable[0], sb.buildable[1]
        assert Counter(f.status.value for f in sb.facts()).get("refuted", 0) == 0
        enforce_contracts(sb, [assert_zero_spills()])

    # OpenCL 4x2 outer_product_tile with double2 vectorization
    sv = (
        outer_product_tile(
            Schedule(_gemm_f64, target="opencl"),
            row=_gemm_f64.c.i,
            col=_gemm_f64.c.j,
            reduce=_gemm_f64.c.r,
            tile_m=4,
            tile_n=2,
            wg_m=8,
            wg_n=8,
            vec_width=2,
        )
        .assume(_gemm_f64.m % 32 == 0)
        .assume(_gemm_f64.n % 16 == 0)
    )
    assert sv.buildable[0], sv.buildable[1]
    assert Counter(f.status.value for f in sv.facts()).get("refuted", 0) == 0
    rep_v = analyze_schedule(sv)
    assert not any(w.code == "DYNAMIC_PRIVATE_ARRAY_INDEX" for w in rep_v.warnings)
    assert not any(w.code == "UNCOALESCED_GLOBAL_ACCESS" for w in rep_v.warnings)
    enforce_contracts(sv, [assert_zero_spills()])
    code_v = emit_code(sv)
    assert "double2 acc_r[4]" in code_v
    assert "__global double2 const *__restrict__ b" in code_v
    assert "__global double2 *__restrict__ c" in code_v

    queue = _opencl_queue_or_none()
    if queue is not None and "cl_khr_fp64" in queue.device.extensions:
        import pyopencl.array as cla

        rng = np.random.default_rng(19)
        A = rng.normal(size=(32, 24))
        B = rng.normal(size=(24, 32))
        A_d = cla.to_device(queue, A)
        B_d = cla.to_device(queue, B)
        C_d = cla.zeros(queue, (32, 32), np.float64)
        sv.compiled(queue)(a=A_d, b=B_d, c=C_d)
        assert np.allclose(C_d.get(), A @ B, atol=1e-12)

        # Also live parity for non-vectorized 4x4x2 outer_product_tile
        s44 = (
            outer_product_tile(
                Schedule(_gemm_f64, target="opencl"),
                row=_gemm_f64.c.i,
                col=_gemm_f64.c.j,
                reduce=_gemm_f64.c.r,
                tile_m=4,
                tile_n=4,
                tile_k=2,
                wg_m=8,
                wg_n=8,
            )
            .assume(_gemm_f64.m % 32 == 0)
            .assume(_gemm_f64.n % 32 == 0)
            .assume(_gemm_f64.k % 2 == 0)
        )
        C2_d = cla.zeros(queue, (32, 32), np.float64)
        s44.compiled(queue)(a=A_d, b=B_d, c=C2_d)
        assert np.allclose(C2_d.get(), A @ B, atol=1e-12)


def test_outer_product_tile_validation():
    """outer_product_tile rejects invalid targets, tile sizes, handles, vec_width."""
    with pytest.raises(ValueError, match="target='opencl' or target='cuda'"):
        outer_product_tile(
            Schedule(_gemm_f64, target="c"),
            row=_gemm_f64.c.i,
            col=_gemm_f64.c.j,
            reduce=_gemm_f64.c.r,
        )
    with pytest.raises(ValueError, match="positive integer"):
        outer_product_tile(
            Schedule(_gemm_f64, target="opencl"),
            row=_gemm_f64.c.i,
            col=_gemm_f64.c.j,
            reduce=_gemm_f64.c.r,
            tile_m=0,
        )
    with pytest.raises(TypeError, match="loop handle"):
        outer_product_tile(
            Schedule(_gemm_f64, target="opencl"),
            row="i",
            col=_gemm_f64.c.j,
            reduce=_gemm_f64.c.r,
        )
    with pytest.raises(ValueError, match="divisible by vec_width"):
        outer_product_tile(
            Schedule(_gemm_f64, target="opencl"),
            row=_gemm_f64.c.i,
            col=_gemm_f64.c.j,
            reduce=_gemm_f64.c.r,
            tile_n=3,
            vec_width=2,
        )
    with pytest.raises(ValueError, match="target='opencl'"):
        outer_product_tile(
            Schedule(_gemm_f64, target="cuda"),
            row=_gemm_f64.c.i,
            col=_gemm_f64.c.j,
            reduce=_gemm_f64.c.r,
            tile_n=2,
            vec_width=2,
        )


# }}}
