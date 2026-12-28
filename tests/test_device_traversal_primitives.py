"""Tests for device tree-traversal primitives across Python, ISL, C, OpenCL, and CUDA.

Covers all four primitives:
1. Width-pinned bitwise intrinsics (``clz32``, ``clz64``, ``popcount32``,
   ``popcount64``) with zero-safe semantics and ISL bounded-integer typing.
2. Verified device exclusive and inclusive prefix scan (Blelloch workgroup
   ``__local`` / ``__shared__`` + multi-block parallel prefix scan).
3. Subgroup / warp lane and ballot primitives (``subgroup_size``,
   ``subgroup_lane_id``, ``subgroup_ballot``) with CUDA ``__ballot_sync``,
   OpenCL ``sub_group_ballot`` + portable ``__local`` barrier fallback, and
   Native-C 32-lane emulation.
4. Bounded stack-driven traversal loop (``while_bounded``) with static
   termination, early-exit codegen, and ISL in-bounds verification.
5. End-to-end mini Karras radix-tree + warp-cooperative stack-walk pipeline
   exercising all four primitives together across all backends.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Const,
    Fin,
    Real,
    Schedule,
    decided_facts,
    dims,
    emit_code,
    kernel,
    local,
    subgroup_ballot,
    subgroup_lane_id,
    subgroup_size,
    while_bounded,
)
from loopty.backends.executor import LoopyExecutor
from loopty.ir.interpret import interpret
from loopty.math import (
    bit_and,
    bit_xor,
    clz32,
    clz64,
    lshift,
    popcount32,
    popcount64,
)
from loopty.stdlib.scan import (
    exclusive_scan,
    inclusive_scan,
    make_exclusive_scan,
    make_inclusive_scan,
)

pytest.importorskip("loopy")

n, nw, n_nodes, n_q = dims("n nw n_nodes n_q")


def _has_opencl() -> bool:
    try:
        import pyopencl as cl
    except ImportError:
        return False
    try:
        return any(platform.get_devices() for platform in cl.get_platforms())
    except cl.LogicError:
        return False


def _require_opencl() -> None:
    if not _has_opencl():
        pytest.skip("no OpenCL device")


def _nvcc_check(source: str) -> None:
    if shutil.which("nvcc") is None:
        return
    from loopty.backends.cuda.build import build_cubin

    try:
        build_cubin(source, arch="sm_80")
    except RuntimeError as exc:
        if "No such file" in str(exc):
            return
        raise


def _assert_zero_refuted(knl) -> list:
    facts = decided_facts(knl.term)
    refuted = [f for f in facts if f.status is Status.REFUTED]
    assert not refuted, f"Refuted facts for {knl.qualname}: {refuted}"
    return facts


# =========================================================================
# 1. Bitwise Intrinsics: clz32, clz64, popcount32, popcount64
# =========================================================================


@kernel(non_polyhedral=True)
def _bitwise_width_pinned(
    k1: Arr[Fin[n], np.uint64],
    k2: Arr[Fin[n], np.uint64],
    m32: Arr[Fin[n], np.uint32],
    hist64: Arr[Fin[65], np.int32],
    hist32: Arr[Fin[33], np.int32],
    out: Arr[Fin[n], Fin[4], np.int32],
):
    for i in k1.dom:
        delta = clz64(bit_xor(k1[i], k2[i]))
        pc64 = popcount64(k1[i])
        lz32 = clz32(m32[i])
        pc32 = popcount32(m32[i])
        out[i, 0] = delta
        out[i, 1] = pc64
        out[i, 2] = lz32
        out[i, 3] = pc32
        hist64[delta] = hist64[delta] + np.int32(1)
        hist32[pc32] = hist32[pc32] + np.int32(1)


def test_bitwise_python_semantics_and_errors() -> None:
    assert clz32(0) == np.int32(32)
    assert clz32(np.uint32(0)) == np.int32(32)
    assert clz32(np.uint32(1)) == np.int32(31)
    assert clz32(np.uint32(0x80000000)) == np.int32(0)
    assert clz32(np.int32(-1)) == np.int32(0)

    assert clz64(0) == np.int32(64)
    assert clz64(np.uint64(0)) == np.int32(64)
    assert clz64(np.uint64(1)) == np.int32(63)
    assert clz64(np.uint64(1 << 63)) == np.int32(0)
    assert clz64(np.int64(-1)) == np.int32(0)

    assert popcount32(0) == np.int32(0)
    assert popcount32(np.uint32(0xFFFFFFFF)) == np.int32(32)
    assert popcount32(np.uint32(0x0F0F0F0F)) == np.int32(16)

    assert popcount64(0) == np.int32(0)
    assert popcount64(np.uint64((1 << 64) - 1)) == np.int32(64)
    assert popcount64(np.uint64(0x5555555555555555)) == np.int32(32)

    for fn in (clz32, clz64, popcount32, popcount64):
        with pytest.raises(TypeError, match="integer operands"):
            fn(True)
        with pytest.raises(TypeError, match="integer operands"):
            fn(1.5)
        with pytest.raises(TypeError, match="cell by cell"):
            fn(np.array([1, 2], dtype=np.uint32))


def test_bitwise_isl_bounds_native_c_opencl_and_cuda() -> None:
    facts = _assert_zero_refuted(_bitwise_width_pinned)
    hist_bounds = [
        f
        for f in facts
        if f.kind == "in-bounds"
        and ("hist64[" in f.statement or "hist32[" in f.statement)
    ]
    assert hist_bounds
    assert all(f.status is Status.DECIDED for f in hist_bounds)

    k1 = np.array(
        [0, 1, 1 << 63, 0xF00DCAFE12345678, 0x00000000FFFFFFFF, (1 << 64) - 1],
        dtype=np.uint64,
    )
    k2 = np.array(
        [0, 0, 0, 0xF00DCAFE12345678, 0x00000000FFFF0000, 0],
        dtype=np.uint64,
    )
    m32 = np.array(
        [0, 1, 0x80000000, 0xFFFFFFFF, 0x0F0F0F0F, 0x00010000],
        dtype=np.uint32,
    )

    out_nat = Arr.zeros((len(k1), 4), np.int32)
    h64_nat = Arr.zeros(65, np.int32)
    h32_nat = Arr.zeros(33, np.int32)
    _bitwise_width_pinned(
        k1=Arr.from_numpy(k1),
        k2=Arr.from_numpy(k2),
        m32=Arr.from_numpy(m32),
        hist64=h64_nat,
        hist32=h32_nat,
        out=out_nat,
    )
    # Duplicate Morton keys and zero inputs must return exact bit width (64 / 32).
    assert out_nat.numpy()[0, 0] == 64
    assert out_nat.numpy()[3, 0] == 64
    assert out_nat.numpy()[0, 2] == 32
    assert out_nat.numpy()[3, 3] == 32

    # Native-C execution & codegen inspection.
    c_code = emit_code(_bitwise_width_pinned)
    assert "__builtin_clzll" in c_code
    assert "__builtin_clz(" in c_code
    assert "__builtin_popcountll" in c_code
    assert "__builtin_popcount(" in c_code
    res_c = LoopyExecutor().run(
        _bitwise_width_pinned,
        k1=k1,
        k2=k2,
        m32=m32,
        hist64=np.zeros(65, np.int32),
        hist32=np.zeros(33, np.int32),
        out=np.zeros((len(k1), 4), np.int32),
    )
    np.testing.assert_array_equal(res_c["out"], out_nat.numpy())
    np.testing.assert_array_equal(res_c["hist64"], h64_nat.numpy())
    np.testing.assert_array_equal(res_c["hist32"], h32_nat.numpy())

    # CUDA codegen inspection (and optional nvcc compile check).
    cuda_code = emit_code(Schedule(_bitwise_width_pinned, target="cuda:sm_80"))
    assert "__clzll(" in cuda_code
    assert "__clz(" in cuda_code
    assert "__popcll(" in cuda_code
    assert "__popc(" in cuda_code
    _nvcc_check(cuda_code)

    # OpenCL codegen & PoCL execution.
    ocl_code = emit_code(Schedule(_bitwise_width_pinned, target="opencl"))
    assert "clz((ulong)" in ocl_code
    assert "clz((uint)" in ocl_code
    assert "popcount((ulong)" in ocl_code
    assert "popcount((uint)" in ocl_code
    if _has_opencl():
        res_ocl = LoopyExecutor(target="opencl").run(
            _bitwise_width_pinned,
            k1=k1,
            k2=k2,
            m32=m32,
            hist64=np.zeros(65, np.int32),
            hist32=np.zeros(33, np.int32),
            out=np.zeros((len(k1), 4), np.int32),
        )
        np.testing.assert_array_equal(res_ocl["out"], out_nat.numpy())
        np.testing.assert_array_equal(res_ocl["hist64"], h64_nat.numpy())
        np.testing.assert_array_equal(res_ocl["hist32"], h32_nat.numpy())


# =========================================================================
# 2. Verified Device Exclusive / Inclusive Prefix Scan
# =========================================================================


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_exclusive_scan_isl_native_c_and_cuda(dtype) -> None:
    plan = make_exclusive_scan(dtype, block_size=16)
    report = plan.verify()
    assert report.refuted == 0
    assert report.undecided == 0

    rng = np.random.default_rng(123)
    for size in (0, 1, 7, 16, 45, 300):
        if np.issubdtype(dtype, np.integer):
            inp = rng.integers(-8, 12, size=size, dtype=dtype)
        else:
            inp = rng.uniform(-1.5, 2.5, size=size).astype(dtype)
        for target in ("native", "c"):
            out, total = plan.run(inp, target=target, return_total=True)
            plan.check_contract(inp, out, total)

    c_block, c_add = plan.emit_code("c")
    assert "omp parallel for" in c_block
    assert "omp parallel for" in c_add

    cuda_block, cuda_add = plan.emit_code("cuda:sm_80")
    assert "__shared__" in cuda_block
    assert "__syncthreads()" in cuda_block
    assert "blockIdx.x" in cuda_add
    _nvcc_check(cuda_block)
    _nvcc_check(cuda_add)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_exclusive_scan_opencl_pocl(dtype) -> None:
    _require_opencl()
    plan = make_exclusive_scan(dtype, block_size=16)
    ocl_block, ocl_add = plan.emit_code("opencl")
    assert "__local" in ocl_block
    assert "barrier(CLK_LOCAL_MEM_FENCE)" in ocl_block
    assert "get_group_id(0)" in ocl_add

    rng = np.random.default_rng(456)
    for size in (0, 1, 13, 16, 64, 300):
        if np.issubdtype(dtype, np.integer):
            inp = rng.integers(-5, 9, size=size, dtype=dtype)
        else:
            inp = rng.uniform(-1.0, 2.0, size=size).astype(dtype)
        out, total = plan.run(inp, target="opencl", return_total=True)
        plan.check_contract(inp, out, total)


def test_inclusive_scan_and_default_block_size_256() -> None:
    inc_plan = make_inclusive_scan(np.int32, block_size=16)
    rep = inc_plan.verify()
    assert rep.refuted == 0 and rep.undecided == 0

    arr = np.arange(1, 301, dtype=np.int32)
    for target in ("native", "c"):
        out, total = inclusive_scan(
            arr, block_size=16, target=target, return_total=True
        )
        inc_plan.check_contract(arr, out, total)
        assert total == np.int32(300 * 301 // 2)

    plan256 = make_exclusive_scan(np.int32, block_size=256)
    rep256 = plan256.verify()
    assert rep256.refuted == 0 and rep256.undecided == 0
    arr600 = np.ones(600, dtype=np.int32)
    out600, tot600 = exclusive_scan(
        arr600, block_size=256, target="c", return_total=True
    )
    plan256.check_contract(arr600, out600, tot600)
    assert tot600 == np.int32(600)

    with pytest.raises(TypeError, match="prefix scan supports"):
        make_exclusive_scan(np.complex128)
    with pytest.raises(ValueError, match="power of two"):
        make_exclusive_scan(np.int32, block_size=24)


# =========================================================================
# 3. Subgroup / Warp Ballot & Lane Primitives
# =========================================================================


@kernel
def _warp_ballot_compact(
    flags: Arr[Fin[nw], Fin[32], np.int32],
    out_lane: Arr[Fin[nw], Fin[32], np.int32],
    out_mask: Arr[Fin[nw], Fin[32], np.uint32],
    out_prefix: Arr[Fin[nw], Fin[32], np.int32],
    lane_hist: Arr[Fin[32], np.int32],
):
    for w in out_mask.dom:
        for lane in out_mask.dom[w]:
            lid = subgroup_lane_id()
            mask = subgroup_ballot(flags[w, lane] != 0)
            low_mask = lshift(np.uint32(1), lid) - np.uint32(1)
            out_lane[w, lane] = lid
            out_mask[w, lane] = mask
            out_prefix[w, lane] = popcount32(bit_and(mask, low_mask))
            lane_hist[lid] = lane_hist[lid] + np.int32(1)


@kernel
def _flat_1d_ballot(
    flags: Arr[Fin[n], np.int32],
    out_lane: Arr[Fin[n], np.int32],
    out_mask: Arr[Fin[n], np.uint32],
):
    for i in out_mask.dom:
        out_lane[i] = subgroup_lane_id()
        out_mask[i] = subgroup_ballot(flags[i] != 0)


def test_subgroup_primitives_python_isl_c_opencl_and_cuda() -> None:
    assert subgroup_size() == 32
    assert subgroup_ballot([1, 0, 1, 1]) == np.uint32(0b1101)

    facts = _assert_zero_refuted(_warp_ballot_compact)
    lane_hist_facts = [
        f for f in facts if f.kind == "in-bounds" and "lane_hist[" in f.statement
    ]
    assert lane_hist_facts
    assert all(f.status is Status.DECIDED for f in lane_hist_facts)

    rng = np.random.default_rng(77)
    flags = rng.integers(0, 2, size=(4, 32), dtype=np.int32)
    flags[0, :] = 0
    flags[1, :] = 1

    exp_lanes = np.tile(np.arange(32, dtype=np.int32), (4, 1))
    exp_masks = np.zeros((4, 32), dtype=np.uint32)
    exp_prefix = np.zeros((4, 32), dtype=np.int32)
    for w in range(4):
        m = sum((1 << lane) for lane in range(32) if flags[w, lane] != 0)
        exp_masks[w, :] = np.uint32(m)
        running = 0
        for lane in range(32):
            exp_prefix[w, lane] = running
            running += int(flags[w, lane] != 0)

    # Python reference run & term interpreter.
    l_nat = Arr.zeros((4, 32), np.int32)
    m_nat = Arr.zeros((4, 32), np.uint32)
    p_nat = Arr.zeros((4, 32), np.int32)
    h_nat = Arr.zeros(32, np.int32)
    _warp_ballot_compact(
        flags=Arr.from_numpy(flags),
        out_lane=l_nat,
        out_mask=m_nat,
        out_prefix=p_nat,
        lane_hist=h_nat,
    )
    np.testing.assert_array_equal(l_nat.numpy(), exp_lanes)
    np.testing.assert_array_equal(m_nat.numpy(), exp_masks)
    np.testing.assert_array_equal(p_nat.numpy(), exp_prefix)
    np.testing.assert_array_equal(h_nat.numpy(), np.full(32, 4, dtype=np.int32))

    interp_out = interpret(
        _warp_ballot_compact.term,
        {
            "flags": flags,
            "out_lane": np.zeros((4, 32), np.int32),
            "out_mask": np.zeros((4, 32), np.uint32),
            "out_prefix": np.zeros((4, 32), np.int32),
            "lane_hist": np.zeros(32, np.int32),
        },
    )
    np.testing.assert_array_equal(interp_out["out_mask"], exp_masks)
    np.testing.assert_array_equal(interp_out["out_prefix"], exp_prefix)

    # Native-C 32-lane emulation.
    res_c = LoopyExecutor().run(
        _warp_ballot_compact,
        flags=flags,
        out_lane=np.zeros((4, 32), np.int32),
        out_mask=np.zeros((4, 32), np.uint32),
        out_prefix=np.zeros((4, 32), np.int32),
        lane_hist=np.zeros(32, np.int32),
    )
    np.testing.assert_array_equal(res_c["out_lane"], exp_lanes)
    np.testing.assert_array_equal(res_c["out_mask"], exp_masks)
    np.testing.assert_array_equal(res_c["out_prefix"], exp_prefix)

    # 1D non-multiple-of-32 ballot (partial tail warp) across Python and Native-C.
    flags_1d = rng.integers(0, 2, size=50, dtype=np.int32)
    l1_nat = Arr.zeros(50, np.int32)
    m1_nat = Arr.zeros(50, np.uint32)
    _flat_1d_ballot(flags=Arr.from_numpy(flags_1d), out_lane=l1_nat, out_mask=m1_nat)
    res_1d_c = LoopyExecutor().run(
        _flat_1d_ballot,
        flags=flags_1d,
        out_lane=np.zeros(50, np.int32),
        out_mask=np.zeros(50, np.uint32),
    )
    np.testing.assert_array_equal(res_1d_c["out_lane"], l1_nat.numpy())
    np.testing.assert_array_equal(res_1d_c["out_mask"], m1_nat.numpy())

    # CUDA codegen inspection.
    @kernel
    def _warp_vote_only(
        flags: Arr[Fin[nw], Fin[32], np.int32],
        out_lane: Arr[Fin[nw], Fin[32], np.int32],
        out_mask: Arr[Fin[nw], Fin[32], np.uint32],
    ):
        for w in out_mask.dom:
            for lane in out_mask.dom[w]:
                out_lane[w, lane] = subgroup_lane_id()
                out_mask[w, lane] = subgroup_ballot(flags[w, lane] != 0)

    sched_cuda = (
        Schedule(_warp_vote_only, target="cuda:sm_80")
        .tag(_warp_vote_only.w, "g.0")
        .tag(_warp_vote_only.lane, "l.0")
    )
    cuda_code = emit_code(sched_cuda)
    assert "__ballot_sync(0xFFFFFFFFu" in cuda_code
    assert "threadIdx.x & 31" in cuda_code
    _nvcc_check(cuda_code)

    # OpenCL codegen & PoCL execution (portable __local 32-lane fallback).
    sched_ocl = (
        Schedule(_warp_vote_only, target="opencl")
        .tag(_warp_vote_only.w, "g.0")
        .tag(_warp_vote_only.lane, "l.0")
    )
    ocl_code = emit_code(sched_ocl)
    assert "sub_group_ballot" in ocl_code
    assert "__local unsigned int _loopty_sg_ballot[32]" in ocl_code
    assert "barrier(CLK_LOCAL_MEM_FENCE)" in ocl_code
    if _has_opencl():
        res_ocl = LoopyExecutor(target="opencl").run(
            sched_ocl,
            flags=flags,
            out_lane=np.zeros((4, 32), np.int32),
            out_mask=np.zeros((4, 32), np.uint32),
        )
        np.testing.assert_array_equal(res_ocl["out_lane"], exp_lanes)
        np.testing.assert_array_equal(res_ocl["out_mask"], exp_masks)


# =========================================================================
# 4. Bounded Stack-Driven Traversal Loop (while_bounded)
# =========================================================================


@kernel
def _stack_tree_walk(
    left: Arr[Fin[n_nodes], np.int32],
    right: Arr[Fin[n_nodes], np.int32],
    val: Arr[Fin[n_nodes], Real],
    roots: Arr[Fin[n_q], np.int32],
    out: Arr[Fin[n_q], Real],
    steps_taken: Arr[Fin[n_q], np.int32],
    max_steps: Const[int] = 64,
    stack_cap: Const[int] = 32,
):
    for q in out.dom:
        stack = local(Fin[stack_cap], np.int32, memory="private")
        top = local(Fin[1], np.int32, memory="private")
        pop_idx = local(Fin[1], np.int32, memory="private")
        push_l = local(Fin[1], np.int32, memory="private")
        push_r = local(Fin[1], np.int32, memory="private")
        cur = local(Fin[1], np.int32, memory="private")
        acc = local(Fin[1], Real, memory="private")
        cnt = local(Fin[1], np.int32, memory="private")
        stack[0] = roots[q]
        top[0] = np.int32(1)
        acc[0] = 0.0
        cnt[0] = np.int32(0)
        for step in while_bounded(max_steps, top[0] > 0):
            cnt[0] = cnt[0] + np.int32(1)
            pop_idx[0] = top[0] - np.int32(1)
            cur[0] = np.int32(-1)
            if 0 <= pop_idx[0] and pop_idx[0] < stack_cap:
                cur[0] = stack[pop_idx[0]]
                top[0] = pop_idx[0]
            nd = cur[0]
            if 0 <= nd and nd < left.dom.size:
                acc[0] = acc[0] + val[nd]
                lc = left[nd]
                rc = right[nd]
                push_l[0] = top[0]
                if lc >= 0 and 0 <= push_l[0] and push_l[0] < stack_cap:
                    stack[push_l[0]] = lc
                    top[0] = push_l[0] + np.int32(1)
                push_r[0] = top[0]
                if rc >= 0 and 0 <= push_r[0] and push_r[0] < stack_cap:
                    stack[push_r[0]] = rc
                    top[0] = push_r[0] + np.int32(1)
        out[q] = acc[0]
        steps_taken[q] = cnt[0]


def test_while_bounded_stack_walk_and_cap() -> None:
    knl = _stack_tree_walk.specialize(max_steps=64, stack_cap=32)
    facts = _assert_zero_refuted(knl)
    undecided_bounds = [
        f for f in facts if f.kind == "in-bounds" and f.outcome.name == "UNDECIDED"
    ]
    assert not undecided_bounds

    left = np.array([1, 3, 5, -1, -1, -1, -1], dtype=np.int32)
    right = np.array([2, 4, 6, -1, -1, -1, -1], dtype=np.int32)
    val = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=np.float64)
    roots = np.array([0, 1, 2, 5], dtype=np.int32)
    expected_out = np.array([127.0, 26.0, 100.0, 32.0], dtype=np.float64)
    expected_steps = np.array([7, 3, 3, 1], dtype=np.int32)

    out_nat = Arr.zeros(4, np.float64)
    steps_nat = Arr.zeros(4, np.int32)
    knl(
        left=Arr.from_numpy(left),
        right=Arr.from_numpy(right),
        val=Arr.from_numpy(val),
        roots=Arr.from_numpy(roots),
        out=out_nat,
        steps_taken=steps_nat,
    )
    np.testing.assert_allclose(out_nat.numpy(), expected_out)
    np.testing.assert_array_equal(steps_nat.numpy(), expected_steps)

    # Native-C with early-exit break.
    c_code = emit_code(knl)
    assert "break;" in c_code
    res_c = LoopyExecutor().run(
        knl,
        left=left,
        right=right,
        val=val,
        roots=roots,
        out=np.zeros(4, np.float64),
        steps_taken=np.zeros(4, np.int32),
    )
    np.testing.assert_allclose(res_c["out"], expected_out)
    np.testing.assert_array_equal(res_c["steps_taken"], expected_steps)

    # Static max_steps cap enforcement (max_steps=3 stops root 0 after 3 steps).
    capped = _stack_tree_walk.specialize(max_steps=3, stack_cap=32)
    out_cap = Arr.zeros(4, np.float64)
    steps_cap = Arr.zeros(4, np.int32)
    capped(
        left=Arr.from_numpy(left),
        right=Arr.from_numpy(right),
        val=Arr.from_numpy(val),
        roots=Arr.from_numpy(roots),
        out=out_cap,
        steps_taken=steps_cap,
    )
    res_cap_c = LoopyExecutor().run(
        capped,
        left=left,
        right=right,
        val=val,
        roots=roots,
        out=np.zeros(4, np.float64),
        steps_taken=np.zeros(4, np.int32),
    )
    np.testing.assert_array_equal(steps_cap.numpy(), np.array([3, 3, 3, 1], np.int32))
    np.testing.assert_allclose(res_cap_c["out"], out_cap.numpy())
    np.testing.assert_array_equal(res_cap_c["steps_taken"], steps_cap.numpy())

    # CUDA codegen check.
    cuda_code = emit_code(Schedule(knl, target="cuda:sm_80").tag(knl.q, "g.0"))
    assert "break;" in cuda_code
    _nvcc_check(cuda_code)

    # OpenCL PoCL execution.
    sched_ocl = Schedule(knl, target="opencl").tag(knl.q, "g.0")
    assert "break;" in emit_code(sched_ocl)
    if _has_opencl():
        res_ocl = LoopyExecutor(target="opencl").run(
            sched_ocl,
            left=left,
            right=right,
            val=val,
            roots=roots,
            out=np.zeros(4, np.float64),
            steps_taken=np.zeros(4, np.int32),
        )
        np.testing.assert_allclose(res_ocl["out"], expected_out)
        np.testing.assert_array_equal(res_ocl["steps_taken"], expected_steps)


def test_while_bounded_outside_kernel_and_validation() -> None:
    count = [0]
    steps = list(while_bounded(10, lambda: count[0] < 4))
    assert steps == list(range(10))  # count not mutated inside list()
    seen = []
    for s in while_bounded(10, lambda: count[0] < 4):
        seen.append(s)
        count[0] += 1
    assert seen == [0, 1, 2, 3]

    with pytest.raises(ValueError, match="nonnegative"):
        while_bounded(-1, lambda: True)
    with pytest.raises(TypeError, match="integer or symbolic"):
        while_bounded(1.5, lambda: True)
    with pytest.raises(TypeError, match="zero-argument callable"):
        while_bounded(4, True)


# =========================================================================
# 5. End-to-End Mini Karras Radix-Tree + Dual-Tree Traversal Pipeline
# =========================================================================


@kernel
def _karras_lcp_and_active(
    morton_keys: Arr[Fin[n], np.uint64],
    lcp_adj: Arr[Fin[n], np.int32],
    is_unique: Arr[Fin[n], np.int32],
):
    """Stage 1: Karras adjacent-key LCP via clz64 + unique-leaf indicator."""
    for i in morton_keys.dom:
        if i + 1 < morton_keys.dom.size:
            d = clz64(bit_xor(morton_keys[i], morton_keys[i + 1]))
            lcp_adj[i] = d
            is_unique[i] = np.int32(1) if d < np.int32(64) else np.int32(0)
        else:
            lcp_adj[i] = np.int32(64)
            is_unique[i] = np.int32(1)


@kernel
def _warp_query_filter(
    query_active: Arr[Fin[nw], Fin[32], np.int32],
    warp_masks: Arr[Fin[nw], Fin[32], np.uint32],
    warp_counts: Arr[Fin[nw], Fin[32], np.int32],
):
    """Stage 3: 32-lane warp-cooperative ballot + popcount32 active count."""
    for w in warp_masks.dom:
        for lane in warp_masks.dom[w]:
            mask = subgroup_ballot(query_active[w, lane] != 0)
            warp_masks[w, lane] = mask
            warp_counts[w, lane] = popcount32(mask)


def test_end_to_end_karras_scan_ballot_and_dual_tree_walk() -> None:
    """End-to-end mini dual-tree pipeline combining all four primitives."""
    _assert_zero_refuted(_karras_lcp_and_active)
    _assert_zero_refuted(_warp_query_filter)
    walk_knl = _stack_tree_walk.specialize(max_steps=64, stack_cap=32)
    _assert_zero_refuted(walk_knl)

    # Sorted 64-bit Morton keys with intentional duplicate keys (delta == 64).
    keys = np.array(
        [
            0x0000000000000001,
            0x0000000000000001,  # duplicate -> clz64(0) == 64!
            0x0000000000000005,
            0x0000000000000007,
            0x0000000000000010,
            0x0000000000000011,
            0x0000000000000011,  # duplicate
            0x0000000000000019,
        ],
        dtype=np.uint64,
    )

    # Binary tree over the 6 unique Morton leaves (7 internal+leaf nodes).
    left = np.array([1, 3, 5, -1, -1, -1, -1], dtype=np.int32)
    right = np.array([2, 4, 6, -1, -1, -1, -1], dtype=np.int32)
    node_charges = np.array([0.0, 0.0, 0.0, 1.5, 2.5, 3.0, 4.0], dtype=np.float64)
    query_flags = np.zeros((1, 32), dtype=np.int32)
    query_flags[0, [0, 3, 7, 15, 31]] = 1
    query_roots = np.array([0, 1, 2, 3, 6], dtype=np.int32)

    def run_pipeline(target: str) -> dict[str, np.ndarray]:
        n_keys = len(keys)
        if target == "native":
            lcp = Arr.zeros(n_keys, np.int32)
            uniq = Arr.zeros(n_keys, np.int32)
            _karras_lcp_and_active(
                morton_keys=Arr.from_numpy(keys), lcp_adj=lcp, is_unique=uniq
            )
            lcp_arr, uniq_arr = lcp.numpy(), uniq.numpy()

            offsets, n_unique = exclusive_scan(
                uniq_arr, block_size=8, target="native", return_total=True
            )

            w_masks = Arr.zeros((1, 32), np.uint32)
            w_cnts = Arr.zeros((1, 32), np.int32)
            _warp_query_filter(
                query_active=Arr.from_numpy(query_flags),
                warp_masks=w_masks,
                warp_counts=w_cnts,
            )

            pot = Arr.zeros(len(query_roots), np.float64)
            steps = Arr.zeros(len(query_roots), np.int32)
            walk_knl(
                left=Arr.from_numpy(left),
                right=Arr.from_numpy(right),
                val=Arr.from_numpy(node_charges),
                roots=Arr.from_numpy(query_roots),
                out=pot,
                steps_taken=steps,
            )
            return {
                "lcp": lcp_arr,
                "offsets": offsets,
                "n_unique": np.array([n_unique], dtype=np.int32),
                "warp_masks": w_masks.numpy(),
                "warp_counts": w_cnts.numpy(),
                "pot": pot.numpy(),
                "steps": steps.numpy(),
            }

        ex = LoopyExecutor(target=target)
        s1 = (
            Schedule(_karras_lcp_and_active, target=target).tag(
                _karras_lcp_and_active.i, "g.0"
            )
            if target == "opencl"
            else Schedule(_karras_lcp_and_active, target=target)
        )
        r1 = ex.run(
            s1,
            morton_keys=keys,
            lcp_adj=np.zeros(n_keys, np.int32),
            is_unique=np.zeros(n_keys, np.int32),
        )
        offsets, n_unique = exclusive_scan(
            r1["is_unique"], block_size=8, target=target, return_total=True
        )
        s3 = (
            Schedule(_warp_query_filter, target=target)
            .tag(_warp_query_filter.w, "g.0")
            .tag(_warp_query_filter.lane, "l.0")
            if target == "opencl"
            else Schedule(_warp_query_filter, target=target)
        )
        r3 = ex.run(
            s3,
            query_active=query_flags,
            warp_masks=np.zeros((1, 32), np.uint32),
            warp_counts=np.zeros((1, 32), np.int32),
        )
        s4 = (
            Schedule(walk_knl, target=target).tag(walk_knl.q, "g.0")
            if target == "opencl"
            else Schedule(walk_knl, target=target)
        )
        r4 = ex.run(
            s4,
            left=left,
            right=right,
            val=node_charges,
            roots=query_roots,
            out=np.zeros(len(query_roots), np.float64),
            steps_taken=np.zeros(len(query_roots), np.int32),
        )
        return {
            "lcp": r1["lcp_adj"],
            "offsets": offsets,
            "n_unique": np.array([n_unique], dtype=np.int32),
            "warp_masks": r3["warp_masks"],
            "warp_counts": r3["warp_counts"],
            "pot": r4["out"],
            "steps": r4["steps_taken"],
        }

    ref = run_pipeline("native")
    assert ref["lcp"][0] == 64  # duplicate key pair
    assert ref["n_unique"][0] == 6  # 8 keys - 2 duplicates = 6 unique leaves
    assert ref["warp_counts"][0, 0] == 5
    np.testing.assert_allclose(ref["pot"], [11.0, 4.0, 7.0, 1.5, 4.0])

    c_res = run_pipeline("c")
    for k in ref:
        np.testing.assert_allclose(c_res[k], ref[k])

    # Emit & check CUDA source for every stage.
    cuda_s1 = emit_code(
        Schedule(_karras_lcp_and_active, target="cuda:sm_80").tag(
            _karras_lcp_and_active.i, "g.0"
        )
    )
    cuda_s2_b, cuda_s2_a = make_exclusive_scan(np.int32, block_size=8).emit_code(
        "cuda:sm_80"
    )
    cuda_s3 = emit_code(
        Schedule(_warp_query_filter, target="cuda:sm_80")
        .tag(_warp_query_filter.w, "g.0")
        .tag(_warp_query_filter.lane, "l.0")
    )
    cuda_s4 = emit_code(Schedule(walk_knl, target="cuda:sm_80").tag(walk_knl.q, "g.0"))
    assert "__clzll(" in cuda_s1
    assert "__shared__" in cuda_s2_b and "__syncthreads()" in cuda_s2_b
    assert "__ballot_sync(0xFFFFFFFFu" in cuda_s3 and "__popc(" in cuda_s3
    assert "break;" in cuda_s4
    for src in (cuda_s1, cuda_s2_b, cuda_s2_a, cuda_s3, cuda_s4):
        _nvcc_check(src)

    # Full OpenCL PoCL end-to-end parity when an OpenCL device is available.
    if _has_opencl():
        ocl_res = run_pipeline("opencl")
        for k in ref:
            np.testing.assert_allclose(ocl_res[k], ref[k])
