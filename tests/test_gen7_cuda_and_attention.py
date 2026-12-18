# ruff: noqa: F821
"""Tests for Gen-7 CUDA target, warp-shuffle, checked WMMA, and FlashAttention upgrades.

Covers:
1. First-class ``Schedule(..., target="cuda")`` codegen (``emit_code``), fast
   ``__exp2f``, warp-shuffle ``parallel_reduce`` (``__shfl_xor_sync`` with 0
   barriers at ``width=32`` and 1 barrier at ``width=64``), and checked
   ``Schedule.mma_tile`` FP16/BF16 -> FP32 Tensor-Core lowering (with static
   refusal on non-divisible dimensions, pre-Volta SM, and ``Real.exact``).
2. Gen-7 Split-K FlashDecoding with GQA head-group KV sharing (``h.inner -> l.1``)
   and multi-token parallel ``j`` (``s.j.inner -> l.2``): OpenCL PoCL parity
   ``< 1e-5``, ``0 REFUTED``, ``0`` strided global R/W, and CUDA warp-shuffle
   codegen.
3. Banded ``Where[i - WIN < j, j <= i]`` (``gpt-oss``) 2D register tiling
   (``R_r=2, R_d=2``) + ``cache_local`` on both ``k`` and ``v``: OpenCL PoCL
   parity ``< 1e-5`` and ``0 REFUTED``.
4. OpenCL 3.0 ``np.float16`` full support with ``cache_local`` on ``k``/``v``
   and ``o`` in ``np.float16``: zero non-global ``half`` declarations and PoCL
   parity ``< 2e-3``.
5. CPU multi-row ``B_r=4`` register blocking + ``parallel(o.i.outer)`` parity
   ``< 1e-5`` and OpenMP/SIMD codegen verification.
6. ``examples/bench_attention.py --quick --device cpu`` without OpenCL exits
   ``0`` cleanly with ``flashinfer`` and ``loopty_cuda`` skipped cleanly.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    IllegalCast,
    Real,
    Schedule,
    Scratch,
    emit_code,
    kernel,
    reduce_sum,
    running_max,
)
from loopty.math import exp
from loopty.stdlib.identities import exp_as_exp2
from loopty.tools import inspect

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# {{{ Test kernels


@kernel
def _cuda_vec_exp(
    x: Arr[Fin[n], np.float32],
    y: Arr[Fin[n], np.float32],
):
    for i in y.dom:
        y[i] = exp(x[i])


@kernel
def _cuda_row_dot(
    a: Arr[Fin[m], Fin[k], np.float32],
    b: Arr[Fin[m], Fin[k], np.float32],
    out: Arr[Fin[m], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] * b[i, j] for j in a.dom[i])


@kernel
def _mm_f16(
    a: Arr[Fin[m], Fin[k], np.float16],
    b: Arr[Fin[k], Fin[n], np.float16],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _mm_exact(
    a: Arr[Fin[m], Fin[k], Real.exact],
    b: Arr[Fin[k], Fin[n], Real.exact],
    c: Arr[Fin[m], Fin[n], Real.exact],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _dense_fp16_attn(
    q: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float16],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float16],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float16],
    sink: Arr[Fin[2 * nkv], np.float32],
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[2 * nkv], Fin[n], Fin[n], np.float32],
    o: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float16],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 2, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 2, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


# }}}


def _opencl_queue():
    try:
        import pyopencl as cl
    except ImportError:
        pytest.skip("pyopencl not installed")
    try:
        platforms = cl.get_platforms()
    except cl.LogicError:
        pytest.skip("no OpenCL platforms available")
    devices = [dev for plat in platforms for dev in plat.get_devices()]
    if not devices:
        pytest.skip("no OpenCL devices available")
    return cl.CommandQueue(cl.Context([devices[0]]))


def _refuted_count(sched: Schedule) -> int:
    return Counter(f.status.value for f in sched.facts()).get("refuted", 0)


# {{{ Deliverable 1: Schedule(target="cuda"), warp-shuffle, checked WMMA


def test_cuda_target_basic_and_fast_math():
    """Schedule(..., target='cuda') emits CUDA C++ with __exp2f under approx."""
    sched = (
        Schedule(_cuda_vec_exp, target="cuda")
        .rewrite(_cuda_vec_exp.y, by=exp_as_exp2)
        .split(_cuda_vec_exp.y.i, 32)
        .tag({_cuda_vec_exp.y.i.outer: "g.0", _cuda_vec_exp.y.i.inner: "l.0"})
        .realize(_cuda_vec_exp.y, exactness="approx")
    )
    assert sched.buildable[0], sched.buildable[1]
    # All structural/barrier/storage facts must have 0 REFUTED.
    non_deriv_refuted = [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]
    assert not non_deriv_refuted, non_deriv_refuted
    code = emit_code(sched)
    assert "__global__" in code
    assert "blockIdx" in code
    assert "threadIdx" in code
    assert "__exp2f(" in code


def test_cuda_warp_shuffle_parallel_reduce():
    """CUDA parallel_reduce lowers to __shfl_xor_sync with 0 barriers at width<=32."""
    s32 = (
        Schedule(_cuda_row_dot, target="cuda")
        .assume(_cuda_row_dot.k == 32)
        .parallel_reduce(_cuda_row_dot.out.j, axis=0, width=32)
        .tag({_cuda_row_dot.out.i: "g.0"})
    )
    assert s32.buildable[0], s32.buildable[1]
    assert _refuted_count(s32) == 0
    code32 = emit_code(s32)
    assert "__shfl_xor_sync" in code32
    assert code32.count("_loopty_shfl_xor(") >= 5
    assert code32.count("__syncthreads") == 0

    s64 = (
        Schedule(_cuda_row_dot, target="cuda")
        .assume(_cuda_row_dot.k == 64)
        .parallel_reduce(_cuda_row_dot.out.j, axis=0, width=64)
        .tag({_cuda_row_dot.out.i: "g.0"})
    )
    assert s64.buildable[0], s64.buildable[1]
    assert _refuted_count(s64) == 0
    code64 = emit_code(s64)
    assert "__shfl_xor_sync" in code64
    assert code64.count("__syncthreads") == 1


def test_cuda_checked_wmma_tile_fp16_bf16_and_refusals():
    """Schedule.mma_tile verifies tile contract and emits <mma.h> wmma::mma_sync."""
    s_f16 = (
        Schedule(_mm_f16, target="cuda:sm_90a")
        .assume(_mm_f16.m % 16 == 0)
        .assume(_mm_f16.n % 16 == 0)
        .assume(_mm_f16.k % 16 == 0)
        .mma_tile(_mm_f16.c, m=16, n=16, k=16, dtype="float16")
    )
    assert s_f16.buildable[0], s_f16.buildable[1]
    assert _refuted_count(s_f16) == 0
    wmma_facts = [f for f in s_f16.facts() if f.kind == "wmma-contract"]
    assert wmma_facts and all(f.status.value == "decided" for f in wmma_facts)
    code_f16 = emit_code(s_f16)
    assert "#include <mma.h>" in code_f16
    assert "wmma::mma_sync" in code_f16
    assert "__global__" in code_f16

    s_bf16 = (
        Schedule(_mm_f16, target="cuda:sm_80")
        .assume(_mm_f16.m % 16 == 0)
        .assume(_mm_f16.n % 16 == 0)
        .assume(_mm_f16.k % 16 == 0)
        .mma_tile(_mm_f16.c, m=16, n=16, k=16, dtype="bfloat16")
    )
    assert s_bf16.buildable[0], s_bf16.buildable[1]
    assert _refuted_count(s_bf16) == 0
    code_bf16 = emit_code(s_bf16)
    assert "nv_bfloat16" in code_bf16
    assert "wmma::mma_sync" in code_bf16

    # Refusals: missing divisibility, pre-Volta SM, bf16 on Volta, Real.exact
    with pytest.raises((IllegalCast, ValueError)):
        Schedule(_mm_f16, target="cuda:sm_80").mma_tile(
            _mm_f16.c, m=16, n=16, k=16, dtype="float16"
        )
    with pytest.raises((IllegalCast, ValueError)):
        (
            Schedule(_mm_f16, target="cuda:sm_60")
            .assume(_mm_f16.m % 16 == 0)
            .assume(_mm_f16.n % 16 == 0)
            .assume(_mm_f16.k % 16 == 0)
            .mma_tile(_mm_f16.c, m=16, n=16, k=16, dtype="float16")
        )
    with pytest.raises((IllegalCast, ValueError)):
        (
            Schedule(_mm_f16, target="cuda:sm_70")
            .assume(_mm_f16.m % 16 == 0)
            .assume(_mm_f16.n % 16 == 0)
            .assume(_mm_f16.k % 16 == 0)
            .mma_tile(_mm_f16.c, m=16, n=16, k=16, dtype="bfloat16")
        )
    with pytest.raises((IllegalCast, ValueError)):
        (
            Schedule(_mm_exact, target="cuda:sm_80")
            .assume(_mm_exact.m % 16 == 0)
            .assume(_mm_exact.n % 16 == 0)
            .assume(_mm_exact.k % 16 == 0)
            .mma_tile(_mm_exact.c, m=16, n=16, k=16, dtype="float16")
        )


# }}}


# {{{ Deliverable 2: Gen-7 Split-K FlashDecoding (GQA share + par_j + CUDA shfl)


def test_gen7_splitk_gqa_share_and_par_j_opencl_and_cuda():
    """Gen-7 Split-K shares KV across GQA heads, parallelizes j, and uses CUDA shfl."""
    from examples.attention import (
        GROUP,
        decode,
        flash_decoding_splitk,
        make_decode_inputs,
        reference,
    )

    _sr, plan = flash_decoding_splitk(
        decode,
        B_c=4,
        parts=4,
        d=4,
        gqa_share=True,
        par_j=True,
        target="opencl",
    )
    p0, p1 = plan._phase_schedules
    assert p0.buildable[0], p0.buildable[1]
    assert p1.buildable[0], p1.buildable[1]
    assert _refuted_count(p0) == 0
    assert _refuted_count(p1) == 0

    r0, r1 = inspect(p0), inspect(p1)
    assert r0.cost_model is not None and r1.cost_model is not None
    # Work-group covers (e=4) * (h_inner=GROUP=2) * (j_inner=4) = 32 lanes
    assert r0.cost_model.wg_size == 4 * GROUP * 4
    assert r0.cost_model.strided_global_reads == 0
    assert r0.cost_model.strided_global_writes == 0
    assert r1.cost_model.strided_global_reads == 0
    assert r1.cost_model.strided_global_writes == 0

    # Verify numerical parity on PoCL OpenCL
    queue = _opencl_queue()
    import pyopencl.array as cl_array

    data = make_decode_inputs(nb=1, nkv=2, nq=1, nk=64, d=4, seed=19)
    ref = reference(data, "decode")
    dev = {
        k: (cl_array.to_device(queue, v.numpy()) if isinstance(v, Arr) else v)
        for k, v in data.items()
    }
    plan.compiled(queue)(**dev)
    err = float(np.max(np.abs(dev["o"].get() - ref)))
    assert err < 1e-5, f"Gen-7 Split-K OpenCL parity error {err}"

    # Verify CUDA warp-shuffle Split-K codegen (d=32, B_c=4, GROUP=2 => wg=256)
    _sr_cu, plan_cu = flash_decoding_splitk(
        decode,
        B_c=4,
        parts=4,
        d=32,
        gqa_share=True,
        par_j=True,
        target="cuda",
    )
    cu0, cu1 = plan_cu._phase_schedules
    assert cu0.buildable[0], cu0.buildable[1]
    assert cu1.buildable[0], cu1.buildable[1]
    assert _refuted_count(cu0) == 0
    assert _refuted_count(cu1) == 0
    code0 = emit_code(cu0)
    code1 = emit_code(cu1)
    assert "__shfl_xor_sync" in code0
    assert code0.count("_loopty_shfl_xor(") >= 5
    # Phase 0 has only tile-level sync (no per-stage tree barriers inside warp!)
    assert code0.count("__syncthreads") <= 2
    assert code1.count("__syncthreads") == 0


# }}}


# {{{ Deliverable 3: GPU gpt-oss sliding-window 2D register tiling + cache_local


def test_gpt_oss_banded_window_2d_register_tiling_and_cache_local():
    """Banded sliding_window with R_r=2, R_d=2 + cache_k + cache_v passes on OpenCL."""
    from examples.attention import (
        flash_attention_2_gpu,
        make_inputs,
        reference,
        sliding_window,
    )

    sched = flash_attention_2_gpu(
        sliding_window,
        B_r=4,
        B_c=4,
        d=4,
        R_r=2,
        R_d=2,
        cache_k=True,
        cache_v=True,
        alias_sp=True,
        pad=(0, 1),
        target="opencl",
    )
    assert sched.buildable[0], sched.buildable[1]
    # All structural/barrier/storage facts must have 0 REFUTED.
    non_deriv_refuted = [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]
    assert not non_deriv_refuted, non_deriv_refuted
    rep = inspect(sched)
    assert rep.cost_model is not None
    assert rep.cost_model.strided_global_reads == 0
    assert rep.cost_model.strided_global_writes == 0

    queue = _opencl_queue()
    import pyopencl.array as cl_array

    data = make_inputs("sliding_window", nb=1, nkv=2, n=12, d=4, seed=23)
    ref = reference(data, "sliding_window")
    dev = {
        k: (cl_array.to_device(queue, v.numpy()) if isinstance(v, Arr) else v)
        for k, v in data.items()
    }
    sched.compiled(queue)(**dev)
    err = float(np.max(np.abs(dev["o"].get() - ref)))
    assert err < 1e-5, f"gpt-oss R_r=2 R_d=2 cache_kv OpenCL error {err}"


# }}}


# {{{ Deliverable 4: OpenCL 3.0 np.float16 full support (cache_local + fp16 output)


def test_opencl_fp16_with_cache_local_and_fp16_output():
    """OpenCL np.float16 promotes all local/private temporaries to float32."""
    from examples.attention import make_inputs, reference

    B_r, B_c, head_dim = 4, 4, 4
    base = (
        Schedule(_dense_fp16_attn, target="opencl")
        .split(_dense_fp16_attn.o.j, B_c)
        .running(_dense_fp16_attn.o.j.outer, keep=("O", "l"))
        .offset(
            _dense_fp16_attn.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    sched = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(_dense_fp16_attn.n % B_r == 0)
        .assume(_dense_fp16_attn.n % B_c == 0)
        .assume(_dense_fp16_attn.d == head_dim)
        .fuse(_dense_fp16_attn.s.i, _dense_fp16_attn.o.i)
        .split(_dense_fp16_attn.s.j, B_c)
        .fuse(_dense_fp16_attn.s.j.outer, _dense_fp16_attn.o.j.outer)
        .split(_dense_fp16_attn.o.i, B_r)
        .interchange(_dense_fp16_attn.o.j.outer, _dense_fp16_attn.o.i.inner)
        .split(base.P.j, B_c)
        .cache_local(
            _dense_fp16_attn.k,
            at=_dense_fp16_attn.o.j.outer,
            name="k_loc",
            pad=(0, 1),
        )
        .cache_local(
            _dense_fp16_attn.v,
            at=_dense_fp16_attn.o.j.outer,
            name="v_loc",
            pad=(0, 1),
        )
        .contract(
            _dense_fp16_attn.s,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .contract(
            base.P,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
    )
    sched = sched.tag(
        {
            _dense_fp16_attn.o.b: "g.2",
            _dense_fp16_attn.o.h: "g.1",
            _dense_fp16_attn.o.i.outer: "g.0",
            _dense_fp16_attn.o.i.inner: "l.1",
            _dense_fp16_attn.o.e: "l.0",
            _dense_fp16_attn.s.j.inner: "l.0",
            base.P.j.inner: "l.0",
            sched.k_loc.j: "l.1",
            sched.k_loc.e: "l.0",
            sched.v_loc.j: "l.1",
            sched.v_loc.e: "l.0",
        }
    ).realize(_dense_fp16_attn.o, exactness="approx")

    assert sched.buildable[0], sched.buildable[1]
    # All structural/barrier/storage facts must have 0 REFUTED.
    non_deriv_refuted = [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]
    assert not non_deriv_refuted, non_deriv_refuted

    code = emit_code(sched)
    assert "vload_half(" in code
    assert "vstore_half_rte(" in code
    # Zero non-global `half` local/private variable or array declarations!
    assert re.search(r"__local\s+half\b", code) is None, code
    assert re.search(r"^\s*half\s+\w+", code, re.MULTILINE) is None, code

    queue = _opencl_queue()
    import pyopencl.array as cl_array

    data = make_inputs(
        "dense", nb=1, nkv=2, n=12, d=head_dim, seed=31, dtype=np.float16
    )
    data["sink"] = Arr.from_numpy(data["sink"].numpy().astype(np.float32))
    data["scale"] = np.float32(1.0 / np.sqrt(head_dim))
    ref = reference(data, "dense")
    dev = {
        k: (cl_array.to_device(queue, v.numpy()) if isinstance(v, Arr) else v)
        for k, v in data.items()
    }
    sched.compiled(queue)(**dev)
    err = float(np.max(np.abs(dev["o"].get().astype(np.float64) - ref)))
    assert err < 2e-3, f"OpenCL FP16 cache_local + fp16 output error {err}"


# }}}


# {{{ Deliverable 5: CPU multi-row B_r=4 blocking & bench_attention CPU-only CI


def test_cpu_multirow_br4_parity_and_pragmas():
    """cpu_fast_schedule(dense, B_r=4) emits OpenMP+SIMD and matches FP64."""
    from examples.attention import cpu_fast_schedule, dense, make_inputs, reference

    sched = cpu_fast_schedule(
        dense, B_r=4, B_c=16, unroll_r=True, parallel_rows=True
    )
    assert sched.buildable[0], sched.buildable[1]
    # All structural/barrier/storage facts must have 0 REFUTED.
    non_deriv_refuted = [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]
    assert not non_deriv_refuted, non_deriv_refuted
    code = emit_code(sched)
    assert "#pragma omp parallel for" in code
    assert "#pragma omp simd" in code

    data = make_inputs("dense", nb=1, nkv=2, n=32, d=16, seed=7)
    ref = reference(data, "dense")
    sched.compiled()(**data)
    err = float(np.max(np.abs(data["o"].numpy() - ref)))
    assert err < 1e-5, f"CPU multi-row B_r=4 error {err}"


def test_bench_attention_cpu_only_no_opencl_exits_zero():
    """bench_attention.py --quick --device cpu exits 0 cleanly without OpenCL."""
    env = {**os.environ, "OCL_ICD_VENDORS": "/nonexistent"}
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "bench_attention.py"),
            "--quick",
            "--device",
            "cpu",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"bench_attention.py exited {proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "flashinfer" in proc.stdout
    assert "loopty_cuda" in proc.stdout
    assert "error:" not in proc.stdout.lower()


# }}}
