# ruff: noqa: F821
"""Tests for Upgrade #3 (profiler & compiler feedback) and Upgrade #6 (autotune/Gen-8).

Covers:
1. Self-calibrating ``calibrate_device("c")`` + JSON caching & neutral labels.
2. Real ``parse_ptxas_output`` and ``parse_clang_rpass`` parser tests +
   graceful ``inspect_compiler_feedback``.
3. ``profile_kernel`` wall-time percentiles, calibrated roofline utilization,
   and differential dtype-width ablation diagnosing latency/barrier/issue-bound
   vs bandwidth-bound kernels.
4. Verified cost-guided ``autotune`` on CPU: rejects ``IllegalCast`` cleanly,
   prunes via ``loopty.perf.cost_model.analyze_schedule``, compiles only top-K, and
   beats the unscheduled baseline with verified numerical parity.
5. Gen-8 CUDA lowering primitives: 128-bit ``float4``/``uint4`` vector loads,
   guarded ``sm_80+`` ``cp.async.cg.shared.global``, Gen-8 Split-K FlashDecoding,
   and single-kernel fused WMMA FlashAttention-2 (``0 REFUTED``).
6. Strict lazy top-level exports in ``loopty`` (no eager ``loopy``/``islpy``).
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, Fin, Schedule, Scratch, Where, emit_code, kernel, reduce_sum
from loopty.backends.backend import lower_cuda_cp_async, lower_vectorized_global_loads
from loopty.math import exp
from loopty.perf.autotune import AutotuneSpace, autotune
from loopty.perf.profiler import (
    CalibratedDevice,
    calibrate_device,
    inspect_compiler_feedback,
    parse_clang_rpass,
    parse_ptxas_output,
    profile_kernel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@kernel
def _vec_scale_add(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    s: np.float32,
    c: Arr[Fin[n], np.float32],
):
    for i in c.dom:
        c[i] = a[i] + s * b[i]


@kernel
def _gemm_f32(
    a: Arr[Fin[m], Fin[k], np.float32],
    b: Arr[Fin[k], Fin[n], np.float32],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _recurrence_1d(
    a: Arr[Fin[n], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = a[i] + (out[i - 1] if i > 0 else np.float32(0.0))


# {{{ Upgrade #3: CalibratedDevice, compiler feedback parsers, differential profiler


def test_calibrate_device_cpu_and_cache(tmp_path: Path):
    """calibrate_device('c') measures ceilings quickly and caches JSON cleanly."""
    t0 = time.perf_counter()
    dev = calibrate_device("c", cache=True, force=True, cache_dir=tmp_path)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0
    assert dev.target == "c"
    assert dev.dram_bw_gbs > 0.0
    assert dev.l1_bw_gbs > 0.0
    assert dev.compute_gflops > 0.0
    assert dev.launch_overhead_us >= 0.0
    assert dev.ridge_point > 0.0
    assert dev.device_label.startswith("host-c-")
    md = dev.summary()
    assert "DRAM/L2 STREAM Bandwidth" in md
    assert "FP32 Compute Ceiling" in md

    # Second call should load directly from cache with identical timestamp.
    t1 = time.perf_counter()
    dev2 = calibrate_device("c", cache=True, force=False, cache_dir=tmp_path)
    assert (time.perf_counter() - t1) < 0.2
    assert dev2 == dev


def test_parse_ptxas_output_real_sample():
    """parse_ptxas_output extracts registers, smem, cmem, stack, and spills."""
    sample = (
        "ptxas info    : 0 bytes gmem\n"
        "ptxas info    : Compiling entry function 'decode_phase_0' for 'sm_90a'\n"
        "ptxas info    : Function properties for decode_phase_0\n"
        "    0 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads\n"
        "ptxas info    : Used 64 registers, 4096+0 bytes smem, "
        "384 bytes cmem[0], 16 bytes cmem[2]\n"
    )
    fb = parse_ptxas_output(sample)
    assert fb.compiler == "ptxas"
    assert fb.kernel_name == "decode_phase_0"
    assert fb.registers == 64
    assert fb.shared_mem_bytes == 4096
    assert fb.const_mem_bytes == 400
    assert fb.spill_stores_bytes == 16
    assert fb.spill_loads_bytes == 24
    assert fb.stack_frame_bytes == 0
    summary = fb.summary()
    assert "64" in summary
    assert "4096 B" in summary


def test_parse_clang_rpass_real_sample():
    """parse_clang_rpass extracts vectorized widths and missed vectorization reasons."""
    sample = (
        "kernel.c:42:5: remark: vectorized loop "
        "(vectorization width: 16, interleaved count: 2) [-Rpass=loop-vectorize]\n"
        "kernel.c:58:9: remark: loop not vectorized: "
        "cannot prove it is safe to reorder memory operations "
        "[-Rpass-missed=loop-vectorize]\n"
        "kernel.c:77:5: remark: vectorized loop "
        "(vectorization width: 8, interleaved count: 4) [-Rpass=loop-vectorize]\n"
    )
    fb = parse_clang_rpass(sample)
    assert fb.compiler == "clang"
    assert len(fb.vectorized_loops) == 2
    assert fb.vectorized_loops[0]["line"] == 42
    assert fb.vectorized_loops[0]["width"] == 16
    assert fb.vectorized_loops[0]["interleave"] == 2
    assert fb.vectorized_loops[1]["width"] == 8
    assert len(fb.missed_vectorizations) == 1
    assert fb.missed_vectorizations[0]["line"] == 58
    assert "reorder memory operations" in fb.missed_vectorizations[0]["reason"]
    assert "Vectorized loops" in fb.summary()


def test_inspect_compiler_feedback_graceful():
    """inspect_compiler_feedback runs or degrades cleanly without crashing."""
    sched = (
        Schedule(_vec_scale_add, target="c")
        .simd(_vec_scale_add.c.i)
        .with_host_isa()
    )
    fb_c = inspect_compiler_feedback(sched, target="c")
    assert fb_c.compiler == "clang"
    fb_cu = inspect_compiler_feedback(
        'extern "C" __global__ void f() {}', target="cuda"
    )
    assert fb_cu.compiler == "ptxas"


def test_profile_kernel_and_dtype_ablation_diagnosis(tmp_path: Path):
    """profile_kernel reports roofline pct and diagnoses dtype-invariant latency."""
    dev = calibrate_device("c", cache=True, cache_dir=tmp_path)
    n = 65536
    rng = np.random.default_rng(0)
    inputs = {
        "a": Arr.from_numpy(rng.normal(size=n).astype(np.float32)),
        "b": Arr.from_numpy(rng.normal(size=n).astype(np.float32)),
        "s": np.float32(1.5),
        "c": Arr.zeros((n,), np.float32),
    }
    sched = (
        Schedule(_vec_scale_add, target="c")
        .simd(_vec_scale_add.c.i)
        .with_host_isa()
    )
    rep = profile_kernel(
        sched,
        inputs,
        target="c",
        device_profile=dev,
        flops=2 * n,
        warmup=1,
        repeats=5,
    )
    assert rep.median_ms > 0.0
    assert rep.p10_ms <= rep.median_ms <= rep.p90_ms
    assert rep.achieved_gbs is not None and rep.achieved_gbs > 0.0
    assert rep.achieved_gflops is not None and rep.achieved_gflops > 0.0
    assert rep.bw_roofline_pct is not None and rep.bw_roofline_pct > 0.0
    assert "Profile Report" in rep.summary()

    # Differential dtype-width ablation: a latency-bound workload whose wall
    # time barely changes when halving width -> must diagnose
    # "latency/barrier/issue-bound (dtype-width invariant)".
    def _latency_noop(**_kw: object) -> None:
        time.sleep(0.002)

    rep_lat = profile_kernel(
        _latency_noop,
        inputs,
        target="c",
        device_profile=dev,
        flops=2 * n,
        dtype_ablation_fn=lambda: (_latency_noop, inputs),
        warmup=0,
        repeats=3,
    )
    assert rep_lat.ablation_ratio is not None
    assert rep_lat.diagnosis == "latency/barrier/issue-bound (dtype-width invariant)"

    # Near STREAM bandwidth floor diagnosis
    tight_dev = CalibratedDevice(
        target="c",
        fingerprint="test",
        device_label="test-cpu",
        dram_bw_gbs=max(rep.achieved_gbs * 1.2, 0.1),
        l1_bw_gbs=100.0,
        compute_gflops=500.0,
        launch_overhead_us=1.0,
        calibrated_at=0.0,
    )
    rep_bw = profile_kernel(
        sched,
        inputs,
        target="c",
        device_profile=tight_dev,
        flops=2 * n,
        warmup=1,
        repeats=3,
    )
    assert rep_bw.diagnosis == "near hardware bandwidth floor"


# }}}


# {{{ Upgrade #6a: Verified cost-guided autotune on CPU


def test_autotune_cpu_beats_baseline_and_rejects_illegal_cast(tmp_path: Path):
    """autotune rejects IllegalCast, prunes statically, and beats naive CPU baseline."""
    dev = calibrate_device("c", cache=True, cache_dir=tmp_path)
    m, n, k = 128, 128, 128
    rng = np.random.default_rng(7)
    a_np = rng.normal(size=(m, k)).astype(np.float32)
    b_np = rng.normal(size=(k, n)).astype(np.float32)
    inputs = {
        "a": Arr.from_numpy(a_np),
        "b": Arr.from_numpy(b_np),
        "c": Arr.zeros((m, n), np.float32),
    }

    def builder(cfg: dict[str, object]) -> Schedule:
        if cfg["illegal"]:
            # Intentionally illegal parallelization of a carried recurrence!
            return Schedule(_recurrence_1d, target="c").parallel(_recurrence_1d.out.i)
        s = Schedule(_gemm_f32, target="c")
        if cfg["expand"]:
            s = s.expand_reduction(_gemm_f32.c, over=_gemm_f32.c.j)
        tile = int(cfg["tile"])
        if tile > 1:
            s = s.split(_gemm_f32.c.i, tile)
            if cfg["parallel"]:
                s = s.parallel(_gemm_f32.c.i.outer)
        elif cfg["parallel"]:
            s = s.parallel(_gemm_f32.c.i)
        if cfg["simd"]:
            if cfg["expand"]:
                s = s.simd(_gemm_f32.c.j).simd(s.loops.j_zero)
            else:
                s = s.simd(_gemm_f32.c.j)
        if cfg["host_isa"]:
            s = s.with_host_isa()
        return s

    space = AutotuneSpace(
        illegal=(False, True),
        expand=(False, True),
        tile=(1, 16, 32),
        parallel=(False, True),
        simd=(False, True),
        host_isa=(True,),
    )
    res = autotune(
        builder,
        inputs,
        space=space,
        target="c",
        top_k=4,
        max_candidates=48,
        stop_roofline_fraction=0.95,
        device_profile=dev,
        flops=2.0 * m * n * k,
        warmup=1,
        repeats=5,
        baseline_schedule=Schedule(_gemm_f32, target="c"),
    )
    assert res.n_rejected >= 1
    assert any(t.status == "rejected_illegal_cast" for t in res.trials)
    assert res.n_pruned >= 1
    assert 1 <= res.n_benchmarked <= 4
    assert res.baseline_ms is not None
    assert res.speedup is not None and res.speedup > 1.2, res.summary()
    assert "Autotune Result" in res.summary()

    # Verify winning compiled schedule matches NumPy reference.
    check_inputs = {
        "a": Arr.from_numpy(a_np.copy()),
        "b": Arr.from_numpy(b_np.copy()),
        "c": Arr.zeros((m, n), np.float32),
    }
    res.best_compiled(**check_inputs)
    err = float(np.max(np.abs(check_inputs["c"].numpy() - (a_np @ b_np))))
    assert err < 1e-3, f"autotune winner parity error {err}"


# }}}


# {{{ Upgrade #6b: Gen-8 CUDA vector loads, cp.async, Split-K, and fused WMMA


def test_gen8_cuda_vector_loads_and_cp_async():
    """CUDA backend helpers emit 128-bit float4/uint4 loads and guarded cp.async."""
    base = (
        Schedule(_vec_scale_add, target="cuda:sm_90a")
        .split(_vec_scale_add.c.i, 32)
        .tag({_vec_scale_add.c.i.outer: "g.0", _vec_scale_add.c.i.inner: "l.0"})
    )
    s_vec = lower_vectorized_global_loads(base, width=4, target="cuda")
    s_async = lower_cuda_cp_async(s_vec, stages=2)
    assert s_async.buildable[0], s_async.buildable[1]
    assert Counter(f.status.value for f in s_async.facts()).get("refuted", 0) == 0
    code = emit_code(s_async)
    assert "reinterpret_cast<const float4 *>" in code
    assert "reinterpret_cast<const uint4 *>" in code
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)" in code
    assert "cp.async.cg.shared.global" in code
    assert "cp.async.commit_group" in code
    assert "cp.async.wait_group" in code

    # OpenCL vload4 helper
    ocl_base = (
        Schedule(_vec_scale_add, target="opencl")
        .split(_vec_scale_add.c.i, 32)
        .tag({_vec_scale_add.c.i.outer: "g.0", _vec_scale_add.c.i.inner: "l.0"})
    )
    ocl_vec = lower_vectorized_global_loads(ocl_base, width=4, target="opencl")
    assert "vload4(" in emit_code(ocl_vec)


def test_gen8_fused_wmma_attention_cuda_codegen():
    """Gen-8 fused WMMA FlashAttention emits Q@K^T + softmax + P@V with 0 REFUTED."""
    from examples.attention import dense, flash_attention_2_wmma_cuda

    sched = flash_attention_2_wmma_cuda(
        dense, B_r=16, B_c=16, d=64, dtype="float16", use_cp_async=True, arch="sm_90a"
    )
    assert sched.buildable[0], sched.buildable[1]
    assert Counter(f.status.value for f in sched.facts()).get("refuted", 0) == 0

    code = emit_code(sched)
    assert "#include <mma.h>" in code
    assert "#include <cuda_fp16.h>" in code
    assert code.count("wmma::mma_sync") == 2
    assert "exp2f(" in code
    assert "__exp2f" not in code
    assert "reinterpret_cast<const float4 *>" in code
    assert "cp.async.cg.shared.global" in code
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)" in code
    assert "_dense(" in code
    assert "-INFINITY" not in code


def test_gen8_fused_wmma_causal_and_sliding_window_masks():
    """Causal and sliding-window fused WMMA emit real masks + tile skipping."""
    from examples.attention import causal, flash_attention_2_wmma_cuda

    # 1. Causal (j <= i)
    sched_causal = flash_attention_2_wmma_cuda(
        causal, B_r=16, B_c=16, d=64, dtype="float16", use_cp_async=True, arch="sm_90a"
    )
    assert sched_causal.buildable[0], sched_causal.buildable[1]
    assert Counter(f.status.value for f in sched_causal.facts()).get("refuted", 0) == 0
    c_causal = emit_code(sched_causal)
    assert "_causal(" in c_causal
    assert "const int n_seen = (q_row_base + 15) / 16 + 1;" in c_causal
    assert "bool valid = (c_global <= r_global);" in c_causal
    assert "(-INFINITY)" in c_causal
    assert "(blk - blk_start) & 1" in c_causal
    assert "_q_row_base" in c_causal

    # 2. gpt-oss style 4:1 GQA sliding window (i - 128 < j <= i, d=128)
    @kernel
    def _gpt_oss_win128(
        q: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[d], np.float32],
        k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        sink: Arr[Fin[4 * nkv], np.float32],
        scale: np.float32,
        s: Scratch[
            Where[
                b : Fin[nb],
                h : Fin[4 * nkv],
                i : Fin[n],
                j : Fin[n],
                i - 128 < j,
                j <= i,
            ],
            np.float32,
        ],
        o: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[d], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
            ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    sched_win = flash_attention_2_wmma_cuda(
        _gpt_oss_win128,
        B_r=16,
        B_c=16,
        d=64,
        dtype="float16",
        use_cp_async=True,
        arch="sm_90a",
    )
    assert sched_win.buildable[0], sched_win.buildable[1]
    assert Counter(f.status.value for f in sched_win.facts()).get("refuted", 0) == 0
    c_win = emit_code(sched_win)
    assert "_win128(" in c_win
    assert "constexpr int WINDOW = 128;" in c_win
    assert "int min_col = q_row_base - WINDOW + 1;" in c_win
    assert "int blk_start = (min_col > 0) ? (min_col / 16) : 0;" in c_win
    assert "const int n_seen = (q_row_base + 15) / 16 + 1;" in c_win
    assert "(c_global <= r_global) && (c_global > r_global - WINDOW)" in c_win
    assert "(-INFINITY)" in c_win
    assert "const int _kv_h = wmma_h / 4;" in c_win
    assert "(blk - blk_start) & 1" in c_win

    # Wrong explicit GQA group must be refused loudly.
    with pytest.raises(ValueError, match="GQA group=2 does not match"):
        flash_attention_2_wmma_cuda(_gpt_oss_win128, group=2, d=64, arch="sm_90a")


def test_gen8_fused_wmma_refuses_unsupported_where_predicates():
    """Default-deny ISL check refuses any unsupported Where predicate loudly."""
    from examples.attention import flash_attention_2_wmma_cuda

    @kernel
    def _upper_tri_attn(
        q: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
        k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        sink: Arr[Fin[2 * nkv], np.float32],
        scale: np.float32,
        s: Scratch[
            Where[b : Fin[nb], h : Fin[2 * nkv], i : Fin[n], j : Fin[n], j >= i],
            np.float32,
        ],
        o: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h // 2, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h // 2, j, e] for j in s.dom[b, h, i]
            ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    @kernel
    def _even_keys_attn(
        q: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
        k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        sink: Arr[Fin[2 * nkv], np.float32],
        scale: np.float32,
        s: Scratch[
            Where[
                b : Fin[nb],
                h : Fin[2 * nkv],
                i : Fin[n],
                j : Fin[n],
                j % 2 == 0,
            ],
            np.float32,
        ],
        o: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h // 2, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h // 2, j, e] for j in s.dom[b, h, i]
            ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    @kernel
    def _bidir_window_attn(
        q: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
        k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        sink: Arr[Fin[2 * nkv], np.float32],
        scale: np.float32,
        s: Scratch[
            Where[
                b : Fin[nb],
                h : Fin[2 * nkv],
                i : Fin[n],
                j : Fin[n],
                i - 16 < j,
                j <= i + 4,
            ],
            np.float32,
        ],
        o: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h // 2, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h // 2, j, e] for j in s.dom[b, h, i]
            ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    from loopty.backends.backend import lower_cuda_fused_wmma_stages

    for bad_kernel in (_upper_tri_attn, _even_keys_attn, _bidir_window_attn):
        with pytest.raises(ValueError, match="refusing unsupported score domain"):
            flash_attention_2_wmma_cuda(bad_kernel, d=64, arch="sm_90a")
        with pytest.raises(ValueError, match="refusing unsupported score domain"):
            lower_cuda_fused_wmma_stages(
                Schedule(bad_kernel, target="cuda:sm_90a"), head_dim=64
            )


def test_gen8_splitk_flashdecoding_cuda_codegen():
    """Gen-8 Split-K FlashDecoding emits float4 loads, __shfl_xor_sync, 0 REFUTED."""
    from examples.attention import (
        decode,
        flash_decoding_splitk_gen8,
        recommended_splitk_parts,
    )

    from loopty.perf.cost_model import analyze_schedule

    _sr, plan = flash_decoding_splitk_gen8(
        decode, B_c=8, parts=4, d=64, vec_width=4, k_unroll=4, target="cuda"
    )
    p0, p1 = plan._phase_schedules
    assert p0.buildable[0], p0.buildable[1]
    assert p1.buildable[0], p1.buildable[1]
    assert Counter(f.status.value for f in p0.facts()).get("refuted", 0) == 0
    assert Counter(f.status.value for f in p1.facts()).get("refuted", 0) == 0

    c0 = emit_code(p0)
    c1 = emit_code(p1)
    assert "__shfl_xor_sync" in c0
    assert c0.count("_loopty_shfl_xor(") >= 5
    assert "reinterpret_cast<const float4 *>" in c0
    assert "cp.async.cg.shared.global" in c0
    assert "reinterpret_cast<const float4 *>" in c1
    assert c1.count("__syncthreads") == 0

    # GQA 4:1 Split-K parts auto-scaling keeps Hopper CTA grid saturated.
    assert (
        recommended_splitk_parts(
            batch=8, n_kv_heads=32, group=1, gqa_tile=1, n_kv=65536
        )
        == 64
    )
    assert (
        recommended_splitk_parts(
            batch=8, n_kv_heads=8, group=4, gqa_tile=2, n_kv=65536
        )
        == 128
    )
    assert (
        recommended_splitk_parts(
            batch=8, n_kv_heads=8, group=4, gqa_tile=4, n_kv=65536
        )
        == 256
    )

    # 4:1 GQA at d=128 defaults to max_wg=256 (gqa_tile=2, wg=256 instead of 512)
    # and auto-scales parts up when batch/n_kv_heads/n_kv are provided.
    @kernel
    def _decode_gqa4(
        q: Arr[Fin[nb], Fin[4 * nkv], Fin[nq], Fin[d], np.float32],
        k: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
        v: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
        sink: Arr[Fin[4 * nkv], np.float32],
        scale: np.float32,
        s: Scratch[Fin[nb], Fin[4 * nkv], Fin[nq], Fin[nk], np.float32],
        o: Arr[Fin[nb], Fin[4 * nkv], Fin[nq], Fin[d], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
            ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    _sr4, plan4 = flash_decoding_splitk_gen8(
        _decode_gqa4,
        B_c=8,
        d=128,
        group=4,
        batch=8,
        n_kv_heads=8,
        n_kv=65536,
        target="cuda",
    )
    p0_gqa4, p1_gqa4 = plan4._phase_schedules
    assert p0_gqa4.buildable[0], p0_gqa4.buildable[1]
    assert p1_gqa4.buildable[0], p1_gqa4.buildable[1]
    assert Counter(f.status.value for f in p0_gqa4.facts()).get("refuted", 0) == 0
    rep_gqa4 = analyze_schedule(p0_gqa4)
    assert rep_gqa4.wg_size == 256
    assert "__shfl_xor_sync" in emit_code(p0_gqa4)


def test_lazy_top_level_exports_no_eager_loopy():
    """Importing profiler and autotune submodules loads zero loopy/islpy."""
    probe = """import sys
import loopty
from loopty.perf.profiler import (
    CalibratedDevice,
    CompilerFeedback,
    ProfileReport,
    calibrate_device,
    parse_ptxas_output,
    parse_clang_rpass,
    inspect_compiler_feedback,
    profile_kernel,
)
from loopty.perf.autotune import (
    AutotuneSpace,
    AutotuneTrial,
    AutotuneResult,
    autotune,
)
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
