# SPDX-License-Identifier: MIT
"""Comprehensive tests for Loopty v0.19.0 FlashAttention-2 (xywei/loopty#501).

Covers:
1. Strictly lazy import boundary (importing ``loopty.methods.flash_attention``
   loads neither ``loopy`` nor ``islpy`` nor ``pyopencl``).
2. ISL obligation discharge (``0 REFUTED``, ``0 UNDECIDED``) on polyhedral
   dense & causal FlashAttention-2 ``@kernel``s and derived ``Schedule``s, plus
   static ``IllegalCast`` refusal on invalid 1-slot state contraction.
3. Numerical exactness against independent FP64 NumPy reference across
   ``N in {64, 128, 256, 512}``, ``D in {32, 64}``, multiple ``(Br, Bc)`` tile
   sizes (including partial/non-divisible tails), both causal and non-causal
   modes, and both FP64 (``<= 1e-13``) and FP32 (``<= 1e-5``) — plus extreme
   negative scores, late maxima, and NaN-filled outputs.
4. Multi-layer ``LIRSchedule`` warp-role pipeline (``double_buffer`` +
   ``split_roles`` + ``parallelize_disjoint``), verifying ring-buffer modulo
   indexing, explicit ``lir.barrier(shared)`` acquire/release barriers, Region
   Lineage DAG staleness (``StaleRegionError``), and full numerical parity.
5. Multi-target codegen: ``target="c"``, ``target="opencl"``,
   ``target="cuda:sm_90a"`` (shared memory + ``exp2f`` + checked WMMA
   ``#include <mma.h>`` / ``wmma::mma_sync`` for FP16 & BF16), and freestanding
   WebAssembly C emission.
6. Analytical complexity & memory-traffic model (``O(N)`` vs ``O(N^2)``).
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from loopty import IllegalCast, emit_code
from loopty.ir.region_lineage import (
    AFFINE_STATUS,
    NON_AFFINE_STATUS,
    StaleRegionError,
)
from loopty.methods import flash_attention as fa

# ---------------------------------------------------------------------------
# 1. Lazy Import & Analytical Memory-Traffic Model
# ---------------------------------------------------------------------------


def test_flash_attention_module_import_is_lazy() -> None:
    """Importing loopty.methods.flash_attention loads no heavy compiler deps."""
    probe = """
import sys
import loopty.methods.flash_attention as fa

assert hasattr(fa, "flash_attention_forward")
bad = [m for m in ("loopy", "islpy", "pyopencl") if m in sys.modules]
assert not bad, f"Unexpected heavy imports on module import: {bad}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_complexity_model_shows_linear_vs_quadratic_memory() -> None:
    """FlashAttention keeps O(N) HBM traffic and O(1) tile scratch vs O(N^2)."""
    m64 = fa.analyze_attention_complexity(1, 4, 64, 64, causal=False, elem_bytes=4)
    m512 = fa.analyze_attention_complexity(1, 4, 512, 64, causal=False, elem_bytes=4)
    m512_c = fa.analyze_attention_complexity(1, 4, 512, 64, causal=True, elem_bytes=4)

    # Tile scratchpad stays constant as N grows from 64 -> 512.
    assert m64.flash_scratch_bytes == m512.flash_scratch_bytes
    # Naive dense workspace scales quadratically (8^2 = 64x).
    assert m512.naive_materialized_bytes == 64 * m64.naive_materialized_bytes
    # FlashAttention HBM traffic scales linearly (8x).
    assert m512.flash_hbm_bytes == pytest.approx(8.0 * m64.flash_hbm_bytes)
    # At N=512, D=64, FlashAttention achieves much higher arithmetic intensity.
    assert m512.flash_arithmetic_intensity > 4.0 * m512.naive_arithmetic_intensity
    assert m512.traffic_reduction > 5.0
    assert m512.workspace_reduction > 30.0
    # Causal halves active pairs: N*(N+1)/2 vs N^2.
    assert m512_c.active_pairs == (512 * 513) // 2
    assert m512.active_pairs == 512 * 512


# ---------------------------------------------------------------------------
# 2. ISL Obligation Discharge & Static Bug Refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_polyhedral_kernel_isl_obligations_zero_refuted_and_undecided(
    causal: bool, dtype: str
) -> None:
    """Every polyhedral attention @kernel discharges with 0 REFUTED, 0 UNDECIDED."""
    knl = (
        fa.make_flash_attention_causal_kernel(dtype)
        if causal
        else fa.make_flash_attention_dense_kernel(dtype)
    )
    summary = fa.verify_polyhedral_obligations(knl)
    assert summary.decided > 0
    assert summary.refuted == 0
    assert summary.undecided == 0
    assert summary.is_clean


def test_one_slot_state_contraction_refused_statically() -> None:
    """Contracting running max m to 1 slot instead of 2 is statically refused."""
    with pytest.raises(IllegalCast):
        fa.one_slot_refusal_schedule(causal=False, dtype="float64", bc=16)


# ---------------------------------------------------------------------------
# 3. Polyhedral CPU FlashAttention-2: ISL Obligations & Numerical Exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    ("dtype", "np_dt", "tol"),
    [("float64", np.float64, 1e-13), ("float32", np.float32, 1e-5)],
)
def test_polyhedral_cpu_schedule_obligations_and_parity(
    causal: bool, dtype: str, np_dt: type[Any], tol: float
) -> None:
    """Polyhedral CPU FlashAttention-2 passes ISL checks and matches reference."""
    br = 1 if causal else 4
    bc = 32
    sched = fa.flash_attention_cpu_schedule(
        causal=causal, dtype=dtype, br=br, bc=bc, parallel_rows=True
    )
    assert sched.buildable[0], sched.buildable[1]
    obs = fa.verify_polyhedral_obligations(sched)
    assert obs.decided > 0
    assert obs.is_clean, obs

    # Sweep sequence lengths N=64, 128, 256, 512 and head dims D=32, 64 on the
    # same symbolic compiled kernel!
    shapes = [(1, 2, 64, 32), (1, 2, 128, 64), (1, 2, 256, 32), (1, 2, 512, 64)]
    for idx, (b, h, n_seq, d_head) in enumerate(shapes):
        rng = np.random.default_rng(1000 + idx * 17 + int(causal))
        q = rng.standard_normal((b, h, n_seq, d_head)).astype(np_dt)
        k = rng.standard_normal((b, h, n_seq, d_head)).astype(np_dt)
        v = rng.standard_normal((b, h, n_seq, d_head)).astype(np_dt)
        out = fa.flash_attention_forward(
            q, k, v, causal=causal, br=br, bc=bc, mode="polyhedral"
        )
        assert np.all(np.isfinite(out))
        ref = fa.reference_attention(q, k, v, causal=causal, dtype=np.float64)
        err = float(np.max(np.abs(out.astype(np.float64) - ref)))
        assert err <= tol, (
            f"polyhedral {dtype} causal={causal} shape={(b, h, n_seq, d_head)}: "
            f"max_abs_err={err:.3e} > {tol:.1e}"
        )


def test_polyhedral_cpu_alternate_tile_size_and_stability_edges() -> None:
    """Verify alternate (Br=4, Bc=16) tiling, late maxima, and all-negative scores."""
    sched = fa.flash_attention_cpu_schedule(
        causal=False, dtype="float64", br=4, bc=16, parallel_rows=True
    )
    assert sched.buildable[0], sched.buildable[1]
    assert fa.verify_polyhedral_obligations(sched).is_clean

    rng = np.random.default_rng(77)
    # 1. Late maxima: huge positive spike in the very last KV block tests
    # online rescaling exp(m_old - m_new).
    q = rng.standard_normal((1, 2, 64, 32))
    k = rng.standard_normal((1, 2, 64, 32))
    v = rng.standard_normal((1, 2, 64, 32))
    k[:, :, -1, :] = 12.0 * q[:, :, 0, :]
    out_late = fa.flash_attention_forward(
        q, k, v, causal=False, br=4, bc=16, mode="polyhedral"
    )
    ref_late = fa.reference_attention(q, k, v, causal=False, dtype=np.float64)
    assert float(np.max(np.abs(out_late - ref_late))) <= 1e-13

    # 2. All-negative scores: shift Q and K so all dot products are large negative.
    q_neg = np.full((1, 2, 64, 32), 2.5)
    k_neg = np.full((1, 2, 64, 32), -2.5) + 0.1 * rng.standard_normal((1, 2, 64, 32))
    out_neg = fa.flash_attention_forward(
        q_neg, k_neg, v, causal=False, br=4, bc=16, mode="polyhedral"
    )
    ref_neg = fa.reference_attention(q_neg, k_neg, v, causal=False, dtype=np.float64)
    assert float(np.max(np.abs(out_neg - ref_neg))) <= 1e-13


# ---------------------------------------------------------------------------
# 4. Multi-Layer LIRSchedule: double_buffer + split_roles + parallelize_disjoint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "np_dt", "tol"),
    [("float64", np.float64, 1e-13), ("float32", np.float32, 1e-5)],
)
def test_lir_pipelined_double_buffer_split_roles_and_parity(
    dtype: str, np_dt: type[Any], tol: float
) -> None:
    """LIRSchedule double_buffer + split_roles + parallelize_disjoint parity."""
    sched = fa.flash_attention_pipelined_lir_schedule(
        dtype=dtype, stages=2, parallel=True
    )
    c_src = sched.emit_c()
    # 2-stage ping-pong ring indexing + shared producer-consumer barriers + OpenMP.
    assert "loopty_mod_i64" in c_src and "2LL" in c_src
    assert "lir.barrier(shared)" in c_src
    assert "#pragma omp" in c_src

    # Region Lineage DAG: pre-split producer/consumer names are stale.
    with pytest.raises(StaleRegionError) as stale_p:
        sched.region("kv_tma_producer")
    assert "kv_tma_producer.producer" in str(stale_p.value)
    with pytest.raises(StaleRegionError) as stale_c:
        sched.region("mma_softmax_consumer")
    assert "mma_softmax_consumer.consumer" in str(stale_c.value)
    assert sched.region("kv_tma_producer.producer").status == AFFINE_STATUS
    assert sched.region("mma_softmax_consumer.consumer").status == NON_AFFINE_STATUS

    # Test N in {64, 128, 256, 512, 73}, D in {32, 64}, multiple (Br, Bc) tiles,
    # and both causal and non-causal masks.
    cases = [
        (1, 2, 64, 32, 4, 16, False),
        (1, 2, 64, 32, 8, 16, True),
        (1, 2, 73, 32, 8, 16, False),  # partial non-divisible tiles
        (1, 2, 73, 32, 8, 16, True),   # partial non-divisible causal tiles
        (1, 2, 128, 64, 16, 32, False),
        (1, 2, 128, 64, 16, 32, True),
        (1, 2, 256, 32, 16, 32, False),
        (1, 2, 256, 32, 16, 32, True),
        (1, 2, 512, 64, 16, 32, False),
        (1, 2, 512, 64, 16, 32, True),
    ]
    for idx, (b, h, n_seq, d_head, br, bc, causal) in enumerate(cases):
        rng = np.random.default_rng(2000 + idx * 31)
        q = rng.standard_normal((b, h, n_seq, d_head)).astype(np_dt)
        k = rng.standard_normal((b, h, n_seq, d_head)).astype(np_dt)
        v = rng.standard_normal((b, h, n_seq, d_head)).astype(np_dt)
        out = fa.flash_attention_forward(
            q, k, v, causal=causal, br=br, bc=bc, mode="lir_pipelined"
        )
        assert np.all(np.isfinite(out))
        ref = fa.reference_attention(q, k, v, causal=causal, dtype=np.float64)
        err = float(np.max(np.abs(out.astype(np.float64) - ref)))
        assert err <= tol, (
            f"lir_pipelined {dtype} causal={causal} N={n_seq} D={d_head} "
            f"br={br} bc={bc}: max_abs_err={err:.3e} > {tol:.1e}"
        )


# ---------------------------------------------------------------------------
# 5. Multi-Target Codegen: OpenCL, CUDA (SRAM + WMMA), WebAssembly
# ---------------------------------------------------------------------------


def test_opencl_flash_attention_codegen_and_obligations() -> None:
    """OpenCL 2D cooperative FlashAttention-2 emits __local SRAM with 0 REFUTED."""
    sched = fa.flash_attention_gpu_schedule(
        target="opencl", causal=False, dtype="float32", br=8, bc=16, d=32
    )
    assert sched.buildable[0], sched.buildable[1]
    obs = fa.verify_polyhedral_obligations(sched)
    assert obs.decided > 0
    assert obs.is_clean, obs

    code = emit_code(sched)
    assert "__kernel" in code
    assert "__local" in code
    assert "barrier(" in code
    assert "exp2(" in code or "native_exp2(" in code


@pytest.mark.parametrize("causal", [False, True])
def test_cuda_flash_attention_codegen_and_obligations(causal: bool) -> None:
    """CUDA Hopper FlashAttention-2 emits __shared__ SRAM + exp2f with 0 REFUTED."""
    sched = fa.flash_attention_gpu_schedule(
        target="cuda:sm_90a", causal=causal, dtype="float32", br=8, bc=16, d=32
    )
    assert sched.buildable[0], sched.buildable[1]
    obs = fa.verify_polyhedral_obligations(sched)
    assert obs.decided > 0
    assert obs.is_clean, obs

    code = emit_code(sched)
    assert "__global__" in code
    assert "__shared__" in code
    assert "blockIdx" in code and "threadIdx" in code
    assert "__syncthreads()" in code
    assert "exp2f(" in code


@pytest.mark.parametrize(
    ("wmma_dtype", "expected_token"),
    [("float16", "wmma::mma_sync"), ("bfloat16", "nv_bfloat16")],
)
def test_cuda_wmma_tensor_core_tile_schedules(
    wmma_dtype: str, expected_token: str
) -> None:
    """Checked Schedule.mma_tile lowers Q@K^T and P@V tiles to wmma::mma_sync."""
    s_qk, s_pv = fa.flash_attention_cuda_wmma_schedules(
        arch="sm_90a", dtype=wmma_dtype
    )
    for sched in (s_qk, s_pv):
        assert sched.buildable[0], sched.buildable[1]
        obs = fa.verify_polyhedral_obligations(sched)
        assert obs.is_clean, obs
        wmma_facts = [f for f in sched.facts() if f.kind == "wmma-contract"]
        assert wmma_facts and all(f.status.value == "decided" for f in wmma_facts)
        code = emit_code(sched)
        assert "#include <mma.h>" in code
        assert "wmma::mma_sync" in code
        assert expected_token in code
        assert "__global__" in code


def test_wasm_flash_attention_c_emission() -> None:
    """Freestanding WebAssembly C source emits cleanly from tiled FlashAttention."""
    wasm_c = fa.flash_attention_wasm_c_source(causal=False, dtype="float32", bc=16)
    assert "flash_attention_dense" in wasm_c
    assert "expf" in wasm_c or "exp(" in wasm_c
    assert len(wasm_c) > 200
