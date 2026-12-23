# ruff: noqa: F821
"""Tests for Stage 3: Idiomatic checked Schedule API + Gen-9/Gen-10 CUDA launchers.

Covers:
1. Lazy-import boundary for ``loopty.backends.cuda.launcher`` and
``loopty.backends.cuda`` exports.
2. ``Schedule.swizzle_local`` (valid 128B/FP64 swizzles, ``DECIDED`` fact,
   ``loopty.backends.cuda.hw_layout`` proof, and loud refusal on bank-conflicting
   layouts).
3. ``Schedule.warp_specialize`` (valid 2/3-stage producer-consumer rings,
   ``DECIDED`` fact, ``loopty.backends.cuda.hw_layout`` BFS proof, and loud refusal with
   counterexamples on deadlocking/aliasing rings).
4. ``Schedule.mma_tile(..., level="wmma" | "mma_sync" | "wgmma")`` across FP16
   and FP64, backwards compatibility, sub-``sm_90a`` refusal for ``wgmma``,
   and unconditional TCB negative-mask refusals on all three levels.
5. ``CompiledCudaKernel`` & ``parse_cubin_ptxas_stats`` diagnostics.
6. All four Gen-9 / Gen-10 builders in ``examples/attention.py`` (plus live
   ``nvcc -cubin -O3`` zero-spill verification when ``nvcc`` is available).
7. ``examples/bench_sota_cuda.py --dry-run --quick`` with ``EvolutionLedger``
   and JSON report generation.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Dim,
    Fin,
    IllegalCast,
    Schedule,
    Where,
    emit_code,
    kernel,
    reduce_sum,
)
from loopty.backends.cuda.launcher import (
    CompiledCudaKernel,
    PtxasStats,
    parse_cubin_ptxas_stats,
)
from loopty.math import exp
from loopty.schedule.storage import UnsupportedStoragePlan
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

B = Dim("B")
H = Dim("H")
M = Dim("M")
N = Dim("N")
K = Dim("K")
D = Dim("D")


# {{{ Test kernels


@kernel
def _gemm_f16_acc_f32(
    a: Arr[Fin[M], Fin[K], np.float16],
    b: Arr[Fin[K], Fin[N], np.float16],
    c: Arr[Fin[M], Fin[N], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f64(
    a: Arr[Fin[M], Fin[K], np.float64],
    b: Arr[Fin[K], Fin[N], np.float64],
    c: Arr[Fin[M], Fin[N], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _masked_gemm_f16_lower_tri(
    a: Arr[Fin[M], Fin[K], np.float16],
    b: Arr[Fin[K], Fin[N], np.float16],
    c: Arr[Where[i : Fin[M], j : Fin[N], j <= i], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _masked_gemm_f64_even(
    a: Arr[Fin[M], Fin[K], np.float64],
    b: Arr[Fin[K], Fin[N], np.float64],
    c: Arr[Where[i : Fin[M], j : Fin[N], j % 2 == 0], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _bad_even_attn(
    q: Arr[Fin[N], Fin[D], np.float32],
    k: Arr[Fin[N], Fin[D], np.float32],
    v: Arr[Fin[N], Fin[D], np.float32],
    o: Arr[Fin[N], Fin[D], np.float32],
):
    s: Arr[Where[i : Fin[N], j : Fin[N], j % 2 == 0], np.float32]
    for i, j in s.dom:
        s[i, j] = reduce_sum(q[i, e] * k[j, e] for e in q.dom[i])
    for i, e in o.dom:
        o[i, e] = reduce_sum(exp(s[i, j]) * v[j, e] for j in s.dom[i])


@kernel
def _dense_attn_small(
    q: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
    k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    sink: Arr[Fin[4 * H], np.float32],
    scale: np.float32,
    o: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
):
    s: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[N], np.float32]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def _causal_attn_small(
    q: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
    k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    sink: Arr[Fin[4 * H], np.float32],
    scale: np.float32,
    o: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
):
    s: Arr[
        Where[b : Fin[B], h : Fin[4 * H], i : Fin[N], j : Fin[N], j <= i],
        np.float32,
    ]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def _window_attn_small(
    q: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
    k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    sink: Arr[Fin[4 * H], np.float32],
    scale: np.float32,
    o: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
):
    s: Arr[
        Where[
            b : Fin[B],
            h : Fin[4 * H],
            i : Fin[N],
            j : Fin[N],
            i - 128 < j,
            j <= i,
        ],
        np.float32,
    ]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


# }}}


# {{{ 1. Lazy-import boundary


def test_launcher_lazy_import_boundary():
    """Importing CompiledCudaKernel must pull in zero heavy runtime packages."""
    code = (
        "import sys; "
        "from loopty.backends.cuda import CompiledCudaKernel, PtxasStats, "
        "compile_emitted_cuda, parse_cubin_ptxas_stats; "
        "heavy = {'numpy', 'loopy', 'islpy', 'pyopencl', 'torch', 'cupy'}; "
        "loaded = sorted(heavy & set(sys.modules)); "
        "assert not loaded, f'heavy imports loaded: {loaded}'"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


# }}}


# {{{ 2. Schedule.swizzle_local


def test_schedule_swizzle_local_valid_fp16_and_fp64():
    """swizzle_local verifies bijection + 32-bank conflict freedom and attaches Fact."""
    base = Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a")
    swz = base.swizzle_local(
        _gemm_f16_acc_f32.a, bits=3, base=3, shift=3, cols=64, elem_bytes=2
    )
    # Immutability: base schedule unchanged
    assert base.swizzle_layouts == {}
    assert "a" in swz.swizzle_layouts
    layout = swz.swizzle_layouts["a"]
    assert (layout.bits, layout.base, layout.shift) == (3, 3, 3)

    swz_facts = [f for f in swz.facts() if f.kind == "swizzle-layout"]
    assert swz_facts, "expected swizzle-layout Fact"
    assert all(f.status.name == "DECIDED" for f in swz_facts)
    assert not any(f.status.name == "REFUTED" for f in swz.facts())

    # FP64 8-byte layout: cols=16, elem_bytes=8 -> 128B row (8x 16B chunks)
    s64 = Schedule(_gemm_f64, target="cuda:sm_90a").swizzle_local(
        _gemm_f64.a, bits=3, base=1, shift=3, cols=16, elem_bytes=8
    )
    assert "a" in s64.swizzle_layouts
    assert s64.swizzle_layouts["a"].elem_bytes == 8


def test_schedule_swizzle_local_refuses_conflicts_and_unknown_arrays():
    """swizzle_local loudly refuses bank-conflicting swizzles and unknown arrays."""
    base = Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a")
    with pytest.raises((IllegalCast, ValueError), match="bank conflict|shift"):
        base.swizzle_local(
            _gemm_f16_acc_f32.a, bits=3, base=3, shift=0, cols=64, elem_bytes=2
        )
    with pytest.raises((IllegalCast, ValueError, KeyError, TypeError)):
        base.swizzle_local("does_not_exist", bits=3, base=3, shift=3, cols=64)


def test_schedule_swizzle_local_verifies_with_hw_layout(monkeypatch):
    """swizzle_local verifies via loopty.backends.cuda.hw_layout and propagates
    refusals."""
    from loopty.backends.cuda import hw_layout

    s = Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a").swizzle_local(
        _gemm_f16_acc_f32.a, bits=3, base=3, shift=3, cols=64, elem_bytes=2
    )
    assert "a" in s.swizzle_layouts
    swz_facts = [f for f in s.facts() if f.kind == "swizzle-layout"]
    assert swz_facts and swz_facts[0].decided_by == "loopty.backends.cuda.hw_layout"

    # Inject a bank-conflict refutation from loopty.backends.cuda.hw_layout and confirm
    # refusal.
    orig_analyze = hw_layout.analyze_bank_conflicts
    monkeypatch.setattr(
        hw_layout,
        "analyze_bank_conflicts",
        lambda spec, **kw: types.SimpleNamespace(
            max_ways=4, fact=orig_analyze(spec, **kw).fact
        ),
    )
    with pytest.raises(
        (IllegalCast, ValueError), match="loopty.backends.cuda.hw_layout"
    ):
        Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a").swizzle_local(
            _gemm_f16_acc_f32.a, bits=3, base=3, shift=3, cols=64, elem_bytes=2
        )


# }}}


# {{{ 3. Schedule.warp_specialize


def test_schedule_warp_specialize_valid_and_refusals():
    """warp_specialize verifies mbarrier circular ring & refuses deadlocks."""
    base = Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a")
    ws = base.warp_specialize(
        producer_warps=1, consumer_warpgroups=1, stages=2, pending_wgmma=0
    )
    assert base.warp_specialization is None
    assert ws.warp_specialization is not None
    assert ws.warp_specialization["stages"] == 2
    assert ws.warp_specialization["total_threads"] == 160

    ws2 = base.warp_specialize(
        producer_warps=1, consumer_warpgroups=2, stages=3, pending_wgmma=1
    )
    assert ws2.warp_specialization["total_threads"] == 288

    ws_facts = [f for f in ws.facts() if f.kind == "warp-specialize"]
    assert ws_facts and all(f.status.name == "DECIDED" for f in ws_facts)
    assert not any(f.status.name == "REFUTED" for f in ws.facts())

    # Buggy ring: stages=1 with pending_wgmma=0 still fails stages >= 2
    with pytest.raises((IllegalCast, ValueError), match="stages"):
        base.warp_specialize(
            producer_warps=1, consumer_warpgroups=1, stages=1, pending_wgmma=0
        )

    # Buggy ring: pending_wgmma >= stages causes WAR aliasing hazard
    with pytest.raises((IllegalCast, ValueError), match="pending_wgmma|WAR|hazard"):
        base.warp_specialize(
            producer_warps=1, consumer_warpgroups=1, stages=2, pending_wgmma=2
        )

    # Non-CUDA target refused
    cpu_sched = Schedule(_gemm_f16_acc_f32, target="c")
    with pytest.raises(UnsupportedStoragePlan, match="cuda"):
        cpu_sched.warp_specialize(stages=2)


def test_schedule_warp_specialize_verifies_with_hw_layout(monkeypatch):
    """warp_specialize verifies via loopty.backends.cuda.hw_layout BFS and refutes bugs.
    """
    from loopty.backends.cuda import hw_layout

    s = Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a").warp_specialize(
        producer_warps=1, consumer_warpgroups=2, stages=3, pending_wgmma=1
    )
    assert s.warp_specialization is not None
    assert s.warp_specialization["hw_ring_states"] > 0
    ws_facts = [f for f in s.facts() if f.kind == "warp-specialize"]
    assert ws_facts and ws_facts[0].decided_by == "loopty.backends.cuda.hw_layout"

    # Counterexample propagation from loopty.backends.cuda.hw_layout
    monkeypatch.setattr(
        hw_layout,
        "verify_tma_ring_protocol",
        lambda spec, **kw: types.SimpleNamespace(
            safe=False,
            violation_kind="WAR",
            counterexample=("WAR overlap at step 2",),
            states_explored=5,
        ),
    )
    with pytest.raises((IllegalCast, ValueError), match="WAR overlap at step 2"):
        Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a").warp_specialize(
            stages=2
        )


# }}}


# {{{ 4. Schedule.mma_tile(level=...) + TCB negative-mask refusals


def test_schedule_mma_tile_wmma_mma_sync_and_wgmma():
    """mma_tile supports level='wmma' (default), 'mma_sync', and 'wgmma'."""
    # 1. Default level='wmma' (backwards compatible)
    s_wmma = (
        Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a")
        .assume(_gemm_f16_acc_f32.M % 16 == 0)
        .assume(_gemm_f16_acc_f32.N % 16 == 0)
        .assume(_gemm_f16_acc_f32.K % 16 == 0)
    )
    s_wmma = s_wmma.mma_tile(_gemm_f16_acc_f32.c, dtype="float16")
    assert len(s_wmma.mma_specs) == 1
    assert s_wmma.mma_specs[0].level == "wmma"
    assert not any(f.status.name == "REFUTED" for f in s_wmma.facts())
    code_wmma = emit_code(s_wmma)
    assert "wmma::mma_sync" in code_wmma

    # 2. level='mma_sync' FP16 (m16n8k16)
    s_sync = (
        Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a")
        .assume(_gemm_f16_acc_f32.M % 16 == 0)
        .assume(_gemm_f16_acc_f32.N % 8 == 0)
        .assume(_gemm_f16_acc_f32.K % 16 == 0)
    )
    s_sync = s_sync.mma_tile(
        _gemm_f16_acc_f32.c, dtype="float16", level="mma_sync", warps=4, stages=2
    )
    assert s_sync.mma_specs[0].level == "mma_sync"
    assert (s_sync.mma_specs[0].m, s_sync.mma_specs[0].n, s_sync.mma_specs[0].k) == (
        16,
        8,
        16,
    )
    assert s_sync.mma_specs[0].warps == 4
    assert s_sync.mma_specs[0].stages == 2
    assert not any(f.status.name == "REFUTED" for f in s_sync.facts())

    # 3. level='mma_sync' FP64 (m8n8k4)
    s_dmma = (
        Schedule(_gemm_f64, target="cuda:sm_90a")
        .assume(_gemm_f64.M % 8 == 0)
        .assume(_gemm_f64.N % 8 == 0)
        .assume(_gemm_f64.K % 4 == 0)
    )
    s_dmma = s_dmma.mma_tile(
        _gemm_f64.c, dtype="float64", level="mma_sync", warps=4, stages=3
    )
    assert s_dmma.mma_specs[0].level == "mma_sync"
    assert (s_dmma.mma_specs[0].m, s_dmma.mma_specs[0].n, s_dmma.mma_specs[0].k) == (
        8,
        8,
        4,
    )
    assert s_dmma.mma_specs[0].stages == 3
    assert not any(f.status.name == "REFUTED" for f in s_dmma.facts())

    # 4. level='wgmma' Hopper sm_90a (m64n64k16)
    s_wg = (
        Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a")
        .assume(_gemm_f16_acc_f32.M % 64 == 0)
        .assume(_gemm_f16_acc_f32.N % 64 == 0)
        .assume(_gemm_f16_acc_f32.K % 16 == 0)
    )
    s_wg = s_wg.mma_tile(
        _gemm_f16_acc_f32.c, dtype="float16", level="wgmma", warps=4, stages=2
    )
    assert s_wg.mma_specs[0].level == "wgmma"
    assert (s_wg.mma_specs[0].m, s_wg.mma_specs[0].n, s_wg.mma_specs[0].k) == (
        64,
        64,
        16,
    )
    assert not any(f.status.name == "REFUTED" for f in s_wg.facts())


def test_schedule_mma_tile_wgmma_refuses_non_sm90a_and_fp64():
    """level='wgmma' refuses Ampere sm_80 and FP64."""
    s_amp = (
        Schedule(_gemm_f16_acc_f32, target="cuda:sm_80")
        .assume(_gemm_f16_acc_f32.M % 64 == 0)
        .assume(_gemm_f16_acc_f32.N % 64 == 0)
        .assume(_gemm_f16_acc_f32.K % 16 == 0)
    )
    with pytest.raises((IllegalCast, ValueError), match="sm_90a"):
        s_amp.mma_tile(_gemm_f16_acc_f32.c, dtype="float16", level="wgmma")

    s_f64 = (
        Schedule(_gemm_f64, target="cuda:sm_90a")
        .assume(_gemm_f64.M % 64 == 0)
        .assume(_gemm_f64.N % 64 == 0)
        .assume(_gemm_f64.K % 16 == 0)
    )
    with pytest.raises((IllegalCast, ValueError), match="float16|bfloat16"):
        s_f64.mma_tile(_gemm_f64.c, dtype="float64", level="wgmma")


@pytest.mark.parametrize("level", ["wmma", "mma_sync", "wgmma"])
def test_schedule_mma_tile_tcb_refuses_masked_domain_all_levels(level: str):
    """Unconditional TCB gate refuses masked Where[j <= i] GEMM on all 3 levels."""
    s = (
        Schedule(_masked_gemm_f16_lower_tri, target="cuda:sm_90a")
        .assume(_masked_gemm_f16_lower_tri.M % 64 == 0)
        .assume(_masked_gemm_f16_lower_tri.N % 64 == 0)
        .assume(_masked_gemm_f16_lower_tri.K % 16 == 0)
    )
    with pytest.raises((IllegalCast, UnsupportedTemplateLowering)):
        s.mma_tile(_masked_gemm_f16_lower_tri.c, dtype="float16", level=level)


def test_schedule_mma_tile_tcb_refuses_even_col_mask_fp64():
    """Unconditional TCB gate refuses Where[j % 2 == 0] FP64 contraction."""
    s = (
        Schedule(_masked_gemm_f64_even, target="cuda:sm_90a")
        .assume(_masked_gemm_f64_even.M % 8 == 0)
        .assume(_masked_gemm_f64_even.N % 8 == 0)
        .assume(_masked_gemm_f64_even.K % 4 == 0)
    )
    with pytest.raises((IllegalCast, UnsupportedTemplateLowering)):
        s.mma_tile(_masked_gemm_f64_even.c, dtype="float64", level="mma_sync")


# }}}


# {{{ 5. PtxasStats parsing


def test_parse_cubin_ptxas_stats_multi_entry():
    """parse_cubin_ptxas_stats extracts per-symbol register and spill counts."""
    sample_log = """
ptxas info    : Compiling entry function 'kernel_a' for 'sm_90a'
ptxas info    : Function properties for kernel_a
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 16384 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function 'kernel_b' for 'sm_90a'
ptxas info    : Function properties for kernel_b
    16 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads
ptxas info    : Used 96 registers, 0 bytes smem, 400 bytes cmem[0]
"""
    st_a = parse_cubin_ptxas_stats(sample_log, symbol="kernel_a")
    assert st_a == PtxasStats(
        registers=64,
        smem_bytes=16384,
        cmem_bytes=384,
        spill_stores_bytes=0,
        spill_loads_bytes=0,
        lmem_bytes=0,
    )
    assert st_a.zero_spills is True

    st_b = parse_cubin_ptxas_stats(sample_log, symbol="kernel_b")
    assert st_b.registers == 96
    assert st_b.spill_stores_bytes == 8
    assert st_b.spill_loads_bytes == 12
    assert st_b.zero_spills is False


# }}}


# {{{ 6. All 4 Gen-9 / Gen-10 builders in examples/attention.py


def _has_working_nvcc() -> bool:
    """True when nvcc is on PATH and can compile a trivial sm_80 cubin."""
    if shutil.which("nvcc") is None:
        return False
    from loopty.backends.cuda.launcher import _discover_cuda_include_dirs

    nvcc = shutil.which("nvcc")
    assert nvcc is not None
    inc_flags = [
        flag for p in _discover_cuda_include_dirs(nvcc) for flag in ("-I", str(p))
    ]
    ccbin = os.environ.get("LOOPTY_NVCC_CCBIN")
    cmd = [nvcc, "-cubin", "-arch=sm_80", *inc_flags]
    if ccbin:
        cmd.extend(["-ccbin", ccbin])
    # Quick probe via stdin-backed temp file in /tmp
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe.cu"
        out = Path(td) / "probe.cubin"
        src.write_text('extern "C" __global__ void _p(int *x) { *x = 1; }\n')
        done = subprocess.run(
            [*cmd, str(src), "-o", str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        return done.returncode == 0 and out.is_file()


def test_examples_attention_gen9_gen10_builders_and_tcb_refusals():
    """All 4 Gen-9/Gen-10 builders emit verified kernels and refuse bad masks."""
    # Import builders from examples/attention.py (via sys.path repo root)
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from examples.attention import (
        dmma_gen9_multiwarp_cuda,
        flash_attention_gen9_fa2_cuda,
        flash_attention_gen10_fa3_wgmma_cuda,
        flash_decoding_gen9_fp16_gqa_cuda,
    )

    # 1. Gen-9 FA2 (dense, causal, sliding_window)
    for k_fn, expected_mask in [
        (_dense_attn_small, "dense"),
        (_causal_attn_small, "causal"),
        (_window_attn_small, "sliding_window"),
    ]:
        ck = flash_attention_gen9_fa2_cuda(
            k_fn, b_r=64, b_c=64, n_warps=4, stages=2, head_dim=64, arch="sm_90a"
        )
        assert isinstance(ck, CompiledCudaKernel)
        assert ck.buildable[0] is True
        assert ck.emitted.certificate.matched_mask == expected_mask
        assert "mma.sync.aligned.m16n8k16" in ck.source
        assert "ldmatrix" in ck.source
        assert not any(f.status.name == "REFUTED" for f in ck.facts())

    with pytest.raises(UnsupportedTemplateLowering):
        flash_attention_gen9_fa2_cuda(_bad_even_attn, arch="sm_90a")

    # 2. Gen-10 FA3 WGMMA (sm_90a native + sm_80 automatic fallback)
    ck_fa3 = flash_attention_gen10_fa3_wgmma_cuda(
        _causal_attn_small, n_consumer_wg=1, stages=2, head_dim=64, arch="sm_90a"
    )
    assert isinstance(ck_fa3, CompiledCudaKernel)
    assert ck_fa3.emitted.certificate.matched_mask == "causal"
    assert "wgmma.mma_async.sync.aligned.m64n64k16" in ck_fa3.source

    ck_fa3_fb = flash_attention_gen10_fa3_wgmma_cuda(
        _causal_attn_small, n_consumer_wg=1, stages=2, head_dim=64, arch="sm_80"
    )
    assert "mma.sync.aligned.m16n8k16" in ck_fa3_fb.source

    with pytest.raises(UnsupportedTemplateLowering):
        flash_attention_gen10_fa3_wgmma_cuda(_bad_even_attn, arch="sm_90a")

    # 3. Gen-9 FP16 half8 Register-Broadcast GQA Decode
    ck_dec = flash_decoding_gen9_fp16_gqa_cuda(
        _dense_attn_small, group_size=4, parts=64, head_dim=128, arch="sm_90a"
    )
    assert isinstance(ck_dec, CompiledCudaKernel)
    assert ck_dec.default_n_splits == 64
    assert ck_dec.emitted.metadata.get("stage2_name")
    assert "uint4" in ck_dec.source

    with pytest.raises(UnsupportedTemplateLowering):
        flash_decoding_gen9_fp16_gqa_cuda(_bad_even_attn, arch="sm_90a")

    # 4. Gen-9 Multi-Warp FP64 DMMA GEMM
    ck_dmma = dmma_gen9_multiwarp_cuda(
        _gemm_f64, cta_m=128, cta_n=64, cta_k=16, n_warps=4, stages=2, arch="sm_90a"
    )
    assert isinstance(ck_dmma, CompiledCudaKernel)
    assert ck_dmma.emitted.certificate.matched_mask == "dense"
    assert "mma.sync.aligned.m8n8k4" in ck_dmma.source

    with pytest.raises(UnsupportedTemplateLowering):
        dmma_gen9_multiwarp_cuda(_masked_gemm_f64_even, arch="sm_90a")


def test_examples_attention_gen9_gen10_nvcc_zero_spill_cubins():
    """When nvcc is available, all 4 builders compile to 0-spill sm_90a cubins."""
    if not _has_working_nvcc():
        pytest.skip("compatible nvcc toolchain not available")

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from examples.attention import (
        dmma_gen9_multiwarp_cuda,
        flash_attention_gen9_fa2_cuda,
        flash_attention_gen10_fa3_wgmma_cuda,
        flash_decoding_gen9_fp16_gqa_cuda,
    )

    builders = [
        (
            "fa2_causal",
            flash_attention_gen9_fa2_cuda(
                _causal_attn_small,
                b_r=64,
                b_c=64,
                n_warps=4,
                stages=2,
                head_dim=64,
                arch="sm_90a",
                compile_now=True,
            ),
        ),
        (
            "fa3_wgmma_causal",
            flash_attention_gen10_fa3_wgmma_cuda(
                _causal_attn_small,
                n_consumer_wg=1,
                stages=2,
                head_dim=64,
                arch="sm_90a",
                compile_now=True,
            ),
        ),
        (
            "decode_fp16_gqa4",
            flash_decoding_gen9_fp16_gqa_cuda(
                _dense_attn_small,
                group_size=4,
                parts=64,
                head_dim=128,
                arch="sm_90a",
                compile_now=True,
            ),
        ),
        (
            "dmma_multiwarp",
            dmma_gen9_multiwarp_cuda(
                _gemm_f64,
                cta_m=128,
                cta_n=64,
                cta_k=16,
                n_warps=4,
                stages=2,
                arch="sm_90a",
                compile_now=True,
            ),
        ),
    ]

    for label, ck in builders:
        stats = ck.ptxas_stats()
        assert stats.registers > 0, f"{label}: expected positive register count"
        assert stats.zero_spills, (
            f"{label}: unexpected register spills: "
            f"{stats.spill_stores_bytes}B stores / {stats.spill_loads_bytes}B loads"
        )


# }}}


# {{{ 7. examples/bench_sota_cuda.py --dry-run --quick


def test_bench_sota_cuda_dry_run_quick(tmp_path: Path):
    """examples/bench_sota_cuda.py --dry-run --quick exits 0 and emits valid JSON."""
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples" / "bench_sota_cuda.py"
    out_json = tmp_path / "sota_dry_report.json"

    env = dict(os.environ)
    if shutil.which("nvcc") is not None and not _has_working_nvcc():
        # Strip incompatible nvcc from PATH so offline TCB dry-run still runs.
        nvcc_dir = str(Path(shutil.which("nvcc") or "").parent)
        env["PATH"] = os.pathsep.join(
            p for p in env.get("PATH", "").split(os.pathsep) if p != nvcc_dir
        )

    done = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run",
            "--quick",
            "--arch",
            "sm_90a",
            "--json-out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(repo_root),
        env=env,
    )
    assert done.returncode == 0, f"stdout:\n{done.stdout}\nstderr:\n{done.stderr}"
    assert out_json.is_file()
    report = json.loads(out_json.read_text())
    assert report["mode"] == "dry-run"
    assert report["arch"] == "sm_90a"
    assert report["total_candidates"] >= 6
    assert report["zero_spills_all"] is True
    winners = report["winners"]
    assert any(k.startswith("prefill:") for k in winners)
    assert any(k.startswith("decode:") for k in winners)
    assert any(k.startswith("dmma:") for k in winners)
    for cand in report["candidates"]:
        assert cand["spill_stores_bytes"] == 0
        assert cand["spill_loads_bytes"] == 0
        assert cand["tcb_mask"] in ("dense", "causal", "sliding_window")


# }}}
