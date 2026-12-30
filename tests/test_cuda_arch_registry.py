# ruff: noqa: F821
"""Tests for the modular declarative CUDA architecture & emitter registry."""

from __future__ import annotations

import subprocess
import sys
import types
from dataclasses import replace

import numpy as np
import pytest

import loopty
from loopty import Arr, Dim, Fin, Schedule, Where, kernel, reduce_sum
from loopty.backends.cuda import (
    BUILTIN_CUDA_ARCHES,
    CudaArchSpec,
    CudaTarget,
    cuda_type_headers_for_names,
    emit_decode_fp16_gqa_cuda,
    emit_dmma_multiwarp_cuda,
    emit_fa2_mma_sync_cuda,
    emit_fa3_wgmma_cuda,
    format_compute_cap,
    fp64_dmma_gemm_schedule,
    get_cuda_arch,
    get_cuda_emitter,
    list_cuda_arches,
    list_cuda_emitters,
    parse_cuda_sm,
    register_cuda_arch,
    register_cuda_emitter,
    resolve_cuda_arch,
    supports_wgmma_arch,
    temporary_cuda_arch,
    temporary_cuda_emitter,
    unregister_cuda_arch,
    unregister_cuda_emitter,
    wgmma_ptx_preamble,
)
from loopty.math import exp
from loopty.perf.roofline.profiles import (
    HARDWARE_PROFILES,
    register_hardware_profile,
    resolve_hardware_profile,
    temporary_hardware_profile,
    unregister_hardware_profile,
)
from loopty.perf.roofline.suggestions import suggest_optimizations


@kernel
def _gemm_f16_acc_f32(
    a: Arr[Fin[m], Fin[k], np.float16],
    b: Arr[Fin[k], Fin[n], np.float16],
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


B = Dim("B")
H = Dim("H")
N = Dim("N")
D = Dim("D")


@kernel
def _causal_attn(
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
def _dense_gqa_attn(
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


def test_builtin_arches_and_capabilities() -> None:
    expected = (
        "sm_70",
        "sm_80",
        "sm_86",
        "sm_89",
        "sm_90",
        "sm_90a",
        "sm_100",
        "sm_100a",
        "sm_120",
        "sm_120a",
    )
    assert tuple(s.arch for s in list_cuda_arches()) == expected
    assert set(BUILTIN_CUDA_ARCHES) == set(expected)

    sm70 = get_cuda_arch("sm_70")
    assert sm70.family == "volta"
    assert (sm70.sm_major, sm70.sm_minor, sm70.sm_version) == (7, 0, 70)
    assert sm70.supports("fp16") and sm70.supports("wmma")
    assert not sm70.supports("bf16") and not sm70.supports("mma_sync")
    assert sm70.nvcc_arch_flag == "-arch=sm_70"

    sm80 = get_cuda_arch("sm_80")
    assert sm80.family == "ampere"
    assert sm80.supports_all(("fp16", "bf16", "tf32", "mma_sync", "dmma", "cp_async"))
    assert not sm80.supports("fp8_e4m3") and not sm80.supports("tma")

    sm89 = get_cuda_arch("sm_89")
    assert sm89.family == "ada"
    assert sm89.supports_all(("fp8_e4m3", "fp8_e5m2"))
    assert not sm89.supports("tma") and not sm89.supports("fp4_e2m1")

    sm90 = get_cuda_arch("sm_90")
    sm90a = get_cuda_arch("sm_90a")
    assert sm90.family == "hopper" and sm90a.family == "hopper"
    assert not sm90.arch_accelerated and sm90a.arch_accelerated
    assert sm90.supports_all(("tma", "cluster", "dsmem", "pdl"))
    assert not sm90.supports("wgmma") and sm90a.supports("wgmma")
    assert supports_wgmma_arch("sm_90a") is True
    assert supports_wgmma_arch("sm_90") is False
    assert supports_wgmma_arch("sm_100a") is False
    assert supports_wgmma_arch("sm_120a") is False

    sm100 = get_cuda_arch("sm_100")
    sm100a = get_cuda_arch("sm_100a")
    assert sm100.family == "blackwell" and sm100a.family == "blackwell"
    assert sm100.tmem_per_sm_kb == 256 and sm100a.tmem_per_sm_kb == 256
    assert sm100a.supports_all(
        ("fp8_e4m3", "fp8_e5m2", "fp4_e2m1", "tma", "tmem", "tcgen05", "pdl")
    )
    assert not sm100.supports("tcgen05") and not sm100a.supports("wgmma")
    assert "tcgen05" in sm100a.tensor_core_families

    sm120 = get_cuda_arch("sm_120")
    sm120a = get_cuda_arch("sm_120a")
    assert sm120.family == "blackwell" and sm120a.family == "blackwell"
    assert sm120a.arch_accelerated and sm120a.tmem_per_sm_kb == 0
    assert sm120a.supports_all(("fp8_e4m3", "fp8_e5m2", "fp4_e2m1", "tma", "pdl"))
    assert not sm120a.supports("tcgen05") and not sm120a.supports("wgmma")

    # Compute-cap formatting handles Hopper and Blackwell generations declaratively.
    assert format_compute_cap(8, 0) == "sm_80"
    assert format_compute_cap(8, 9) == "sm_89"
    assert format_compute_cap(9, 0) == "sm_90a"
    assert format_compute_cap(10, 0) == "sm_100a"
    assert format_compute_cap(12, 0) == "sm_120a"
    assert parse_cuda_sm("sm_100a") == 100
    assert parse_cuda_sm("sm_120a") == 120

    with pytest.raises(ValueError, match="invalid CUDA architecture"):
        resolve_cuda_arch("not_an_arch")
    with pytest.raises(KeyError, match="unregistered CUDA architecture"):
        get_cuda_arch("sm_110a")


def test_custom_arch_registration_sm_110a_and_fallback() -> None:
    # Unregistered valid SM resolves conservatively without leaking arch-locked caps.
    fallback = resolve_cuda_arch("sm_130a")
    assert (fallback.sm_major, fallback.sm_minor, fallback.arch_accelerated) == (
        13,
        0,
        True,
    )
    assert fallback.supports("mma_sync") and fallback.supports("fp4_e2m1")
    assert not fallback.supports("wgmma") and not fallback.supports("tcgen05")

    sm110a = CudaArchSpec(
        arch="sm_110a",
        family="nextgen",
        sm_major=11,
        sm_minor=0,
        arch_accelerated=True,
        capabilities=frozenset(
            {
                "fp16",
                "bf16",
                "tf32",
                "fp8_e4m3",
                "fp8_e5m2",
                "fp4_e2m1",
                "wmma",
                "mma_sync",
                "dmma",
                "cp_async",
                "tma",
                "tmem",
                "tcgen05",
                "cluster",
                "dsmem",
                "pdl",
            }
        ),
        max_smem_per_block_kb=256,
        tmem_per_sm_kb=512,
        min_ptx_isa="9.0",
        tensor_core_families=("wmma", "mma_sync", "dmma", "tcgen05"),
        default_roofline_profile="blackwell_gpu",
    )

    with temporary_cuda_arch(sm110a):
        assert get_cuda_arch("sm_110a") is sm110a
        assert resolve_cuda_arch("sm_110a") is sm110a
        assert format_compute_cap(11, 0) == "sm_110a"
        assert CudaTarget("sm_110a").arch_spec is sm110a
        assert sm110a in list_cuda_arches(family="nextgen")
        with pytest.raises(ValueError, match="already registered"):
            register_cuda_arch(sm110a)
        updated = replace(sm110a, max_smem_per_block_kb=320)
        register_cuda_arch(updated, overwrite=True)
        assert get_cuda_arch("sm_110a").max_smem_per_block_kb == 320

    # Cleaned up automatically on context exit.
    with pytest.raises(KeyError):
        get_cuda_arch("sm_110a")
    assert format_compute_cap(11, 0) == "sm_110"

    # Explicit register + unregister restores shadowed built-ins.
    custom_sm80 = replace(get_cuda_arch("sm_80"), max_smem_per_block_kb=192)
    register_cuda_arch(custom_sm80, overwrite=True)
    assert get_cuda_arch("sm_80").max_smem_per_block_kb == 192
    unregister_cuda_arch("sm_80")
    assert get_cuda_arch("sm_80").max_smem_per_block_kb == 164


def test_custom_emitter_registration_and_capability_gating() -> None:
    def _dummy_tcgen05_emitter(kernel_obj: object, *, arch: str = "sm_100a") -> str:
        return f"tcgen05:{arch}:{kernel_obj}"

    with temporary_cuda_emitter(
        "tcgen05_gemm",
        _dummy_tcgen05_emitter,
        required_capabilities=("tcgen05", "tmem"),
        description="Custom Blackwell tcgen05 + TMEM GEMM emitter",
    ):
        fn = get_cuda_emitter("tcgen05_gemm", "sm_100a")
        assert fn("k", arch="sm_100a") == "tcgen05:sm_100a:k"
        assert "tcgen05_gemm" in {e.name for e in list_cuda_emitters(arch="sm_100a")}
        assert "tcgen05_gemm" not in {e.name for e in list_cuda_emitters(arch="sm_90a")}
        assert "tcgen05_gemm" not in {
            e.name for e in list_cuda_emitters(arch="sm_120a")
        }

        with pytest.raises(ValueError, match="sm_90a.*tcgen05"):
            get_cuda_emitter("tcgen05_gemm", "sm_90a")
        with pytest.raises(ValueError, match="already registered"):
            register_cuda_emitter("tcgen05_gemm", _dummy_tcgen05_emitter)

    with pytest.raises(KeyError, match="unknown CUDA emitter"):
        get_cuda_emitter("tcgen05_gemm")

    # Built-in emitter registry gating works cleanly without importing heavy modules.
    assert "fa3_wgmma" in {e.name for e in list_cuda_emitters(arch="sm_90a")}
    assert "fa3_wgmma" not in {e.name for e in list_cuda_emitters(arch="sm_100a")}
    assert "fa2_mma_sync" in {e.name for e in list_cuda_emitters(arch="sm_100a")}
    unregister_cuda_emitter("nonexistent_emitter")


def test_wgmma_refusal_on_blackwell_sm_100a_is_actionable() -> None:
    for fn in (
        lambda: resolve_cuda_arch("sm_100a").require("wgmma"),
        lambda: wgmma_ptx_preamble("float16", arch="sm_100a"),
        lambda: get_cuda_emitter("fa3_wgmma", "sm_100a"),
        lambda: emit_fa3_wgmma_cuda(
            _causal_attn, arch="sm_100a", allow_fallback=False
        ),
    ):
        with pytest.raises(ValueError) as exc_info:
            fn()
        msg = str(exc_info.value)
        assert "sm_100a" in msg
        assert "blackwell" in msg.lower()
        assert "tcgen05" in msg
        assert "wgmma" in msg
        assert "mma_sync" in msg
        assert "decode_fp16_gqa" in msg
        assert "register_cuda_emitter" in msg

    # Default allow_fallback=True on sm_100a still produces a valid FA2 kernel
    # while recording the exact Blackwell tcgen05 reason.
    fb = emit_fa3_wgmma_cuda(_causal_attn, arch="sm_100a")
    assert fb.metadata["fallback"] == "fa2_mma_sync"
    assert "tcgen05" in fb.metadata["fallback_reason"]
    assert "mma.sync.aligned.m16n8k16" in fb.source

    # Non-accelerated Hopper sm_90 points specifically to sm_90a.
    with pytest.raises(ValueError, match="sm_90a"):
        resolve_cuda_arch("sm_90").require("wgmma")


def test_cuda_target_fp8_fp4_bf16_headers_and_dtype_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import loopy as lp

    # Header gating checks architecture capabilities cleanly.
    assert cuda_type_headers_for_names("sm_70", ("__half",)) == (
        ("00_loopty_cuda_fp16", "#include <cuda_fp16.h>"),
    )
    assert cuda_type_headers_for_names(
        "sm_89", ("__nv_bfloat16", "__nv_fp8_e4m3", "__nv_fp8_e5m2")
    ) == (
        ("00_loopty_cuda_bf16", "#include <cuda_bf16.h>"),
        ("00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
    )
    assert cuda_type_headers_for_names(
        "sm_100a", ("__nv_fp8_e4m3", "__nv_fp4_e2m1")
    ) == (
        ("00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
        ("00_loopty_cuda_fp4", "#include <cuda_fp4.h>"),
    )

    with pytest.raises(ValueError, match="sm_70.*bf16"):
        cuda_type_headers_for_names("sm_70", ("__nv_bfloat16",))
    with pytest.raises(ValueError, match="sm_80.*fp8_e4m3"):
        cuda_type_headers_for_names("sm_80", ("__nv_fp8_e4m3",))
    with pytest.raises(ValueError, match="sm_90a.*fp4_e2m1"):
        cuda_type_headers_for_names("sm_90a", ("__nv_fp4_e2m1",))

    # Mock ml_dtypes to verify dtype registry gating AND end-to-end Loopy CUDA
    # codegen headers (<cuda_bf16.h>, <cuda_fp8.h>, <cuda_fp4.h>) even when
    # optional ml_dtypes is not installed in the base environment.
    fake_ml = types.ModuleType("ml_dtypes")
    fake_ml.bfloat16 = np.dtype([("bf16", "<u2")])  # type: ignore[attr-defined]
    fake_ml.float8_e4m3fn = np.dtype([("e4m3", "u1")])  # type: ignore[attr-defined]
    fake_ml.float8_e5m2 = np.dtype([("e5m2", "u1")])  # type: ignore[attr-defined]
    fake_ml.float4_e2m1fn = np.dtype([("e2m1", "u1")])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ml_dtypes", fake_ml)

    reg_sm70 = CudaTarget("sm_70").get_dtype_registry()
    assert reg_sm70.dtype_to_ctype(np.dtype(np.float16)) == "__half"
    with pytest.raises(ValueError):
        reg_sm70.dtype_to_ctype(fake_ml.bfloat16)  # type: ignore[attr-defined]

    reg_sm80 = CudaTarget("sm_80").get_dtype_registry()
    assert reg_sm80.dtype_to_ctype(fake_ml.bfloat16) == "__nv_bfloat16"  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        reg_sm80.dtype_to_ctype(fake_ml.float8_e4m3fn)  # type: ignore[attr-defined]

    reg_sm89 = CudaTarget("sm_89").get_dtype_registry()
    assert reg_sm89.dtype_to_ctype(fake_ml.float8_e4m3fn) == "__nv_fp8_e4m3"  # type: ignore[attr-defined]
    assert reg_sm89.dtype_to_ctype(fake_ml.float8_e5m2) == "__nv_fp8_e5m2"  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        reg_sm89.dtype_to_ctype(fake_ml.float4_e2m1fn)  # type: ignore[attr-defined]

    reg_sm100a = CudaTarget("sm_100a").get_dtype_registry()
    assert reg_sm100a.dtype_to_ctype(fake_ml.float4_e2m1fn) == "__nv_fp4_e2m1"  # type: ignore[attr-defined]

    # End-to-end Loopy CUDA codegen for FP16, BF16, FP8, FP4 headers!
    for arch, np_dt, c_type, expected_hdr in (
        ("sm_70", np.dtype(np.float16), "__half", "#include <cuda_fp16.h>"),
        ("sm_80", fake_ml.bfloat16, "__nv_bfloat16", "#include <cuda_bf16.h>"),  # type: ignore[attr-defined]
        ("sm_89", fake_ml.float8_e4m3fn, "__nv_fp8_e4m3", "#include <cuda_fp8.h>"),  # type: ignore[attr-defined]
        ("sm_90a", fake_ml.float8_e5m2, "__nv_fp8_e5m2", "#include <cuda_fp8.h>"),  # type: ignore[attr-defined]
        ("sm_100a", fake_ml.float4_e2m1fn, "__nv_fp4_e2m1", "#include <cuda_fp4.h>"),  # type: ignore[attr-defined]
        ("sm_120a", fake_ml.float4_e2m1fn, "__nv_fp4_e2m1", "#include <cuda_fp4.h>"),  # type: ignore[attr-defined]
    ):
        knl = lp.make_kernel(
            "{ [i]: 0 <= i < 16 }",
            "out[i] = inp[i]",
            [
                lp.GlobalArg("inp", dtype=lp.types.NumpyType(np_dt), shape=(16,)),
                lp.GlobalArg("out", dtype=lp.types.NumpyType(np_dt), shape=(16,)),
            ],
            target=CudaTarget(arch),
            lang_version=(2018, 2),
        )
        code = lp.generate_code_v2(knl).device_code()
        assert expected_hdr in code
        assert c_type in code


def test_cuda_emitters_use_arch_capabilities() -> None:
    for arch in ("sm_80", "sm_90a", "sm_100a", "sm_120a"):
        fa2 = emit_fa2_mma_sync_cuda(_causal_attn, arch=arch)
        assert fa2.arch == arch
        dmma = emit_dmma_multiwarp_cuda(_gemm_f64, arch=arch)
        assert dmma.arch == arch
        dec = emit_decode_fp16_gqa_cuda(
            _dense_gqa_attn, dtype="bfloat16", group_size=4, arch=arch
        )
        assert dec.arch == arch

    # Volta sm_70 lacks cp_async/mma_sync/dmma/bf16.
    with pytest.raises(ValueError, match="sm_70.*cp_async"):
        emit_fa2_mma_sync_cuda(_causal_attn, arch="sm_70")
    with pytest.raises(ValueError, match="sm_70.*dmma"):
        emit_dmma_multiwarp_cuda(_gemm_f64, arch="sm_70")
    with pytest.raises(ValueError, match="sm_70.*bf16"):
        emit_decode_fp16_gqa_cuda(
            _dense_gqa_attn, dtype="bfloat16", group_size=4, arch="sm_70"
        )
    with pytest.raises(ValueError, match="sm_80"):
        fp64_dmma_gemm_schedule(_gemm_f64, arch="sm_70")


def test_roofline_profile_extensibility_and_arch_linkage() -> None:
    # Target-to-profile resolution uses CudaArchSpec as single source of truth.
    assert resolve_hardware_profile(None, target="cuda:sm_100a").name == "blackwell_gpu"
    assert resolve_hardware_profile(None, target="cuda:sm_120a").name == "blackwell_gpu"
    assert resolve_hardware_profile(None, target="cuda:sm_90a").name == "hopper_gpu"
    assert resolve_hardware_profile(None, target="cuda:sm_80").name == "generic_gpu"
    assert resolve_hardware_profile("sm_100a").name == "blackwell_gpu"
    assert resolve_hardware_profile("sm_120a").name == "blackwell_gpu"

    # DeviceProfile.preset also stays consistent via declarative _PROFILE_ALIASES.
    from loopty.perf.cost_model import DeviceProfile

    assert DeviceProfile.preset("sm_90a").name == "hopper_gpu"
    assert DeviceProfile.preset("sm_100a").name == "blackwell_gpu"
    assert DeviceProfile.preset("sm_120a").name == "blackwell_gpu"

    # Registering a custom HardwareProfile + custom CudaArchSpec wires end-to-end.
    rubin_profile = replace(
        HARDWARE_PROFILES["blackwell_gpu"],
        name="rubin_gpu",
        cost_model_device="rubin_gpu",
        num_sms=208,
        peak_bw_gb_s=13000.0,
        cuda_arch="sm_110a",
    )
    rubin_arch = replace(
        get_cuda_arch("sm_100a"),
        arch="sm_110a",
        family="rubin",
        sm_major=11,
        sm_minor=0,
        default_roofline_profile="rubin_gpu",
    )

    with (
        temporary_hardware_profile("rubin_gpu", rubin_profile, aliases=("r100",)),
        temporary_cuda_arch(rubin_arch),
    ):
        assert resolve_hardware_profile("rubin_gpu") is rubin_profile
        assert resolve_hardware_profile("r100") is rubin_profile
        assert resolve_hardware_profile("sm_110a") is rubin_profile
        assert resolve_hardware_profile(None, target="cuda:sm_110a") is rubin_profile
        with pytest.raises(ValueError, match="already registered"):
            register_hardware_profile("rubin_gpu", rubin_profile)

    assert "rubin_gpu" not in HARDWARE_PROFILES
    unregister_hardware_profile("nonexistent_profile")

    # Roofline suggestions reflect Blackwell tcgen05/TMEM vs Hopper wgmma.
    sched = Schedule(_gemm_f16_acc_f32, target="cuda:sm_100a")
    shapes = {"m": 512, "n": 512, "k": 512}
    opps_bw = suggest_optimizations(sched, profile="blackwell_gpu", shapes=shapes)
    tc_bw = [o for o in opps_bw if o.kind == "contraction_pipe"]
    assert tc_bw
    assert "tcgen05" in tc_bw[0].rationale and "TMEM" in tc_bw[0].rationale
    assert tc_bw[0].metadata["recommended_tc_isa"] == "tcgen05"

    sched_h = Schedule(_gemm_f16_acc_f32, target="cuda:sm_90a")
    opps_h = suggest_optimizations(sched_h, profile="hopper_gpu", shapes=shapes)
    tc_h = [o for o in opps_h if o.kind == "contraction_pipe"]
    assert tc_h
    assert "wgmma" in tc_h[0].rationale
    assert tc_h[0].metadata["recommended_tc_isa"] == "wgmma"


def test_zero_heavy_imports_and_top_level_all_budget() -> None:
    assert len(loopty.__all__) <= 100
    probe = """
import sys
import loopty.backends.cuda.arch as arch
assert arch.resolve_cuda_arch("sm_100a").supports("tcgen05")
assert arch.format_compute_cap(12, 0) == "sm_120a"
bad = [m for m in ("numpy", "loopy", "islpy", "pyopencl", "lanky") if m in sys.modules]
assert not bad, f"unexpected heavy imports: {bad}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
