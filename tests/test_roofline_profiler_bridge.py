# ruff: noqa: F821
"""Tests for the Roofline <-> CalibratedDevice bridge and Wasm profiler support.

Covers:
1. ``roofline.resolve_hardware_profile()`` accepting ``profiler.CalibratedDevice``
   directly for CPU (AVX2 / AVX-512), CUDA (Hopper / generic), OpenCL (GPU / CPU),
   and WebAssembly (SIMD128 / Relaxed SIMD) without losing measured accuracy.
2. End-to-end integration of ``CalibratedDevice`` into ``analyze_roofline()``,
   ``suggest_optimizations()``, and ``check_contracts()``.
3. ``target="wasm"`` support in ``profiler.py``:
   - ``calibrate_device("wasm")`` & ``calibrate_device("wasm_relaxed_simd")``
     (live execution when toolchain+runtime are present, graceful preset
     degradation + JSON caching when absent).
   - ``inspect_compiler_feedback(..., target="wasm")`` (real ``clang --target=wasm32
     -msimd128 -Rpass=loop-vectorize`` diagnostics when available, graceful
     degradation when absent, plus ``WasmModule`` binary SIMD summary).
   - ``profile_kernel(..., target="wasm")`` (real Wasm execution via ``WasmModule``
     / runtime, callable + dtype-width ablation on Wasm ceilings, and graceful
     degradation when toolchain/runtime is absent).
4. Strict lazy import hygiene (``import loopty`` loads no ``loopy``, ``islpy``,
   ``pyopencl``, ``wasmtime``, ``ziglang``, or ``loopty.backends.wasm``).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, DType, Fin, Schedule, kernel, reduce_sum
from loopty.backends.wasm import WasmKernelSig, WasmModule, WasmParam, WasmToolchain
from loopty.perf.profiler import (
    CalibratedDevice,
    calibrate_device,
    inspect_compiler_feedback,
    profile_kernel,
)
from loopty.perf.roofline import (
    HARDWARE_PROFILES,
    HardwareProfile,
    RooflineReport,
    analyze_roofline,
    resolve_hardware_profile,
    suggest_optimizations,
)
from loopty.verify.contracts import (
    assert_min_roofline_fraction,
    check_contracts,
    enforce_contracts,
)

F32 = DType("F32", default=np.float32)
I8 = DType("I8", default=np.int8)
I32 = DType("I32", default=np.int32)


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
def _int8_dot_kernel(
    A: Arr[Fin[M], Fin[K], I8],
    B: Arr[Fin[N], Fin[K], I8],
    C: Arr[Fin[M], Fin[N], I32],
):
    for i in C.dom:
        for j in C.dom[i]:
            C[i, j] = reduce_sum(A[i, k] * B[j, k] for k in A.dom[i])


@kernel
def _gemm_f32(
    A: Arr[Fin[M], Fin[K], F32],
    B: Arr[Fin[K], Fin[N], F32],
    C: Arr[Fin[M], Fin[N], F32],
):
    for i in C.dom:
        for j in C.dom[i]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in A.dom[i])


# {{{ Minimal valid WebAssembly binary builder for live JS runtime tests


def _uleb(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _wasm_section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + _uleb(len(payload)) + payload


def _wasm_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return _uleb(len(b)) + b


def _wasm_body(code: bytes) -> bytes:
    payload = b"\x00" + code + b"\x0b"
    return _uleb(len(payload)) + payload


def _build_minimal_cal_wasm() -> bytes:
    """Build a tiny spec-compliant .wasm binary exporting the 4 calibration symbols."""
    i32, f32 = 0x7F, 0x7D
    types = [
        (bytes([i32, i32, i32, f32, i32, i32]), b""),
        (bytes([i32, i32, i32, i32]), b""),
        (bytes([i32]), bytes([f32])),
        (b"", b""),
    ]
    type_sec = _uleb(len(types)) + b"".join(
        b"\x60" + _uleb(len(p)) + p + _uleb(len(r)) + r for p, r in types
    )
    func_sec = _uleb(4) + bytes([0, 1, 2, 3])
    mem_sec = _uleb(1) + bytes([0x00, 0x01])
    exports = [
        ("memory", 0x02, 0),
        ("bench_stream_triad", 0x00, 0),
        ("bench_l1_copy", 0x00, 1),
        ("bench_fma", 0x00, 2),
        ("bench_noop", 0x00, 3),
    ]
    exp_sec = _uleb(len(exports)) + b"".join(
        _wasm_str(name) + bytes([kind]) + _uleb(idx) for name, kind, idx in exports
    )
    code_sec = _uleb(4) + (
        _wasm_body(b"")
        + _wasm_body(b"")
        + _wasm_body(b"\x43\x00\x00\x80\x3f")  # f32.const 1.0
        + _wasm_body(b"")
    )
    return (
        b"\x00asm\x01\x00\x00\x00"
        + _wasm_section(1, type_sec)
        + _wasm_section(3, func_sec)
        + _wasm_section(5, mem_sec)
        + _wasm_section(7, exp_sec)
        + _wasm_section(10, code_sec)
    )


def _build_minimal_kernel_wasm(export_name: str = "vec_scale_add") -> WasmModule:
    """Build a minimal valid WasmModule matching ``_vec_scale_add`` ABI."""
    i32, f32 = 0x7F, 0x7D
    # (a: i32, b: i32, s: f32, c: i32, n: i32) -> ()
    params_t = bytes([i32, i32, f32, i32, i32])
    type_sec = _uleb(1) + b"\x60" + _uleb(len(params_t)) + params_t + b"\x00"
    func_sec = _uleb(1) + b"\x00"
    mem_sec = _uleb(1) + bytes([0x00, 0x01])
    exports = [("memory", 0x02, 0), (export_name, 0x00, 0)]
    exp_sec = _uleb(len(exports)) + b"".join(
        _wasm_str(name) + bytes([kind]) + _uleb(idx) for name, kind, idx in exports
    )
    code_sec = _uleb(1) + _wasm_body(b"")
    wasm_bytes = (
        b"\x00asm\x01\x00\x00\x00"
        + _wasm_section(1, type_sec)
        + _wasm_section(3, func_sec)
        + _wasm_section(5, mem_sec)
        + _wasm_section(7, exp_sec)
        + _wasm_section(10, code_sec)
    )
    sig = WasmKernelSig(
        name=export_name,
        params=(
            WasmParam("a", np.dtype(np.float32), is_pointer=True),
            WasmParam("b", np.dtype(np.float32), is_pointer=True),
            WasmParam("s", np.dtype(np.float32), is_pointer=False),
            WasmParam("c", np.dtype(np.float32), is_pointer=True, is_output=True),
            WasmParam("n", np.dtype(np.int32), is_pointer=False),
        ),
        outputs=("c",),
        array_args=("a", "b", "c"),
        value_args=("s",),
        temporary_args=(),
        size_params=("n",),
    )
    c_src = (
        "typedef int int32_t;\n"
        f"void {export_name}(const float *__restrict__ a, "
        "const float *__restrict__ b, float s, float *__restrict__ c, int32_t n) {\n"
        "  for (int32_t i = 0; i < n; ++i) c[i] = a[i] + s * b[i];\n"
        "}\n"
    )
    return WasmModule(
        wasm_bytes=wasm_bytes,
        c_source=c_src,
        exports={export_name: sig},
        simd128=True,
        simd_opcode_count=0,
        toolchain="synthetic",
    )


# }}}


# {{{ 1. Roofline <-> CalibratedDevice bridge


def test_resolve_hardware_profile_accepts_calibrated_cpu_avx2_and_avx512() -> None:
    cal_avx2 = CalibratedDevice(
        target="c",
        fingerprint="deadbeef12345678",
        device_label="host-c-x86_64-12t-avx2,fma",
        dram_bw_gbs=47.25,
        l1_bw_gbs=312.5,
        compute_gflops=384.0,
        launch_overhead_us=0.32,
        calibrated_at=1000.0,
    )
    hw = resolve_hardware_profile(cal_avx2)
    assert isinstance(hw, HardwareProfile)
    assert hw.name == "host-c-x86_64-12t-avx2,fma"
    assert hw.kind == "cpu"
    assert hw.cost_model_device == "generic_cpu"
    assert hw.num_sms == 12
    assert hw.native_simd_bits == 256
    assert hw.vector_load_max_bytes == 32
    assert hw.peak_bw_gb_s == pytest.approx(47.25)
    assert hw.l1_bw_gb_s == pytest.approx(312.5)
    assert hw.simd_fp32_gflops == pytest.approx(384.0)
    assert hw.launch_latency_us == pytest.approx(0.32)
    # Exact ridge point preservation: simd_fp32_gflops / peak_bw_gb_s == cal.ridge_point
    assert (hw.simd_fp32_gflops / hw.peak_bw_gb_s) == pytest.approx(
        cal_avx2.ridge_point
    )
    # Proportional scalar pipe scaling preserves the 8x AVX2 SIMD ratio
    assert hw.scalar_fp32_gflops == pytest.approx(384.0 / 8.0)
    assert hw.scalar_fp64_gflops == pytest.approx(384.0 / 16.0)
    assert hw.supports_tensor_core is False
    assert hw.tensor_fp16_gflops == 0.0

    cal_512 = CalibratedDevice(
        target="c",
        fingerprint="feedface12345678",
        device_label="host-c-x86_64-32t-avx512dq,avx512f,fma",
        dram_bw_gbs=185.0,
        l1_bw_gbs=1200.0,
        compute_gflops=1600.0,
        launch_overhead_us=0.25,
        calibrated_at=1000.0,
    )
    hw512 = resolve_hardware_profile(cal_512)
    assert hw512.kind == "cpu"
    assert hw512.num_sms == 32
    assert hw512.native_simd_bits == 512
    assert hw512.vector_load_max_bytes == 64
    assert hw512.peak_bw_gb_s == pytest.approx(185.0)
    assert hw512.l1_bw_gb_s == pytest.approx(1200.0)
    assert hw512.simd_fp32_gflops == pytest.approx(1600.0)
    assert hw512.scalar_fp32_gflops == pytest.approx(1600.0 / 16.0)


def test_resolve_hardware_profile_accepts_calibrated_cuda_opencl_and_wasm() -> None:
    # CUDA Hopper
    cal_hopper = CalibratedDevice(
        target="cuda",
        fingerprint="1111222233334444",
        device_label="cuda-sm_90a",
        dram_bw_gbs=3100.0,
        l1_bw_gbs=17500.0,
        compute_gflops=60000.0,
        launch_overhead_us=5.5,
        calibrated_at=1000.0,
    )
    hw_h = resolve_hardware_profile(cal_hopper)
    assert hw_h.kind == "gpu"
    assert hw_h.cost_model_device == "hopper_gpu"
    assert hw_h.supports_tensor_core is True
    assert hw_h.peak_bw_gb_s == pytest.approx(3100.0)
    assert hw_h.l1_bw_gb_s == pytest.approx(17500.0)
    assert hw_h.simd_fp32_gflops == pytest.approx(60000.0)
    assert hw_h.scalar_fp32_gflops == pytest.approx(60000.0)
    assert hw_h.launch_latency_us == pytest.approx(5.5)
    # Tensor core ceiling scales proportionally with measured FP32 compute
    base_h = HARDWARE_PROFILES["hopper_gpu"]
    assert hw_h.tensor_fp16_gflops == pytest.approx(
        base_h.tensor_fp16_gflops * (60000.0 / base_h.simd_fp32_gflops)
    )

    # OpenCL GPU with CU count in label
    cal_ocl = CalibratedDevice(
        target="opencl",
        fingerprint="5555666677778888",
        device_label="opencl-gpu-48cu",
        dram_bw_gbs=920.0,
        l1_bw_gbs=4200.0,
        compute_gflops=14000.0,
        launch_overhead_us=12.4,
        calibrated_at=1000.0,
    )
    hw_ocl = resolve_hardware_profile(cal_ocl)
    assert hw_ocl.kind == "gpu"
    assert hw_ocl.num_sms == 48
    assert hw_ocl.peak_bw_gb_s == pytest.approx(920.0)
    assert hw_ocl.l1_bw_gb_s == pytest.approx(4200.0)
    assert hw_ocl.launch_latency_us == pytest.approx(12.4)

    # OpenCL CPU fallback
    cal_ocl_cpu = CalibratedDevice(
        target="opencl",
        fingerprint="aaaa1111bbbb2222",
        device_label="opencl-cpu-16cu",
        dram_bw_gbs=52.0,
        l1_bw_gbs=240.0,
        compute_gflops=280.0,
        launch_overhead_us=3.1,
        calibrated_at=1000.0,
    )
    hw_ocl_cpu = resolve_hardware_profile(cal_ocl_cpu)
    assert hw_ocl_cpu.kind == "cpu"
    assert hw_ocl_cpu.num_sms == 16
    assert hw_ocl_cpu.peak_bw_gb_s == pytest.approx(52.0)

    # Wasm SIMD128 and Relaxed SIMD
    cal_wasm = CalibratedDevice(
        target="wasm",
        fingerprint="99990000aaaa1111",
        device_label="wasm-simd128-node",
        dram_bw_gbs=24.5,
        l1_bw_gbs=68.0,
        compute_gflops=21.0,
        launch_overhead_us=1.7,
        calibrated_at=1000.0,
    )
    hw_w = resolve_hardware_profile(cal_wasm)
    assert hw_w.kind == "wasm"
    assert hw_w.cost_model_device == "wasm_simd128"
    assert hw_w.peak_bw_gb_s == pytest.approx(24.5)
    assert hw_w.l1_bw_gb_s == pytest.approx(68.0)
    assert hw_w.simd_fp32_gflops == pytest.approx(21.0)
    assert hw_w.launch_latency_us == pytest.approx(1.7)
    assert (hw_w.simd_fp32_gflops / hw_w.peak_bw_gb_s) == pytest.approx(
        cal_wasm.ridge_point
    )

    cal_wasm_rel = CalibratedDevice(
        target="wasm",
        fingerprint="99990000aaaa2222",
        device_label="wasm-relaxed-simd-node",
        dram_bw_gbs=28.0,
        l1_bw_gbs=74.0,
        compute_gflops=44.0,
        launch_overhead_us=1.3,
        calibrated_at=1000.0,
    )
    hw_wr = resolve_hardware_profile(cal_wasm_rel)
    assert hw_wr.kind == "wasm"
    assert hw_wr.cost_model_device == "wasm_relaxed_simd"
    assert hw_wr.simd_fp32_gflops == pytest.approx(44.0)
    assert hw_wr.peak_bw_gb_s == pytest.approx(28.0)

    # Degenerate zero measurements fall back cleanly without crashing
    cal_zero = CalibratedDevice(
        target="c",
        fingerprint="0000",
        device_label="",
        dram_bw_gbs=0.0,
        l1_bw_gbs=0.0,
        compute_gflops=0.0,
        launch_overhead_us=-1.0,
        calibrated_at=0.0,
    )
    hw_zero = resolve_hardware_profile(cal_zero)
    assert hw_zero.peak_bw_gb_s == HARDWARE_PROFILES["cpu"].peak_bw_gb_s
    assert hw_zero.simd_fp32_gflops == HARDWARE_PROFILES["cpu"].simd_fp32_gflops
    assert hw_zero.launch_latency_us == 0.0

    # Unrecognized object still raises TypeError mentioning CalibratedDevice
    with pytest.raises(TypeError, match="CalibratedDevice"):
        resolve_hardware_profile(object())


def test_calibrated_device_end_to_end_roofline_suggestions_and_contracts(
    tmp_path: Path,
) -> None:
    """Live CalibratedDevice flows seamlessly into roofline, suggestions & contracts."""
    dev = calibrate_device("c", cache=True, cache_dir=tmp_path)
    spec = _gemm_f32.specialize(F32=np.float32)
    sched = Schedule(spec, target="c")
    shapes = {"M": 128, "N": 128, "K": 128}

    rep = analyze_roofline(sched, profile=dev, shapes=shapes)
    assert isinstance(rep, RooflineReport)
    assert rep.profile.peak_bw_gb_s == pytest.approx(dev.dram_bw_gbs)
    assert rep.profile.l1_bw_gb_s == pytest.approx(dev.l1_bw_gbs)
    assert rep.profile.simd_fp32_gflops == pytest.approx(dev.compute_gflops)
    assert rep.profile.launch_latency_us == pytest.approx(dev.launch_overhead_us)
    assert rep.arithmetic_intensity > 0.0
    assert dev.device_label in rep.summary()

    opps = suggest_optimizations(sched, profile=dev, shapes=shapes)
    assert any(o.kind in ("contraction_pipe", "reuse_tiling") for o in opps)

    creport = check_contracts(
        sched,
        [assert_min_roofline_fraction(0.0)],
        profile=dev,
        shapes=shapes,
    )
    assert creport.passed
    enforce_contracts(
        sched,
        [assert_min_roofline_fraction(0.0)],
        profile=dev,
        shapes=shapes,
    )

    # Calibrated Wasm Relaxed SIMD still recognizes wasm_relaxed_dot pipe gap
    cal_wasm_rel = CalibratedDevice(
        target="wasm",
        fingerprint="wasmrel1",
        device_label="wasm-relaxed-simd-node",
        dram_bw_gbs=29.9,
        l1_bw_gbs=60.0,
        compute_gflops=48.0,
        launch_overhead_us=1.5,
        calibrated_at=1000.0,
    )
    dot_spec = _int8_dot_kernel.specialize(I8=np.int8, I32=np.int32)
    dot_sched = Schedule(dot_spec, target="wasm")
    dot_rep = analyze_roofline(
        dot_sched, profile=cal_wasm_rel, shapes={"M": 128, "N": 128, "K": 128}
    )
    assert dot_rep.isa_pipe_ceiling.best_eligible_pipe == "wasm_relaxed_dot"
    assert dot_rep.isa_pipe_ceiling.pipe_gap_ratio >= 5.0


# }}}


# {{{ 2. Wasm profiler support (calibrate, compiler feedback, profile_kernel)


def test_calibrate_device_wasm_and_graceful_degradation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """calibrate_device('wasm') degrades cleanly when toolchain/runtime is absent."""
    import loopty.backends.wasm as wasm_mod

    # Force offline preset path
    monkeypatch.setattr(wasm_mod, "detect_wasm_toolchain", lambda: None)
    monkeypatch.setattr(wasm_mod, "detect_wasm_runtime", lambda preferred=None: None)

    dev = calibrate_device("wasm", cache=True, force=True, cache_dir=tmp_path)
    assert dev.target == "wasm"
    assert dev.device_label == "wasm-simd128-preset"
    assert dev.dram_bw_gbs == pytest.approx(29.9)
    assert dev.l1_bw_gbs == pytest.approx(60.0)
    assert dev.compute_gflops == pytest.approx(24.0)
    assert dev.launch_overhead_us == pytest.approx(2.0)
    assert dev.ridge_point > 0.0

    # Reload from cache with identical timestamp
    dev_cached = calibrate_device("wasm", cache=True, force=False, cache_dir=tmp_path)
    assert dev_cached == dev

    # Relaxed SIMD gets distinct cache entry & higher preset compute ceiling
    dev_rel = calibrate_device(
        "wasm_relaxed_simd", cache=True, force=True, cache_dir=tmp_path
    )
    assert dev_rel.target == "wasm"
    assert dev_rel.device_label == "wasm-relaxed-simd-preset"
    assert dev_rel.compute_gflops == pytest.approx(48.0)
    assert dev_rel.fingerprint != dev.fingerprint

    # Bridge directly into roofline
    hw = resolve_hardware_profile(dev_rel)
    assert hw.kind == "wasm"
    assert hw.cost_model_device == "wasm_relaxed_simd"
    assert hw.simd_fp32_gflops == pytest.approx(48.0)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_calibrate_device_wasm_live_in_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live Wasm calibration executes real WebAssembly in Node when toolchain exists."""
    import loopty.backends.wasm as wasm_mod

    cal_wasm = _build_minimal_cal_wasm()
    fake_tc = WasmToolchain(kind="clang+wasm-ld", compiler="clang", linker="wasm-ld")
    monkeypatch.setattr(wasm_mod, "detect_wasm_toolchain", lambda: fake_tc)
    monkeypatch.setattr(
        wasm_mod, "detect_wasm_runtime", lambda preferred=None: "node"
    )
    monkeypatch.setattr(
        wasm_mod, "_compile_c_to_wasm", lambda *a, **kw: (cal_wasm, "clang+wasm-ld")
    )

    dev = calibrate_device("wasm", cache=True, force=True, cache_dir=tmp_path)
    assert dev.target == "wasm"
    assert dev.device_label == "wasm-simd128-node"
    assert dev.dram_bw_gbs > 0.0
    assert dev.l1_bw_gbs > 0.0
    assert dev.compute_gflops > 0.0
    assert dev.launch_overhead_us >= 0.0

    # Verify cache roundtrip
    dev2 = calibrate_device("wasm", cache=True, force=False, cache_dir=tmp_path)
    assert dev2 == dev


def test_inspect_compiler_feedback_wasm_real_and_graceful(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """inspect_compiler_feedback(..., target='wasm') runs clang -Rpass or degrades."""
    import loopty.backends.wasm as wasm_mod
    import loopty.perf.profiler as prof_mod

    sched_wasm = Schedule(_vec_scale_add, target="wasm")
    fb = inspect_compiler_feedback(sched_wasm, target="wasm")
    assert fb.compiler == "clang-wasm32"
    assert fb.kernel_name == "_vec_scale_add"
    if shutil.which("clang") is not None:
        # Real LLVM wasm32 SIMD128 auto-vectorization of f32x4 loop (width=4)
        assert len(fb.vectorized_loops) >= 1, fb.raw_diagnostics
        assert any(v.get("width") == 4 for v in fb.vectorized_loops)

    # Also works on a host C schedule or Kernel with explicit target="wasm"
    fb_from_c = inspect_compiler_feedback(
        Schedule(_vec_scale_add, target="c"), target="wasm"
    )
    assert fb_from_c.compiler == "clang-wasm32"

    # Also works on a WasmModule and includes binary stats
    mod = _build_minimal_kernel_wasm()
    fb_mod = inspect_compiler_feedback(mod, target="wasm")
    assert fb_mod.compiler == "clang-wasm32"
    assert "[wasm binary]" in fb_mod.raw_diagnostics

    # Graceful degradation when neither clang nor zig is present
    monkeypatch.setattr(prof_mod, "_find_clang_binary", lambda: None)
    monkeypatch.setattr(wasm_mod, "detect_wasm_toolchain", lambda: None)
    fb_missing = inspect_compiler_feedback(mod, target="wasm")
    assert fb_missing.compiler == "clang-wasm32"
    assert "not found" in fb_missing.raw_diagnostics
    assert "[wasm binary]" in fb_missing.raw_diagnostics


def test_profile_kernel_wasm_graceful_degradation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """profile_kernel(..., target='wasm') degrades cleanly when toolchain is absent."""
    import loopty.backends.wasm as wasm_mod

    monkeypatch.setattr(wasm_mod, "detect_wasm_toolchain", lambda: None)
    monkeypatch.setattr(wasm_mod, "detect_wasm_runtime", lambda preferred=None: None)

    n = 1024
    inputs = {
        "a": Arr.from_numpy(np.ones(n, dtype=np.float32)),
        "b": Arr.from_numpy(np.ones(n, dtype=np.float32)),
        "s": np.float32(2.0),
        "c": Arr.zeros((n,), np.float32),
    }
    sched = Schedule(_vec_scale_add, target="wasm")
    dev = calibrate_device("wasm", cache=True, cache_dir=tmp_path)
    rep = profile_kernel(
        sched,
        inputs,
        target="wasm",
        device_profile=dev,
        flops=2 * n,
        warmup=1,
        repeats=3,
        collect_compiler_feedback=True,
    )
    assert rep.target == "wasm"
    assert rep.device == dev
    assert "wasm profiling unavailable" in rep.diagnosis
    assert rep.compiler_feedback is not None
    assert rep.compiler_feedback.compiler == "clang-wasm32"
    assert "Profile Report" in rep.summary()

    # Plain callable with target="wasm" still runs and supports dtype ablation
    def _sleep_fn(**_kw: object) -> None:
        time.sleep(0.001)

    rep_fn = profile_kernel(
        _sleep_fn,
        inputs,
        target="wasm",
        device_profile=dev,
        flops=2 * n,
        dtype_ablation_fn=lambda: (_sleep_fn, inputs),
        warmup=0,
        repeats=3,
    )
    assert rep_fn.target == "wasm"
    assert rep_fn.median_ms > 0.0
    assert rep_fn.ablation_ratio is not None
    assert (
        rep_fn.diagnosis == "latency/barrier/issue-bound (dtype-width invariant)"
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_profile_kernel_wasm_live_module_in_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """profile_kernel runs real per-iteration Wasm timing in Node on a WasmModule."""
    import loopty.backends.wasm as wasm_mod

    monkeypatch.setattr(
        wasm_mod, "detect_wasm_runtime", lambda preferred=None: "node"
    )
    mod = _build_minimal_kernel_wasm()
    n = 4096
    inputs = {
        "a": np.ones(n, dtype=np.float32),
        "b": np.full(n, 2.0, dtype=np.float32),
        "s": np.float32(1.5),
        "c": np.zeros(n, dtype=np.float32),
        "n": np.int32(n),
    }
    dev = CalibratedDevice(
        target="wasm",
        fingerprint="testnode",
        device_label="wasm-simd128-node",
        dram_bw_gbs=29.9,
        l1_bw_gbs=60.0,
        compute_gflops=24.0,
        launch_overhead_us=2.0,
        calibrated_at=0.0,
    )
    rep = profile_kernel(
        mod,
        inputs,
        target="wasm",
        device_profile=dev,
        flops=2 * n,
        warmup=1,
        repeats=5,
        collect_compiler_feedback=True,
    )
    assert rep.target == "wasm"
    assert rep.name == "vec_scale_add"
    assert rep.median_ms >= 0.0
    assert rep.p10_ms <= rep.median_ms <= rep.p90_ms
    assert rep.achieved_gbs is not None and rep.achieved_gbs > 0.0
    assert rep.achieved_gflops is not None and rep.achieved_gflops > 0.0
    assert rep.bw_roofline_pct is not None and rep.bw_roofline_pct > 0.0
    assert rep.compiler_feedback is not None
    assert rep.compiler_feedback.compiler == "clang-wasm32"
    assert "Profile Report" in rep.summary()


# }}}


# {{{ 3. Lazy import hygiene


def test_lazy_import_hygiene_bridge_and_wasm_profiler() -> None:
    """Importing roofline/profiler bridge keeps heavy dependencies unloaded."""
    probe = """import sys
import loopty
from loopty.perf.profiler import (
    CalibratedDevice,
    calibrate_device,
    inspect_compiler_feedback,
    profile_kernel,
)
from loopty.perf.roofline import analyze_roofline, resolve_hardware_profile

dev = CalibratedDevice(
    target="wasm",
    fingerprint="lazycheck",
    device_label="wasm-simd128-preset",
    dram_bw_gbs=29.9,
    l1_bw_gbs=60.0,
    compute_gflops=24.0,
    launch_overhead_us=2.0,
    calibrated_at=0.0,
)
hw = resolve_hardware_profile(dev)
assert hw.kind == "wasm"
assert hw.peak_bw_gb_s == 29.9
assert hw.l1_bw_gb_s == 60.0

forbidden = (
    "loopy",
    "islpy",
    "pyopencl",
    "wasmtime",
    "ziglang",
    "loopty.backends.wasm",
    "loopty.perf.tools",
    "loopty.stdlib",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
