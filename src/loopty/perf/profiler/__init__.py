"""Self-calibrating empirical roofline profiler and compiler feedback ingestion.

Provides:
- :class:`CalibratedDevice` and :func:`calibrate_device`: portable microbenchmarks
  for ``"c"``, ``"opencl"``, ``"cuda"``, and ``"wasm"`` cached in
  ``~/.cache/loopty/profiles/``.
- :class:`CompilerFeedback`, :func:`parse_ptxas_output`, :func:`parse_clang_rpass`,
  and :func:`inspect_compiler_feedback`: backend diagnostics from ``nvcc``/``ptxas``
  and ``clang`` (host C and ``wasm32``).
- :class:`ProfileReport` and :func:`profile_kernel`: empirical timing, calibrated
  roofline utilization, and optional dtype-width differential ablation.

Core :mod:`loopty` module with zero top-level imports of ``loopy``, ``islpy``,
``pyopencl``, ``wasmtime``, ``torch``, or ``loopty.perf.tools``.
"""

from __future__ import annotations

import shutil as shutil

from loopty.perf.profiler.calibrate_cpu import (
    _C_MICROBENCH_SRC as _C_MICROBENCH_SRC,
)
from loopty.perf.profiler.calibrate_cpu import (
    _calibrate_c_compiled as _calibrate_c_compiled,
)
from loopty.perf.profiler.calibrate_cpu import (
    _calibrate_numpy_fallback as _calibrate_numpy_fallback,
)
from loopty.perf.profiler.calibrate_gpu import (
    _CUDA_MICROBENCH_SRC as _CUDA_MICROBENCH_SRC,
)
from loopty.perf.profiler.calibrate_gpu import (
    _OCL_FP16_SRC as _OCL_FP16_SRC,
)
from loopty.perf.profiler.calibrate_gpu import (
    _OCL_FP64_SRC as _OCL_FP64_SRC,
)
from loopty.perf.profiler.calibrate_gpu import (
    _OCL_MICROBENCH_SRC as _OCL_MICROBENCH_SRC,
)
from loopty.perf.profiler.calibrate_gpu import (
    _calibrate_cuda_or_preset as _calibrate_cuda_or_preset,
)
from loopty.perf.profiler.calibrate_gpu import (
    _calibrate_opencl as _calibrate_opencl,
)
from loopty.perf.profiler.calibrate_gpu import (
    calibrate_device as calibrate_device,
)
from loopty.perf.profiler.calibrate_wasm import (
    _WASM_CAL_JS_SCRIPT as _WASM_CAL_JS_SCRIPT,
)
from loopty.perf.profiler.calibrate_wasm import (
    _WASM_MICROBENCH_SRC as _WASM_MICROBENCH_SRC,
)
from loopty.perf.profiler.calibrate_wasm import (
    _calibrate_wasm_or_preset as _calibrate_wasm_or_preset,
)
from loopty.perf.profiler.calibrate_wasm import (
    _run_wasm_calibration_js as _run_wasm_calibration_js,
)
from loopty.perf.profiler.calibrate_wasm import (
    _run_wasm_calibration_wasmtime as _run_wasm_calibration_wasmtime,
)
from loopty.perf.profiler.calibrate_wasm import (
    _wasm_preset as _wasm_preset,
)
from loopty.perf.profiler.calibrate_wasm import (
    _wasmtime_ensure_mem as _wasmtime_ensure_mem,
)
from loopty.perf.profiler.calibrate_wasm import (
    _wasmtime_instantiate as _wasmtime_instantiate,
)
from loopty.perf.profiler.compiler_feedback import (
    _CLANG_MISSED_RE as _CLANG_MISSED_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    _CLANG_REGALLOC_RE as _CLANG_REGALLOC_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    _CLANG_SPILLS_RE as _CLANG_SPILLS_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    _CLANG_VEC_RE as _CLANG_VEC_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    _PTXAS_CMEM_RE as _PTXAS_CMEM_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    _PTXAS_ENTRY_RE as _PTXAS_ENTRY_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    _PTXAS_REGS_RE as _PTXAS_REGS_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    _PTXAS_SMEM_RE as _PTXAS_SMEM_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    _PTXAS_SPILL_RE as _PTXAS_SPILL_RE,
)
from loopty.perf.profiler.compiler_feedback import (
    CompilerFeedback as CompilerFeedback,
)
from loopty.perf.profiler.compiler_feedback import (
    _compile_and_diag as _compile_and_diag,
)
from loopty.perf.profiler.compiler_feedback import (
    _find_clang_binary as _find_clang_binary,
)
from loopty.perf.profiler.compiler_feedback import (
    _inspect_wasm_compiler_feedback as _inspect_wasm_compiler_feedback,
)
from loopty.perf.profiler.compiler_feedback import (
    _is_wasm_compiled as _is_wasm_compiled,
)
from loopty.perf.profiler.compiler_feedback import (
    _is_wasm_module as _is_wasm_module,
)
from loopty.perf.profiler.compiler_feedback import (
    inspect_compiler_feedback as inspect_compiler_feedback,
)
from loopty.perf.profiler.compiler_feedback import (
    parse_clang_rpass as parse_clang_rpass,
)
from loopty.perf.profiler.compiler_feedback import (
    parse_ptxas_output as parse_ptxas_output,
)
from loopty.perf.profiler.device import (
    _DEFAULT_PROFILE_DIR as _DEFAULT_PROFILE_DIR,
)
from loopty.perf.profiler.device import (
    CalibratedDevice as CalibratedDevice,
)
from loopty.perf.profiler.device import (
    _apply_cache_sweep as _apply_cache_sweep,
)
from loopty.perf.profiler.device import (
    _bench_dt as _bench_dt,
)
from loopty.perf.profiler.device import (
    _bench_np_matmul_gflops as _bench_np_matmul_gflops,
)
from loopty.perf.profiler.device import (
    _bench_rate as _bench_rate,
)
from loopty.perf.profiler.device import (
    _build_ptr_chase_cycle as _build_ptr_chase_cycle,
)
from loopty.perf.profiler.device import (
    _CalibrationMeasurement as _CalibrationMeasurement,
)
from loopty.perf.profiler.device import (
    _clean_float as _clean_float,
)
from loopty.perf.profiler.device import (
    _clean_int as _clean_int,
)
from loopty.perf.profiler.device import (
    _compute_dram_probe_bytes as _compute_dram_probe_bytes,
)
from loopty.perf.profiler.device import (
    _cpu_fingerprint as _cpu_fingerprint,
)
from loopty.perf.profiler.device import (
    _cpu_topology as _cpu_topology,
)
from loopty.perf.profiler.device import (
    _cpuinfo_flags as _cpuinfo_flags,
)
from loopty.perf.profiler.device import (
    _cuda_fingerprint as _cuda_fingerprint,
)
from loopty.perf.profiler.device import (
    _detect_available_ram_bytes as _detect_available_ram_bytes,
)
from loopty.perf.profiler.device import (
    _detect_cache_hierarchy as _detect_cache_hierarchy,
)
from loopty.perf.profiler.device import (
    _detect_host_l3_bytes as _detect_host_l3_bytes,
)
from loopty.perf.profiler.device import (
    _fmt_bytes as _fmt_bytes,
)
from loopty.perf.profiler.device import (
    _is_wasm_relaxed as _is_wasm_relaxed,
)
from loopty.perf.profiler.device import (
    _is_wasm_target as _is_wasm_target,
)
from loopty.perf.profiler.device import (
    _measurement_from_hardware_profile as _measurement_from_hardware_profile,
)
from loopty.perf.profiler.device import (
    _normalize_target as _normalize_target,
)
from loopty.perf.profiler.device import (
    _opencl_fingerprint as _opencl_fingerprint,
)
from loopty.perf.profiler.device import (
    _parse_cache_size_bytes as _parse_cache_size_bytes,
)
from loopty.perf.profiler.device import (
    _run_cache_sweep as _run_cache_sweep,
)
from loopty.perf.profiler.device import (
    _sanitize_neutral_label as _sanitize_neutral_label,
)
from loopty.perf.profiler.device import (
    _short_digest as _short_digest,
)
from loopty.perf.profiler.device import (
    _wasm_fingerprint as _wasm_fingerprint,
)
from loopty.perf.profiler.device import (
    _wasm_raw_target as _wasm_raw_target,
)
from loopty.perf.profiler.kernel_profile import (
    _WASM_PROFILE_JS_SCRIPT as _WASM_PROFILE_JS_SCRIPT,
)
from loopty.perf.profiler.kernel_profile import (
    ProfileReport as ProfileReport,
)
from loopty.perf.profiler.kernel_profile import (
    _classify_bottleneck as _classify_bottleneck,
)
from loopty.perf.profiler.kernel_profile import (
    _copy_inputs as _copy_inputs,
)
from loopty.perf.profiler.kernel_profile import (
    _cuda_sync_fn as _cuda_sync_fn,
)
from loopty.perf.profiler.kernel_profile import (
    _infer_bytes_moved as _infer_bytes_moved,
)
from loopty.perf.profiler.kernel_profile import (
    _measure_target_object as _measure_target_object,
)
from loopty.perf.profiler.kernel_profile import (
    _object_display_name as _object_display_name,
)
from loopty.perf.profiler.kernel_profile import (
    _resolve_runner_and_sync as _resolve_runner_and_sync,
)
from loopty.perf.profiler.kernel_profile import (
    _summarize_samples_ms as _summarize_samples_ms,
)
from loopty.perf.profiler.kernel_profile import (
    _time_runner as _time_runner,
)
from loopty.perf.profiler.kernel_profile import (
    _time_wasm_module as _time_wasm_module,
)
from loopty.perf.profiler.kernel_profile import (
    profile_kernel as profile_kernel,
)

__all__ = [
    "CalibratedDevice",
    "CompilerFeedback",
    "ProfileReport",
    "calibrate_device",
    "inspect_compiler_feedback",
    "parse_clang_rpass",
    "parse_ptxas_output",
    "profile_kernel",
]
