"""loopy's CUDA target, with an architecture and the half types (experimental).

loopy's ``CudaTarget`` writes CUDA C source and nothing else: no host code,
no build, no launch (:mod:`loopty.backends.cuda.build` builds and
:mod:`loopty.backends.cuda.executor` launches). Two things are added here, by
subclassing, and nothing in loopy is changed:

* **An architecture.** ``arch`` is what
  :func:`loopty.backends.cuda.build.build_kernel` asks nvcc to build for, and a
  collective refuses, when loopy writes the kernel, a target whose ``arch``
  its header is not written for. It is part of the target's hash, so two
  kernels for two architectures are two kernels.
* **The half types**, as storage types: ``__nv_bfloat16`` for
  ``ml_dtypes.bfloat16`` (when ml_dtypes is installed) and ``__half`` for
  ``numpy.float16``, with ``cuda_bf16.h`` and ``cuda_fp16.h`` included. A
  kernel that only copies them, or hands them to a collective, needs no
  more. Arithmetic on them is not offered: convert to float32 first.

A kernel may also carry eight bfloat16 values in one ``uint4`` (16 bytes),
loopy's own CUDA vector type, which is what a 16-byte load wants anyway.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Iterable
from typing import Any

import loopy as lp
import numpy as np
from constantdict import constantdict
from loopy.kernel.function_interface import ScalarCallable
from loopy.target.cuda import CUDACASTBuilder
from loopy.types import NumpyType

from loopty.backends.cuda.arch import (
    CudaArchSpec,
    format_compute_cap,
    resolve_cuda_arch,
)
from loopty.backends.names import SafeNames, unless_declared
from loopty.ir.operations import CODE_DIGEST


class _ShflXorCallable(ScalarCallable):
    """Loopy scalar callable for ``_loopty_shfl_xor(val, offset)``."""

    def with_types(
        self, arg_id_to_dtype: Any, clbl_inf_ctx: Any
    ) -> tuple[Any, Any]:
        val_dtype = arg_id_to_dtype.get(0)
        if val_dtype is None:
            return self, clbl_inf_ctx
        new_dtypes = dict(arg_id_to_dtype)
        new_dtypes[1] = NumpyType(np.int32)
        new_dtypes[-1] = val_dtype
        return (
            self.copy(
                name_in_target="_loopty_shfl_xor",
                arg_id_to_dtype=constantdict(new_dtypes),
            ),
            clbl_inf_ctx,
        )


def _shfl_xor_preamble(preamble_info: Any) -> Any:
    """Emit warp-shuffle butterfly helpers when ``_loopty_shfl_xor`` is called."""
    seen = {
        getattr(f, "name", "")
        for f in getattr(preamble_info, "seen_functions", ())
    }
    if "_loopty_shfl_xor" in seen:
        yield (
            "02_loopty_cuda_shfl_xor",
            "__device__ __forceinline__ float _loopty_shfl_xor(float v, int offset)\n"
            "{ return __shfl_xor_sync(0xffffffffu, v, offset); }\n"
            "__device__ __forceinline__ double _loopty_shfl_xor(double v, int offset)\n"
            "{ return __shfl_xor_sync(0xffffffffu, v, offset); }",
        )


#: Declarative mapping from CUDA C++ storage/vector typename to
#: ``(required_capability, preamble_key, include_directive)``.
_CUDA_TYPE_HEADERS: tuple[tuple[str, str, str, str], ...] = (
    ("__half", "fp16", "00_loopty_cuda_fp16", "#include <cuda_fp16.h>"),
    ("half", "fp16", "00_loopty_cuda_fp16", "#include <cuda_fp16.h>"),
    ("__half2", "fp16", "00_loopty_cuda_fp16", "#include <cuda_fp16.h>"),
    ("__nv_bfloat16", "bf16", "00_loopty_cuda_bf16", "#include <cuda_bf16.h>"),
    ("__nv_bfloat162", "bf16", "00_loopty_cuda_bf16", "#include <cuda_bf16.h>"),
    ("__nv_fp8_e4m3", "fp8_e4m3", "00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
    ("__nv_fp8x2_e4m3", "fp8_e4m3", "00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
    ("__nv_fp8x4_e4m3", "fp8_e4m3", "00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
    ("__nv_fp8_e5m2", "fp8_e5m2", "00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
    ("__nv_fp8x2_e5m2", "fp8_e5m2", "00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
    ("__nv_fp8x4_e5m2", "fp8_e5m2", "00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
    ("__nv_fp4_e2m1", "fp4_e2m1", "00_loopty_cuda_fp4", "#include <cuda_fp4.h>"),
    ("__nv_fp4x2_e2m1", "fp4_e2m1", "00_loopty_cuda_fp4", "#include <cuda_fp4.h>"),
    ("__nv_fp4x4_e2m1", "fp4_e2m1", "00_loopty_cuda_fp4", "#include <cuda_fp4.h>"),
)

#: Capabilities that affect CUDA dtype registry entries.
_CUDA_DTYPE_CAPS: frozenset[str] = frozenset(
    {"fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1"}
)


def cuda_type_headers_for_names(
    arch: str | CudaArchSpec, typenames: Iterable[str]
) -> tuple[tuple[str, str], ...]:
    """Return required CUDA headers for ``typenames``, gated by ``CudaArchSpec``."""
    spec = resolve_cuda_arch(arch)
    seen_names = set(typenames)
    headers: list[tuple[str, str]] = []
    emitted_keys: set[str] = set()
    for typename, req_cap, key, include in _CUDA_TYPE_HEADERS:
        if typename in seen_names:
            spec.require(req_cap, context=f"CUDA type {typename!r}")
            if key not in emitted_keys:
                emitted_keys.add(key)
                headers.append((key, include))
    return tuple(headers)


def _half_type_headers(preamble_info: Any) -> Any:
    """The CUDA headers of half/FP8/FP4 storage types, gated by architecture."""
    target = preamble_info.kernel.target
    names = {
        target.dtype_to_typename(dtype)
        for dtype in preamble_info.seen_dtypes
    }
    arch_ref = getattr(target, "arch_spec", getattr(target, "arch", "sm_80"))
    required_headers = cuda_type_headers_for_names(arch_ref, names)
    existing = tuple(
        (str(k), str(code))
        for k, code in getattr(preamble_info.kernel, "preambles", ())
    )
    for key, include in required_headers:
        inc_keys = [k for k, code in existing if include in code]
        if inc_keys:
            first_inc_key = min(inc_keys)
            # Safe to skip emitting a duplicate include iff no earlier preamble
            # precedes the one that already supplies ``include``.
            if not any(k < first_inc_key for k, _ in existing):
                continue
        yield (key, include)


def vector_load_preamble() -> tuple[str, str]:
    """CUDA 128-bit aligned global vector loads (``float4``/``double2``/``uint4``)."""
    return (
        "03_loopty_cuda_vec_load",
        "__device__ __forceinline__ float4 _loopty_ldg_f4(const float *p)\n"
        "{ return *reinterpret_cast<const float4 *>(p); }\n"
        "__device__ __forceinline__ double2 _loopty_ldg_d2(const double *p)\n"
        "{ return *reinterpret_cast<const double2 *>(p); }\n"
        "__device__ __forceinline__ uint4 _loopty_ldg_u4(const void *p)\n"
        "{ return *reinterpret_cast<const uint4 *>(p); }",
    )


def cp_async_preamble() -> tuple[str, str]:
    """CUDA ``sm_80+`` ``cp.async.cg.shared.global`` double-buffer prefetch helpers."""
    from loopty.backends.cuda._ptx_common import cp_async_ptx_helpers

    return ("04_loopty_cuda_cp_async", cp_async_ptx_helpers("_loopty_"))


def _vector_load_preamble_gen(preamble_info: Any) -> Any:
    seen = {
        getattr(f, "name", "")
        for f in getattr(preamble_info, "seen_functions", ())
    }
    if (
        "_loopty_ldg_f4" in seen
        or "_loopty_ldg_d2" in seen
        or "_loopty_ldg_u4" in seen
    ):
        yield vector_load_preamble()


def _cp_async_preamble_gen(preamble_info: Any) -> Any:
    seen = {
        getattr(f, "name", "")
        for f in getattr(preamble_info, "seen_functions", ())
    }
    if any(name.startswith("_loopty_cp_async_") for name in seen):
        yield cp_async_preamble()


class _CudaCode(CUDACASTBuilder):
    """loopy's CUDA kernel code, with half headers and warp-shuffle helpers."""

    def symbol_manglers(self) -> Any:
        return [unless_declared(each) for each in super().symbol_manglers()]

    def preamble_generators(self) -> Any:
        return [
            *super().preamble_generators(),
            _half_type_headers,
            _shfl_xor_preamble,
            _vector_load_preamble_gen,
            _cp_async_preamble_gen,
        ]


def _format_compute_cap(major: int, minor: int) -> str:
    """Format a CUDA compute capability pair into an ``nvcc -arch`` target."""
    return format_compute_cap(major, minor)


@functools.cache
def detect_cuda_arch(device: int = 0) -> str:
    """Detect the active CUDA GPU's SM architecture, falling back to ``'sm_80'``.

    Queries ``cuda.core.Device(device).compute_capability`` first, then
    ``nvidia-smi`` if ``cuda.core`` is unavailable. Never raises on hosts
    without a CUDA GPU or driver.
    """
    try:
        import cuda.core as core  # pyright: ignore[reportMissingImports]

        dev = core.Device(device)
        cap = dev.compute_capability
        major = int(getattr(cap, "major", cap[0]))
        minor = int(getattr(cap, "minor", cap[1]))
        if major >= 5:
            return _format_compute_cap(major, minor)
    except Exception:  # noqa: BLE001 - optional CUDA driver / cuda.core
        pass
    try:
        import shutil
        import subprocess

        smi = shutil.which("nvidia-smi")
        if smi is not None:
            done = subprocess.run(
                [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if done.returncode == 0:
                lines = [ln.strip() for ln in done.stdout.splitlines() if ln.strip()]
                if 0 <= device < len(lines):
                    parts = lines[device].split(".")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        return _format_compute_cap(int(parts[0]), int(parts[1]))
    except Exception:  # noqa: BLE001 - optional nvidia-smi
        pass
    return "sm_80"


class CudaTarget(SafeNames, lp.CudaTarget):
    """loopy's ``CudaTarget`` for one architecture, with the half types.

    ``loopty.backends.cuda.CudaTarget("sm_90a")`` where loopy's own would be
    ``lp.CudaTarget()``.

    Kernels are declared ``extern "C" __global__`` (so a loader finds them
    by name) with ``__launch_bounds__`` when the block size is a number, as
    loopy writes them.
    """

    hash_fields = (*lp.CudaTarget.hash_fields, "arch", "arithmetic")
    arithmetic = CODE_DIGEST
    language = "cuda"
    comparison_fields = (*lp.CudaTarget.comparison_fields, "arch")

    def __init__(self, arch: str | CudaArchSpec) -> None:
        # Validate syntax and normalize through the declarative CUDA arch registry.
        spec = resolve_cuda_arch(arch)
        self.arch = spec.arch
        super().__init__(extern_c=True)

    @property
    def arch_spec(self) -> CudaArchSpec:
        """Declarative :class:`CudaArchSpec` for this target's SM architecture."""
        return resolve_cuda_arch(self.arch)

    def get_device_ast_builder(self) -> Any:
        return _CudaCode(self)

    def get_dtype_registry(self) -> Any:
        return _cuda_types(self.arch_spec)


@functools.cache
def _cuda_types_for_capabilities(
    dtype_caps: frozenset[str], ml_dtypes_mod: Any
) -> Any:
    """Build a Loopy ``DTypeRegistry`` gated by ``CudaArchSpec`` dtype capabilities."""
    from loopy.target.c.compyte.dtypes import DTypeRegistry, fill_registry_with_c_types
    from loopy.target.cuda import _register_vector_types

    registry = DTypeRegistry()
    fill_registry_with_c_types(registry, respect_windows=True)
    _register_vector_types(registry)
    if "fp16" in dtype_caps:
        registry.get_or_register_dtype("__half", np.dtype(np.float16))
    if ml_dtypes_mod is not None:
        optional_types = (
            ("bf16", "bfloat16", "__nv_bfloat16"),
            ("fp8_e4m3", "float8_e4m3fn", "__nv_fp8_e4m3"),
            ("fp8_e5m2", "float8_e5m2", "__nv_fp8_e5m2"),
            ("fp4_e2m1", "float4_e2m1fn", "__nv_fp4_e2m1"),
        )
        for cap, attr, c_name in optional_types:
            if cap in dtype_caps and hasattr(ml_dtypes_mod, attr):
                registry.get_or_register_dtype(
                    c_name, np.dtype(getattr(ml_dtypes_mod, attr))
                )
    return registry


def _cuda_types(arch: str | CudaArchSpec = "sm_80") -> Any:
    """loopy's CUDA types (C/vector types plus arch-supported FP16/BF16/FP8/FP4)."""
    spec = resolve_cuda_arch(arch)
    dtype_caps = spec.capabilities & _CUDA_DTYPE_CAPS
    try:
        ml_dtypes_mod: Any = importlib.import_module("ml_dtypes")
    except ImportError:
        ml_dtypes_mod = None
    return _cuda_types_for_capabilities(dtype_caps, ml_dtypes_mod)
