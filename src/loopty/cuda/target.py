"""loopy's CUDA target, with an architecture and the half types (experimental).

loopy's ``CudaTarget`` writes CUDA C source and nothing else: no host code,
no build, no launch (:mod:`loopty.cuda.build` builds and
:mod:`loopty.cuda.executor` launches). Two things are added here, by
subclassing, and nothing in loopy is changed:

* **An architecture.** ``arch`` is what
  :func:`loopty.cuda.build.build_kernel` asks nvcc to build for, and a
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
import re
from typing import Any

import loopy as lp
import numpy as np
from constantdict import constantdict
from loopy.kernel.function_interface import ScalarCallable
from loopy.target.cuda import CUDACASTBuilder
from loopy.types import NumpyType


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


def _half_type_headers(preamble_info: Any) -> Any:
    """The CUDA headers of the half types, where a kernel names one."""
    names = {
        preamble_info.kernel.target.dtype_to_typename(dtype)
        for dtype in preamble_info.seen_dtypes
    }
    if "__half" in names:
        yield ("00_loopty_cuda_fp16", "#include <cuda_fp16.h>")
    if "__nv_bfloat16" in names:
        yield ("00_loopty_cuda_bf16", "#include <cuda_bf16.h>")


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
    return (
        "04_loopty_cuda_cp_async",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
        "__device__ __forceinline__ void _loopty_cp_async_cg_16(\n"
        "    void *smem_ptr, const void *gmem_ptr)\n"
        "{\n"
        "    unsigned smem_addr = static_cast<unsigned>(\n"
        "        __cvta_generic_to_shared(smem_ptr));\n"
        '    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n"\n'
        '                 :: "r"(smem_addr), "l"(gmem_ptr));\n'
        "}\n"
        "__device__ __forceinline__ void _loopty_cp_async_commit_group()\n"
        '{ asm volatile("cp.async.commit_group;\\n" ::: "memory"); }\n'
        "template <int N>\n"
        "__device__ __forceinline__ void _loopty_cp_async_wait_group()\n"
        '{ asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory"); }\n'
        "__device__ __forceinline__ void _loopty_cp_async_wait_all()\n"
        '{ asm volatile("cp.async.wait_all;\\n" ::: "memory"); }\n'
        "#else\n"
        "__device__ __forceinline__ void _loopty_cp_async_cg_16(\n"
        "    void *smem_ptr, const void *gmem_ptr)\n"
        "{\n"
        "    *reinterpret_cast<uint4 *>(smem_ptr) =\n"
        "        *reinterpret_cast<const uint4 *>(gmem_ptr);\n"
        "}\n"
        "__device__ __forceinline__ void _loopty_cp_async_commit_group() {}\n"
        "template <int N>\n"
        "__device__ __forceinline__ void _loopty_cp_async_wait_group() {}\n"
        "__device__ __forceinline__ void _loopty_cp_async_wait_all() {}\n"
        "#endif",
    )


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
    if (major, minor) == (9, 0):
        return "sm_90a"
    if (major, minor) == (10, 0):
        return "sm_100a"
    return f"sm_{major}{minor}"


@functools.cache
def detect_cuda_arch(device: int = 0) -> str:
    """Detect the active CUDA GPU's SM architecture, falling back to ``'sm_80'``.

    Queries ``cuda.core.Device(device).compute_capability`` first, then
    ``nvidia-smi`` if ``cuda.core`` is unavailable. Never raises on hosts
    without a CUDA GPU or driver.
    """
    try:
        import cuda.core as core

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


class CudaTarget(lp.CudaTarget):
    """loopy's ``CudaTarget`` for one architecture, with the half types.

    ``loopty.cuda.CudaTarget("sm_90a")`` where loopy's own would be
    ``lp.CudaTarget()``.

    Kernels are declared ``extern "C" __global__`` (so a loader finds them
    by name) with ``__launch_bounds__`` when the block size is a number, as
    loopy writes them.
    """

    hash_fields = (*lp.CudaTarget.hash_fields, "arch")
    comparison_fields = (*lp.CudaTarget.comparison_fields, "arch")

    def __init__(self, arch: str) -> None:
        # nvcc decides whether the requested architecture is supported.
        if not re.fullmatch(r"sm_[0-9]+[a-z]?", arch):
            raise ValueError(f"invalid CUDA architecture {arch!r}")
        self.arch = arch
        super().__init__(extern_c=True)

    def get_device_ast_builder(self) -> Any:
        return _CudaCode(self)

    def get_dtype_registry(self) -> Any:
        return _cuda_types()


@functools.cache
def _cuda_types() -> Any:
    """loopy's CUDA types (C types and vector types) and the half types."""
    from loopy.target.c.compyte.dtypes import DTypeRegistry, fill_registry_with_c_types
    from loopy.target.cuda import _register_vector_types

    registry = DTypeRegistry()
    fill_registry_with_c_types(registry, respect_windows=True)
    _register_vector_types(registry)
    registry.get_or_register_dtype("__half", np.dtype(np.float16))
    try:
        import ml_dtypes
    except ImportError:
        pass
    else:
        registry.get_or_register_dtype("__nv_bfloat16", np.dtype(ml_dtypes.bfloat16))
    return registry
