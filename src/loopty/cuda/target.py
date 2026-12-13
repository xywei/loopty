"""loopy's CUDA target, with an architecture and the half types (experimental).

loopy's ``CudaTarget`` writes CUDA C source and nothing else: no host code,
no build, no launch (:mod:`loopty.cuda.build` builds and
:mod:`loopty.cuda.executor` launches). Two things are added here, by
subclassing, and nothing in loopy is changed:

* **An architecture.** ``arch`` (``"sm_90a"`` by default) is what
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
from typing import Any

import loopy as lp
import numpy as np
from loopy.target.cuda import CUDACASTBuilder

#: The architectures a collective of this package may be built for.
ARCHITECTURES = ("sm_90a",)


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


class _CudaCode(CUDACASTBuilder):
    """loopy's CUDA kernel code, with the half types' headers."""

    def preamble_generators(self) -> Any:
        return [*super().preamble_generators(), _half_type_headers]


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

    def __init__(self, arch: str = "sm_90a") -> None:
        if arch not in ARCHITECTURES:
            raise ValueError(
                f"the CUDA target builds for {', '.join(ARCHITECTURES)}; "
                f"{arch!r} is not one of them"
            )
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
