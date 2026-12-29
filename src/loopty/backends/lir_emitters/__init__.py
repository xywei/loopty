# SPDX-License-Identifier: MIT
"""Multi-target zero-``loopy`` emitters consuming structured :class:`LIRKernel`.

Phase 2B of Architecture RFC #971 (``Term -> Schedule -> LIR -> Target``):

- **OpenCL C emitter** (:func:`emit_opencl`): emits ``__kernel void ...`` with
  explicit ``__global`` / ``__local`` / ``__constant`` address-space qualifiers,
  ``barrier(CLK_LOCAL_MEM_FENCE)`` / ``barrier(CLK_GLOBAL_MEM_FENCE)``,
  ``get_global_id(...)`` grid-stride mapping for ``LIRFor(parallel=True)``,
  conditional ``cl_khr_fp64`` enablement, and OpenCL atomics.
- **CUDA C++ emitter** (:func:`emit_cuda`): emits ``extern "C" __global__ void``,
  static and dynamic ``__shared__`` allocations, ``__syncthreads()``,
  ``blockIdx.* * blockDim.* + threadIdx.*`` mapping for ``LIRFor(parallel=True)``,
  and ``atomicAdd`` / ``atomicMax`` / ``atomicMin`` / bitwise atomics.
- **Freestanding WebAssembly C99 + SIMD128 emitter** (:func:`emit_wasm_c`):
  emits zero-libc freestanding C99 with ``__attribute__((export_name(...)))``
  and direct AST-driven ``wasm_simd128.h`` intrinsics for vectorizable
  ``LIRFor(vector_lanes=...)`` loops (zero regex matching on C text).
- **WebAssembly Text (WAT) emitter** (:func:`emit_wasm_wat`): emits structured
  S-expression ``(module ...)`` WAT directly from :class:`LIRKernel`.
- **Capability-gated target dispatcher** (:func:`emit_for_target`,
  :func:`emit_target`) and :class:`LIRTargetAdapter` implementing
  :class:`~loopty.backends.protocol.Backend` for direct zero-``loopy`` source
  emission.

This module imports **no** ``loopy``, **no** ``islpy``, and **no** ``re``.
"""

from __future__ import annotations

import math as math
from collections.abc import Callable as Callable
from collections.abc import Mapping as Mapping
from collections.abc import Sequence as Sequence
from dataclasses import dataclass as dataclass
from typing import Any as Any

from loopty.backends.lir_emitters.common import (
    GPU_PRIVATE_STACK_LIMIT_BYTES,
    WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES,
    WASM_STACK_ALLOC_LIMIT_BYTES,
    KernelFeatures,
    LIRCapabilityError,
    LIRVerificationError,
    analyze_kernel_features,
    validate_target_compatibility,
)
from loopty.backends.lir_emitters.common import (
    _can_negate_const as _can_negate_const,
)
from loopty.backends.lir_emitters.common import (
    _const_int_value as _const_int_value,
)
from loopty.backends.lir_emitters.common import (
    _format_float_literal as _format_float_literal,
)
from loopty.backends.lir_emitters.common import (
    _require_valid_lir as _require_valid_lir,
)
from loopty.backends.lir_emitters.common import (
    _SplitComplexMixin as _SplitComplexMixin,
)
from loopty.backends.lir_emitters.common import (
    _static_shape_product as _static_shape_product,
)
from loopty.backends.lir_emitters.cuda import (
    _CUDA_AXIS as _CUDA_AXIS,
)
from loopty.backends.lir_emitters.cuda import (
    _CUDA_MATH_F32 as _CUDA_MATH_F32,
)
from loopty.backends.lir_emitters.cuda import (
    _CUDA_MATH_F64 as _CUDA_MATH_F64,
)
from loopty.backends.lir_emitters.cuda import (
    _CUDAEmitter as _CUDAEmitter,
)
from loopty.backends.lir_emitters.cuda import (
    emit_cuda,
)
from loopty.backends.lir_emitters.dispatch import (
    LIRTargetAdapter,
    emit_for_target,
    emit_target,
)
from loopty.backends.lir_emitters.opencl import (
    _OPENCL_GENERIC_MATH as _OPENCL_GENERIC_MATH,
)
from loopty.backends.lir_emitters.opencl import (
    _OPENCL_SCALAR_TYPE as _OPENCL_SCALAR_TYPE,
)
from loopty.backends.lir_emitters.opencl import (
    _OPENCL_SPACE_QUAL as _OPENCL_SPACE_QUAL,
)
from loopty.backends.lir_emitters.opencl import (
    _OpenCLEmitter as _OpenCLEmitter,
)
from loopty.backends.lir_emitters.opencl import (
    emit_opencl,
)
from loopty.backends.lir_emitters.wasm_c import (
    _WASM_SIMD_BINOPS as _WASM_SIMD_BINOPS,
)
from loopty.backends.lir_emitters.wasm_c import (
    _WASM_SIMD_PREFIX as _WASM_SIMD_PREFIX,
)
from loopty.backends.lir_emitters.wasm_c import (
    _expr_uses_var as _expr_uses_var,
)
from loopty.backends.lir_emitters.wasm_c import (
    _is_unit_stride_in as _is_unit_stride_in,
)
from loopty.backends.lir_emitters.wasm_c import (
    _WasmCEmitter as _WasmCEmitter,
)
from loopty.backends.lir_emitters.wasm_c import (
    emit_wasm_c,
)
from loopty.backends.lir_emitters.wasm_wat import (
    _WAT_SCALAR_TYPE as _WAT_SCALAR_TYPE,
)
from loopty.backends.lir_emitters.wasm_wat import (
    _WasmWATEmitter as _WasmWATEmitter,
)
from loopty.backends.lir_emitters.wasm_wat import (
    emit_wasm_wat,
)
from loopty.backends.protocol import (
    DEFAULT_REGISTRY as DEFAULT_REGISTRY,
)
from loopty.backends.protocol import (
    BackendRegistry as BackendRegistry,
)
from loopty.backends.protocol import (
    TargetCaps as TargetCaps,
)
from loopty.ir.lir import (
    F32 as F32,
)
from loopty.ir.lir import (
    F64 as F64,
)
from loopty.ir.lir import (
    I32 as I32,
)
from loopty.ir.lir import (
    I64 as I64,
)
from loopty.ir.lir import (
    U32 as U32,
)
from loopty.ir.lir import (
    U64 as U64,
)
from loopty.ir.lir import (
    AddressSpace as AddressSpace,
)
from loopty.ir.lir import (
    LIRAffineRegion as LIRAffineRegion,
)
from loopty.ir.lir import (
    LIRAlloc as LIRAlloc,
)
from loopty.ir.lir import (
    LIRAtomic as LIRAtomic,
)
from loopty.ir.lir import (
    LIRBarrier as LIRBarrier,
)
from loopty.ir.lir import (
    LIRBinary as LIRBinary,
)
from loopty.ir.lir import (
    LIRBufferSlice as LIRBufferSlice,
)
from loopty.ir.lir import (
    LIRCall as LIRCall,
)
from loopty.ir.lir import (
    LIRCast as LIRCast,
)
from loopty.ir.lir import (
    LIRConst as LIRConst,
)
from loopty.ir.lir import (
    LIRExpr as LIRExpr,
)
from loopty.ir.lir import (
    LIRFor as LIRFor,
)
from loopty.ir.lir import (
    LIRIf as LIRIf,
)
from loopty.ir.lir import (
    LIRKernel as LIRKernel,
)
from loopty.ir.lir import (
    LIRKernelCall as LIRKernelCall,
)
from loopty.ir.lir import (
    LIRLet as LIRLet,
)
from loopty.ir.lir import (
    LIRLoad as LIRLoad,
)
from loopty.ir.lir import (
    LIRReturn as LIRReturn,
)
from loopty.ir.lir import (
    LIRSelect as LIRSelect,
)
from loopty.ir.lir import (
    LIRStmt as LIRStmt,
)
from loopty.ir.lir import (
    LIRStore as LIRStore,
)
from loopty.ir.lir import (
    LIRType as LIRType,
)
from loopty.ir.lir import (
    LIRUnary as LIRUnary,
)
from loopty.ir.lir import (
    LIRVar as LIRVar,
)
from loopty.ir.lir import (
    LIRWhile as LIRWhile,
)
from loopty.ir.lir import (
    emit_c as emit_c,
)
from loopty.ir.lir import (
    verify_lir as verify_lir,
)

__all__ = [
    "GPU_PRIVATE_STACK_LIMIT_BYTES",
    "WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES",
    "WASM_STACK_ALLOC_LIMIT_BYTES",
    "KernelFeatures",
    "LIRCapabilityError",
    "LIRTargetAdapter",
    "LIRVerificationError",
    "analyze_kernel_features",
    "emit_cuda",
    "emit_for_target",
    "emit_opencl",
    "emit_target",
    "emit_wasm_c",
    "emit_wasm_wat",
    "validate_target_compatibility",
]
