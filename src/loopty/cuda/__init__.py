"""Experimental CUDA code generation, launch and checked collective calls.

Use CudaTarget to specify the architecture. Declare a collective with its
C++ symbol, header, operand contracts, thread count and reference function.
Pass header directories to compiled() when building the translation unit.
All exported names are loaded lazily.
"""

from __future__ import annotations

from typing import Any

#: Where each public name lives.
_NAMES = {
    "CudaTarget": "loopty.cuda.target",
    "cp_async_preamble": "loopty.cuda.target",
    "detect_cuda_arch": "loopty.cuda.target",
    "vector_load_preamble": "loopty.cuda.target",
    "Collective": "loopty.cuda.collectives",
    "Operand": "loopty.cuda.collectives",
    "collective": "loopty.cuda.collectives",
    "registers": "loopty.cuda.collectives",
    "shared": "loopty.cuda.collectives",
    "value": "loopty.cuda.collectives",
    "group_index": "loopty.cuda.collectives",
    "CudaKernel": "loopty.cuda.executor",
    "compiled": "loopty.cuda.executor",
    "WMMATileSpec": "loopty.cuda.wmma",
    "fp64_dmma_gemm_schedule": "loopty.cuda.dmma",
    "wmma_helper_preamble": "loopty.cuda.wmma",
    "SwizzleLayout": "loopty.cuda.swizzle",
    "swizzle_cuda_preamble": "loopty.cuda.swizzle",
    "cp_async_swizzle_preamble": "loopty.cuda.swizzle",
    "EmittedCudaKernel": "loopty.cuda.mma_ptx",
    "emit_fa2_mma_sync_cuda": "loopty.cuda.mma_ptx",
    "emit_dmma_multiwarp_cuda": "loopty.cuda.mma_ptx",
    "mma_m16n8k16_a_coords": "loopty.cuda.mma_ptx",
    "mma_m16n8k16_b_coords": "loopty.cuda.mma_ptx",
    "mma_m16n8k16_c_coords": "loopty.cuda.mma_ptx",
    "ldmatrix_x4_a_addr_coords": "loopty.cuda.mma_ptx",
    "ldmatrix_x4_k_addr_coords": "loopty.cuda.mma_ptx",
    "dmma_m8n8k4_coords": "loopty.cuda.mma_ptx",
    "encode_smem_desc": "loopty.cuda.tma_wgmma",
    "decode_smem_desc": "loopty.cuda.tma_wgmma",
    "wgmma_m64n64k16_c_coords": "loopty.cuda.tma_wgmma",
    "verify_mbarrier_ring_protocol": "loopty.cuda.tma_wgmma",
    "wgmma_ptx_preamble": "loopty.cuda.tma_wgmma",
    "supports_wgmma_arch": "loopty.cuda.tma_wgmma",
    "emit_fa3_wgmma_cuda": "loopty.cuda.tma_wgmma",
    "emit_decode_fp16_gqa_cuda": "loopty.cuda.decode_fp16",
    "CompiledCudaKernel": "loopty.cuda.launcher",
    "PtxasStats": "loopty.cuda.launcher",
    "compile_emitted_cuda": "loopty.cuda.launcher",
    "parse_cubin_ptxas_stats": "loopty.cuda.launcher",
}

__all__ = list(_NAMES)


def __getattr__(name: str) -> Any:
    module = _NAMES.get(name)
    if module is None:
        raise AttributeError(f"module 'loopty.cuda' has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module), name)
