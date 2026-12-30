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
    "BUILTIN_CUDA_ARCHES": "loopty.backends.cuda.arch",
    "CudaArchSpec": "loopty.backends.cuda.arch",
    "RegisteredCudaEmitter": "loopty.backends.cuda.arch",
    "format_compute_cap": "loopty.backends.cuda.arch",
    "get_cuda_arch": "loopty.backends.cuda.arch",
    "get_cuda_emitter": "loopty.backends.cuda.arch",
    "list_cuda_arches": "loopty.backends.cuda.arch",
    "list_cuda_emitters": "loopty.backends.cuda.arch",
    "register_cuda_arch": "loopty.backends.cuda.arch",
    "register_cuda_emitter": "loopty.backends.cuda.arch",
    "resolve_cuda_arch": "loopty.backends.cuda.arch",
    "temporary_cuda_arch": "loopty.backends.cuda.arch",
    "temporary_cuda_emitter": "loopty.backends.cuda.arch",
    "unregister_cuda_arch": "loopty.backends.cuda.arch",
    "unregister_cuda_emitter": "loopty.backends.cuda.arch",
    "CudaTarget": "loopty.backends.cuda.target",
    "cp_async_preamble": "loopty.backends.cuda.target",
    "cuda_type_headers_for_names": "loopty.backends.cuda.target",
    "detect_cuda_arch": "loopty.backends.cuda.target",
    "vector_load_preamble": "loopty.backends.cuda.target",
    "Collective": "loopty.backends.cuda.collectives",
    "Operand": "loopty.backends.cuda.collectives",
    "collective": "loopty.backends.cuda.collectives",
    "registers": "loopty.backends.cuda.collectives",
    "shared": "loopty.backends.cuda.collectives",
    "value": "loopty.backends.cuda.collectives",
    "group_index": "loopty.backends.cuda.collectives",
    "CudaKernel": "loopty.backends.cuda.executor",
    "compiled": "loopty.backends.cuda.executor",
    "WMMATileSpec": "loopty.backends.cuda.wmma",
    "fp64_dmma_gemm_schedule": "loopty.backends.cuda.dmma",
    "lower_cuda_fused_wmma_stages": "loopty.backends.cuda.attention",
    "parse_cuda_sm": "loopty.backends.cuda.build",
    "wmma_fused_attention_preamble": "loopty.backends.cuda.attention",
    "wmma_helper_preamble": "loopty.backends.cuda.wmma",
    "SwizzleLayout": "loopty.backends.cuda.swizzle",
    "swizzle_cuda_preamble": "loopty.backends.cuda.swizzle",
    "cp_async_swizzle_preamble": "loopty.backends.cuda.swizzle",
    "BankConflictReport": "loopty.backends.cuda.hw_layout",
    "DMMA_M8N8K4_F64": "loopty.backends.cuda.hw_layout",
    "FragmentLayout": "loopty.backends.cuda.hw_layout",
    "FragmentPartitionProof": "loopty.backends.cuda.hw_layout",
    "MMA_LAYOUTS": "loopty.backends.cuda.hw_layout",
    "MMA_M16N8K16_F16": "loopty.backends.cuda.hw_layout",
    "RingProtocolProof": "loopty.backends.cuda.hw_layout",
    "SwizzleProof": "loopty.backends.cuda.hw_layout",
    "SwizzleSpec": "loopty.backends.cuda.hw_layout",
    "WGMMA_M64N64K16_F16": "loopty.backends.cuda.hw_layout",
    "WGMMA_M64N128K16_F16": "loopty.backends.cuda.hw_layout",
    "WarpGroupRingSpec": "loopty.backends.cuda.hw_layout",
    "analyze_bank_conflicts": "loopty.backends.cuda.hw_layout",
    "check_swizzle_bijection": "loopty.backends.cuda.hw_layout",
    "dmma_m8n8k4_f64": "loopty.backends.cuda.hw_layout",
    "lane_coords": "loopty.backends.cuda.hw_layout",
    "mma_m16n8k16_f16": "loopty.backends.cuda.hw_layout",
    "owner_of": "loopty.backends.cuda.hw_layout",
    "recommend_swizzle": "loopty.backends.cuda.hw_layout",
    "verify_mma_fragment_partition": "loopty.backends.cuda.hw_layout",
    "verify_tma_ring_protocol": "loopty.backends.cuda.hw_layout",
    "wgmma_m64n64k16_f16": "loopty.backends.cuda.hw_layout",
    "wgmma_m64n128k16_f16": "loopty.backends.cuda.hw_layout",
    "EmittedCudaKernel": "loopty.backends.cuda.mma_ptx",
    "emit_fa2_mma_sync_cuda": "loopty.backends.cuda.mma_ptx",
    "emit_dmma_multiwarp_cuda": "loopty.backends.cuda.mma_ptx",
    "mma_m16n8k16_a_coords": "loopty.backends.cuda.mma_ptx",
    "mma_m16n8k16_b_coords": "loopty.backends.cuda.mma_ptx",
    "mma_m16n8k16_c_coords": "loopty.backends.cuda.mma_ptx",
    "ldmatrix_x4_a_addr_coords": "loopty.backends.cuda.mma_ptx",
    "ldmatrix_x4_k_addr_coords": "loopty.backends.cuda.mma_ptx",
    "dmma_m8n8k4_coords": "loopty.backends.cuda.mma_ptx",
    "encode_smem_desc": "loopty.backends.cuda.tma_wgmma",
    "decode_smem_desc": "loopty.backends.cuda.tma_wgmma",
    "wgmma_m64n64k16_c_coords": "loopty.backends.cuda.tma_wgmma",
    "verify_mbarrier_ring_protocol": "loopty.backends.cuda.tma_wgmma",
    "wgmma_ptx_preamble": "loopty.backends.cuda.tma_wgmma",
    "supports_wgmma_arch": "loopty.backends.cuda.build",
    "emit_fa3_wgmma_cuda": "loopty.backends.cuda.tma_wgmma",
    "emit_decode_fp16_gqa_cuda": "loopty.backends.cuda.decode_fp16",
    "CompiledCudaKernel": "loopty.backends.cuda.launcher",
    "PtxasStats": "loopty.backends.cuda.launcher",
    "compile_emitted_cuda": "loopty.backends.cuda.launcher",
    "parse_cubin_ptxas_stats": "loopty.backends.cuda.launcher",
}

__all__ = list(_NAMES)


def __getattr__(name: str) -> Any:
    module = _NAMES.get(name)
    if module is None:
        raise AttributeError(f"module 'loopty.backends.cuda' has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module), name)
