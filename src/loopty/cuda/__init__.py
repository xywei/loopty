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
}

__all__ = list(_NAMES)


def __getattr__(name: str) -> Any:
    module = _NAMES.get(name)
    if module is None:
        raise AttributeError(f"module 'loopty.cuda' has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module), name)
