"""CUDA through loopy, with the tile steps of a kernel done by CuTe (experimental).

This package is experimental: what it builds is correct and checked, and it
is not fast yet. Its first kernel, a BF16 matrix product whose tile step is a
Hopper warpgroup MMA, runs at about a fifth of cuBLAS's speed, because each
step loads its tiles and waits for them before multiplying; overlapping the
loads with the tensor cores (TMA and a pipeline of stages) is the next step.
``docs/cuda.md`` has the whole story. Its parts:

* :class:`~loopty.cuda.target.CudaTarget`: loopy's CUDA target with the
  architecture it builds for (``"sm_90a"``) and the half types.
* :func:`~loopty.cuda.collectives.collective`: a step a whole group of threads
  takes together on tiles (a warpgroup MMA), which loopy writes as one call
  per thread with the address of each tile, declared with its contract and
  a reference body in numpy. The call is a function of loopty's own header
  (``include/loopty/cuda/sm90.cuh``) that calls CuTe.
  :data:`~loopty.cuda.collectives.mma_bf16_64x128` is the first.
* :mod:`loopty.cuda.cutlass`: the CUTLASS commit loopty is tested with, and
  where its headers are found (``LOOPTY_CUTLASS_DIR``) or fetched to
  (:func:`~loopty.cuda.cutlass.fetch`, which checks the archive's SHA-256).
  CUTLASS is never shipped with loopty.
* :mod:`loopty.cuda.build`: nvcc to a cubin, kept by a key over the source,
  the flags, nvcc, the host compiler and the CUTLASS headers, with ptxas's
  log and the SASS beside it.
* :func:`~loopty.cuda.executor.compiled`: a kernel built and loaded, called
  with device arrays (anything with ``__cuda_array_interface__`` or DLPack)
  and launched through ``cuda.core``: the ``cuda`` extra,
  ``pip install "loopty[cuda]"``.

The loops, the tiles, the loads into shared memory and the epilogue of a
kernel are loopy's; only the tile step is CuTe's.

``import loopty.cuda`` imports nothing but this module; each name below is
imported where it is first used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: The directory holding ``loopty/cuda/sm90.cuh``, passed to nvcc with ``-I``.
INCLUDE_DIR = Path(__file__).parent / "include"

#: Where each public name lives.
_NAMES = {
    "CudaTarget": "loopty.cuda.target",
    "Collective": "loopty.cuda.collectives",
    "Operand": "loopty.cuda.collectives",
    "collective": "loopty.cuda.collectives",
    "registers": "loopty.cuda.collectives",
    "shared": "loopty.cuda.collectives",
    "value": "loopty.cuda.collectives",
    "group_index": "loopty.cuda.collectives",
    "mma_bf16_64x128": "loopty.cuda.collectives",
    "accumulation_error_bound": "loopty.cuda.collectives",
    "bfloat16_bits": "loopty.cuda.collectives",
    "bfloat16_values": "loopty.cuda.collectives",
    "CudaKernel": "loopty.cuda.executor",
    "compiled": "loopty.cuda.executor",
}

__all__ = ["INCLUDE_DIR", *_NAMES]


def __getattr__(name: str) -> Any:
    module = _NAMES.get(name)
    if module is None:
        raise AttributeError(f"module 'loopty.cuda' has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module), name)
