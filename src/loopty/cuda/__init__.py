"""CUDA through loopy, with the tile steps of a kernel done by CuTe.

This package is a pilot. It is what a first kernel needs, and no more:

* :mod:`loopty.cuda.target`: :class:`~loopty.cuda.target.CuteCudaTarget`,
  loopy's CUDA target with the architecture it builds for and the half
  types (``__nv_bfloat16``, ``__half``) in its registry of types.
* :mod:`loopty.cuda.collective`: :class:`~loopty.cuda.collective.CollectiveCallable`,
  a step a whole warpgroup takes together on tiles in shared memory and in
  registers, which loopy emits as one call per thread with the address of
  each tile. The call is a function of loopty's own header
  (``include/loopty/cuda/sm90.cuh``) that calls CuTe.
* :mod:`loopty.cuda.build`: nvcc to a cubin, for the architecture the
  kernel's target names, with a cache keyed by the source, the flags and the
  compiler, and the ptxas log and the SASS kept
  beside each cubin, so that a test can read what ptxas said.
* :mod:`loopty.cuda.launch`: loading a cubin and launching a kernel with
  CuPy, and the grid and block sizes loopy computed.

The loops, tiles, shared-memory loads and the epilogue of a kernel are
loopy's; only the tile step is CuTe's. CUTLASS is not vendored: its headers
are found from ``LOOPTY_CUTLASS_DIR`` (a checkout or an unpacked archive).

``import loopty.cuda`` imports nothing but this module.
"""

from __future__ import annotations

import os
from pathlib import Path

#: The directory holding ``loopty/cuda/sm90.cuh``, passed to nvcc with ``-I``.
INCLUDE_DIR = Path(__file__).parent / "include"


def cutlass_include_dir() -> Path:
    """CUTLASS's ``include/``, from ``LOOPTY_CUTLASS_DIR``, refused in words if unset."""
    root = os.environ.get("LOOPTY_CUTLASS_DIR")
    if not root:
        raise FileNotFoundError(
            "the CUDA target calls CuTe, which is part of CUTLASS and is not "
            "shipped with loopty; set LOOPTY_CUTLASS_DIR to a CUTLASS checkout "
            "or unpacked archive (the directory that holds include/cute)"
        )
    include = Path(root) / "include"
    if not (include / "cute" / "tensor.hpp").is_file():
        raise FileNotFoundError(
            f"LOOPTY_CUTLASS_DIR={root} has no include/cute/tensor.hpp; point "
            "it at the top of a CUTLASS checkout"
        )
    return include
