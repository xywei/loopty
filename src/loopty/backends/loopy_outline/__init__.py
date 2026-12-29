# SPDX-License-Identifier: MIT
"""Affine-region detection, outlining, and peer ``LoopyBackend`` specialization.

Establishes Loopty's two-level compilation architecture (RFC #971):

- **``LIR`` as the ``scf``-style superset** (:mod:`loopty.ir.lir`): expresses
  both affine loop nests and enclosing non-affine control flow (``LIRWhile``,
  indirect CSR bounds/subscripts, dynamic branches, scoped allocations, and
  ``LIRKernelCall``) with **zero** ``loopy`` imports.
- **``LoopyBackend`` as a specialized affine-region peer backend** (this
  module): automatically detects strictly quasi-affine sub-regions inside
  arbitrary non-affine :class:`~loopty.ir.lir.LIRKernel` programs, outlines
  each selected region into a standalone affine :class:`LIRKernel` invoked via
  :class:`~loopty.ir.lir.LIRKernelCall`, translates ONLY the outlined affine
  sub-kernel into a real ``loopy.TranslationUnit`` (preserving ``loopy``'s
  strengths: OpenCL/CUDA GPU codegen, ``split_iname``, ``tag_inames``,
  ``add_prefetch``, local memory, and ``sumpy``/``pytential`` interop), and
  executes hybrid LIR + Loopy programs end-to-end.

All ``loopy``, ``pymbolic``, and ``numpy`` imports in this module are strictly
lazy (function-local) so importing :mod:`loopty.backends.loopy_outline` never
pulls heavy optional dependencies into pure-LIR/C99/AOT/WASM processes.
"""

from __future__ import annotations

from .discover import (  # noqa: F401
    _analyze_stmts_io,
    _build_candidate,
    _collect_expr_refs,
    _stmts_contain_for,
    _stmts_contain_unsupported_loopy_ops,
    find_affine_regions,
)
from .execute import (  # noqa: F401
    LOOPY_CAPS,
    LoopyBackend,
    _find_c_compiler,
    _format_c_param,
    _lir_type_to_ctypes,
    _prepare_ctypes_call,
    _rewrite_callee_names,
    execute_hybrid_lir_loopy,
    execute_lir_c,
    register_loopy_backend,
)
from .lower import (  # noqa: F401
    _apply_loopy_transform,
    _collect_param_index_assumptions,
    _decompose_lower_bound,
    _decompose_upper_bound,
    _extract_emitted_c_arg_order,
    _lir_expr_to_isl_str,
    _lir_expr_to_pymbolic,
    _lir_type_to_numpy,
    _resolve_loopy_target,
    _subst_lir_var_simple,
    lir_to_loopy,
    specialize_region_with_loopy,
)
from .outline import (  # noqa: F401
    _collect_scope_at_path,
    _replace_at_path,
    _rewrite_address_spaces_expr,
    _rewrite_address_spaces_stmts,
    outline_affine_region,
    outline_affine_regions,
)
from .types import (  # noqa: F401
    AffineRegionCandidate,
    HybridExecutionResult,
    OutlinedLIRProgram,
    OutlinedRegion,
    SpecializedLoopyRegion,
    _BufferSpec,
)

__all__ = [
    "LOOPY_CAPS",
    "AffineRegionCandidate",
    "HybridExecutionResult",
    "LoopyBackend",
    "OutlinedLIRProgram",
    "OutlinedRegion",
    "SpecializedLoopyRegion",
    "execute_hybrid_lir_loopy",
    "execute_lir_c",
    "find_affine_regions",
    "lir_to_loopy",
    "outline_affine_region",
    "outline_affine_regions",
    "register_loopy_backend",
    "specialize_region_with_loopy",
]
