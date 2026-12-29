# SPDX-License-Identifier: MIT
"""Unified Python-AST to internal ``LIRKernel`` lowering behind ``@kernel``.

Lowers ``@kernel`` functions that contain non-affine or imperative features
beyond the strictly quasi-affine ``Term`` path directly into verified
:class:`~loopty.ir.lir.LIRKernel` + helper callees:

- ``while`` loops (and ``while_bounded``)
- Ragged / indirect CSR loops (``for p in range(row_ptr[row], row_ptr[row + 1]):``)
  and indirect gathers/scatters (``b_mat[col_idx[p], j]``, ``out[idx[i]] += ...``)
- ``complex64`` / ``complex128`` arrays, scalars, literals, arithmetic,
  ``.real``, ``.imag``, ``conj``, ``abs``, ``exp``
- Scalar-carry recurrences (reassigned scalar state across loop iterations,
  including simultaneous tuple updates ``p0, p1 = p1, p2``)
- Scoped ``with region("name"):`` blocks and ``# @label: name`` point anchors
- Sub-``@kernel`` calls inside ``@kernel`` (both top-level multi-stage calls
  with body-local intermediates and inner-loop subroutine calls)

Design invariants:
- Layer L0 (``loopty.ir``): zero ``loopy``, ``islpy``, or higher-layer imports.
- Strictly internal behind ``@kernel`` and ``Schedule`` (no ``@lir_kernel``).
"""

from __future__ import annotations

from .detect import (
    LIRLoweredKernel,
    _classify_untyped_array_params,
    _first_loop_carried_scalar_line,
    _format_non_polyhedral_error,
    _get_func_ast_and_anchors,
    _has_loop_carried_scalar,
    _is_non_data_subscript,
    _resolve_closure_and_globals,
    check_non_polyhedral_constructs,
    kernel_requires_lir_frontend,
)
from .lowerer import _ASTToLIRLowerer, lower_kernel_ast_to_lir
from .types import (
    _ast_int_expr_to_lir,
    _axis_expr_to_lir,
    _BufMeta,
    _sort_to_lir_type,
)

__all__ = [
    "LIRLoweredKernel",
    "check_non_polyhedral_constructs",
    "kernel_requires_lir_frontend",
    "lower_kernel_ast_to_lir",
]

# Ensure internal helpers stay cleanly exported for tests and internal callers.
_INTERNAL_EXPORTS = (
    _ASTToLIRLowerer,
    _BufMeta,
    _ast_int_expr_to_lir,
    _axis_expr_to_lir,
    _classify_untyped_array_params,
    _first_loop_carried_scalar_line,
    _format_non_polyhedral_error,
    _get_func_ast_and_anchors,
    _has_loop_carried_scalar,
    _is_non_data_subscript,
    _resolve_closure_and_globals,
    _sort_to_lir_type,
)
