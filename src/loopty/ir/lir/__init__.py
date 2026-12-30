# SPDX-License-Identifier: MIT
"""Structured Lowered IR (LIR) dialect, verifier, Term lowering, and C99 emitter.

Phase 2 IR foundation of Architecture RFC #971 (``Term -> Schedule -> LIR``):

- **Structured imperative dialect** (MLIR ``scf``-style): frozen dataclasses
  for typed parameters, scoped allocations, immutable ``LIRLet`` bindings,
  stores, atomics, structured ``LIRFor`` loops (with parallelism, unrolling,
  and SIMD vector-lane metadata), ``LIRIf`` conditionals (with uniformity
  annotations), ``LIRBarrier`` fences, and ``LIRKernel`` containers.
- **Structural verifier** (:func:`verify_lir`): checks defined-before-use for
  variables and buffers, rank/shape and dtype consistency, address-space
  compatibility, non-zero positive loop steps, and barrier placement validity
  (rejecting barriers inside non-uniform / divergent conditionals).
- **Direct ``Term -> LIR`` lowering** (:func:`lower_term_to_lir`): lowers
  affine/dense :class:`~loopty.ir.term.Term` kernels (nested loops, loads,
  stores, scalar/reduction accumulations, conditionals) to :class:`LIRKernel`
  with **zero** ``loopy`` imports.
- **Dependency-free C99 emitter** (:func:`emit_c`): emits clean, readable,
  standalone C99 directly from :class:`LIRKernel` (proving end-to-end
  ``Term -> LIR -> C`` with zero ``loopy`` coupling).
"""

from __future__ import annotations

from loopty.ir.lir.affine import (
    _build_affine_expr as _build_affine_expr,
)
from loopty.ir.lir.affine import (
    _conjoin as _conjoin,
)
from loopty.ir.lir.affine import (
    _const_trip_upper as _const_trip_upper,
)
from loopty.ir.lir.affine import (
    _eval_const_int as _eval_const_int,
)
from loopty.ir.lir.affine import (
    _expr_has_only_affine_loads as _expr_has_only_affine_loads,
)
from loopty.ir.lir.affine import (
    _is_affine_cond as _is_affine_cond,
)
from loopty.ir.lir.affine import (
    is_affine_expr as is_affine_expr,
)
from loopty.ir.lir.affine import (
    is_affine_region as is_affine_region,
)
from loopty.ir.lir.emit_c import (
    _C_MATH_F32 as _C_MATH_F32,
)
from loopty.ir.lir.emit_c import (
    _C_MATH_F64 as _C_MATH_F64,
)
from loopty.ir.lir.emit_c import (
    _CEmitter as _CEmitter,
)
from loopty.ir.lir.emit_c import (
    emit_c as emit_c,
)
from loopty.ir.lir.lower_schedule import (
    _embed_isl_set as _embed_isl_set,
)
from loopty.ir.lir.lower_schedule import (
    _extract_dim_bounds as _extract_dim_bounds,
)
from loopty.ir.lir.lower_schedule import (
    _isl_aff_to_lir as _isl_aff_to_lir,
)
from loopty.ir.lir.lower_schedule import (
    _isl_pw_aff_to_lir as _isl_pw_aff_to_lir,
)
from loopty.ir.lir.lower_schedule import (
    _isl_set_to_cond as _isl_set_to_cond,
)
from loopty.ir.lir.lower_schedule import (
    _MinimalSpecLowerer as _MinimalSpecLowerer,
)
from loopty.ir.lir.lower_schedule import (
    _perm_map as _perm_map,
)
from loopty.ir.lir.lower_schedule import (
    _permute_set_dims as _permute_set_dims,
)
from loopty.ir.lir.lower_schedule import (
    _stmt_read_arrays as _stmt_read_arrays,
)
from loopty.ir.lir.lower_schedule import (
    lower_transformed_term_to_lir as lower_transformed_term_to_lir,
)
from loopty.ir.lir.lower_term import (
    _REDUCTION_COMBINE_OP as _REDUCTION_COMBINE_OP,
)
from loopty.ir.lir.lower_term import (
    _aff_constraint_to_cond as _aff_constraint_to_cond,
)
from loopty.ir.lir.lower_term import (
    _aff_to_components as _aff_to_components,
)
from loopty.ir.lir.lower_term import (
    _promote_numeric as _promote_numeric,
)
from loopty.ir.lir.lower_term import (
    _reduction_identity as _reduction_identity,
)
from loopty.ir.lir.lower_term import (
    _TermLowerer as _TermLowerer,
)
from loopty.ir.lir.lower_term import (
    _wrap_in_isl_loops as _wrap_in_isl_loops,
)
from loopty.ir.lir.lower_term import (
    arena_expr_to_lir as arena_expr_to_lir,
)
from loopty.ir.lir.lower_term import (
    lower_term_to_lir as lower_term_to_lir,
)
from loopty.ir.lir.nodes import (
    LIRAffineRegion as LIRAffineRegion,
)
from loopty.ir.lir.nodes import (
    LIRAlloc as LIRAlloc,
)
from loopty.ir.lir.nodes import (
    LIRArg as LIRArg,
)
from loopty.ir.lir.nodes import (
    LIRAtomic as LIRAtomic,
)
from loopty.ir.lir.nodes import (
    LIRBarrier as LIRBarrier,
)
from loopty.ir.lir.nodes import (
    LIRBinary as LIRBinary,
)
from loopty.ir.lir.nodes import (
    LIRBreak as LIRBreak,
)
from loopty.ir.lir.nodes import (
    LIRBufferSlice as LIRBufferSlice,
)
from loopty.ir.lir.nodes import (
    LIRCall as LIRCall,
)
from loopty.ir.lir.nodes import (
    LIRCallStmt as LIRCallStmt,
)
from loopty.ir.lir.nodes import (
    LIRCast as LIRCast,
)
from loopty.ir.lir.nodes import (
    LIRConst as LIRConst,
)
from loopty.ir.lir.nodes import (
    LIRContinue as LIRContinue,
)
from loopty.ir.lir.nodes import (
    LIRExpr as LIRExpr,
)
from loopty.ir.lir.nodes import (
    LIRFor as LIRFor,
)
from loopty.ir.lir.nodes import (
    LIRForeignCall as LIRForeignCall,
)
from loopty.ir.lir.nodes import (
    LIRIf as LIRIf,
)
from loopty.ir.lir.nodes import (
    LIRKernel as LIRKernel,
)
from loopty.ir.lir.nodes import (
    LIRKernelCall as LIRKernelCall,
)
from loopty.ir.lir.nodes import (
    LIRLet as LIRLet,
)
from loopty.ir.lir.nodes import (
    LIRLoad as LIRLoad,
)
from loopty.ir.lir.nodes import (
    LIRParam as LIRParam,
)
from loopty.ir.lir.nodes import (
    LIRReturn as LIRReturn,
)
from loopty.ir.lir.nodes import (
    LIRSelect as LIRSelect,
)
from loopty.ir.lir.nodes import (
    LIRStmt as LIRStmt,
)
from loopty.ir.lir.nodes import (
    LIRStore as LIRStore,
)
from loopty.ir.lir.nodes import (
    LIRUnary as LIRUnary,
)
from loopty.ir.lir.nodes import (
    LIRVar as LIRVar,
)
from loopty.ir.lir.nodes import (
    LIRWhile as LIRWhile,
)
from loopty.ir.lir.nodes import (
    _coerce_index_expr as _coerce_index_expr,
)
from loopty.ir.lir.nodes import (
    _contains_loop_or_sync as _contains_loop_or_sync,
)
from loopty.ir.lir.passes import (
    _affine_linear_form as _affine_linear_form,
)
from loopty.ir.lir.passes import (
    _all_inner_loops_small_tile as _all_inner_loops_small_tile,
)
from loopty.ir.lir.passes import (
    _const_i64 as _const_i64,
)
from loopty.ir.lir.passes import (
    _count_stmts as _count_stmts,
)
from loopty.ir.lir.passes import (
    _expr_loads as _expr_loads,
)
from loopty.ir.lir.passes import (
    _expr_vars as _expr_vars,
)
from loopty.ir.lir.passes import (
    _indices_injective_2d as _indices_injective_2d,
)
from loopty.ir.lir.passes import (
    _promote_register_accumulators as _promote_register_accumulators,
)
from loopty.ir.lir.passes import (
    _simplify_affine_diff as _simplify_affine_diff,
)
from loopty.ir.lir.passes import (
    _simplify_arith as _simplify_arith,
)
from loopty.ir.lir.passes import (
    _specialize_full_tiles as _specialize_full_tiles,
)
from loopty.ir.lir.passes import (
    _split_min_const_bound as _split_min_const_bound,
)
from loopty.ir.lir.passes import (
    _subst_expr as _subst_expr,
)
from loopty.ir.lir.passes import (
    optimize_lir as optimize_lir,
)
from loopty.ir.lir.types import (
    _ARITH_BINARY_OPS as _ARITH_BINARY_OPS,
)
from loopty.ir.lir.types import (
    _BITWISE_BINARY_OPS as _BITWISE_BINARY_OPS,
)
from loopty.ir.lir.types import (
    _CMP_BINARY_OPS as _CMP_BINARY_OPS,
)
from loopty.ir.lir.types import (
    _COMPLEX_ARITH_BINARY_OPS as _COMPLEX_ARITH_BINARY_OPS,
)
from loopty.ir.lir.types import (
    _COMPLEX_CMP_BINARY_OPS as _COMPLEX_CMP_BINARY_OPS,
)
from loopty.ir.lir.types import (
    _COMPLEX_SCALARS as _COMPLEX_SCALARS,
)
from loopty.ir.lir.types import (
    _FLOAT_SCALARS as _FLOAT_SCALARS,
)
from loopty.ir.lir.types import (
    _IDENT_RE as _IDENT_RE,
)
from loopty.ir.lir.types import (
    _INT_SCALARS as _INT_SCALARS,
)
from loopty.ir.lir.types import (
    _LOGIC_BINARY_OPS as _LOGIC_BINARY_OPS,
)
from loopty.ir.lir.types import (
    _REGION_NAME_RE as _REGION_NAME_RE,
)
from loopty.ir.lir.types import (
    _SCALAR_ALIASES as _SCALAR_ALIASES,
)
from loopty.ir.lir.types import (
    _SCALAR_BYTES as _SCALAR_BYTES,
)
from loopty.ir.lir.types import (
    _SCALAR_TO_C as _SCALAR_TO_C,
)
from loopty.ir.lir.types import (
    _SIGNED_INT_SCALARS as _SIGNED_INT_SCALARS,
)
from loopty.ir.lir.types import (
    _VALID_ATOMIC_OPS as _VALID_ATOMIC_OPS,
)
from loopty.ir.lir.types import (
    _VALID_BINARY_OPS as _VALID_BINARY_OPS,
)
from loopty.ir.lir.types import (
    _VALID_SCALARS as _VALID_SCALARS,
)
from loopty.ir.lir.types import (
    _VALID_STORE_OPS as _VALID_STORE_OPS,
)
from loopty.ir.lir.types import (
    _VALID_UNARY_OPS as _VALID_UNARY_OPS,
)
from loopty.ir.lir.types import (
    BOOL as BOOL,
)
from loopty.ir.lir.types import (
    C64 as C64,
)
from loopty.ir.lir.types import (
    C128 as C128,
)
from loopty.ir.lir.types import (
    COMPLEX64 as COMPLEX64,
)
from loopty.ir.lir.types import (
    COMPLEX128 as COMPLEX128,
)
from loopty.ir.lir.types import (
    F32 as F32,
)
from loopty.ir.lir.types import (
    F64 as F64,
)
from loopty.ir.lir.types import (
    I8 as I8,
)
from loopty.ir.lir.types import (
    I16 as I16,
)
from loopty.ir.lir.types import (
    I32 as I32,
)
from loopty.ir.lir.types import (
    I64 as I64,
)
from loopty.ir.lir.types import (
    U8 as U8,
)
from loopty.ir.lir.types import (
    U16 as U16,
)
from loopty.ir.lir.types import (
    U32 as U32,
)
from loopty.ir.lir.types import (
    U64 as U64,
)
from loopty.ir.lir.types import (
    AddressSpace as AddressSpace,
)
from loopty.ir.lir.types import (
    LIRType as LIRType,
)
from loopty.ir.lir.types import (
    _coerce_lir_type as _coerce_lir_type,
)
from loopty.ir.lir.verify import (
    _BufferInfo as _BufferInfo,
)
from loopty.ir.lir.verify import (
    verify_lir as verify_lir,
)

__all__ = [
    "BOOL",
    "C64",
    "C128",
    "COMPLEX64",
    "COMPLEX128",
    "F32",
    "F64",
    "I8",
    "I16",
    "I32",
    "I64",
    "U8",
    "U16",
    "U32",
    "U64",
    "AddressSpace",
    "LIRAffineRegion",
    "LIRAlloc",
    "LIRArg",
    "LIRAtomic",
    "LIRBarrier",
    "LIRBinary",
    "LIRBreak",
    "LIRBufferSlice",
    "LIRCall",
    "LIRCallStmt",
    "LIRCast",
    "LIRConst",
    "LIRContinue",
    "LIRExpr",
    "LIRFor",
    "LIRForeignCall",
    "LIRIf",
    "LIRKernel",
    "LIRKernelCall",
    "LIRLet",
    "LIRLoad",
    "LIRParam",
    "LIRReturn",
    "LIRSelect",
    "LIRStmt",
    "LIRStore",
    "LIRType",
    "LIRUnary",
    "LIRVar",
    "LIRWhile",
    "arena_expr_to_lir",
    "emit_c",
    "is_affine_expr",
    "is_affine_region",
    "lower_term_to_lir",
    "lower_transformed_term_to_lir",
    "optimize_lir",
    "verify_lir",
]
