# SPDX-License-Identifier: MIT
"""Structural island-shaping schedules on enclosing non-affine LIR.

Provides :class:`LIRSchedule`, an immutable, history-recording schedule over
:class:`~loopty.ir.lir.LIRKernel` programs that contain enclosing non-affine
control flow (``LIRWhile``, ragged CSR/list bounds, indirect gathers/scatters,
mixed affine/non-affine loops) and shapes them to expose and optimize
strictly quasi-affine :class:`~loopty.ir.lir.LIRAffineRegion` islands:

- **Five checked structural transforms** with explicit static effect/dependence
  analysis and loud refusal (:class:`LIRTransformError`) when unsafe:
  1. :meth:`LIRSchedule.stage_gather` — stages an indirect read ``x[idx[k]]``
     into a contiguous scratch buffer before the compute loop, creating a new
     pure :class:`~loopty.ir.lir.LIRAffineRegion`.
  2. :meth:`LIRSchedule.fission` — splits a mixed ``[affine; non-affine]`` loop
     body across ``split_at`` after checking backward/output dependences,
     isolating affine halves into named :class:`~loopty.ir.lir.LIRAffineRegion`s.
  3. :meth:`LIRSchedule.chunk_ragged` — strip-mines a ragged loop
     ``for p = start; p < end; p += 1`` into a fixed-size ``chunk_size`` inner
     affine tile plus a clean ragged epilogue.
  4. :meth:`LIRSchedule.hoist_invariant` — hoists pure loop-invariant
     :class:`~loopty.ir.lir.LIRLet` bindings out of ``LIRFor`` or ``LIRWhile``
     loops with zero-mutation and safe-execution guards.
  5. :meth:`LIRSchedule.parallelize_disjoint` — marks an outer non-affine loop
     ``parallel=True`` only when justified by an automatic structural
     disjointness proof (``"structural-checked"``), an explicit
     :class:`DisjointWriteContract` (``"Lanky-contract"`` / ``"ISL-decided"`` /
     ``"Lean-proved"``), or an explicit waiver (``"waived"``).
- **Bidirectional ``LIRAffineRegion <-> Schedule`` bridge**:
  :func:`lift_region_to_schedule`, :meth:`LIRSchedule.on_region`, and
  :meth:`LIRSchedule.specialize_region_with_loopy`.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module (eager or lazy); works
  with ``sys.modules["loopy"] = None`` on all pure-LIR paths.
- **Explicit evidence labels**: never uses vague blanket claims; every record
  carries an explicit label from ``"structural-checked"``, ``"Lanky-contract"``,
  ``"ISL-decided"``, ``"Lean-proved"``, ``"readback-checked"``,
  ``"numerically tested"``, or ``"waived"``.
"""

from __future__ import annotations

from .analysis import (
    _affine_coeff_in_var,
    _analyze_effects,
    _collect_all_names,
    _collect_expr_info,
    _collect_scope_at_path,
    _expr_contains_load_or_div,
    _expr_linear_form,
    _expr_vars_and_bufs,
    _find_loops,
    _fresh_name,
    _normalize_zero_offset,
    _replace_slice_at_path,
    _resolve_single_loop,
    _rewrite_addr_spaces_expr,
    _rewrite_addr_spaces_stmts,
    _subst_expr,
    _subst_stmts,
)
from .lift import (
    _extract_reduction_loop_chain,
    _lift_lir_kernel_to_term,
    _lir_affine_to_isl_str,
    _lir_cond_to_isl_str,
    _lir_expr_to_pymbolic,
    _lir_type_to_lanky_sort,
    _make_lifted_schedule,
    lift_region_to_schedule,
)
from .regions import (
    _build_region_wrapper,
    _can_lift_region_stmts,
    _collect_nested_labels,
    _discover_regions,
    _enclosing_region_at_path,
    _infer_bare_region_scope,
    _stmts_contain_explicit_region,
    _stmts_contain_for,
    _synthesize_standalone_kernel_from_region,
)
from .schedule import LIRSchedule
from .types import (
    _LIR_SCALAR_TO_CTYPES,
    _LIR_SCALAR_TO_NUMPY_NAME,
    _VALID_LIR_REGION_NAME_RE,
    EVIDENCE_LABELS,
    CompiledLIRKernel,
    DisjointWriteContract,
    LIRAffineRegionInfo,
    LIRLiftError,
    LIRTransformError,
    LIRTransformRecord,
    _BlockEffects,
    _BufSpec,
    _infer_witness_evidence,
)

__all__ = [
    "EVIDENCE_LABELS",
    "CompiledLIRKernel",
    "DisjointWriteContract",
    "LIRAffineRegionInfo",
    "LIRLiftError",
    "LIRSchedule",
    "LIRTransformError",
    "LIRTransformRecord",
    "lift_region_to_schedule",
]

# Preserve private top-level helpers on the package namespace for internal callers.
_INTERNAL_EXPORTS = (
    _BlockEffects,
    _BufSpec,
    _LIR_SCALAR_TO_CTYPES,
    _LIR_SCALAR_TO_NUMPY_NAME,
    _VALID_LIR_REGION_NAME_RE,
    _affine_coeff_in_var,
    _analyze_effects,
    _build_region_wrapper,
    _can_lift_region_stmts,
    _collect_all_names,
    _collect_expr_info,
    _collect_nested_labels,
    _collect_scope_at_path,
    _discover_regions,
    _enclosing_region_at_path,
    _expr_contains_load_or_div,
    _expr_linear_form,
    _expr_vars_and_bufs,
    _extract_reduction_loop_chain,
    _find_loops,
    _fresh_name,
    _infer_bare_region_scope,
    _infer_witness_evidence,
    _lift_lir_kernel_to_term,
    _lir_affine_to_isl_str,
    _lir_cond_to_isl_str,
    _lir_expr_to_pymbolic,
    _lir_type_to_lanky_sort,
    _make_lifted_schedule,
    _normalize_zero_offset,
    _replace_slice_at_path,
    _resolve_single_loop,
    _rewrite_addr_spaces_expr,
    _rewrite_addr_spaces_stmts,
    _stmts_contain_explicit_region,
    _stmts_contain_for,
    _subst_expr,
    _subst_stmts,
    _synthesize_standalone_kernel_from_region,
)
