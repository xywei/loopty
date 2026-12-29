# SPDX-License-Identifier: MIT
"""``LIRTarget(lp.TargetBase)`` + ``LIRASTBuilder``: direct ``loopy -> LIR`` lowering.

Public exports for Loopty's ``v0.19.0`` polyhedral-to-LIR backend:
- :class:`LIRTarget` and :class:`LIRASTBuilder`
- :func:`lower_loopy_to_lir`, :func:`lower_loopy_to_lir_unit`, and
  :class:`LIRLoweredUnit`
- Custom ``pytools.tag.Tag`` subclasses preserved through ``loopy`` scheduling
  (:class:`LooptySimdTag`, :class:`LooptyOmpTag`, :class:`LooptyUnrollTag`,
  :class:`LooptyPrefetchTag`, :class:`LooptyNoAliasTag`, :class:`LooptyIntrinsicTag`)
- Mangled hardware intrinsic registration (:class:`IntrinsicSpec`,
  :func:`register_loopty_intrinsics`, :data:`BUILTIN_INTRINSICS`)
- Bidirectional arbitrary-depth ``loopy <-> LIR`` composition
  (:class:`LIRCalleeCallable`, :func:`register_lir_callee`,
  :func:`compose_lir_dag`, :func:`lower_affine_regions_via_loopy`)
"""

from __future__ import annotations

from loopty.backends.lir_target.ast_builder import LIRASTBuilder
from loopty.backends.lir_target.compose import (
    LIRCalleeCallable,
    LIRLoweredUnit,
    compose_lir_dag,
    lower_affine_regions_via_loopy,
    lower_loopy_to_lir,
    lower_loopy_to_lir_unit,
    register_lir_callee,
)
from loopty.backends.lir_target.inner_contracts import (
    EVIDENCE_PROVED_FROM_CALLER,
    EVIDENCE_RUNTIME_CHECK_EMITTED,
    CalleeContractSpec,
    ComposedStageUnit,
    InnerContractObligation,
    InnerContractReport,
    compose_stage_with_contracts,
    verify_and_instrument_inner_calls,
)
from loopty.backends.lir_target.tags import (
    BUILTIN_INTRINSICS,
    IntrinsicSpec,
    LooptyIntrinsicCallable,
    LooptyIntrinsicTag,
    LooptyNoAliasTag,
    LooptyOmpSimdTag,
    LooptyOmpTag,
    LooptyPrefetchTag,
    LooptySimdTag,
    LooptyUnrollTag,
    make_mangle_info,
    register_loopty_intrinsics,
)
from loopty.backends.lir_target.target import LIRTarget

__all__ = [
    "BUILTIN_INTRINSICS",
    "EVIDENCE_PROVED_FROM_CALLER",
    "EVIDENCE_RUNTIME_CHECK_EMITTED",
    "CalleeContractSpec",
    "ComposedStageUnit",
    "InnerContractObligation",
    "InnerContractReport",
    "IntrinsicSpec",
    "LIRASTBuilder",
    "LIRCalleeCallable",
    "LIRLoweredUnit",
    "LIRTarget",
    "LooptyIntrinsicCallable",
    "LooptyIntrinsicTag",
    "LooptyNoAliasTag",
    "LooptyOmpSimdTag",
    "LooptyOmpTag",
    "LooptyPrefetchTag",
    "LooptySimdTag",
    "LooptyUnrollTag",
    "compose_lir_dag",
    "compose_stage_with_contracts",
    "lower_affine_regions_via_loopy",
    "lower_loopy_to_lir",
    "lower_loopy_to_lir_unit",
    "make_mangle_info",
    "register_lir_callee",
    "register_loopty_intrinsics",
    "verify_and_instrument_inner_calls",
]
