"""Tier 2 floating-point accuracy rescues and Error-Free Transformations.

Provides composable Error-Free Transformations (EFTs) and kernel
derivation passes that rescue catastrophic cancellation, accumulation drift,
range-reduction error, and mixed-precision emulation:

- EFT primitives: :func:`two_sum`, :func:`fast_two_sum`, :func:`two_prod`,
  plus double-double building blocks :func:`dd_add`, :func:`dd_mul`.
- Compensated reductions: :func:`compensated_sum` (Kahan, Neumaier, Klein),
  :func:`compensated_dot` (Ogita-Rump-Oishi ``Dot2``).
- Cancellation rescues: :func:`kahan_diff_of_products`,
  :func:`cancellation_rescue` (``expm1``, ``log1p``, ``hypot``, ``half_angle``,
  ``rationalize``, ``log_add_exp``, ``softplus``, ``citardauq``).
- Range reduction & emulated extended precision: :func:`cody_waite`,
  :func:`double_double`, :func:`ozaki_slice`.

Every transform returns a :class:`DerivedResult` (unpackable as
``(derived_kernel, evidence)``), runs full ISL verification (``0 REFUTED``),
and attaches structured Higham error-bound metadata in
:class:`TransformEvidence`.
"""

from __future__ import annotations

from collections.abc import Callable

from ..piecewise_accuracy import (
    AccuracyVerificationReport,
    LoweredPiecewiseLIR,
    PiecewiseAccuracyError,
    PiecewiseBranchEvidence,
    PiecewiseEvidence,
    SynthesizedLIRKernel,
    has_lanky_piecewise,
    lower_piecewise_safe_to_lir,
    synthesize_safe_lir_kernel,
)
from .cancellation import (
    _match_diff_of_products as _match_diff_of_products,
)
from .cancellation import (
    cancellation_rescue,
    kahan_diff_of_products,
)
from .cody_waite import (
    cody_waite,
    double_double,
)
from .eft import (
    compensated_dot,
    compensated_sum,
    dd_add,
    dd_mul,
    fast_two_sum,
    two_prod,
    two_sum,
)
from .equilibration import (
    EquilibratedOperator,
    EquilibratedOperatorPair,
    equilibrate,
    equilibrate_operator,
    equilibrate_operator_pair,
)
from .equilibration import (
    _refuse_reads_left as _refuse_reads_left,
)
from .equilibration import (
    _unwrap_matrix_2d as _unwrap_matrix_2d,
)
from .ozaki import (
    ozaki_slice,
)
from .types import (
    _ENTRIES_ONLY as _ENTRIES_ONLY,
)
from .types import (
    DerivationError,
    DerivedKernel,
    DerivedResult,
    TransformEvidence,
    copysign,
    fma,
)
from .types import (
    _all_term_names as _all_term_names,
)
from .types import (
    _cells_fact as _cells_fact,
)
from .types import (
    _domain_iname_extent as _domain_iname_extent,
)
from .types import (
    _dtype_info as _dtype_info,
)
from .types import (
    _exact_fma_scalar as _exact_fma_scalar,
)
from .types import (
    _find_reduction_in_expr as _find_reduction_in_expr,
)
from .types import (
    _fresh_name as _fresh_name,
)
from .types import (
    _is_call as _is_call,
)
from .types import (
    _is_const_number as _is_const_number,
)
from .types import (
    _make_abs as _make_abs,
)
from .types import (
    _make_add as _make_add,
)
from .types import (
    _make_call as _make_call,
)
from .types import (
    _make_mul as _make_mul,
)
from .types import (
    _make_neg as _make_neg,
)
from .types import (
    _make_sub as _make_sub,
)
from .types import (
    _make_sub_expr as _make_sub_expr,
)
from .types import (
    _make_where as _make_where,
)
from .types import (
    _matches_target as _matches_target,
)
from .types import (
    _outer_temp_spec as _outer_temp_spec,
)
from .types import (
    _rebuild_children as _rebuild_children,
)
from .types import (
    _rebuild_term as _rebuild_term,
)
from .types import (
    _resolve_lanky_known_refs as _resolve_lanky_known_refs,
)
from .types import (
    _resolve_target_name as _resolve_target_name,
)
from .types import (
    _resolve_term as _resolve_term,
)
from .types import (
    _split_dot_factors as _split_dot_factors,
)
from .types import (
    _split_signed_sum_terms as _split_signed_sum_terms,
)
from .types import (
    _typed_const as _typed_const,
)
from .types import (
    _values_fact as _values_fact,
)
from .types import (
    _verify_and_wrap as _verify_and_wrap,
)
from .types import (
    _walk_bottom_up as _walk_bottom_up,
)

__all__ = [
    "AccuracyVerificationReport",
    "DERIVE_METHODS",
    "DerivationError",
    "DerivedKernel",
    "DerivedResult",
    "EquilibratedOperator",
    "EquilibratedOperatorPair",
    "LoweredPiecewiseLIR",
    "PiecewiseAccuracyError",
    "PiecewiseBranchEvidence",
    "PiecewiseEvidence",
    "SynthesizedLIRKernel",
    "TransformEvidence",
    "cancellation_rescue",
    "cody_waite",
    "compensated_dot",
    "compensated_sum",
    "copysign",
    "dd_add",
    "dd_mul",
    "double_double",
    "equilibrate",
    "equilibrate_operator",
    "equilibrate_operator_pair",
    "fast_two_sum",
    "fma",
    "has_lanky_piecewise",
    "kahan_diff_of_products",
    "lower_piecewise_safe_to_lir",
    "ozaki_slice",
    "synthesize_safe_lir_kernel",
    "two_prod",
    "two_sum",
]

# ---------------------------------------------------------------------------
# Registry for zero-conflict Derivation wiring
# ---------------------------------------------------------------------------

DERIVE_METHODS: dict[str, Callable[..., DerivedResult]] = {
    "compensated_sum": compensated_sum,
    "compensated_dot": compensated_dot,
    "kahan_diff_of_products": kahan_diff_of_products,
    "cancellation_rescue": cancellation_rescue,
    "cody_waite": cody_waite,
    "double_double": double_double,
    "equilibrate": equilibrate,
    "ozaki_slice": ozaki_slice,
}
