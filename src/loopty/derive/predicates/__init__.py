"""Wave E mathematical & numerical derivations for ``loopty.derive``.

High-impact accuracy rescues, algebraic sum/kernel compactions, stable
interpolation, conditioned least squares, Gaussian quadrature, singularity
subtraction, and branchless table lookup — synthesized from the NIST DLMF
(Ch. 1–36) and *Numerical Recipes* 3rd Ed. (Ch. 1–22) survey.

Every transform exposes:
- A standalone functional API returning :class:`DerivedKernel` (containing the
  compilable Loopty kernel and structured :class:`TransformEvidence` with
  ``name``, ``tier``, ``verified``, ``max_error_bound``, and ``ledger_facts``).
- Registration in :data:`DERIVE_METHODS` so ``loopty.derive.Derivation`` binds
  every method automatically once Wave A merges.
"""

from __future__ import annotations

import dataclasses as dataclasses
import math as math
from collections.abc import Callable
from collections.abc import Iterable as Iterable
from collections.abc import Mapping as Mapping
from collections.abc import Sequence as Sequence
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from enum import StrEnum as StrEnum
from fractions import Fraction as Fraction
from typing import Any as Any

import numpy as np  # noqa: F401
from lanky.induction import Case as Case
from lanky.induction import Lemma as Lemma
from lanky.induction import Use as Use
from lanky.ledger import Fact as Fact
from lanky.ledger import Status as Status
from lanky.ledger import fact_id as fact_id
from lanky.prelude import Int as Int
from lanky.prelude import Nat as Nat
from lanky.prelude import Real as Real
from lanky.terms import Add as Add
from lanky.terms import Call as Call
from lanky.terms import Comparison as Comparison
from lanky.terms import Product as Product
from lanky.terms import Var as Var

from loopty import Arr as Arr
from loopty import Fin as Fin
from loopty import Kernel as Kernel
from loopty import Schedule as Schedule
from loopty import kernel as kernel
from loopty import reduce_max as reduce_max
from loopty import reduce_sum as reduce_sum
from loopty.derive._core import DerivationRefusal as DerivationRefusal
from loopty.derive._evidence import Checked as Checked
from loopty.ir.expr import (
    ADD_TYPES as ADD_TYPES,
)
from loopty.ir.expr import (
    EXPR_NODE_TYPES as EXPR_NODE_TYPES,
)
from loopty.ir.expr import (
    IF_TYPES as IF_TYPES,
)
from loopty.ir.expr import (
    PRODUCT_TYPES as PRODUCT_TYPES,
)
from loopty.ir.expr import (
    QUOTIENT_TYPES as QUOTIENT_TYPES,
)
from loopty.ir.expr import (
    SUBSCRIPT_TYPES as SUBSCRIPT_TYPES,
)
from loopty.ir.expr import (
    VAR_TYPES as VAR_TYPES,
)
from loopty.ir.term import Access as Access
from loopty.ir.term import ArrType as ArrType
from loopty.ir.term import Difference as Difference
from loopty.ir.term import Reduction as Reduction
from loopty.ir.term import Stmt as Stmt
from loopty.ir.term import placed as placed
from loopty.math import fmax as fmax
from loopty.math import log as log
from loopty.math import sqrt as sqrt
from loopty.math import where as where
from loopty.schedule.batch_lift import TermKernel as TermKernel
from loopty.schedule.rewrites import Refuted as Refuted
from loopty.schedule.rewrites import derived as derived
from loopty.schedule.rewrites import evidence_of as evidence_of
from loopty.schedule.rewrites import kernel_of as kernel_of
from loopty.verify.decided import DecidedFact as DecidedFact
from loopty.verify.decided import known_facts as known_facts
from loopty.verify.typing import decided_facts as decided_facts
from loopty.verify.typing import refuted_text as refuted_text

from .core import (
    DerivedKernel,
    SoundnessTier,
    TransformEvidence,
)
from .core import (
    _BoundCompiled as _BoundCompiled,
)
from .core import (
    _isl_facts_checked as _isl_facts_checked,
)
from .core import (
    _make_fact as _make_fact,
)
from .core import (
    _unwrap_kernel as _unwrap_kernel,
)
from .eft import (
    _CCWERRBOUND_A as _CCWERRBOUND_A,
)
from .eft import (
    _EPS64 as _EPS64,
)
from .eft import (
    _ICC_SGN as _ICC_SGN,
)
from .eft import (
    _ICC_SUB_IDX as _ICC_SUB_IDX,
)
from .eft import (
    _ICC_VTX_IDX as _ICC_VTX_IDX,
)
from .eft import (
    _ICCERRBOUND_A as _ICCERRBOUND_A,
)
from .eft import (
    _ISP_CF_PAIR as _ISP_CF_PAIR,
)
from .eft import (
    _ISP_CF_SGN as _ISP_CF_SGN,
)
from .eft import (
    _ISP_CF_ZVTX as _ISP_CF_ZVTX,
)
from .eft import (
    _ISP_PAIR_U as _ISP_PAIR_U,
)
from .eft import (
    _ISP_PAIR_V as _ISP_PAIR_V,
)
from .eft import (
    _ISPERRBOUND_A as _ISPERRBOUND_A,
)
from .eft import (
    _O3D_PAIR_U as _O3D_PAIR_U,
)
from .eft import (
    _O3D_PAIR_V as _O3D_PAIR_V,
)
from .eft import (
    _O3D_SGN as _O3D_SGN,
)
from .eft import (
    _O3D_SUB_IDX as _O3D_SUB_IDX,
)
from .eft import (
    _O3D_Z_VTX as _O3D_Z_VTX,
)
from .eft import (
    _O3DERRBOUND_A as _O3DERRBOUND_A,
)
from .eft import (
    _SPLIT64 as _SPLIT64,
)
from .eft import (
    _exact_fraction_det as _exact_fraction_det,
)
from .eft import (
    _insphere_exact_eft_scalar as _insphere_exact_eft_scalar,
)
from .eft import (
    _insphere_stage2_post_hook as _insphere_stage2_post_hook,
)
from .eft import (
    _make_insphere_tables as _make_insphere_tables,
)
from .eft import (
    _shewchuk_det2_kernel as _shewchuk_det2_kernel,
)
from .eft import (
    _shewchuk_det3_kernel as _shewchuk_det3_kernel,
)
from .eft import (
    _shewchuk_incircle_kernel as _shewchuk_incircle_kernel,
)
from .eft import (
    _shewchuk_insphere_kernel as _shewchuk_insphere_kernel,
)
from .eft import (
    _shewchuk_orient2d_kernel as _shewchuk_orient2d_kernel,
)
from .eft import (
    _shewchuk_orient3d_kernel as _shewchuk_orient3d_kernel,
)
from .eft import (
    _split as _split,
)
from .eft import (
    exact_predicate_sign,
    expansion_sign,
    expansion_sum,
    grow_expansion,
    kahan_diff_of_products,
    scale_expansion,
    shewchuk_predicate,
    two_diff,
    two_prod,
    two_sum,
)
from .eft import (
    l_abs as l_abs,
)
from .interpolation import (
    _barycentric_eval_kernel as _barycentric_eval_kernel,
)
from .interpolation import (
    _floater_hormann_weights as _floater_hormann_weights,
)
from .interpolation import (
    _golub_welsch_nodes_weights as _golub_welsch_nodes_weights,
)
from .interpolation import (
    _golub_welsch_quad_kernel as _golub_welsch_quad_kernel,
)
from .interpolation import (
    _householder_qr_lsq_kernel as _householder_qr_lsq_kernel,
)
from .interpolation import (
    _jacobi_tridiagonal as _jacobi_tridiagonal,
)
from .interpolation import (
    _tikhonov_qr_lsq_kernel as _tikhonov_qr_lsq_kernel,
)
from .interpolation import (
    barycentric_interp,
    barycentric_nodes_and_weights,
    golub_welsch,
    qr_least_squares,
)
from .orthogonal import (
    OrthogonalPolyFamily,
    christoffel_darboux,
    orthogonal_family,
)
from .orthogonal import (
    _cd_closed_form_kernel as _cd_closed_form_kernel,
)
from .orthogonal import (
    _cd_self_contained_kernel as _cd_self_contained_kernel,
)
from .orthogonal import (
    _verify_cd_induction as _verify_cd_induction,
)
from .semiring import (
    _NEG_INF_FLOOR as _NEG_INF_FLOOR,
)
from .semiring import (
    _hmm_forward_prob_kernel as _hmm_forward_prob_kernel,
)
from .semiring import (
    _lift_scalar_constant as _lift_scalar_constant,
)
from .semiring import (
    _lift_semiring_expr as _lift_semiring_expr,
)
from .semiring import (
    _log_add_expr as _log_add_expr,
)
from .semiring import (
    lanky_init_args as lanky_init_args,
)
from .semiring import (
    log_semiring,
)
from .transforms import (
    _branchless_bsearch_le_kernel as _branchless_bsearch_le_kernel,
)
from .transforms import (
    _branchless_bsearch_lt_kernel as _branchless_bsearch_lt_kernel,
)
from .transforms import (
    _singular_sub_custom_kernel as _singular_sub_custom_kernel,
)
from .transforms import (
    _singular_sub_inv_sqrt_kernel as _singular_sub_inv_sqrt_kernel,
)
from .transforms import (
    _singular_sub_log_kernel as _singular_sub_log_kernel,
)
from .transforms import (
    _singular_sub_power_kernel as _singular_sub_power_kernel,
)
from .transforms import (
    branchless_bsearch,
    singularity_subtract,
)
from .transforms import (
    l_pow as l_pow,
)

__all__ = [
    "DERIVE_METHODS",
    "DerivedKernel",
    "OrthogonalPolyFamily",
    "SoundnessTier",
    "TransformEvidence",
    "barycentric_interp",
    "barycentric_nodes_and_weights",
    "branchless_bsearch",
    "christoffel_darboux",
    "exact_predicate_sign",
    "expansion_sign",
    "expansion_sum",
    "golub_welsch",
    "grow_expansion",
    "kahan_diff_of_products",
    "log_semiring",
    "orthogonal_family",
    "qr_least_squares",
    "scale_expansion",
    "shewchuk_predicate",
    "singularity_subtract",
    "two_diff",
    "two_prod",
    "two_sum",
]

# ---------------------------------------------------------------------------
# Registry for seamless wiring onto loopty.derive.Derivation (Wave A)
# ---------------------------------------------------------------------------

DERIVE_METHODS: dict[str, Callable[..., DerivedKernel]] = {
    "shewchuk_predicate": shewchuk_predicate,
    "christoffel_darboux": christoffel_darboux,
    "log_semiring": log_semiring,
    "barycentric_interp": barycentric_interp,
    "qr_least_squares": qr_least_squares,
    "golub_welsch": golub_welsch,
    "singularity_subtract": singularity_subtract,
    "branchless_bsearch": branchless_bsearch,
}
