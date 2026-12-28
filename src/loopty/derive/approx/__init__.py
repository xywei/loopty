"""Tier 3 bounded approximations and algebraic strength reduction.

Provides polynomial/rational/iterative approximations with a mandatory ``L_inf``
error bound on a declared ``[lo, hi]`` domain, plus base-change and
strength-reduction transforms:

- :class:`Interval`, :class:`DualInterval`, :func:`certify_max_error`:
  exact 128-bit outward-rounded rational interval enclosures delegated to
  ``lanky.intervals.Interval`` with 2nd-order Taylor-Form adaptive subdivision,
  which certifies the ``L_inf`` error of an approximation in exact arithmetic
  with zero reliance on float64 libm ULPs. Certified Horner/Estrin polynomial
  rounding bounds are delegated to ``lanky.intervals.certify_polynomial_approximation``
  / ``horner_rounding_bound`` / ``estrin_rounding_bound`` when available in the
  installed ``lanky`` release (with an exact-``Fraction`` fallback on older
  ``lanky`` releases). Without an interval function, as for a Python callable,
  the error is estimated from samples instead, and the fact says ``tested``.
- :func:`newton_refine`: fast initial seed + ``k`` FMA Newton-Raphson or Halley
  refinement steps for ``rcp``, ``rsqrt``, and ``cbrt`` with an enclosed error.
- :func:`minimax_approx`: Chebyshev/Remez minimax polynomial synthesis in
  Horner or Estrin FMA form with an error ``<= tol`` (clean refusal if
  ``max_degree`` does not reach ``tol``).
- :func:`pade_approx`: rational ``P_m(x) / Q_n(x)`` approximant with a
  denominator that does not vanish (``|Q_n(x)| >= delta > 0``) and an ``L_inf``
  error ``<= tol``.
- :func:`base_change`: exact-over-R base-2 transcendental rewrites
  (``exp -> exp2``, ``pow -> exp2(b * log2(a))``, ``log -> log2 * ln(2)``).
- :func:`strength_reduce`: shortest addition-chain integer powers
  (e.g. ``x**15`` in 5 muls), constant-divisor reciprocal multiply, and
  Granlund-Montgomery / Barrett magic multiply-shift for unsigned constant
  integer division.
"""

from __future__ import annotations

from collections.abc import Callable

from loopty.derive.accuracy import (
    DerivationError,
    DerivedKernel,
    DerivedResult,
    TransformEvidence,
)
from loopty.derive.accuracy import (
    _all_term_names as _all_term_names,
)
from loopty.derive.accuracy import (
    _dtype_info as _dtype_info,
)
from loopty.derive.accuracy import (
    _fresh_name as _fresh_name,
)
from loopty.derive.accuracy import (
    _is_call as _is_call,
)
from loopty.derive.accuracy import (
    _is_const_number as _is_const_number,
)
from loopty.derive.accuracy import (
    _make_add as _make_add,
)
from loopty.derive.accuracy import (
    _make_call as _make_call,
)
from loopty.derive.accuracy import (
    _make_mul as _make_mul,
)
from loopty.derive.accuracy import (
    _make_neg as _make_neg,
)
from loopty.derive.accuracy import (
    _make_sub as _make_sub,
)
from loopty.derive.accuracy import (
    _make_sub_expr as _make_sub_expr,
)
from loopty.derive.accuracy import (
    _matches_target as _matches_target,
)
from loopty.derive.accuracy import (
    _outer_temp_spec as _outer_temp_spec,
)
from loopty.derive.accuracy import (
    _rebuild_term as _rebuild_term,
)
from loopty.derive.accuracy import (
    _resolve_lanky_known_refs as _resolve_lanky_known_refs,
)
from loopty.derive.accuracy import (
    _resolve_target_name as _resolve_target_name,
)
from loopty.derive.accuracy import (
    _resolve_term as _resolve_term,
)
from loopty.derive.accuracy import (
    _typed_const as _typed_const,
)
from loopty.derive.accuracy import (
    _verify_and_wrap as _verify_and_wrap,
)
from loopty.derive.accuracy import (
    _walk_bottom_up as _walk_bottom_up,
)

from .certification import (
    _BOUND_FROM as _BOUND_FROM,
)
from .certification import (
    _SAMPLES as _SAMPLES,
)
from .certification import (
    _bound_from as _bound_from,
)
from .certification import (
    _build_poly_expr_estrin as _build_poly_expr_estrin,
)
from .certification import (
    _build_poly_expr_horner as _build_poly_expr_horner,
)
from .certification import (
    _builtin_dual as _builtin_dual,
)
from .certification import (
    _certify_max_error_exact as _certify_max_error_exact,
)
from .certification import (
    _chebyshev_poly_fit as _chebyshev_poly_fit,
)
from .certification import (
    _drawn_inside as _drawn_inside,
)
from .certification import (
    _error_fact as _error_fact,
)
from .certification import (
    _eval_poly_dual as _eval_poly_dual,
)
from .certification import (
    _fallback_estrin_piece_bound as _fallback_estrin_piece_bound,
)
from .certification import (
    _fallback_horner_piece_bound as _fallback_horner_piece_bound,
)
from .certification import (
    _FallbackRoundingCertificate as _FallbackRoundingCertificate,
)
from .certification import (
    certify_max_error,
    certify_polynomial_rounding,
)
from .intervals import (
    _INV_SQRT_2 as _INV_SQRT_2,
)
from .intervals import (
    _INV_SQRT_PI as _INV_SQRT_PI,
)
from .intervals import (
    _IV_NEW as _IV_NEW,
)
from .intervals import (
    _LANKY_INTERVALS as _LANKY_INTERVALS,
)
from .intervals import (
    _LI_ADD_ROUND as _LI_ADD_ROUND,
)
from .intervals import (
    _LI_DIV_ROUND as _LI_DIV_ROUND,
)
from .intervals import (
    _LI_ENCLOSURE_DIV as _LI_ENCLOSURE_DIV,
)
from .intervals import (
    _LI_ENCLOSURE_MUL as _LI_ENCLOSURE_MUL,
)
from .intervals import (
    _LI_IV_CLS as _LI_IV_CLS,
)
from .intervals import (
    _LI_MUL_ROUND as _LI_MUL_ROUND,
)
from .intervals import (
    _LI_PRECISION as _LI_PRECISION,
)
from .intervals import (
    _LI_ROUND as _LI_ROUND,
)
from .intervals import (
    _LI_SQUARE_BOUNDS as _LI_SQUARE_BOUNDS,
)
from .intervals import (
    _LI_SUB_ROUND as _LI_SUB_ROUND,
)
from .intervals import (
    _LN_2 as _LN_2,
)
from .intervals import (
    _LOG2_E as _LOG2_E,
)
from .intervals import (
    ApproximationCertificationError,
    DualInterval,
    Interval,
)
from .intervals import (
    _cbrt_point as _cbrt_point,
)
from .intervals import (
    _contains_pi_multiple as _contains_pi_multiple,
)
from .intervals import (
    _cos_sin_point as _cos_sin_point,
)
from .intervals import (
    _dn as _dn,
)
from .intervals import (
    _erf_point as _erf_point,
)
from .intervals import (
    _erfcx_point as _erfcx_point,
)
from .intervals import (
    _FloatHintInterval as _FloatHintInterval,
)
from .intervals import (
    _frac_to_float_down as _frac_to_float_down,
)
from .intervals import (
    _frac_to_float_up as _frac_to_float_up,
)
from .intervals import (
    _fresh_lanky_operand as _fresh_lanky_operand,
)
from .intervals import (
    _gelu_global_min_enclosure as _gelu_global_min_enclosure,
)
from .intervals import (
    _gelu_point_iv as _gelu_point_iv,
)
from .intervals import (
    _icbrt as _icbrt,
)
from .intervals import (
    _inv_sqrt_2_iv as _inv_sqrt_2_iv,
)
from .intervals import (
    _inv_sqrt_2pi_iv as _inv_sqrt_2pi_iv,
)
from .intervals import (
    _inv_sqrt_pi_iv as _inv_sqrt_pi_iv,
)
from .intervals import (
    _iv_atan as _iv_atan,
)
from .intervals import (
    _iv_cbrt as _iv_cbrt,
)
from .intervals import (
    _iv_cos as _iv_cos,
)
from .intervals import (
    _iv_erf as _iv_erf,
)
from .intervals import (
    _iv_erfcx as _iv_erfcx,
)
from .intervals import (
    _iv_exp as _iv_exp,
)
from .intervals import (
    _iv_gelu as _iv_gelu,
)
from .intervals import (
    _iv_log as _iv_log,
)
from .intervals import (
    _iv_sigmoid as _iv_sigmoid,
)
from .intervals import (
    _iv_sin as _iv_sin,
)
from .intervals import (
    _iv_sqrt as _iv_sqrt,
)
from .intervals import (
    _iv_tanh as _iv_tanh,
)
from .intervals import (
    _lanky_interval_mod as _lanky_interval_mod,
)
from .intervals import (
    _round_fraction_out as _round_fraction_out,
)
from .intervals import (
    _scalar_erfcx as _scalar_erfcx,
)
from .intervals import (
    _scalar_gelu as _scalar_gelu,
)
from .intervals import (
    _scalar_sigmoid as _scalar_sigmoid,
)
from .intervals import (
    _sigmoid_point as _sigmoid_point,
)
from .intervals import (
    _tanh_point as _tanh_point,
)
from .intervals import (
    _to_fraction as _to_fraction,
)
from .intervals import (
    _two_over_sqrt_pi_iv as _two_over_sqrt_pi_iv,
)
from .intervals import (
    _up as _up,
)
from .newton import (
    _match_newton_op_arg as _match_newton_op_arg,
)
from .newton import newton_refine
from .polynomial import (
    _certify_denominator_nonzero as _certify_denominator_nonzero,
)
from .polynomial import (
    _estimate_custom_callable as _estimate_custom_callable,
)
from .polynomial import (
    _extract_func_arg as _extract_func_arg,
)
from .polynomial import (
    _fit_rational_sk as _fit_rational_sk,
)
from .polynomial import (
    _refuse_a_call_inside as _refuse_a_call_inside,
)
from .polynomial import (
    _resolve_approx_func as _resolve_approx_func,
)
from .polynomial import (
    minimax_approx,
    pade_approx,
)
from .strength import (
    _OPTIMAL_CHAINS as _OPTIMAL_CHAINS,
)
from .strength import (
    GranlundMontgomeryPlan as GranlundMontgomeryPlan,
)
from .strength import (
    _is_unsigned_32_expr as _is_unsigned_32_expr,
)
from .strength import (
    addition_chain,
    base_change,
    granlund_montgomery_u32,
    strength_reduce,
)

__all__ = [
    "DERIVE_METHODS",
    "ApproximationCertificationError",
    "DerivationError",
    "DerivedKernel",
    "DerivedResult",
    "DualInterval",
    "Interval",
    "TransformEvidence",
    "addition_chain",
    "base_change",
    "certify_max_error",
    "certify_polynomial_rounding",
    "granlund_montgomery_u32",
    "minimax_approx",
    "newton_refine",
    "pade_approx",
    "strength_reduce",
]

# ---------------------------------------------------------------------------
# Registry for zero-conflict Derivation wiring
# ---------------------------------------------------------------------------

DERIVE_METHODS: dict[str, Callable[..., DerivedResult]] = {
    "newton_refine": newton_refine,
    "minimax_approx": minimax_approx,
    "pade_approx": pade_approx,
    "base_change": base_change,
    "strength_reduce": strength_reduce,
}
