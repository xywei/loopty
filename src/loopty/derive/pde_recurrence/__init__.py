"""Domain-agnostic symbolic PDE-to-Taylor-recurrence and 6-cone dispersion engine.

This module derives exact, minimal PDE-conforming Taylor derivative recurrences
and symbolic 6-cone (4-cone in 2D) decaying-exponential dispersion relations
directly from constant-coefficient linear PDEs :math:`P(\\nabla) u = 0`:

1. **Symbolic PDE Operator & Basis Compression** (:class:`PDEOperator`,
   :func:`pde_compress_basis`, :func:`lift_differential_operator`):
   Eliminates the highest normal derivative :math:`\\partial_z^m` (or
   :math:`\\partial_y^m` in 2D) to compress the full :math:`\\binom{p+d}{d}`
   Taylor basis to the minimal PDE-conforming basis:

   - :math:`(p + 1)^2` for 2nd-order 3D PDEs (Laplace, Yukawa, Helmholtz),
   - :math:`\\binom{p+3}{3} - \\binom{p-1}{3}` (:math:`2p^2 + 2` for
     :math:`p \\ge 1`) for 4th-order 3D PDEs (Biharmonic, Stokes, Kelvin),
   - :math:`2p + 1` for 2nd-order 2D PDEs.

   Also lifts arbitrary scalar or tensor differential operators
   :math:`D(\\nabla) G` (gradient, Hessian, Stokeslet, Stresslet, Kelvin
   elasticity, Maxwell curl) directly onto the compressed basis.

2. **Multi-Index Taylor Derivative Recurrence** (:func:`derive_pde_taylor_recurrence`):
   Derives the normalized scaled-derivative recurrence
   :math:`D_{\\alpha} = \\frac{1}{\\alpha!} \\partial^{\\alpha} G(\\mathbf{r})`
   ordered by total degree :math:`n = |\\alpha| = 0, \\dots, p` via exact
   Leibniz differentiation of radial identities (avoiding unrolled CSE blowup
   and :math:`(2n-1)!!` factorial overflow), storing only the :math:`c < m`
   PDE-conforming slices. Emits a compact, ``Real``-polymorphic Loopty
   ``@kernel`` with depth-2 sliding degree-plane state ready for
   ``Schedule.ring_buffer``, together with what SymPy, isl and a comparison at one
   point say of it (and an opt-in ``lanky.induction`` certificate, which Lean does
   not check here).

3. **Symbolic 6-Cone Decaying-Exponential Dispersion** (:func:`derive_cone_dispersion`):
   Substitutes :math:`(\\partial_x, \\partial_y, \\partial_z) \\mapsto
   (i\\xi_x, i\\xi_y, -\\lambda)` into :math:`P(\\nabla) G = \\delta` for
   constant-coefficient PDEs of order :math:`m \\le 4`, solves symbolically for
   decaying (:math:`\\operatorname{Re}(\\lambda_j) > 0`) roots, multiplicities,
   partial-fraction / Cauchy residues (including degenerate :math:`z^s e^{-\\lambda z}`
   modes and Helmholtz evanescent/propagating regime splits), and exact
   differential-operator lifting factors :math:`D(i\\xi_x, i\\xi_y, -\\lambda_j)`.
   Cleanly reports a structured fallback diagnostic for order :math:`\\ge 5`
   (Abel--Ruffini boundary) or non-constant coefficients.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import sympy as sp

from loopty.derive.pde_recurrence.basis import (
    CompressedBasis as CompressedBasis,
)
from loopty.derive.pde_recurrence.basis import (
    LiftedBasis as LiftedBasis,
)
from loopty.derive.pde_recurrence.basis import (
    _fast_clean as _fast_clean,
)
from loopty.derive.pde_recurrence.basis import (
    _reduce_unscaled_multi_index as _reduce_unscaled_multi_index,
)
from loopty.derive.pde_recurrence.basis import (
    lift_differential_operator as lift_differential_operator,
)
from loopty.derive.pde_recurrence.basis import (
    pde_compress_basis as pde_compress_basis,
)
from loopty.derive.pde_recurrence.certificates import (
    LeanInductionCertificate as LeanInductionCertificate,
)
from loopty.derive.pde_recurrence.certificates import (
    RecurrenceCertificate as RecurrenceCertificate,
)
from loopty.derive.pde_recurrence.certificates import (
    _apply_op_radial as _apply_op_radial,
)
from loopty.derive.pde_recurrence.certificates import (
    _build_lean_certificate as _build_lean_certificate,
)
from loopty.derive.pde_recurrence.certificates import (
    _diff_radial as _diff_radial,
)
from loopty.derive.pde_recurrence.certificates import (
    _pde_facts as _pde_facts,
)
from loopty.derive.pde_recurrence.certificates import (
    _to_radial_expr as _to_radial_expr,
)
from loopty.derive.pde_recurrence.certificates import (
    _verify_algebraic_identities as _verify_algebraic_identities,
)
from loopty.derive.pde_recurrence.certificates import (
    _zero_check as _zero_check,
)
from loopty.derive.pde_recurrence.classifier import (
    _build_radial_spec as _build_radial_spec,
)
from loopty.derive.pde_recurrence.classifier import (
    _classify_pde as _classify_pde,
)
from loopty.derive.pde_recurrence.classifier import (
    _normalize_poly_by_leading as _normalize_poly_by_leading,
)
from loopty.derive.pde_recurrence.classifier import (
    _RadialSpec as _RadialSpec,
)
from loopty.derive.pde_recurrence.dispersion import (
    ConeDispersionResult as ConeDispersionResult,
)
from loopty.derive.pde_recurrence.dispersion import (
    DispersionMode as DispersionMode,
)
from loopty.derive.pde_recurrence.dispersion import (
    LiftedDispersion as LiftedDispersion,
)
from loopty.derive.pde_recurrence.dispersion import (
    _is_decaying_root as _is_decaying_root,
)
from loopty.derive.pde_recurrence.dispersion import (
    _lift_single_dispersion as _lift_single_dispersion,
)
from loopty.derive.pde_recurrence.dispersion import (
    _residue_at_root as _residue_at_root,
)
from loopty.derive.pde_recurrence.dispersion import (
    derive_cone_dispersion as derive_cone_dispersion,
)
from loopty.derive.pde_recurrence.operators import (
    PDEOperator as PDEOperator,
)
from loopty.derive.pde_recurrence.operators import (
    _build_param_subs as _build_param_subs,
)
from loopty.derive.pde_recurrence.operators import (
    _default_diff_names as _default_diff_names,
)
from loopty.derive.pde_recurrence.operators import (
    _default_var_names as _default_var_names,
)
from loopty.derive.pde_recurrence.operators import (
    _enumerate_multi_indices as _enumerate_multi_indices,
)
from loopty.derive.pde_recurrence.operators import (
    _evalf_num as _evalf_num,
)
from loopty.derive.pde_recurrence.operators import (
    _multi_index_factorial as _multi_index_factorial,
)
from loopty.derive.pde_recurrence.operators import (
    _multi_indices_of_degree as _multi_indices_of_degree,
)
from loopty.derive.pde_recurrence.operators import (
    _to_sympy as _to_sympy,
)
from loopty.derive.pde_recurrence.operators import (
    _unit_diff as _unit_diff,
)
from loopty.derive.pde_recurrence.operators import (
    biharmonic_2d as biharmonic_2d,
)
from loopty.derive.pde_recurrence.operators import (
    biharmonic_3d as biharmonic_3d,
)
from loopty.derive.pde_recurrence.operators import (
    gradient_op as gradient_op,
)
from loopty.derive.pde_recurrence.operators import (
    helmholtz_2d as helmholtz_2d,
)
from loopty.derive.pde_recurrence.operators import (
    helmholtz_3d as helmholtz_3d,
)
from loopty.derive.pde_recurrence.operators import (
    hessian_op as hessian_op,
)
from loopty.derive.pde_recurrence.operators import (
    kelvin_op as kelvin_op,
)
from loopty.derive.pde_recurrence.operators import (
    laplace_2d as laplace_2d,
)
from loopty.derive.pde_recurrence.operators import (
    laplace_3d as laplace_3d,
)
from loopty.derive.pde_recurrence.operators import (
    maxwell_curl_op as maxwell_curl_op,
)
from loopty.derive.pde_recurrence.operators import (
    modified_biharmonic_3d as modified_biharmonic_3d,
)
from loopty.derive.pde_recurrence.operators import (
    screened_biharmonic_3d as screened_biharmonic_3d,
)
from loopty.derive.pde_recurrence.operators import (
    stokeslet_op as stokeslet_op,
)
from loopty.derive.pde_recurrence.operators import (
    stresslet_op as stresslet_op,
)
from loopty.derive.pde_recurrence.operators import (
    yukawa_2d as yukawa_2d,
)
from loopty.derive.pde_recurrence.operators import (
    yukawa_3d as yukawa_3d,
)
from loopty.derive.pde_recurrence.taylor import (
    _SYNTH_COUNTER as _SYNTH_COUNTER,
)
from loopty.derive.pde_recurrence.taylor import (
    TaylorRecurrenceResult as TaylorRecurrenceResult,
)
from loopty.derive.pde_recurrence.taylor import (
    _compile_loopty_kernel as _compile_loopty_kernel,
)
from loopty.derive.pde_recurrence.taylor import (
    _max_relative_error_vs_sympy as _max_relative_error_vs_sympy,
)
from loopty.derive.pde_recurrence.taylor import (
    _poly_mul_truncated as _poly_mul_truncated,
)
from loopty.derive.pde_recurrence.taylor import (
    _radial_sympy_taylor as _radial_sympy_taylor,
)
from loopty.derive.pde_recurrence.taylor import (
    derive_pde_taylor_recurrence as derive_pde_taylor_recurrence,
)

__all__ = [
    "CompressedBasis",
    "ConeDispersionResult",
    "DERIVE_METHODS",
    "DispersionMode",
    "LeanInductionCertificate",
    "LiftedBasis",
    "LiftedDispersion",
    "PDEOperator",
    "RecurrenceCertificate",
    "TaylorRecurrenceResult",
    "biharmonic_2d",
    "biharmonic_3d",
    "derive_cone_dispersion",
    "derive_pde_taylor_recurrence",
    "gradient_op",
    "helmholtz_2d",
    "helmholtz_3d",
    "hessian_op",
    "kelvin_op",
    "laplace_2d",
    "laplace_3d",
    "lift_differential_operator",
    "maxwell_curl_op",
    "modified_biharmonic_3d",
    "pde_compress_basis",
    "screened_biharmonic_3d",
    "stokeslet_op",
    "stresslet_op",
    "yukawa_2d",
    "yukawa_3d",
]


def _is_derivation_receiver(obj: Any) -> bool:
    """Detect whether ``obj`` is a ``Derivation`` receiver rather than a PDE arg."""
    return not isinstance(obj, PDEOperator | sp.Basic | Mapping | str) and (
        hasattr(obj, "record")
        or hasattr(obj, "steps")
        or hasattr(obj, "history")
        or hasattr(obj, "expr")
    )


def _record_step(receiver: Any, name: str, result: Any) -> None:
    if hasattr(receiver, "record") and callable(receiver.record):
        receiver.record(name, result)


def _derive_method_pde_compress_basis(
    first: Any, *args: Any, **kwargs: Any
) -> CompressedBasis:
    if _is_derivation_receiver(first):
        operator = args[0] if args else PDEOperator.from_expr(first.expr)
        rest = args[1:]
        res = pde_compress_basis(operator, *rest, **kwargs)
        _record_step(first, "pde_compress_basis", res)
        return res
    return pde_compress_basis(first, *args, **kwargs)


def _derive_method_lift_differential_operator(
    first: Any, *args: Any, **kwargs: Any
) -> LiftedBasis:
    if _is_derivation_receiver(first):
        res = lift_differential_operator(*args, **kwargs)
        _record_step(first, "lift_differential_operator", res)
        return res
    return lift_differential_operator(first, *args, **kwargs)


def _derive_method_pde_taylor_recurrence(
    first: Any, *args: Any, **kwargs: Any
) -> TaylorRecurrenceResult:
    if _is_derivation_receiver(first):
        operator = args[0] if args else PDEOperator.from_expr(first.expr)
        rest = args[1:]
        res = derive_pde_taylor_recurrence(operator, *rest, **kwargs)
        _record_step(first, "pde_taylor_recurrence", res)
        return res
    return derive_pde_taylor_recurrence(first, *args, **kwargs)


def _derive_method_cone_dispersion(
    first: Any, *args: Any, **kwargs: Any
) -> ConeDispersionResult:
    if _is_derivation_receiver(first):
        operator = args[0] if args else PDEOperator.from_expr(first.expr)
        rest = args[1:]
        res = derive_cone_dispersion(operator, *rest, **kwargs)
        _record_step(first, "cone_dispersion", res)
        return res
    return derive_cone_dispersion(first, *args, **kwargs)


#: Method registry wired onto ``loopty.derive.Derivation`` after Wave A merges.
DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "pde_compress_basis": _derive_method_pde_compress_basis,
    "lift_differential_operator": _derive_method_lift_differential_operator,
    "pde_taylor_recurrence": _derive_method_pde_taylor_recurrence,
    "derive_pde_taylor_recurrence": _derive_method_pde_taylor_recurrence,
    "cone_dispersion": _derive_method_cone_dispersion,
    "derive_cone_dispersion": _derive_method_cone_dispersion,
}
