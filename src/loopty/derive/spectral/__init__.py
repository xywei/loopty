"""Dual-space, functional-reduction, spectral, and oscillatory derivations (Wave F).

Implements compiler-level mathematical derivations surveyed from NIST DLMF
(Ch. 1, 2, 3, 5, 10, 13, 14, 15, 18, 20, 21, 23, 24, 25, 34) and *Numerical
Recipes* (3rd Ed., Ch. 4, 12, 13):

- :func:`poisson_ewald_split`: Jacobi modular transformation ``tau -> -1/tau``
  and ``SL(2, Z)`` fundamental-domain reduction for theta series
  (``theta_3(z|tau)`` reaches FP64 in 3--4 terms everywhere) plus 1D/3D Ewald
  Gaussian lattice splitting with tail bounds.
- :func:`functional_reduce`: Declarative algebraic domain reductions:
  Kummer's first transformation ``M(a, b, z) = exp(z) M(b - a, b, -z)``,
  Pfaff/Euler/Möbius maps for ``_2F_1``, Gamma reflection & Legendre
  duplication, and ``exponential_scale_factor`` (``erfcx(x)``, ``e^{-|x|} I_0(x)``).
- :func:`dct_bluestein_reduce`: Makhoul DCT-II / DST-II via ``N``-point FFT
  permutation + post-twiddle, and Bluestein Chirp-z reducing arbitrary/prime-N
  DFT to power-of-2 FFT convolution.
- :func:`wavelet_lifting`: Sweldens in-place predict-update lifting
  factorizations for Haar, CDF 5/3 (integer-reversible), Daubechies D4
  (``db2``), and CDF 9/7, with exact forward and inverse kernels.
- :func:`euler_maclaurin`: Sum-to-integral + Bernoulli endpoint corrections
  (and alternating Boole--Euler variant) with a Peano remainder bound.
- :func:`oscillatory_quadrature`: Filon--Clenshaw--Curtis and Levin collocation
  for ``int_a^b f(x) exp(i omega g(x)) dx`` at O(1) nodes independent of
  frequency ``omega``.
- :func:`addition_theorem_factor`: 2D Graf/Bessel and 3D Legendre/spherical-
  harmonic addition-theorem separation reducing ``O(N^2) -> O(p N)`` with a
  multipole truncation bound.
- :func:`regge_racah_fold`: 72-symmetry Regge canonicalization of Wigner ``3j``
  symbols + Schulten--Gordon midpoint-matched bidirectional 3-term recurrence.

isl checks the indexing of these kernels. The identities and the error bounds are taken
from the literature: nothing here checks them, and their facts say ``assumed``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from loopty.derive.structured import (
    DerivedKernel as DerivedKernel,
)
from loopty.derive.structured import (
    TransformEvidence as TransformEvidence,
)
from loopty.derive.structured import _adapt_derivation_method

from .ewald import (
    _EULER_GAMMA as _EULER_GAMMA,
)
from .ewald import (
    _INV_SQRT_PI as _INV_SQRT_PI,
)
from .ewald import (
    _PI as _PI,
)
from .ewald import (
    _TWO_PI as _TWO_PI,
)
from .ewald import (
    HALF as HALF,
)
from .ewald import (
    NS as NS,
)
from .ewald import (
    NT as NT,
)
from .ewald import (
    ORDER as ORDER,
)
from .ewald import (
    P_DIM as P_DIM,
)
from .ewald import (
    M as M,
)
from .ewald import (
    N as N,
)
from .ewald import (
    _ewald_1d_gaussian_kernel as _ewald_1d_gaussian_kernel,
)
from .ewald import (
    _ewald_3d_coulomb_kernel as _ewald_3d_coulomb_kernel,
)
from .ewald import (
    _jacobi_theta3_modular_kernel as _jacobi_theta3_modular_kernel,
)
from .ewald import (
    poisson_ewald_split as poisson_ewald_split,
)
from .ewald import (
    sl2z_fundamental_domain as sl2z_fundamental_domain,
)
from .functional import (
    _bessel_i0e_scaled_kernel as _bessel_i0e_scaled_kernel,
)
from .functional import (
    _erfcx_scaled_kernel as _erfcx_scaled_kernel,
)
from .functional import (
    _gamma_duplication_kernel as _gamma_duplication_kernel,
)
from .functional import (
    _gamma_refl_expr as _gamma_refl_expr,
)
from .functional import (
    _gamma_reflection_kernel as _gamma_reflection_kernel,
)
from .functional import (
    _hypergeom_euler_kernel as _hypergeom_euler_kernel,
)
from .functional import (
    _hypergeom_mobius_kernel as _hypergeom_mobius_kernel,
)
from .functional import (
    _hypergeom_pfaff_kernel as _hypergeom_pfaff_kernel,
)
from .functional import (
    _kummer_first_kernel as _kummer_first_kernel,
)
from .functional import (
    _lanczos_gamma_expr as _lanczos_gamma_expr,
)
from .functional import (
    functional_reduce as functional_reduce,
)
from .multipole import (
    _graf_2d_multipole_kernel as _graf_2d_multipole_kernel,
)
from .multipole import (
    _legendre_3d_multipole_kernel as _legendre_3d_multipole_kernel,
)
from .multipole import (
    _perm_parity as _perm_parity,
)
from .multipole import (
    _schulten_gordon_wigner3j_kernel as _schulten_gordon_wigner3j_kernel,
)
from .multipole import (
    addition_theorem_factor as addition_theorem_factor,
)
from .multipole import (
    canonicalize_wigner3j as canonicalize_wigner3j,
)
from .multipole import (
    regge_racah_fold as regge_racah_fold,
)
from .quadrature import (
    _BERNOULLI_EVEN as _BERNOULLI_EVEN,
)
from .quadrature import (
    _boole_alternating_kernel as _boole_alternating_kernel,
)
from .quadrature import (
    _chebyshev_lobatto_nodes_and_diff_matrix,  # noqa: F401
)
from .quadrature import (
    _euler_maclaurin_harmonic_kernel as _euler_maclaurin_harmonic_kernel,
)
from .quadrature import (
    _euler_maclaurin_zeta_kernel as _euler_maclaurin_zeta_kernel,
)
from .quadrature import (
    _filon_clenshaw_curtis_kernel as _filon_clenshaw_curtis_kernel,
)
from .quadrature import (
    _levin_collocation_kernel as _levin_collocation_kernel,
)
from .quadrature import (
    euler_maclaurin as euler_maclaurin,
)
from .quadrature import (
    oscillatory_quadrature as oscillatory_quadrature,
)
from .transforms import (
    _bitrev_load_complex_kernel as _bitrev_load_complex_kernel,
)
from .transforms import (
    _bitrev_u32_expr as _bitrev_u32_expr,
)
from .transforms import (
    _bluestein_chirp_finish_kernel as _bluestein_chirp_finish_kernel,
)
from .transforms import (
    _bluestein_chirp_prep_kernel as _bluestein_chirp_prep_kernel,
)
from .transforms import (
    _cdf53_int_lift_fwd as _cdf53_int_lift_fwd,
)
from .transforms import (
    _cdf53_int_lift_inv as _cdf53_int_lift_inv,
)
from .transforms import (
    _cdf53_real_lift_fwd as _cdf53_real_lift_fwd,
)
from .transforms import (
    _cdf53_real_lift_inv as _cdf53_real_lift_inv,
)
from .transforms import (
    _cdf97_lift_fwd as _cdf97_lift_fwd,
)
from .transforms import (
    _cdf97_lift_inv as _cdf97_lift_inv,
)
from .transforms import (
    _complex_pointwise_mul_kernel as _complex_pointwise_mul_kernel,
)
from .transforms import (
    _db2_lift_fwd as _db2_lift_fwd,
)
from .transforms import (
    _db2_lift_inv as _db2_lift_inv,
)
from .transforms import (
    _haar_lift_fwd as _haar_lift_fwd,
)
from .transforms import (
    _haar_lift_inv as _haar_lift_inv,
)
from .transforms import (
    _make_bluestein_runner as _make_bluestein_runner,
)
from .transforms import (
    _makhoul_dct2_kernel as _makhoul_dct2_kernel,
)
from .transforms import (
    _makhoul_dst2_kernel as _makhoul_dst2_kernel,
)
from .transforms import (
    _radix2_fft_kernel as _radix2_fft_kernel,
)
from .transforms import (
    _radix2_stage_kernel as _radix2_stage_kernel,
)
from .transforms import (
    dct_bluestein_reduce as dct_bluestein_reduce,
)
from .transforms import (
    wavelet_lifting as wavelet_lifting,
)

# Registry for wiring onto loopty.derive.Derivation
# =========================================================================

DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "poisson_ewald_split": _adapt_derivation_method(poisson_ewald_split),
    "functional_reduce": _adapt_derivation_method(functional_reduce),
    "dct_bluestein_reduce": _adapt_derivation_method(dct_bluestein_reduce),
    "wavelet_lifting": _adapt_derivation_method(wavelet_lifting),
    "euler_maclaurin": _adapt_derivation_method(euler_maclaurin),
    "oscillatory_quadrature": _adapt_derivation_method(oscillatory_quadrature),
    "addition_theorem_factor": _adapt_derivation_method(addition_theorem_factor),
    "regge_racah_fold": _adapt_derivation_method(regge_racah_fold),
}

__all__ = [
    "DERIVE_METHODS",
    "DerivedKernel",
    "TransformEvidence",
    "addition_theorem_factor",
    "canonicalize_wigner3j",
    "dct_bluestein_reduce",
    "euler_maclaurin",
    "functional_reduce",
    "oscillatory_quadrature",
    "poisson_ewald_split",
    "regge_racah_fold",
    "sl2z_fundamental_domain",
    "wavelet_lifting",
]
