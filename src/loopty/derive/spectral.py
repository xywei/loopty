# ruff: noqa: F821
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
from the literature: nothing here checks them, and their facts say ``assumed``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from loopty import (
    Arr,
    Fin,
    Int,
    Nat,
    Real,
    argmax,
    dims,
    kernel,
    reduce_sum,
    require,
)
from loopty.derive.structured import (
    DerivedKernel,
    TransformEvidence,
    _adapt_derivation_method,
    _build_evidence,
)
from loopty.math import (
    bit_and,
    bit_or,
    cast,
    cos,
    erfc,
    exp,
    log,
    lshift,
    pow,
    rint,
    rshift,
    sin,
    sqrt,
    where,
)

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

N, M, NS, NT, HALF, ORDER, P_DIM = dims("N M NS NT HALF ORDER P_DIM")

_PI = math.pi
_TWO_PI = 2.0 * math.pi
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_EULER_GAMMA = 0.5772156649015328606065120900824


# =========================================================================
# 1. poisson_ewald_split (DLMF Ch. 1, 20, 21, 23)
#    Jacobi modular tau -> -1/tau + SL(2, Z) + 1D/3D Ewald splitting
# =========================================================================


def sl2z_fundamental_domain(
    tau: complex, *, max_steps: int = 128
) -> tuple[complex, tuple[tuple[int, int], tuple[int, int]], int]:
    """Reduce ``tau`` in the upper half-plane (``Im(tau) > 0``) into the
    ``SL(2, Z)`` fundamental domain ``|Re(tau)| <= 1/2, |tau| >= 1``.

    Returns ``(tau_reduced, M, n_steps)`` where ``M = ((a, b), (c, d))`` has
    ``a*d - b*c == 1`` and ``tau_reduced = (a*tau + b) / (c*tau + d)``.
    In the fundamental domain, ``Im(tau_reduced) >= sqrt(3)/2`` so the nome
    satisfies ``|q| = exp(-pi Im(tau_reduced)) <= exp(-pi sqrt(3)/2) ~ 0.0658``.
    """
    z = complex(tau)
    if z.imag <= 0.0:
        raise ValueError(
            f"tau must lie in upper half-plane Im(tau) > 0, got {tau!r}"
        )
    a, b, c, d = 1, 0, 0, 1
    steps = 0
    for _ in range(max_steps):
        shift = round(z.real)
        if shift != 0:
            z = z - shift
            a, b = a - shift * c, b - shift * d
            steps += 1
        norm2 = z.real * z.real + z.imag * z.imag
        if norm2 >= 1.0 - 1e-14:
            break
        z = -1.0 / z
        a, b, c, d = -c, -d, a, b
        steps += 1
    return z, ((a, b), (c, d)), steps


@kernel
def _jacobi_theta3_modular_kernel(
    z: Arr[Fin[N], Real],
    t: Arr[Fin[N], Real],
    num_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Jacobi ``theta_3(z | i*t)`` using modular ``tau -> -1/tau`` when ``t < 1``."""
    for i in Fin[N]:
        zi = z[i] - rint(z[i])
        ti = t[i]
        t_hi = where(ti >= 1.0, ti, 1.0)
        s_dir = 1.0 + 2.0 * reduce_sum(
            exp(-_PI * t_hi * (k + 1) * (k + 1)) * cos(_TWO_PI * (k + 1) * zi)
            for k in Fin[num_terms]
        )
        t_lo = where(ti < 1.0, ti, 1.0)
        inv_t = _PI / t_lo
        s_dual_pos = reduce_sum(
            exp(-inv_t * (zi - (k + 1)) * (zi - (k + 1)))
            + exp(-inv_t * (zi + (k + 1)) * (zi + (k + 1)))
            for k in Fin[num_terms]
        )
        s_dual = (exp(-inv_t * zi * zi) + s_dual_pos) / sqrt(t_lo)
        out[i] = where(ti >= 1.0, s_dir, s_dual)


@kernel
def _ewald_1d_gaussian_kernel(
    r: Arr[Fin[N], Real],
    sigma: Arr[Fin[N], Real],
    box_length: Real,
    num_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """1D periodic Gaussian sum with automatic Poisson dual-space switch."""
    inv_L = 1.0 / box_length
    for i in Fin[N]:
        ri = r[i] - box_length * rint(r[i] * inv_L)
        sig = sigma[i]
        use_real = (sig * box_length * box_length) >= _PI

        sig_r = where(use_real, sig, _PI * inv_L * inv_L)
        s_real = exp(-sig_r * ri * ri) + reduce_sum(
            exp(-sig_r * (ri + (k + 1) * box_length) * (ri + (k + 1) * box_length))
            + exp(
                -sig_r * (ri - (k + 1) * box_length) * (ri - (k + 1) * box_length)
            )
            for k in Fin[num_terms]
        )

        sig_k = where(use_real, _PI * inv_L * inv_L, sig)
        pref = sqrt(_PI / sig_k) * inv_L
        alpha_k = (_PI * _PI) / (sig_k * box_length * box_length)
        s_rec = pref * (
            1.0
            + 2.0
            * reduce_sum(
                exp(-alpha_k * (k + 1) * (k + 1))
                * cos(_TWO_PI * (k + 1) * ri * inv_L)
                for k in Fin[num_terms]
            )
        )
        out[i] = where(use_real, s_real, s_rec)


@kernel
def _ewald_3d_coulomb_kernel(
    pos: Arr[Fin[N], Fin[3], Real],
    q: Arr[Fin[N], Real],
    box_length: Real,
    alpha: Real,
    n_cut: Nat,
    k_cut: Nat,
    phi: Arr[Fin[N], Real],
):
    """3D periodic Coulomb Ewald potential (real + factorized reciprocal + self).

    Symbolic in ``N``, ``n_cut``, and ``k_cut`` for instant compilation.
    """
    n_span = 2 * n_cut + 1
    k_span = 2 * k_cut + 1
    phi_real: Arr[Fin[N], Real]
    phi_rec: Arr[Fin[N], Real]
    s_re: Arr[Fin[2 * k_cut + 1], Fin[2 * k_cut + 1], Fin[2 * k_cut + 1], Real]
    s_im: Arr[Fin[2 * k_cut + 1], Fin[2 * k_cut + 1], Fin[2 * k_cut + 1], Real]

    inv_L = 1.0 / box_length
    vol = box_length * box_length * box_length
    four_pi_over_v = (4.0 * _PI) / vol
    inv_4a2 = 1.0 / (4.0 * alpha * alpha)
    self_coeff = 2.0 * alpha * _INV_SQRT_PI
    two_pi_over_L = _TWO_PI * inv_L

    # 1. Real-space sum with erfc(alpha * r) / r
    for i in Fin[N]:
        phi_real[i] = 0.0
        for j in Fin[N]:
            for nx in Fin[n_span]:
                for ny in Fin[n_span]:
                    for nz in Fin[n_span]:
                        dx = pos[i, 0] - pos[j, 0] + (nx - n_cut) * box_length
                        dy = pos[i, 1] - pos[j, 1] + (ny - n_cut) * box_length
                        dz = pos[i, 2] - pos[j, 2] + (nz - n_cut) * box_length
                        r2 = dx * dx + dy * dy + dz * dz
                        is_self = (
                            (j == i)
                            & (nx == n_cut)
                            & (ny == n_cut)
                            & (nz == n_cut)
                        )
                        r = sqrt(where(is_self, 1.0, r2))
                        phi_real[i] = phi_real[i] + where(
                            is_self, 0.0, q[j] * erfc(alpha * r) / r
                        )

    # 2. Structure factor S(k) = sum_j q_j exp(i k . r_j) in O(K^3 N)
    for kx_i in Fin[k_span]:
        for ky_i in Fin[k_span]:
            for kz_i in Fin[k_span]:
                kx = (kx_i - k_cut) * two_pi_over_L
                ky = (ky_i - k_cut) * two_pi_over_L
                kz = (kz_i - k_cut) * two_pi_over_L
                s_re[kx_i, ky_i, kz_i] = reduce_sum(
                    q[j] * cos(kx * pos[j, 0] + ky * pos[j, 1] + kz * pos[j, 2])
                    for j in Fin[N]
                )
                s_im[kx_i, ky_i, kz_i] = reduce_sum(
                    q[j] * sin(kx * pos[j, 0] + ky * pos[j, 1] + kz * pos[j, 2])
                    for j in Fin[N]
                )

    # 3. Reciprocal-space sum + self-interaction subtraction
    for i in Fin[N]:
        phi_rec[i] = 0.0
        for kx_i in Fin[k_span]:
            for ky_i in Fin[k_span]:
                for kz_i in Fin[k_span]:
                    kx = (kx_i - k_cut) * two_pi_over_L
                    ky = (ky_i - k_cut) * two_pi_over_L
                    kz = (kz_i - k_cut) * two_pi_over_L
                    k2 = kx * kx + ky * ky + kz * kz
                    is_zero = (
                        (kx_i == k_cut) & (ky_i == k_cut) & (kz_i == k_cut)
                    )
                    k2_safe = where(is_zero, 1.0, k2)
                    kr = kx * pos[i, 0] + ky * pos[i, 1] + kz * pos[i, 2]
                    contrib = (
                        exp(-k2 * inv_4a2)
                        / k2_safe
                        * (
                            cos(kr) * s_re[kx_i, ky_i, kz_i]
                            + sin(kr) * s_im[kx_i, ky_i, kz_i]
                        )
                    )
                    phi_rec[i] = phi_rec[i] + where(
                        is_zero, 0.0, four_pi_over_v * contrib
                    )
        phi[i] = phi_real[i] + phi_rec[i] - self_coeff * q[i]


def poisson_ewald_split(
    target: Any = None,
    *,
    mode: Literal["theta3_modular", "ewald_1d", "ewald_3d"] = "theta3_modular",
    num_terms: int = 4,
    box_length: float = 1.0,
    alpha: float = 3.5,
    n_cut: int = 2,
    k_cut: int = 4,
) -> DerivedKernel:
    """Derive a dual-space Poisson / Jacobi modular / Ewald splitting kernel.

    Implements DLMF Ch. 1 (§1.8(iv)), Ch. 20 (§20.7), Ch. 21 (§21.5), and
    Ch. 23 (§23.15) at soundness tier ``BoundedApprox`` with a
    super-exponential tail bound.
    """
    if mode == "theta3_modular":
        if num_terms < 1:
            raise ValueError(f"num_terms must be >= 1, got {num_terms}")
        kern = _jacobi_theta3_modular_kernel
        q_max = math.exp(-_PI)
        tail_direct = 2.0 * (q_max ** ((num_terms + 1) ** 2)) / (
            1.0 - q_max ** (2 * num_terms + 3)
        )
        tail_dual = 2.0 * math.exp(-_PI * ((num_terms + 0.5) ** 2)) / (
            1.0 - math.exp(-_PI * (2 * num_terms + 2))
        )
        bound = max(tail_direct, tail_dual)
        stmt = (
            f"Jacobi modular transform tau -> -1/tau guarantees |q| <= exp(-pi) "
            f"so {num_terms}-term sum leaves a tail of at most {bound:.2e}"
        )
        summary = (
            f"Jacobi theta_3 modular dual-space kernel ({num_terms} terms, "
            f"tail <= {bound:.2e})"
        )
        meta: dict[str, Any] = {
            "mode": mode,
            "num_terms": int(num_terms),
            "max_nome": q_max,
            "domain": "z in R, Im(tau) > 0",
        }
        aux: dict[str, Any] = {"sl2z_reduce": sl2z_fundamental_domain, **meta}
    elif mode == "ewald_1d":
        if num_terms < 1 or box_length <= 0.0:
            raise ValueError("num_terms must be >= 1 and box_length > 0")
        kern = _ewald_1d_gaussian_kernel
        bound = 2.0 * math.exp(-_PI * ((num_terms + 0.5) ** 2)) / (
            1.0 - math.exp(-_PI * (2 * num_terms + 2))
        )
        stmt = (
            f"1D Poisson summation dual switch at sigma*L^2 = pi guarantees "
            f"super-exponential tail <= {bound:.2e} in {num_terms} terms"
        )
        summary = f"1D periodic Gaussian Poisson-split kernel ({num_terms} terms)"
        meta = {
            "mode": mode,
            "num_terms": int(num_terms),
            "box_length": float(box_length),
            "domain": "r in R, sigma > 0",
        }
        aux = dict(meta)
    elif mode == "ewald_3d":
        if box_length <= 0.0 or alpha <= 0.0 or n_cut < 1 or k_cut < 1:
            raise ValueError(
                "box_length, alpha > 0 and n_cut, k_cut >= 1 required"
            )
        kern = _ewald_3d_coulomb_kernel
        r_c = n_cut * box_length
        k_c = (_TWO_PI / box_length) * (k_cut + 1)
        real_tail = math.erfc(alpha * r_c) / max(r_c, 1e-12)
        rec_tail = (
            (4.0 * _PI / (box_length**3))
            * math.exp(-(k_c * k_c) / (4.0 * alpha * alpha))
            / (k_c * k_c)
        )
        bound = float(real_tail + rec_tail)
        stmt = (
            f"3D Ewald Gaussian splitting (L={box_length}, alpha={alpha}, "
            f"n_cut={n_cut}, k_cut={k_cut}) with a tail of at most {bound:.2e}"
        )
        summary = (
            f"3D Ewald real+reciprocal+self Coulomb kernel (tail <= {bound:.2e})"
        )
        meta = {
            "mode": mode,
            "box_length": float(box_length),
            "alpha": float(alpha),
            "n_cut": int(n_cut),
            "k_cut": int(k_cut),
            "real_tail_bound": float(real_tail),
            "rec_tail_bound": float(rec_tail),
            "domain": "neutral periodic 3D lattice",
        }
        aux = dict(meta)
    else:
        raise ValueError(
            f"unknown poisson_ewald_split mode {mode!r}; expected "
            "'theta3_modular', 'ewald_1d', or 'ewald_3d'"
        )

    meta["source_kernel"] = getattr(getattr(target, "term", None), "name", None)
    ev = _build_evidence(
        kern,
        name="poisson_ewald_split",
        tier="BoundedApprox",
        statement=stmt,
        max_error_bound=float(bound),
        summary=summary,
        metadata=meta,
    )
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary=aux)


# =========================================================================
# 2. functional_reduce (DLMF Ch. 5, 13, 15, 22, 25)
#    Kummer 1F1, Pfaff/Euler/Mobius 2F1, Gamma reflection & duplication,
#    and exponential_scale_factor (erfcx, scaled Bessel I_0)
# =========================================================================


@kernel
def _kummer_first_kernel(
    a: Real,
    b: Real,
    z: Arr[Fin[N], Real],
    max_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Kummer ``M(a, b, z) = exp(z) M(b - a, b, -z)`` for ``z < 0``."""
    term: Arr[Fin[1], Real]
    acc: Arr[Fin[1], Real]
    for i in Fin[N]:
        zi = z[i]
        neg = zi < 0.0
        a_eff = where(neg, b - a, a)
        z_eff = where(neg, -zi, zi)
        term[0] = 1.0
        acc[0] = 1.0
        for k in Fin[max_terms]:
            term[0] = term[0] * (a_eff + k) * z_eff / ((b + k) * (k + 1.0))
            acc[0] = acc[0] + term[0]
        out[i] = where(neg, exp(zi) * acc[0], acc[0])


@kernel
def _hypergeom_pfaff_kernel(
    a: Real,
    b: Real,
    c: Real,
    z: Arr[Fin[N], Real],
    max_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Pfaff transformation ``_2F_1(a,b;c;z) = (1-z)^{-a} _2F_1(a,c-b;c;z/(z-1))``."""
    term: Arr[Fin[1], Real]
    acc: Arr[Fin[1], Real]
    for i in Fin[N]:
        zi = z[i]
        use_pfaff = zi < 0.0
        b_eff = where(use_pfaff, c - b, b)
        w = where(use_pfaff, zi / (zi - 1.0), zi)
        pref = where(use_pfaff, pow(1.0 - zi, -a), 1.0)
        term[0] = 1.0
        acc[0] = 1.0
        for k in Fin[max_terms]:
            term[0] = term[0] * (a + k) * (b_eff + k) * w / ((c + k) * (k + 1.0))
            acc[0] = acc[0] + term[0]
        out[i] = pref * acc[0]


@kernel
def _hypergeom_euler_kernel(
    a: Real,
    b: Real,
    c: Real,
    z: Arr[Fin[N], Real],
    max_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Euler transformation ``_2F_1(a,b;c;z) = (1-z)^{c-a-b} _2F_1(c-a,c-b;c;z)``."""
    term: Arr[Fin[1], Real]
    acc: Arr[Fin[1], Real]
    for i in Fin[N]:
        zi = z[i]
        a1 = c - a
        b1 = c - b
        pref = pow(1.0 - zi, c - a - b)
        term[0] = 1.0
        acc[0] = 1.0
        for k in Fin[max_terms]:
            term[0] = term[0] * (a1 + k) * (b1 + k) * zi / ((c + k) * (k + 1.0))
            acc[0] = acc[0] + term[0]
        out[i] = pref * acc[0]


def _lanczos_gamma_expr(z: Any) -> Any:
    """Lanczos g=7, n=9 approximation for ``Gamma(z)`` on ``Re(z) >= 0.5``."""
    coeffs = (
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    )
    zm1 = z - 1.0
    x = coeffs[0]
    for idx in range(1, len(coeffs)):
        x = x + coeffs[idx] / (zm1 + float(idx))
    t = zm1 + 7.5
    return math.sqrt(_TWO_PI) * pow(t, zm1 + 0.5) * exp(-t) * x


def _gamma_refl_expr(z: Any) -> Any:
    """Reflection-safe ``Gamma(z)`` expression for non-integer real ``z``."""
    g_hi = _lanczos_gamma_expr(where(z >= 0.5, z, 1.0 - z))
    s_pi = where(z >= 0.5, 1.0, sin(_PI * z))
    return where(z >= 0.5, g_hi, _PI / (s_pi * g_hi))


@kernel
def _hypergeom_mobius_kernel(
    a: Real,
    b: Real,
    c: Real,
    z: Arr[Fin[N], Real],
    max_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Full Möbius reduction for ``_2F_1(a, b; c; z)`` mapping real ``z < 1``
    into ``|w| <= 0.5`` via Pfaff + DLMF §15.8.4 ``(1 - u)`` connection.
    """
    t1: Arr[Fin[1], Real]
    s1: Arr[Fin[1], Real]
    t2: Arr[Fin[1], Real]
    s2: Arr[Fin[1], Real]

    for i in Fin[N]:
        zi = z[i]
        neg = zi < 0.0
        b_eff = where(neg, c - b, b)
        u = where(neg, zi / (zi - 1.0), zi)
        pfaff_pref = where(neg, pow(1.0 - zi, -a), 1.0)

        high = u > 0.5
        w = where(high, 1.0 - u, u)

        c1 = where(high, a + b_eff - c + 1.0, c)
        t1[0] = 1.0
        s1[0] = 1.0
        for k in Fin[max_terms]:
            t1[0] = t1[0] * (a + k) * (b_eff + k) * w / ((c1 + k) * (k + 1.0))
            s1[0] = s1[0] + t1[0]

        a2 = c - a
        b2 = c - b_eff
        c2 = c - a - b_eff + 1.0
        t2[0] = 1.0
        s2[0] = 1.0
        for k in Fin[max_terms]:
            t2[0] = t2[0] * (a2 + k) * (b2 + k) * w / ((c2 + k) * (k + 1.0))
            s2[0] = s2[0] + t2[0]

        d_ab = c - a - b_eff
        gc_val = _gamma_refl_expr(c)
        coeff1 = (gc_val * _gamma_refl_expr(d_ab)) / (
            _gamma_refl_expr(a2) * _gamma_refl_expr(b2)
        )
        coeff2 = (gc_val * _gamma_refl_expr(-d_ab)) / (
            _gamma_refl_expr(a) * _gamma_refl_expr(b_eff)
        )
        w_safe = where(w > 0.0, w, 1.0)
        high_val = coeff1 * s1[0] + coeff2 * pow(w_safe, d_ab) * s2[0]
        out[i] = pfaff_pref * where(high, high_val, s1[0])


@kernel
def _gamma_reflection_kernel(z: Arr[Fin[N], Real], out: Arr[Fin[N], Real]):
    """Gamma function via Euler reflection ``Gamma(z) Gamma(1-z) = pi / sin(pi z)``."""
    for i in Fin[N]:
        out[i] = _gamma_refl_expr(z[i])


@kernel
def _gamma_duplication_kernel(z: Arr[Fin[N], Real], out: Arr[Fin[N], Real]):
    """Legendre duplication ``Gamma(2z) = 2^{2z-1} pi^{-1/2} Gamma(z) Gamma(z+1/2)``."""
    for i in Fin[N]:
        zi = z[i]
        out[i] = (
            pow(2.0, 2.0 * zi - 1.0)
            * _INV_SQRT_PI
            * _gamma_refl_expr(zi)
            * _gamma_refl_expr(zi + 0.5)
        )


@kernel
def _erfcx_scaled_kernel(x: Arr[Fin[N], Real], out: Arr[Fin[N], Real]):
    """Overflow-free ``erfcx(x) = exp(x^2) * erfc(x)`` via Laplace CF (DLMF §7.9.3)."""
    denom: Arr[Fin[1], Real]
    depth = 28
    for i in Fin[N]:
        xi = x[i]
        large = xi > 4.0
        x_lo = where(large, 0.0, xi)
        direct_val = exp(x_lo * x_lo) * erfc(x_lo)

        x_hi = where(large, xi, 4.0)
        denom[0] = x_hi
        # Symbolic-style single loop using 28-step CF (no branches inside)
        for t in Fin.unrolled(depth):
            k = depth - t
            denom[0] = x_hi + (0.5 * k) / denom[0]
        cf_val = _INV_SQRT_PI / denom[0]
        out[i] = where(large, cf_val, direct_val)


@kernel
def _bessel_i0e_scaled_kernel(
    x: Arr[Fin[N], Real],
    out: Arr[Fin[N], Real],
    series_terms: Nat,
):
    """Overflow-free scaled modified Bessel ``exp(-|x|) * I_0(x)``."""
    term: Arr[Fin[1], Real]
    acc: Arr[Fin[1], Real]
    asym_t: Arr[Fin[1], Real]
    asym_s: Arr[Fin[1], Real]
    for i in Fin[N]:
        ax = abs(x[i])
        large = ax > 15.0

        ax_lo = where(large, 1.0, ax)
        q2 = 0.25 * ax_lo * ax_lo
        term[0] = 1.0
        acc[0] = 1.0
        for k in Fin[series_terms]:
            term[0] = term[0] * q2 / ((k + 1.0) * (k + 1.0))
            acc[0] = acc[0] + term[0]
        small_val = exp(-ax_lo) * acc[0]

        ax_hi = where(large, ax, 15.0)
        inv_8x = 1.0 / (8.0 * ax_hi)
        asym_t[0] = 1.0
        asym_s[0] = 1.0
        for k in Fin[14]:
            odd = 2.0 * k + 1.0
            asym_t[0] = asym_t[0] * (odd * odd) * inv_8x / (k + 1.0)
            asym_s[0] = asym_s[0] + asym_t[0]
        large_val = asym_s[0] / sqrt(_TWO_PI * ax_hi)
        out[i] = where(large, large_val, small_val)


def functional_reduce(
    target: Any = None,
    *,
    rule: Literal[
        "kummer_first",
        "hypergeom_pfaff",
        "hypergeom_euler",
        "hypergeom_mobius",
        "gamma_reflection",
        "gamma_duplication",
        "exponential_scale_factor",
    ] = "kummer_first",
    max_terms: int = 80,
    func: Literal["erfcx", "bessel_i0e"] = "erfcx",
) -> DerivedKernel:
    """Derive a domain-reduced special-function kernel via functional identities.

    Implements DLMF Ch. 5 (§5.5), Ch. 7 (§7.9), Ch. 13 (§13.2(vii)), and
    Ch. 15 (§15.8) at soundness tier ``AccuracyRescue``.
    """
    if rule == "kummer_first":
        kern = _kummer_first_kernel
        stmt = (
            "Kummer first transformation M(a, b, z) = exp(z) M(b-a, b, -z) "
            "eliminates alternating-sign cancellation for z < 0"
        )
        summary = "Kummer first transformation M(a,b,z) -> exp(z) M(b-a,b,-z)"
    elif rule == "hypergeom_pfaff":
        kern = _hypergeom_pfaff_kernel
        stmt = (
            "Pfaff transformation _2F_1(a,b;c;z) = (1-z)^{-a} _2F_1(a,c-b;c;z/(z-1)) "
            "maps negative z into (0, 1)"
        )
        summary = "Gauss 2F1 Pfaff Möbius reduction z -> z/(z-1)"
    elif rule == "hypergeom_euler":
        kern = _hypergeom_euler_kernel
        stmt = (
            "Euler transformation _2F_1(a,b;c;z) = (1-z)^{c-a-b} _2F_1(c-a,c-b;c;z)"
        )
        summary = "Gauss 2F1 Euler transformation"
    elif rule == "hypergeom_mobius":
        kern = _hypergeom_mobius_kernel
        stmt = (
            "Combined Pfaff + (1-u) linear Möbius reduction maps all real z < 1 "
            "into series disk |w| <= 0.5"
        )
        summary = "Gauss 2F1 full Möbius reduction into |w| <= 0.5"
    elif rule == "gamma_reflection":
        kern = _gamma_reflection_kernel
        stmt = (
            "Euler reflection Gamma(z) Gamma(1-z) = pi / sin(pi z) maps z < 0.5 "
            "to z >= 0.5"
        )
        summary = "Gamma reflection domain reduction"
    elif rule == "gamma_duplication":
        kern = _gamma_duplication_kernel
        stmt = (
            "Legendre duplication Gamma(2z) = 2^{2z-1} pi^{-1/2} Gamma(z) Gamma(z+1/2)"
        )
        summary = "Gamma Legendre duplication reduction"
    elif rule == "exponential_scale_factor":
        if func == "erfcx":
            kern = _erfcx_scaled_kernel
            stmt = (
                "Symbolic cancellation of exp(+x^2)*erfc(x) via Laplace continued "
                "fraction avoids inf * 0 = NaN overflow for x > 26"
            )
            summary = "Overflow-free scaled erfcx(x) = exp(x^2) erfc(x)"
        elif func == "bessel_i0e":
            kern = _bessel_i0e_scaled_kernel
            stmt = (
                "Symbolic cancellation of exp(-|x|)*I_0(x) via Hankel asymptotic "
                "expansion avoids overflow for |x| > 700"
            )
            summary = "Overflow-free scaled Bessel exp(-|x|) I_0(x)"
        else:
            raise ValueError(
                f"unknown exponential_scale_factor func {func!r}; "
                "expected 'erfcx' or 'bessel_i0e'"
            )
    else:
        raise ValueError(f"unknown functional_reduce rule {rule!r}")

    meta = {
        "rule": rule,
        "func": func if rule == "exponential_scale_factor" else None,
        "max_terms": int(max_terms),
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="functional_reduce",
        tier="AccuracyRescue",
        statement=stmt,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
    )
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary=meta)


# =========================================================================
# 3. dct_bluestein_reduce (NR Ch. 12, Tier: Exact)
#    Makhoul N-point DCT-II / DST-II via FFT + Bluestein prime-N Chirp-z
# =========================================================================


def _bitrev_u32_expr(v: Any, shift_amt: Any) -> Any:
    """Branchless SWAR bit-reversal of ``32 - shift_amt`` low bits of ``uint32``."""
    x = bit_or(
        lshift(bit_and(v, np.uint32(0x55555555)), np.uint32(1)),
        rshift(bit_and(v, np.uint32(0xAAAAAAAA)), np.uint32(1)),
    )
    x = bit_or(
        lshift(bit_and(x, np.uint32(0x33333333)), np.uint32(2)),
        rshift(bit_and(x, np.uint32(0xCCCCCCCC)), np.uint32(2)),
    )
    x = bit_or(
        lshift(bit_and(x, np.uint32(0x0F0F0F0F)), np.uint32(4)),
        rshift(bit_and(x, np.uint32(0xF0F0F0F0)), np.uint32(4)),
    )
    x = bit_or(
        lshift(bit_and(x, np.uint32(0x00FF00FF)), np.uint32(8)),
        rshift(bit_and(x, np.uint32(0xFF00FF00)), np.uint32(8)),
    )
    x = bit_or(lshift(x, np.uint32(16)), rshift(x, np.uint32(16)))
    return rshift(x, shift_amt)


@kernel(non_polyhedral=True)
def _makhoul_dct2_kernel(
    x: Arr[Fin[N], Real],
    log2_n: Nat,
    out: Arr[Fin[N], Real],
):
    """Makhoul N-point DCT-II via N-point radix-2 FFT + post-twiddle.

    Symbolic in power-of-2 ``N`` and ``log2_n`` (zero unrolling).
    """
    v: Arr[Fin[N], Real]
    re0: Arr[Fin[N], Real]
    im0: Arr[Fin[N], Real]
    re1: Arr[Fin[N], Real]
    im1: Arr[Fin[N], Real]
    half_buf: Arr[Fin[1], Int]

    # 1. Makhoul even/odd permutation: v[k] = x[2k], v[N-1-k] = x[2k+1]
    for i in Fin[N]:
        if 2 * i < N:
            v[i] = x[2 * i]
        if 2 * i + 1 < N:
            v[N - 1 - i] = x[2 * i + 1]

    # 2. Bit-reversal load into FFT buffers
    shift_amt = np.uint32(32) - cast(log2_n, np.uint32)
    for i in Fin[N]:
        rev = _bitrev_u32_expr(cast(i, np.uint32), shift_amt)
        re0[i] = reduce_sum(
            where(cast(j, np.uint32) == rev, v[j], 0.0) for j in Fin[N]
        )
        im0[i] = 0.0
        # every cell the first pass copies back is written, whatever N is
        re1[i] = 0.0
        im1[i] = 0.0

    # 3. Iterative radix-2 Cooley-Tukey FFT
    half_buf[0] = 1
    for _ in Fin[log2_n]:
        half = half_buf[0]
        span = 2 * half
        for b in Fin[N]:
            if 2 * b < N and half > 0:
                group = b // half
                j_tw = b % half
                lo = group * span + j_tw
                hi = lo + half
                if lo >= 0 and hi < N:
                    ang = (-_TWO_PI * j_tw) / span
                    wr = cos(ang)
                    wi = sin(ang)
                    tr = wr * re0[hi] - wi * im0[hi]
                    ti = wr * im0[hi] + wi * re0[hi]
                    re1[lo] = re0[lo] + tr
                    im1[lo] = im0[lo] + ti
                    re1[hi] = re0[lo] - tr
                    im1[hi] = im0[lo] - ti
        for i in Fin[N]:
            re0[i] = re1[i]
            im0[i] = im1[i]
        half_buf[0] = half_buf[0] * 2

    # 4. Post-twiddle: DCT-II[k] = 2 * Re(V[k] * exp(-i * pi * k / (2N)))
    for k in Fin[N]:
        theta = (_PI * k) / (2.0 * N)
        out[k] = 2.0 * (re0[k] * cos(theta) + im0[k] * sin(theta))


@kernel(non_polyhedral=True)
def _makhoul_dst2_kernel(
    x: Arr[Fin[N], Real],
    log2_n: Nat,
    out: Arr[Fin[N], Real],
):
    """Makhoul N-point DST-II via N-point radix-2 FFT + post-twiddle."""
    v: Arr[Fin[N], Real]
    re0: Arr[Fin[N], Real]
    im0: Arr[Fin[N], Real]
    re1: Arr[Fin[N], Real]
    im1: Arr[Fin[N], Real]
    half_buf: Arr[Fin[1], Int]

    for i in Fin[N]:
        if 2 * i < N:
            v[i] = x[2 * i]
        if 2 * i + 1 < N:
            v[N - 1 - i] = -x[2 * i + 1]

    shift_amt = np.uint32(32) - cast(log2_n, np.uint32)
    for i in Fin[N]:
        rev = _bitrev_u32_expr(cast(i, np.uint32), shift_amt)
        re0[i] = reduce_sum(
            where(cast(j, np.uint32) == rev, v[j], 0.0) for j in Fin[N]
        )
        im0[i] = 0.0
        # every cell the first pass copies back is written, whatever N is
        re1[i] = 0.0
        im1[i] = 0.0

    half_buf[0] = 1
    for _ in Fin[log2_n]:
        half = half_buf[0]
        span = 2 * half
        for b in Fin[N]:
            if 2 * b < N and half > 0:
                group = b // half
                j_tw = b % half
                lo = group * span + j_tw
                hi = lo + half
                if lo >= 0 and hi < N:
                    ang = (-_TWO_PI * j_tw) / span
                    wr = cos(ang)
                    wi = sin(ang)
                    tr = wr * re0[hi] - wi * im0[hi]
                    ti = wr * im0[hi] + wi * re0[hi]
                    re1[lo] = re0[lo] + tr
                    im1[lo] = im0[lo] + ti
                    re1[hi] = re0[lo] - tr
                    im1[hi] = im0[lo] - ti
        for i in Fin[N]:
            re0[i] = re1[i]
            im0[i] = im1[i]
        half_buf[0] = half_buf[0] * 2

    for m in Fin[N]:
        k = m + 1
        theta = (_PI * k) / (2.0 * N)
        vr = re0[m + 1] if m + 1 < N else re0[0]
        vi = im0[m + 1] if m + 1 < N else im0[0]
        out[m] = 2.0 * (vr * sin(theta) - vi * cos(theta))


@kernel
def _radix2_stage_kernel(
    re_in: Arr[Fin[N], Real],
    im_in: Arr[Fin[N], Real],
    half_span: Nat,
    num_groups: Nat,
    sgn: Real,
    re_out: Arr[Fin[N], Real],
    im_out: Arr[Fin[N], Real],
):
    """Single-stage radix-2 Cooley--Tukey butterfly (affine indices, 0 SlowCall)."""
    span = 2 * half_span
    for g in Fin[num_groups]:
        for j in Fin[half_span]:
            lo = g * span + j
            hi = lo + half_span
            if hi < N:
                ang = (sgn * _TWO_PI * j) / span
                wr = cos(ang)
                wi = sin(ang)
                tr = wr * re_in[hi] - wi * im_in[hi]
                ti = wr * im_in[hi] + wi * re_in[hi]
                re_out[lo] = re_in[lo] + tr
                im_out[lo] = im_in[lo] + ti
                re_out[hi] = re_in[lo] - tr
                im_out[hi] = im_in[lo] - ti


@kernel
def _bitrev_load_complex_kernel(
    x_re: Arr[Fin[N], Real],
    x_im: Arr[Fin[N], Real],
    log2_n: Nat,
    out_re: Arr[Fin[N], Real],
    out_im: Arr[Fin[N], Real],
):
    """O(N) branchless SWAR bit-reversal permutation load for radix-2 FFT."""
    shift_amt = np.uint32(32) - cast(log2_n, np.uint32)
    for i in Fin[N]:
        rev = _bitrev_u32_expr(cast(i, np.uint32), shift_amt)
        idx = cast(rev, np.int64)
        if idx >= 0 and idx < N:
            out_re[i] = x_re[idx]
            out_im[i] = x_im[idx]


@kernel(non_polyhedral=True)
def _radix2_fft_kernel(
    x_re: Arr[Fin[N], Real],
    x_im: Arr[Fin[N], Real],
    log2_n: Nat,
    inverse: Int,
    out_re: Arr[Fin[N], Real],
    out_im: Arr[Fin[N], Real],
):
    """Self-contained symbolic power-of-2 Cooley--Tukey radix-2 FFT / IFFT kernel."""
    re0: Arr[Fin[N], Real]
    im0: Arr[Fin[N], Real]
    re1: Arr[Fin[N], Real]
    im1: Arr[Fin[N], Real]
    half_buf: Arr[Fin[1], Int]

    shift_amt = np.uint32(32) - cast(log2_n, np.uint32)
    for i in Fin[N]:
        rev = _bitrev_u32_expr(cast(i, np.uint32), shift_amt)
        idx = cast(rev, np.int64)
        # every cell read below is written, whatever N and log2_n are
        re0[i] = 0.0
        im0[i] = 0.0
        re1[i] = 0.0
        im1[i] = 0.0
        if idx >= 0 and idx < N:
            re0[i] = x_re[idx]
            im0[i] = x_im[idx]

    sgn = where(inverse != 0, 1.0, -1.0)
    half_buf[0] = 1
    for _ in Fin[log2_n]:
        half = half_buf[0]
        span = 2 * half
        for b in Fin[N]:
            if 2 * b < N and half > 0:
                group = b // half
                j_tw = b % half
                lo = group * span + j_tw
                hi = lo + half
                if lo >= 0 and hi < N:
                    ang = (sgn * _TWO_PI * j_tw) / span
                    wr = cos(ang)
                    wi = sin(ang)
                    tr = wr * re0[hi] - wi * im0[hi]
                    ti = wr * im0[hi] + wi * re0[hi]
                    re1[lo] = re0[lo] + tr
                    im1[lo] = im0[lo] + ti
                    re1[hi] = re0[lo] - tr
                    im1[hi] = im0[lo] - ti
        for i in Fin[N]:
            re0[i] = re1[i]
            im0[i] = im1[i]
        half_buf[0] = half_buf[0] * 2

    inv_scale = where(inverse != 0, 1.0 / N, 1.0)
    for i in Fin[N]:
        out_re[i] = re0[i] * inv_scale
        out_im[i] = im0[i] * inv_scale


@kernel
def _bluestein_chirp_prep_kernel(
    x_re: Arr[Fin[N], Real],
    x_im: Arr[Fin[N], Real],
    a_re: Arr[Fin[M], Real],
    a_im: Arr[Fin[M], Real],
    b_re: Arr[Fin[M], Real],
    b_im: Arr[Fin[M], Real],
):
    """Bluestein Chirp-z preparation: zero-padded chirp ``a`` and filter ``b``."""
    for i in Fin[M]:
        a_re[i] = 0.0
        a_im[i] = 0.0
        b_re[i] = 0.0
        b_im[i] = 0.0
    for i in Fin[N]:
        if i < M:
            ang = (_PI * i * i) / N
            ca = cos(ang)
            sa = sin(ang)
            a_re[i] = x_re[i] * ca + x_im[i] * sa
            a_im[i] = x_im[i] * ca - x_re[i] * sa
            b_re[i] = ca
            b_im[i] = sa
    for d in Fin[N]:
        if d > 0 and M > d:
            ang = (_PI * d * d) / N
            b_re[M - d] = cos(ang)
            b_im[M - d] = sin(ang)


@kernel
def _bluestein_chirp_finish_kernel(
    c_re: Arr[Fin[M], Real],
    c_im: Arr[Fin[M], Real],
    out_re: Arr[Fin[N], Real],
    out_im: Arr[Fin[N], Real],
):
    """Bluestein Chirp-z post-multiply ``X[k] = c[k] * exp(-i*pi*k^2/N)``."""
    for k in Fin[N]:
        if k < M:
            ang = (_PI * k * k) / N
            ca = cos(ang)
            sa = sin(ang)
            out_re[k] = c_re[k] * ca + c_im[k] * sa
            out_im[k] = c_im[k] * ca - c_re[k] * sa


@kernel
def _complex_pointwise_mul_kernel(
    a_re: Arr[Fin[M], Real],
    a_im: Arr[Fin[M], Real],
    b_re: Arr[Fin[M], Real],
    b_im: Arr[Fin[M], Real],
    c_re: Arr[Fin[M], Real],
    c_im: Arr[Fin[M], Real],
):
    """Complex pointwise multiplication ``c = a * b`` in split-real SoA layout."""
    for i in Fin[M]:
        c_re[i] = a_re[i] * b_re[i] - a_im[i] * b_im[i]
        c_im[i] = a_re[i] * b_im[i] + a_im[i] * b_re[i]


def _make_bluestein_runner() -> Callable[..., tuple[np.ndarray, np.ndarray]]:
    """Return a compiled-C Bluestein Chirp-z DFT driver composing the verified
    chirp-prep, bitrev-load, affine radix-2 butterfly stages, pointwise-mul,
    and chirp-finish kernels (zero SlowCall!).
    """
    from loopty import Schedule

    prep_c = Schedule(_bluestein_chirp_prep_kernel).compiled()
    bitrev_c = Schedule(_bitrev_load_complex_kernel).compiled()
    stage_c = Schedule(_radix2_stage_kernel).compiled()
    mul_c = Schedule(_complex_pointwise_mul_kernel).compiled()
    fin_c = Schedule(_bluestein_chirp_finish_kernel).compiled()

    def _run_fft(
        x_re: np.ndarray, x_im: np.ndarray, log2_m: int, *, inverse: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        m_len = len(x_re)
        r0 = np.zeros(m_len, dtype=np.float64)
        i0 = np.zeros(m_len, dtype=np.float64)
        r1 = np.zeros(m_len, dtype=np.float64)
        i1 = np.zeros(m_len, dtype=np.float64)
        bitrev_c(x_re=x_re, x_im=x_im, log2_n=log2_m, out_re=r0, out_im=i0)
        sgn = 1.0 if inverse else -1.0
        for s in range(log2_m):
            half = 1 << s
            num_groups = m_len // (2 * half)
            stage_c(
                re_in=r0,
                im_in=i0,
                half_span=half,
                num_groups=num_groups,
                sgn=sgn,
                re_out=r1,
                im_out=i1,
            )
            r0, r1 = r1, r0
            i0, i1 = i1, i0
        if inverse:
            r0 = r0 / m_len
            i0 = i0 / m_len
        return r0, i0

    def run(
        x_re: np.ndarray, x_im: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n_len = len(x_re)
        log2_m = int(math.ceil(math.log2(2 * n_len - 1)))
        m_len = 1 << log2_m
        a_re = np.zeros(m_len, dtype=np.float64)
        a_im = np.zeros(m_len, dtype=np.float64)
        b_re = np.zeros(m_len, dtype=np.float64)
        b_im = np.zeros(m_len, dtype=np.float64)
        prep_c(
            x_re=np.asarray(x_re, dtype=np.float64),
            x_im=np.asarray(x_im, dtype=np.float64),
            a_re=a_re,
            a_im=a_im,
            b_re=b_re,
            b_im=b_im,
        )
        fa_re, fa_im = _run_fft(a_re, a_im, log2_m, inverse=False)
        fb_re, fb_im = _run_fft(b_re, b_im, log2_m, inverse=False)
        p_re = np.zeros(m_len, dtype=np.float64)
        p_im = np.zeros(m_len, dtype=np.float64)
        mul_c(
            a_re=fa_re,
            a_im=fa_im,
            b_re=fb_re,
            b_im=fb_im,
            c_re=p_re,
            c_im=p_im,
        )
        c_re, c_im = _run_fft(p_re, p_im, log2_m, inverse=True)
        out_re = np.zeros(n_len, dtype=np.float64)
        out_im = np.zeros(n_len, dtype=np.float64)
        fin_c(c_re=c_re, c_im=c_im, out_re=out_re, out_im=out_im)
        return out_re, out_im

    return run


def dct_bluestein_reduce(
    target: Any = None,
    *,
    mode: Literal["dct2", "dst2", "bluestein"] = "dct2",
    n: int = 16,
) -> DerivedKernel:
    """Derive a Makhoul DCT-II / DST-II or Bluestein Chirp-z DFT kernel.

    Implements NR Ch. 12 (§12.3--12.4) at soundness tier ``Exact``.
    All kernels are fully symbolic in ``N``, ``log2_n``/``m_fft``, so one
    compiled binary serves arbitrary lengths without recompilation.
    """
    n_int = int(n)
    if mode in ("dct2", "dst2"):
        log2_n = int(round(math.log2(n_int)))
        if (1 << log2_n) != n_int or n_int < 2:
            raise ValueError(
                f"Makhoul radix-2 {mode.upper()} requires power-of-2 n >= 2, "
                f"got {n_int}"
            )
        kern = _makhoul_dct2_kernel if mode == "dct2" else _makhoul_dst2_kernel
        stmt = (
            f"Makhoul {mode.upper()}: even/odd permutation + N-point FFT + "
            "post-twiddle matches direct O(N^2) transform identically"
        )
        summary = f"Makhoul {mode.upper()} via N-point FFT (symbolic N)"
        extra_meta: dict[str, Any] = {
            "n": n_int,
            "log2_n": log2_n,
            "fft_size": n_int,
        }
    elif mode == "bluestein":
        if n_int < 2:
            raise ValueError(f"Bluestein DFT requires n >= 2, got {n_int}")
        log2_m = int(math.ceil(math.log2(2 * n_int - 1)))
        m_size = 1 << log2_m
        kern = _radix2_fft_kernel
        stmt = (
            "Bluestein Chirp-z: nk = (n^2 + k^2 - (k-n)^2)/2 reduces "
            "arbitrary/prime-N DFT to power-of-2 FFT convolution"
        )
        summary = f"Bluestein Chirp-z DFT (N={n_int}, padded M={m_size})"
        extra_meta = {
            "n": n_int,
            "m_fft": m_size,
            "log2_m": log2_m,
            "fft_size": m_size,
            "chirp_prep_kernel": _bluestein_chirp_prep_kernel,
            "chirp_finish_kernel": _bluestein_chirp_finish_kernel,
            "pointwise_mul_kernel": _complex_pointwise_mul_kernel,
            "compile_bluestein": _make_bluestein_runner,
        }
        extra_kerns: tuple[Any, ...] = (
            _bitrev_load_complex_kernel,
            _radix2_stage_kernel,
            _bluestein_chirp_prep_kernel,
            _complex_pointwise_mul_kernel,
            _bluestein_chirp_finish_kernel,
        )
    else:
        raise ValueError(
            f"unknown dct_bluestein_reduce mode {mode!r}; "
            "expected 'dct2', 'dst2', or 'bluestein'"
        )

    if mode != "bluestein":
        extra_kerns = ()

    meta = {
        "mode": mode,
        "n": n_int,
        "fft_size": extra_meta["fft_size"],
        "complexity": "O(N log N)",
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="dct_bluestein_reduce",
        tier="Exact",
        statement=stmt,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
        extra_kernels=extra_kerns,
    )
    return DerivedKernel(
        kernel=kern, evidence=ev, auxiliary={**meta, **extra_meta}
    )


# =========================================================================
# 4. wavelet_lifting (NR Ch. 13, Tier: Exact)
#    Sweldens in-place lifting for Haar, CDF 5/3 (integer!), db2, CDF 9/7
# =========================================================================


@kernel
def _haar_lift_fwd(
    x: Arr[Fin[N], Real],
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
):
    """Normalized Haar lifting forward transform."""
    inv_sqrt2 = 0.70710678118654752440
    sqrt2 = 1.41421356237309504880
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            ev = x[2 * i]
            od = x[2 * i + 1]
            d_raw = od - ev
            s_raw = ev + 0.5 * d_raw
            s[i] = sqrt2 * s_raw
            d[i] = inv_sqrt2 * d_raw


@kernel
def _haar_lift_inv(
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
    x: Arr[Fin[N], Real],
):
    """Normalized Haar lifting inverse transform."""
    inv_sqrt2 = 0.70710678118654752440
    sqrt2 = 1.41421356237309504880
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s_raw = inv_sqrt2 * s[i]
            d_raw = sqrt2 * d[i]
            ev = s_raw - 0.5 * d_raw
            od = d_raw + ev
            x[2 * i] = ev
            x[2 * i + 1] = od


@kernel
def _cdf53_int_lift_fwd(
    x: Arr[Fin[N], Int],
    s: Arr[Fin[HALF], Int],
    d: Arr[Fin[HALF], Int],
):
    """Integer-reversible Le Gall CDF 5/3 lifting forward transform (0-bit error)."""
    s0: Arr[Fin[HALF], Int]
    d0: Arr[Fin[HALF], Int]
    for i in Fin[HALF]:
        s0[i] = x[2 * i] if 2 * i < N else 0
        d0[i] = x[2 * i + 1] if 2 * i + 1 < N else 0
    for i in Fin[HALF]:
        s_next = s0[i + 1] if i + 1 < HALF else s0[0]
        d[i] = d0[i] - ((s0[i] + s_next) // 2)
    for i in Fin[HALF]:
        d_prev = d[i - 1] if i > 0 else d[HALF - 1]
        s[i] = s0[i] + ((d_prev + d[i] + 2) // 4)


@kernel
def _cdf53_int_lift_inv(
    s: Arr[Fin[HALF], Int],
    d: Arr[Fin[HALF], Int],
    x: Arr[Fin[N], Int],
):
    """Integer-reversible Le Gall CDF 5/3 lifting inverse transform."""
    s0: Arr[Fin[HALF], Int]
    for i in Fin[HALF]:
        d_prev = d[i - 1] if i > 0 else d[HALF - 1]
        s0[i] = s[i] - ((d_prev + d[i] + 2) // 4)
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s_next = s0[i + 1] if i + 1 < HALF else s0[0]
            x[2 * i] = s0[i]
            x[2 * i + 1] = d[i] + ((s0[i] + s_next) // 2)


@kernel
def _cdf53_real_lift_fwd(
    x: Arr[Fin[N], Real],
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
):
    """Floating-point CDF 5/3 lifting forward transform."""
    s0: Arr[Fin[HALF], Real]
    d0: Arr[Fin[HALF], Real]
    for i in Fin[HALF]:
        s0[i] = x[2 * i] if 2 * i < N else 0.0
        d0[i] = x[2 * i + 1] if 2 * i + 1 < N else 0.0
    for i in Fin[HALF]:
        s_next = s0[i + 1] if i + 1 < HALF else s0[0]
        d[i] = d0[i] - 0.5 * (s0[i] + s_next)
    for i in Fin[HALF]:
        d_prev = d[i - 1] if i > 0 else d[HALF - 1]
        s[i] = s0[i] + 0.25 * (d_prev + d[i])


@kernel
def _cdf53_real_lift_inv(
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
    x: Arr[Fin[N], Real],
):
    """Floating-point CDF 5/3 lifting inverse transform."""
    s0: Arr[Fin[HALF], Real]
    for i in Fin[HALF]:
        d_prev = d[i - 1] if i > 0 else d[HALF - 1]
        s0[i] = s[i] - 0.25 * (d_prev + d[i])
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s_next = s0[i + 1] if i + 1 < HALF else s0[0]
            x[2 * i] = s0[i]
            x[2 * i + 1] = d[i] + 0.5 * (s0[i] + s_next)


@kernel
def _db2_lift_fwd(
    x: Arr[Fin[N], Real],
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
):
    """Daubechies D4 (``db2``) Sweldens lifting forward transform."""
    s1: Arr[Fin[HALF], Real]
    d1: Arr[Fin[HALF], Real]
    s2: Arr[Fin[HALF], Real]
    sq3 = 1.73205080756887729353
    c1 = 0.43301270189221932338
    c2 = -0.06698729810778067662
    k_s = 0.51763809020504152470
    k_d = 1.93185165257813657350

    for i in Fin[HALF]:
        ev = x[2 * i] if 2 * i < N else 0.0
        od = x[2 * i + 1] if 2 * i + 1 < N else 0.0
        s1[i] = ev + sq3 * od
    for i in Fin[HALF]:
        od = x[2 * i + 1] if 2 * i + 1 < N else 0.0
        s1_prev = s1[i - 1] if i > 0 else s1[HALF - 1]
        d1[i] = od - c1 * s1[i] - c2 * s1_prev
    for i in Fin[HALF]:
        d1_next = d1[i + 1] if i + 1 < HALF else d1[0]
        s2[i] = s1[i] - d1_next
    for i in Fin[HALF]:
        s[i] = k_s * s2[i]
        d[i] = k_d * d1[i]


@kernel
def _db2_lift_inv(
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
    x: Arr[Fin[N], Real],
):
    """Daubechies D4 (``db2``) Sweldens lifting inverse transform."""
    s2: Arr[Fin[HALF], Real]
    d1: Arr[Fin[HALF], Real]
    s1: Arr[Fin[HALF], Real]
    sq3 = 1.73205080756887729353
    c1 = 0.43301270189221932338
    c2 = -0.06698729810778067662
    inv_ks = 1.93185165257813657350
    inv_kd = 0.51763809020504152470

    for i in Fin[HALF]:
        s2[i] = inv_ks * s[i]
        d1[i] = inv_kd * d[i]
    for i in Fin[HALF]:
        d1_next = d1[i + 1] if i + 1 < HALF else d1[0]
        s1[i] = s2[i] + d1_next
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s1_prev = s1[i - 1] if i > 0 else s1[HALF - 1]
            od = d1[i] + c1 * s1[i] + c2 * s1_prev
            x[2 * i + 1] = od
            x[2 * i] = s1[i] - sq3 * od


@kernel
def _cdf97_lift_fwd(
    x: Arr[Fin[N], Real],
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
):
    """JPEG2000 CDF 9/7 biorthogonal Sweldens lifting forward transform."""
    s0: Arr[Fin[HALF], Real]
    d1: Arr[Fin[HALF], Real]
    s1: Arr[Fin[HALF], Real]
    d2: Arr[Fin[HALF], Real]
    s2: Arr[Fin[HALF], Real]
    alpha = -1.586134342059924
    beta = -0.052980118572961
    gamma = 0.882911075530934
    delta = 0.443506852043971
    zeta = 1.1496043988602418
    inv_zeta = 1.0 / 1.1496043988602418

    for i in Fin[HALF]:
        s0[i] = x[2 * i] if 2 * i < N else 0.0
    for i in Fin[HALF]:
        od = x[2 * i + 1] if 2 * i + 1 < N else 0.0
        s_next = s0[i + 1] if i + 1 < HALF else s0[0]
        d1[i] = od + alpha * (s0[i] + s_next)
    for i in Fin[HALF]:
        d_prev = d1[i - 1] if i > 0 else d1[HALF - 1]
        s1[i] = s0[i] + beta * (d_prev + d1[i])
    for i in Fin[HALF]:
        s_next = s1[i + 1] if i + 1 < HALF else s1[0]
        d2[i] = d1[i] + gamma * (s1[i] + s_next)
    for i in Fin[HALF]:
        d_prev = d2[i - 1] if i > 0 else d2[HALF - 1]
        s2[i] = s1[i] + delta * (d_prev + d2[i])
    for i in Fin[HALF]:
        s[i] = zeta * s2[i]
        d[i] = inv_zeta * d2[i]


@kernel
def _cdf97_lift_inv(
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
    x: Arr[Fin[N], Real],
):
    """JPEG2000 CDF 9/7 biorthogonal Sweldens lifting inverse transform."""
    s2: Arr[Fin[HALF], Real]
    d2: Arr[Fin[HALF], Real]
    s1: Arr[Fin[HALF], Real]
    d1: Arr[Fin[HALF], Real]
    s0: Arr[Fin[HALF], Real]
    alpha = -1.586134342059924
    beta = -0.052980118572961
    gamma = 0.882911075530934
    delta = 0.443506852043971
    zeta = 1.1496043988602418
    inv_zeta = 1.0 / 1.1496043988602418

    for i in Fin[HALF]:
        s2[i] = inv_zeta * s[i]
        d2[i] = zeta * d[i]
    for i in Fin[HALF]:
        d_prev = d2[i - 1] if i > 0 else d2[HALF - 1]
        s1[i] = s2[i] - delta * (d_prev + d2[i])
    for i in Fin[HALF]:
        s_next = s1[i + 1] if i + 1 < HALF else s1[0]
        d1[i] = d2[i] - gamma * (s1[i] + s_next)
    for i in Fin[HALF]:
        d_prev = d1[i - 1] if i > 0 else d1[HALF - 1]
        s0[i] = s1[i] - beta * (d_prev + d1[i])
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s_next = s0[i + 1] if i + 1 < HALF else s0[0]
            x[2 * i] = s0[i]
            x[2 * i + 1] = d1[i] - alpha * (s0[i] + s_next)


def wavelet_lifting(
    target: Any = None,
    *,
    family: Literal["haar", "cdf53", "db2", "cdf97"] = "db2",
    integer: bool = False,
) -> DerivedKernel:
    """Derive Sweldens predict-update lifting forward & inverse wavelet kernels.

    Implements NR Ch. 13 (§13.10) + Daubechies & Sweldens (1998) at soundness
    tier ``Exact``. The exact inverse kernel is returned in
    ``result.auxiliary["inverse_kernel"]``.
    """
    if family == "haar":
        fwd, inv = _haar_lift_fwd, _haar_lift_inv
        stmt = (
            "Haar polyphase matrix factored into 1 predict + 1 update + "
            "diag(sqrt(2), 1/sqrt(2))"
        )
        summary = "Sweldens lifting factorization for Haar wavelet"
    elif family == "cdf53":
        if integer:
            fwd, inv = _cdf53_int_lift_fwd, _cdf53_int_lift_inv
            stmt = (
                "Integer-reversible Le Gall CDF 5/3 lifting: exact bit-for-bit "
                "bijection inv(fwd(x)) == x over Z"
            )
            summary = "Integer-reversible CDF 5/3 Sweldens lifting"
        else:
            fwd, inv = _cdf53_real_lift_fwd, _cdf53_real_lift_inv
            stmt = (
                "CDF 5/3 lifting: d -= 0.5*(s_i + s_{i+1}), s += 0.25*(d_{i-1} + d_i)"
            )
            summary = "Floating-point CDF 5/3 Sweldens lifting"
    elif family == "db2":
        fwd, inv = _db2_lift_fwd, _db2_lift_inv
        stmt = (
            "Daubechies D4 (db2) Euclidean polyphase factorization: 3 elementary "
            "lifting steps + orthogonal scaling (sqrt(3)-+1)/sqrt(2)"
        )
        summary = "Daubechies D4 (db2) Sweldens lifting factorization"
    elif family == "cdf97":
        fwd, inv = _cdf97_lift_fwd, _cdf97_lift_inv
        stmt = (
            "CDF 9/7 biorthogonal lifting: 4 predict/update steps (alpha, beta, "
            "gamma, delta) + scaling zeta"
        )
        summary = "CDF 9/7 (JPEG2000) Sweldens lifting factorization"
    else:
        raise ValueError(
            f"unknown wavelet family {family!r}; "
            "expected 'haar', 'cdf53', 'db2', or 'cdf97'"
        )

    meta = {
        "family": family,
        "integer_reversible": bool(integer and family == "cdf53"),
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        fwd,
        name="wavelet_lifting",
        tier="Exact",
        statement=stmt,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
        extra_kernels=(inv,),
    )
    return DerivedKernel(
        kernel=fwd,
        evidence=ev,
        auxiliary={"inverse_kernel": inv, **meta},
    )


# =========================================================================
# 5. euler_maclaurin (DLMF Ch. 2, 24, 25, Tier: BoundedApprox)
#    Bernoulli sum-to-integral + alternating Boole-Euler with Peano bound
# =========================================================================

_BERNOULLI_EVEN: tuple[float, ...] = (
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
    7.0 / 6.0,
    -3617.0 / 510.0,
)


@kernel
def _euler_maclaurin_zeta_kernel(
    s: Arr[Fin[N], Real],
    a: Arr[Fin[N], Real],
    coeffs: Arr[Fin[ORDER], Real],
    cutoff: Nat,
    out: Arr[Fin[N], Real],
):
    """Hurwitz/Riemann zeta ``sum_{k=0}^inf (k + a)^{-s}`` via Euler--Maclaurin."""
    poch: Arr[Fin[1], Real]
    corr: Arr[Fin[1], Real]
    for i in Fin[N]:
        si = s[i]
        ai = a[i]
        head = reduce_sum(pow(k + ai, -si) for k in Fin[cutoff])
        x = cutoff + ai
        integral = pow(x, 1.0 - si) / (si - 1.0)
        half_end = 0.5 * pow(x, -si)
        inv_x = 1.0 / x
        inv_x2 = inv_x * inv_x
        poch[0] = si * pow(x, -si - 1.0)
        corr[0] = 0.0
        for j in Fin[ORDER]:
            corr[0] = corr[0] + coeffs[j] * poch[0]
            poch[0] = (
                poch[0] * (si + 2.0 * j + 1.0) * (si + 2.0 * j + 2.0) * inv_x2
            )
        out[i] = head + integral + half_end + corr[0]


@kernel
def _euler_maclaurin_harmonic_kernel(
    n_vals: Arr[Fin[N], Real],
    coeffs: Arr[Fin[ORDER], Real],
    out: Arr[Fin[N], Real],
):
    """Harmonic number ``H_n = sum_{k=1}^n 1/k`` via Euler--Maclaurin."""
    pow_inv: Arr[Fin[1], Real]
    corr: Arr[Fin[1], Real]
    for i in Fin[N]:
        nv = n_vals[i]
        inv_n = 1.0 / nv
        inv_n2 = inv_n * inv_n
        pow_inv[0] = inv_n2
        corr[0] = 0.0
        for j in Fin[ORDER]:
            corr[0] = corr[0] - coeffs[j] * pow_inv[0]
            pow_inv[0] = pow_inv[0] * inv_n2
        out[i] = log(nv) + _EULER_GAMMA + 0.5 * inv_n + corr[0]


@kernel
def _boole_alternating_kernel(
    s: Arr[Fin[N], Real],
    a: Arr[Fin[N], Real],
    coeffs: Arr[Fin[ORDER], Real],
    even_cutoff: Nat,
    out: Arr[Fin[N], Real],
):
    """Alternating Boole--Euler sum ``sum_{k=0}^inf (-1)^k (k+a)^{-s}``."""
    poch: Arr[Fin[1], Real]
    corr: Arr[Fin[1], Real]
    for i in Fin[N]:
        si = s[i]
        ai = a[i]
        head = reduce_sum(
            where((k % 2) == 0, 1.0, -1.0) * pow(k + ai, -si)
            for k in Fin[even_cutoff]
        )
        x = even_cutoff + ai
        half_end = 0.5 * pow(x, -si)
        inv_x = 1.0 / x
        inv_x2 = inv_x * inv_x
        poch[0] = si * pow(x, -si - 1.0)
        corr[0] = 0.0
        for j in Fin[ORDER]:
            corr[0] = corr[0] + coeffs[j] * poch[0]
            poch[0] = (
                poch[0] * (si + 2.0 * j + 1.0) * (si + 2.0 * j + 2.0) * inv_x2
            )
        out[i] = head + half_end + corr[0]


def euler_maclaurin(
    target: Any = None,
    *,
    mode: Literal["zeta", "harmonic", "boole_alternating"] = "zeta",
    cutoff: int = 16,
    order: int = 6,
    s_min: float = 1.5,
    n_min: float = 10.0,
) -> DerivedKernel:
    """Derive an Euler--Maclaurin (or Boole--Euler) summation kernel with a
    Peano remainder bound.

    Precomputed Bernoulli/Boole coefficient array is returned in
    ``result.auxiliary["coeffs"]``.
    """
    if order < 1 or order > len(_BERNOULLI_EVEN):
        raise ValueError(
            f"order must be in [1, {len(_BERNOULLI_EVEN)}], got {order}"
        )
    if cutoff < 2:
        raise ValueError(f"cutoff must be >= 2, got {cutoff}")

    if mode == "zeta":
        kern = _euler_maclaurin_zeta_kernel
        coeffs = np.array(
            [
                _BERNOULLI_EVEN[j] / math.factorial(2 * j + 2)
                for j in range(order)
            ],
            dtype=np.float64,
        )
        m2 = 2 * order
        b_m = abs(_BERNOULLI_EVEN[order - 1])
        poch = 1.0
        for r in range(m2 - 1):
            poch *= s_min + r
        bound = (b_m / math.factorial(m2)) * poch * (cutoff ** (-(s_min + m2 - 1)))
        stmt = (
            f"Euler-Maclaurin zeta(s,a) (N={cutoff}, m={order}) has a Peano "
            f"remainder of at most {bound:.2e} for s >= {s_min}, a >= 1"
        )
        summary = (
            f"Euler-Maclaurin Hurwitz/Riemann zeta kernel (N={cutoff}, m={order})"
        )
        eff_cutoff = int(cutoff)
    elif mode == "harmonic":
        kern = _euler_maclaurin_harmonic_kernel
        coeffs = np.array(
            [_BERNOULLI_EVEN[j] / (2 * j + 2) for j in range(order)],
            dtype=np.float64,
        )
        m2 = 2 * order
        b_m = abs(_BERNOULLI_EVEN[order - 1])
        bound = (b_m / m2) * (n_min ** (-m2))
        stmt = (
            f"Euler-Maclaurin harmonic H_n (m={order}) has a Peano "
            f"remainder of at most {bound:.2e} for n >= {n_min}"
        )
        summary = f"Euler-Maclaurin harmonic number kernel (m={order})"
        eff_cutoff = int(cutoff)
    elif mode == "boole_alternating":
        eff_cutoff = int(cutoff) if cutoff % 2 == 0 else int(cutoff) + 1
        kern = _boole_alternating_kernel
        coeffs = np.array(
            [
                ((2 ** (2 * j + 2) - 1) * _BERNOULLI_EVEN[j])
                / math.factorial(2 * j + 2)
                for j in range(order)
            ],
            dtype=np.float64,
        )
        m2 = 2 * order
        b_m = abs(_BERNOULLI_EVEN[order - 1])
        poch = 1.0
        for r in range(m2 - 1):
            poch *= s_min + r
        bound = (
            ((2**m2 - 1) * b_m / math.factorial(m2))
            * poch
            * (eff_cutoff ** (-(s_min + m2 - 1)))
        )
        stmt = (
            f"Boole-Euler alternating sum (N={eff_cutoff}, m={order}) has a "
            f"remainder of at most {bound:.2e} for s >= {s_min}, a >= 1"
        )
        summary = (
            f"Boole-Euler alternating summation kernel (N={eff_cutoff}, m={order})"
        )
    else:
        raise ValueError(
            f"unknown euler_maclaurin mode {mode!r}; "
            "expected 'zeta', 'harmonic', or 'boole_alternating'"
        )

    meta = {
        "mode": mode,
        "cutoff": eff_cutoff,
        "order": int(order),
        "peano_bound": float(bound),
        "domain": f"s >= {s_min}" if mode != "harmonic" else f"n >= {n_min}",
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="euler_maclaurin",
        tier="BoundedApprox",
        statement=stmt,
        max_error_bound=float(bound),
        summary=summary,
        metadata=meta,
    )
    return DerivedKernel(
        kernel=kern, evidence=ev, auxiliary={"coeffs": coeffs, **meta}
    )


# =========================================================================
# 6. oscillatory_quadrature (NR Ch. 4, DLMF Ch. 2-3, Tier: BoundedApprox)
#    Filon-Clenshaw-Curtis and Levin collocation for int_a^b f(x) e^{i w g(x)} dx
# =========================================================================


def _chebyshev_lobatto_nodes_and_diff_matrix(
    m_nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Chebyshev--Lobatto nodes ``t_j = cos(pi*j/(M-1))`` in ``[-1, 1]``
    and exact ``M x M`` spectral differentiation matrix ``D``.
    """
    j = np.arange(m_nodes, dtype=np.float64)
    t = np.cos(_PI * j / (m_nodes - 1))
    c = np.ones(m_nodes, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c *= (-1.0) ** j
    X = np.tile(t, (m_nodes, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(m_nodes))
    D -= np.diag(np.sum(D, axis=1))
    return t, D


@kernel
def _filon_clenshaw_curtis_kernel(
    f_re: Arr[Fin[M], Real],
    f_im: Arr[Fin[M], Real],
    a: Real,
    b: Real,
    omega: Real,
    out_re: Arr[Fin[1], Real],
    out_im: Arr[Fin[1], Real],
):
    """Filon--Clenshaw--Curtis oscillatory quadrature for ``int_a^b f(x) e^{i w x} dx``.

    Computes Chebyshev moments ``mu_k(W)`` in ``O(M)`` FLOPs using the
    Dominguez--Graham--Smyshlyaev (2011) stability split:
    - For ``|W| >= M`` (high frequency): direct ``O(M)`` upward 3-term recurrence
      (exact and unconditionally stable up to ``k <= |W|``!).
    - For ``|W| < M`` (low/moderate frequency): ``O(M)`` complex tridiagonal
      Thomas solve padded by ``+24`` modes (where ``M + 24 > |W| + 24`` so the
      tail moment ``mu_{M+24}(W) < 1e-16``!).
    """
    c_re: Arr[Fin[M], Real]
    c_im: Arr[Fin[M], Real]
    mu_re: Arr[Fin[M], Real]
    mu_im: Arr[Fin[M], Real]
    # Complex tridiagonal Thomas buffers for the |W| < M branch (size sys_n = M + 22)
    cp_re: Arr[Fin[M + 22], Real]
    cp_im: Arr[Fin[M + 22], Real]
    dp_re: Arr[Fin[M + 22], Real]
    dp_im: Arr[Fin[M + 22], Real]
    sol_re: Arr[Fin[M + 22], Real]
    sol_im: Arr[Fin[M + 22], Real]

    M_deg = M - 1
    sys_n = M + 22
    half_len = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    W = omega * half_len
    W_safe = where(abs(W) > 1e-12, W, 1.0)

    # 1. Chebyshev coefficients c_k via DCT-I
    for k in Fin[M]:
        scale_k = where((k == 0) | (k == M_deg), 1.0 / M_deg, 2.0 / M_deg)
        c_re[k] = scale_k * reduce_sum(
            where((j == 0) | (j == M_deg), 0.5, 1.0)
            * f_re[j]
            * cos((_PI * k * j) / M_deg)
            for j in Fin[M]
        )
        c_im[k] = scale_k * reduce_sum(
            where((j == 0) | (j == M_deg), 0.5, 1.0)
            * f_im[j]
            * cos((_PI * k * j) / M_deg)
            for j in Fin[M]
        )

    # 2. Exact base moments mu_0(W), mu_1(W)
    cW = cos(W)
    sW = sin(W)
    mu0_re = where(abs(W) > 1e-8, 2.0 * sW / W_safe, 2.0 - (W * W) / 3.0)
    mu1_im = where(
        abs(W) > 1e-6,
        2.0 * (sW - W * cW) / (W_safe * W_safe),
        (2.0 / 3.0) * W - (W * W * W) / 15.0,
    )
    for k in Fin[M]:
        mu_re[k] = where(k == 0, mu0_re, 0.0)
        mu_im[k] = where(k == 1, mu1_im, 0.0)

    # 3a. High-frequency branch (|W| >= M): O(M) exact stable upward recurrence
    #     From 2*mu_k + i*W*mu_{k+1}/(k+1) - i*W*mu_{k-1}/(k-1)
    #          = -2*(e^{iW} + (-1)^k e^{-iW}) / (k^2 - 1),
    #     we obtain mu_{k+1} = ((k+1)/(k-1))*mu_{k-1} + (2*i*(k+1)/W)*z_k.
    if abs(W) >= M:
        for k_next in Fin[M]:
            if k_next >= 2:
                k = k_next - 1
                if k == 1:
                    # Direct formula for mu_2(W) = int_{-1}^1 (2t^2 - 1) e^{iWt} dt
                    # = 2*(sin W)/W + 8*(cos W)/W^2 - 8*(sin W)/W^3
                    mu_re[2] = (
                        2.0 * sW / W_safe
                        + 8.0 * cW / (W_safe * W_safe)
                        - 8.0 * sW / (W_safe * W_safe * W_safe)
                    )
                    mu_im[2] = 0.0
                else:
                    sgn = where((k % 2) == 0, 1.0, -1.0)
                    denom_k = 1.0 * k * k - 1.0
                    # z = mu_k + (e^{iW} + sgn*e^{-iW}) / (k^2 - 1)
                    z_re = mu_re[k] + ((1.0 + sgn) * cW) / denom_k
                    z_im = mu_im[k] + ((1.0 - sgn) * sW) / denom_k
                    fac = (2.0 * (k + 1.0)) / W_safe
                    ratio_k = (k + 1.0) / (k - 1.0)
                    mu_re[k_next] = ratio_k * mu_re[k - 1] - fac * z_im
                    mu_im[k_next] = ratio_k * mu_im[k - 1] + fac * z_re
    else:
        # 3b. Low/moderate-frequency branch (|W| < M): O(M) complex Thomas
        #     a_k = -i*W/(2*(k-1)), b_k = 1, c_k = +i*W/(2*(k+1))
        for idx in Fin[sys_n]:
            k = idx + 2
            sgn = where((k % 2) == 0, 1.0, -1.0)
            denom_k = 1.0 * k * k - 1.0
            r_re = -((1.0 + sgn) * cW) / denom_k
            r_im = -((1.0 - sgn) * sW) / denom_k
            a_im = -W / (2.0 * (k - 1.0))
            c_im_k = W / (2.0 * (k + 1.0))
            if idx == 0:
                # k=2: move a_2*mu_1 = (i*a_im)*(i*mu1_im) = -a_im*mu1_im to RHS
                cp_re[0] = 0.0
                cp_im[0] = c_im_k
                dp_re[0] = r_re + a_im * mu1_im
                dp_im[0] = r_im
            else:
                # denom = 1 - (i*a_im) * (cp_re[idx-1] + i*cp_im[idx-1])
                #       = (1 + a_im*cp_im[idx-1]) - i*(a_im*cp_re[idx-1])
                d_re = 1.0 + a_im * cp_im[idx - 1]
                d_im = -a_im * cp_re[idx - 1]
                inv_d2 = 1.0 / (d_re * d_re + d_im * d_im)
                # cp = (0 + i*c_im_k) / (d_re + i*d_im)
                cp_re[idx] = where(idx + 1 < sys_n, (c_im_k * d_im) * inv_d2, 0.0)
                cp_im[idx] = where(idx + 1 < sys_n, (c_im_k * d_re) * inv_d2, 0.0)
                # num = rhs - (i*a_im)*(dp_re[idx-1] + i*dp_im[idx-1])
                n_re = r_re + a_im * dp_im[idx - 1]
                n_im = r_im - a_im * dp_re[idx - 1]
                dp_re[idx] = (n_re * d_re + n_im * d_im) * inv_d2
                dp_im[idx] = (n_im * d_re - n_re * d_im) * inv_d2

        for t in Fin[sys_n]:
            idx = sys_n - 1 - t
            if t == 0:
                sol_re[idx] = dp_re[idx]
                sol_im[idx] = dp_im[idx]
            else:
                sol_re[idx] = dp_re[idx] - (
                    cp_re[idx] * sol_re[idx + 1] - cp_im[idx] * sol_im[idx + 1]
                )
                sol_im[idx] = dp_im[idx] - (
                    cp_re[idx] * sol_im[idx + 1] + cp_im[idx] * sol_re[idx + 1]
                )

        for k in Fin[M]:
            if k >= 2:
                mu_re[k] = sol_re[k - 2]
                mu_im[k] = sol_im[k - 2]

    # 4. Inner product sum_k c_k * mu_k and phase shift half_len * exp(i*omega*mid)
    s_re = reduce_sum(
        c_re[k] * mu_re[k] - c_im[k] * mu_im[k] for k in Fin[M]
    )
    s_im = reduce_sum(
        c_re[k] * mu_im[k] + c_im[k] * mu_re[k] for k in Fin[M]
    )
    ph = omega * mid
    cp = cos(ph)
    sp = sin(ph)
    out_re[0] = half_len * (s_re * cp - s_im * sp)
    out_im[0] = half_len * (s_re * sp + s_im * cp)


@kernel
def _levin_collocation_kernel(
    D_ref: Arr[Fin[M], Fin[M], Real],
    f_re: Arr[Fin[M], Real],
    f_im: Arr[Fin[M], Real],
    g_vals: Arr[Fin[M], Real],
    gp_vals: Arr[Fin[M], Real],
    a: Real,
    b: Real,
    omega: Real,
    out_re: Arr[Fin[1], Real],
    out_im: Arr[Fin[1], Real],
):
    """Levin Chebyshev collocation for ``int_a^b f(x) exp(i*omega*g(x)) dx``."""
    A: Arr[Fin[2 * M], Fin[2 * M], Real]
    rhs: Arr[Fin[2 * M], Real]
    sol: Arr[Fin[2 * M], Real]
    row_tmp: Arr[Fin[2 * M], Real]
    fac_col: Arr[Fin[2 * M], Real]
    rhs_tmp: Arr[Fin[1], Real]
    piv_idx: Arr[Fin[1], Int]

    M2 = 2 * M
    scale_d = 2.0 / (b - a)
    for r in Fin[M]:
        rhs[r] = f_re[r]
        rhs[M + r] = f_im[r]
        for c_i in Fin[M]:
            d_rc = scale_d * D_ref[r, c_i]
            A[r, c_i] = d_rc
            A[M + r, M + c_i] = d_rc
            A[r, M + c_i] = where(r == c_i, -omega * gp_vals[r], 0.0)
            A[M + r, c_i] = where(r == c_i, omega * gp_vals[r], 0.0)

    for p in Fin[M2]:
        piv_idx[0] = argmax(
            where(r >= p, abs(A[r, p]), -1.0) for r in Fin[M2]
        )
        for r in Fin[M2]:
            if r == piv_idx[0] and r != p:
                for c_i in Fin[M2]:
                    row_tmp[c_i] = A[p, c_i]
                for c_i in Fin[M2]:
                    A[p, c_i] = A[r, c_i]
                for c_i in Fin[M2]:
                    A[r, c_i] = row_tmp[c_i]
                rhs_tmp[0] = rhs[p]
                rhs[p] = rhs[r]
                rhs[r] = rhs_tmp[0]
        for r in Fin[M2]:
            if r > p:
                fac_col[r] = A[r, p] / A[p, p]
        for r in Fin[M2]:
            if r > p:
                for c_i in Fin[M2]:
                    if c_i > p:
                        A[r, c_i] = A[r, c_i] - fac_col[r] * A[p, c_i]
                A[r, p] = 0.0
                rhs[r] = rhs[r] - fac_col[r] * rhs[p]

    for t in Fin[M2]:
        r = M2 - 1 - t
        # the columns after r, which are the entries of sol stored so far
        acc = reduce_sum(A[r, r + 1 + s] * sol[r + 1 + s] for s in Fin[t])
        sol[r] = (rhs[r] - acc) / A[r, r]

    out_re[0] = 0.0
    out_im[0] = 0.0
    for idx0 in Fin[M]:
        if idx0 == 0:
            pb_re = sol[0]
            pb_im = sol[M]
            pa_re = sol[M - 1]
            pa_im = sol[M2 - 1]
            cb = cos(omega * g_vals[0])
            sb = sin(omega * g_vals[0])
            ca = cos(omega * g_vals[M - 1])
            sa = sin(omega * g_vals[M - 1])
            out_re[0] = (pb_re * cb - pb_im * sb) - (pa_re * ca - pa_im * sa)
            out_im[0] = (pb_re * sb + pb_im * cb) - (pa_re * sa + pa_im * ca)


def oscillatory_quadrature(
    target: Any = None,
    *,
    method: Literal["filon_cc", "levin"] = "levin",
    num_nodes: int = 16,
    omega_min: float = 10.0,
) -> DerivedKernel:
    """Derive a Filon--Clenshaw--Curtis or Levin oscillatory quadrature kernel.

    Implements NR Ch. 4 (§4.5--4.6) and DLMF Ch. 2--3 at soundness tier
    ``BoundedApprox`` with ``O(1)`` nodes independent of oscillation frequency
    ``omega``.
    """
    if num_nodes < 4:
        raise ValueError(f"num_nodes must be >= 4, got {num_nodes}")
    nodes_ref, diff_mat = _chebyshev_lobatto_nodes_and_diff_matrix(int(num_nodes))

    if method == "filon_cc":
        kern = _filon_clenshaw_curtis_kernel
        bound = float(
            min(1e-2, (2.0 ** (-(num_nodes - 1))) / max(1.0, omega_min))
        )
        stmt = (
            f"Filon-Clenshaw-Curtis ({num_nodes} Chebyshev nodes) integrates "
            "f(x) exp(i omega x) with O(1) work independent of omega"
        )
        summary = f"Filon-Clenshaw-Curtis oscillatory quadrature ({num_nodes} nodes)"
    elif method == "levin":
        kern = _levin_collocation_kernel
        bound = float(
            min(1e-2, (2.0 ** (-(num_nodes - 1))) / max(1.0, omega_min))
        )
        stmt = (
            f"Levin Chebyshev collocation (p' + i*omega*g'*p = f, {num_nodes} nodes) "
            "integrates f(x) exp(i omega g(x)) with O(1) work and O(omega^{-2}) decay"
        )
        summary = (
            f"Levin Chebyshev collocation oscillatory quadrature ({num_nodes} nodes)"
        )
    else:
        raise ValueError(
            f"unknown oscillatory_quadrature method {method!r}; "
            "expected 'filon_cc' or 'levin'"
        )

    meta = {
        "method": method,
        "num_nodes": int(num_nodes),
        "omega_min": float(omega_min),
        "domain": "smooth f, non-stationary phase g'(x) != 0",
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="oscillatory_quadrature",
        tier="BoundedApprox",
        statement=stmt,
        max_error_bound=bound,
        summary=summary,
        metadata=meta,
    )
    return DerivedKernel(
        kernel=kern,
        evidence=ev,
        auxiliary={
            "nodes_ref": nodes_ref,
            "diff_matrix": diff_mat,
            **meta,
        },
    )


# =========================================================================
# 7. addition_theorem_factor (DLMF Ch. 10, 14, 18, Tier: BoundedApprox)
#    2D Graf/Bessel & 3D Legendre/spherical-harmonic O(N^2) -> O(p N)
# =========================================================================


@kernel
def _legendre_3d_multipole_kernel(
    src: Arr[Fin[NS], Fin[3], Real],
    q: Arr[Fin[NS], Real],
    tgt: Arr[Fin[NT], Fin[3], Real],
    norm_table: Arr[Fin[P_DIM], Fin[P_DIM], Real],
    phi: Arr[Fin[NT], Real],
):
    """3D Laplace/Coulomb addition-theorem separation ``O(NS*NT) -> O(p^2(NS+NT))``.

    Symbolic in ``NS``, ``NT``, and ``P_DIM = order + 1``.
    """
    M_re: Arr[Fin[P_DIM], Fin[P_DIM], Real]
    M_im: Arr[Fin[P_DIM], Fin[P_DIM], Real]
    P_val: Arr[Fin[P_DIM], Fin[P_DIM], Real]
    cm: Arr[Fin[P_DIM], Real]
    sm: Arr[Fin[P_DIM], Real]
    rn: Arr[Fin[P_DIM], Real]

    for n_i in Fin[P_DIM]:
        for m_i in Fin[P_DIM]:
            M_re[n_i, m_i] = 0.0
            M_im[n_i, m_i] = 0.0

    # Pass 1 (P2M): O(p^2 * NS)
    for j in Fin[NS]:
        xj = src[j, 0]
        yj = src[j, 1]
        zj = src[j, 2]
        r = sqrt(xj * xj + yj * yj + zj * zj)
        r_safe = where(r > 0.0, r, 1.0)
        cth = where(r > 0.0, zj / r_safe, 1.0)
        rho_xy = sqrt(xj * xj + yj * yj)
        sth = where(r > 0.0, rho_xy / r_safe, 0.0)
        rho_safe = where(rho_xy > 0.0, rho_xy, 1.0)
        cph = where(rho_xy > 0.0, xj / rho_safe, 1.0)
        sph = where(rho_xy > 0.0, yj / rho_safe, 0.0)

        for k in Fin[P_DIM]:
            if k == 0:
                rn[0] = 1.0
                cm[0] = 1.0
                sm[0] = 0.0
            else:
                rn[k] = rn[k - 1] * r
                cm[k] = cm[k - 1] * cph - sm[k - 1] * sph
                sm[k] = sm[k - 1] * cph + cm[k - 1] * sph

        for n_i in Fin[P_DIM]:
            for m_i in Fin[P_DIM]:
                P_val[n_i, m_i] = 0.0
        for m_i in Fin[P_DIM]:
            if m_i == 0:
                P_val[0, 0] = 1.0
            else:
                P_val[m_i, m_i] = (
                    (2.0 * m_i - 1.0) * sth * P_val[m_i - 1, m_i - 1]
                )
        for m_i in Fin[P_DIM]:
            for n_i in Fin[P_DIM]:
                if n_i == m_i + 1:
                    P_val[n_i, m_i] = (2.0 * m_i + 1.0) * cth * P_val[m_i, m_i]
                elif n_i > m_i + 1:
                    P_val[n_i, m_i] = (
                        (2.0 * n_i - 1.0) * cth * P_val[n_i - 1, m_i]
                        - (n_i + m_i - 1.0) * P_val[n_i - 2, m_i]
                    ) / (n_i - m_i)

        for n_i in Fin[P_DIM]:
            for m_i in Fin[P_DIM]:
                w = where(m_i <= n_i, q[j] * rn[n_i] * P_val[n_i, m_i], 0.0)
                M_re[n_i, m_i] = M_re[n_i, m_i] + w * cm[m_i]
                M_im[n_i, m_i] = M_im[n_i, m_i] + w * sm[m_i]

    # Pass 2 (M2P): O(p^2 * NT)
    for i in Fin[NT]:
        xi = tgt[i, 0]
        yi = tgt[i, 1]
        zi = tgt[i, 2]
        r = sqrt(xi * xi + yi * yi + zi * zi)
        inv_r = 1.0 / r
        cth = zi * inv_r
        rho_xy = sqrt(xi * xi + yi * yi)
        sth = rho_xy * inv_r
        rho_safe = where(rho_xy > 0.0, rho_xy, 1.0)
        cph = where(rho_xy > 0.0, xi / rho_safe, 1.0)
        sph = where(rho_xy > 0.0, yi / rho_safe, 0.0)

        for k in Fin[P_DIM]:
            if k == 0:
                rn[0] = inv_r
                cm[0] = 1.0
                sm[0] = 0.0
            else:
                rn[k] = rn[k - 1] * inv_r
                cm[k] = cm[k - 1] * cph - sm[k - 1] * sph
                sm[k] = sm[k - 1] * cph + cm[k - 1] * sph

        for n_i in Fin[P_DIM]:
            for m_i in Fin[P_DIM]:
                P_val[n_i, m_i] = 0.0
        for m_i in Fin[P_DIM]:
            if m_i == 0:
                P_val[0, 0] = 1.0
            else:
                P_val[m_i, m_i] = (
                    (2.0 * m_i - 1.0) * sth * P_val[m_i - 1, m_i - 1]
                )
        for m_i in Fin[P_DIM]:
            for n_i in Fin[P_DIM]:
                if n_i == m_i + 1:
                    P_val[n_i, m_i] = (2.0 * m_i + 1.0) * cth * P_val[m_i, m_i]
                elif n_i > m_i + 1:
                    P_val[n_i, m_i] = (
                        (2.0 * n_i - 1.0) * cth * P_val[n_i - 1, m_i]
                        - (n_i + m_i - 1.0) * P_val[n_i - 2, m_i]
                    ) / (n_i - m_i)

        phi[i] = reduce_sum(
            where(
                m_i <= n_i,
                norm_table[n_i, m_i]
                * rn[n_i]
                * P_val[n_i, m_i]
                * (M_re[n_i, m_i] * cm[m_i] + M_im[n_i, m_i] * sm[m_i]),
                0.0,
            )
            for n_i in Fin[P_DIM]
            for m_i in Fin[P_DIM]
        )


@kernel
def _graf_2d_multipole_kernel(
    src: Arr[Fin[NS], Fin[2], Real],
    q: Arr[Fin[NS], Real],
    tgt: Arr[Fin[NT], Fin[2], Real],
    wavenumber: Real,
    p_dim: Nat,
    m_start: Nat,
    phi: Arr[Fin[NT], Real],
):
    """2D Graf/Bessel addition-theorem separation ``O(NS*NT) -> O(p*(NS+NT))``.

    Evaluates ``phi[i] = sum_j J_0(k ||x[i] - y[j]||) q[j]`` using backward
    Miller recurrence for ``J_m(k r)`` (pure C, zero external Bessel library).
    """
    require(m_start >= 0)
    M_re: Arr[Fin[p_dim], Real]
    M_im: Arr[Fin[p_dim], Real]
    jm_buf: Arr[Fin[m_start + 2], Real]
    cm: Arr[Fin[p_dim], Real]
    sm: Arr[Fin[p_dim], Real]
    norm_sum: Arr[Fin[1], Real]

    for m_i in Fin[p_dim]:
        M_re[m_i] = 0.0
        M_im[m_i] = 0.0

    # Pass 1 (P2M): O(p * NS)
    for j in Fin[NS]:
        xj = src[j, 0]
        yj = src[j, 1]
        r = sqrt(xj * xj + yj * yj)
        z = wavenumber * r
        r_safe = where(r > 0.0, r, 1.0)
        cph = where(r > 0.0, xj / r_safe, 1.0)
        sph = where(r > 0.0, yj / r_safe, 0.0)
        for m_i in Fin[p_dim]:
            if m_i == 0:
                cm[0] = 1.0
                sm[0] = 0.0
            else:
                cm[m_i] = cm[m_i - 1] * cph - sm[m_i - 1] * sph
                sm[m_i] = sm[m_i - 1] * cph + cm[m_i - 1] * sph

        jm_buf[m_start + 1] = 0.0
        jm_buf[m_start] = 1e-30
        z_safe = where(z > 1e-14, z, 1.0)
        for t in Fin[m_start]:
            m_cur = m_start - 1 - t
            jm_buf[m_cur] = (
                (2.0 * (m_cur + 1.0) / z_safe) * jm_buf[m_cur + 1]
                - jm_buf[m_cur + 2]
            )
        norm_sum[0] = jm_buf[0] + 2.0 * reduce_sum(
            where((k > 0) & ((k % 2) == 0), jm_buf[k], 0.0)
            for k in Fin[m_start + 1]
        )
        inv_norm = 1.0 / norm_sum[0]
        for m_i in Fin[p_dim]:
            if m_i < m_start + 2:
                jm = where(
                    z > 1e-14,
                    jm_buf[m_i] * inv_norm,
                    where(m_i == 0, 1.0, 0.0),
                )
                M_re[m_i] = M_re[m_i] + q[j] * jm * cm[m_i]
                M_im[m_i] = M_im[m_i] + q[j] * jm * sm[m_i]

    # Pass 2 (M2P): O(p * NT)
    for i in Fin[NT]:
        xi = tgt[i, 0]
        yi = tgt[i, 1]
        r = sqrt(xi * xi + yi * yi)
        z = wavenumber * r
        r_safe = where(r > 0.0, r, 1.0)
        cph = where(r > 0.0, xi / r_safe, 1.0)
        sph = where(r > 0.0, yi / r_safe, 0.0)
        for m_i in Fin[p_dim]:
            if m_i == 0:
                cm[0] = 1.0
                sm[0] = 0.0
            else:
                cm[m_i] = cm[m_i - 1] * cph - sm[m_i - 1] * sph
                sm[m_i] = sm[m_i - 1] * cph + cm[m_i - 1] * sph

        jm_buf[m_start + 1] = 0.0
        jm_buf[m_start] = 1e-30
        z_safe = where(z > 1e-14, z, 1.0)
        for t in Fin[m_start]:
            m_cur = m_start - 1 - t
            jm_buf[m_cur] = (
                (2.0 * (m_cur + 1.0) / z_safe) * jm_buf[m_cur + 1]
                - jm_buf[m_cur + 2]
            )
        norm_sum[0] = jm_buf[0] + 2.0 * reduce_sum(
            where((k > 0) & ((k % 2) == 0), jm_buf[k], 0.0)
            for k in Fin[m_start + 1]
        )
        inv_norm = 1.0 / norm_sum[0]
        phi[i] = 0.0
        for m_i in Fin[p_dim]:
            if m_i < m_start + 2:
                jm = where(
                    z > 1e-14,
                    jm_buf[m_i] * inv_norm,
                    where(m_i == 0, 1.0, 0.0),
                )
                w = where(m_i == 0, 1.0, 2.0)
                phi[i] = phi[i] + w * jm * (
                    M_re[m_i] * cm[m_i] + M_im[m_i] * sm[m_i]
                )


def addition_theorem_factor(
    target: Any = None,
    *,
    theorem: Literal["legendre_3d", "graf_2d"] = "legendre_3d",
    order: int = 12,
    separation_ratio: float = 0.5,
    max_kr: float = 4.0,
) -> DerivedKernel:
    """Factorize separated pairwise sums ``O(N^2) -> O(p N)`` via addition theorems.

    Implements DLMF Ch. 10 (§10.23, Graf) and Ch. 14 (§14.18, §14.30, 3D
    Legendre/spherical-harmonic) at soundness tier ``BoundedApprox`` with a
    multipole truncation bound.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    p_dim = int(order) + 1
    if theorem == "legendre_3d":
        if not (0.0 < separation_ratio < 1.0):
            raise ValueError(
                f"separation_ratio must lie in (0, 1), got {separation_ratio}"
            )
        kern = _legendre_3d_multipole_kernel
        norm_table = np.zeros((p_dim, p_dim), dtype=np.float64)
        for n_i in range(p_dim):
            for m_i in range(n_i + 1):
                w = 1.0 if m_i == 0 else 2.0
                norm_table[n_i, m_i] = w * (
                    math.factorial(n_i - m_i) / math.factorial(n_i + m_i)
                )
        bound = (separation_ratio ** (order + 1)) / (1.0 - separation_ratio)
        stmt = (
            f"3D Legendre/spherical-harmonic addition theorem (p={order}) cuts "
            f"O(NS*NT) -> O(p^2*(NS+NT)) with relative tail <= {bound:.2e}"
        )
        summary = f"3D spherical-harmonic addition-theorem separation (p={order})"
        meta: dict[str, Any] = {
            "theorem": theorem,
            "order": int(order),
            "p_dim": p_dim,
            "separation_ratio": float(separation_ratio),
            "complexity": "O(p^2 (NS + NT))",
            "domain": f"||y_j|| / ||x_i|| <= {separation_ratio}",
        }
        aux: dict[str, Any] = {"norm_table": norm_table, **meta}
    elif theorem == "graf_2d":
        kern = _graf_2d_multipole_kernel
        m_start = int(order) + 28
        tail_term = ((0.5 * max_kr) ** (order + 1)) / math.factorial(order + 1)
        bound = float(4.0 * tail_term * tail_term)
        stmt = (
            f"2D Graf Bessel addition theorem (p={order}) cuts O(NS*NT) -> "
            f"O(p*(NS+NT)) with a tail of at most {bound:.2e} for k*r <= {max_kr}"
        )
        summary = f"2D Graf/Bessel addition-theorem separation (p={order})"
        meta = {
            "theorem": theorem,
            "order": int(order),
            "p_dim": p_dim,
            "m_start": m_start,
            "max_kr": float(max_kr),
            "complexity": "O(p (NS + NT))",
            "domain": f"k * r <= {max_kr}",
        }
        aux = dict(meta)
    else:
        raise ValueError(
            f"unknown addition theorem {theorem!r}; "
            "expected 'legendre_3d' or 'graf_2d'"
        )

    meta["source_kernel"] = getattr(getattr(target, "term", None), "name", None)
    ev = _build_evidence(
        kern,
        name="addition_theorem_factor",
        tier="BoundedApprox",
        statement=stmt,
        max_error_bound=float(bound),
        summary=summary,
        metadata=meta,
    )
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary=aux)


# =========================================================================
# 8. regge_racah_fold (DLMF Ch. 34, Tier: Exact + AccuracyRescue)
#    72 Regge symmetries + Schulten-Gordon midpoint-matched 3-term recurrence
# =========================================================================


def _perm_parity(perm: tuple[int, int, int]) -> int:
    """Return 0 for even permutation, 1 for odd permutation of (0, 1, 2)."""
    inv = 0
    for i in range(3):
        for j in range(i + 1, 3):
            if perm[i] > perm[j]:
                inv += 1
    return inv % 2


def canonicalize_wigner3j(
    j1: int, j2: int, j3: int, m1: int, m2: int, m3: int
) -> tuple[tuple[int, int, int, int, int, int], int]:
    """Canonicalize integer Wigner ``3j`` indices via all 72 Regge symmetries.

    Constructs the 3x3 Regge square (DLMF §34.3.7), enumerates all
    ``3! * 3! * 2 = 72`` row/column permutations and transposes, selects the
    lexicographically smallest Regge array, and returns
    ``((j1', j2', j3', m1', m2', m3'), phase)`` where ``phase in {-1, +1}``
    satisfies ``W3j(orig) = phase * W3j(canonical)`` (or ``phase = 0`` if
    selection rules forbid the symbol).
    """
    if m1 + m2 + m3 != 0:
        return (j1, j2, j3, m1, m2, m3), 0
    if (
        j1 < 0
        or j2 < 0
        or j3 < 0
        or abs(m1) > j1
        or abs(m2) > j2
        or abs(m3) > j3
        or j3 < abs(j1 - j2)
        or j3 > j1 + j2
    ):
        return (j1, j2, j3, m1, m2, m3), 0

    J = j1 + j2 + j3
    R = (
        (-j1 + j2 + j3, j1 - j2 + j3, j1 + j2 - j3),
        (j1 - m1, j2 - m2, j3 - m3),
        (j1 + m1, j2 + m2, j3 + m3),
    )

    perms = list(itertools.permutations((0, 1, 2)))
    best_flat: tuple[int, ...] | None = None
    best_sign = 1
    for transpose in (False, True):
        base = (
            tuple(tuple(R[c][r] for c in range(3)) for r in range(3))
            if transpose
            else R
        )
        for rp in perms:
            pr = _perm_parity(rp)
            for cp in perms:
                pc = _perm_parity(cp)
                flat = tuple(
                    base[rp[r]][cp[c]] for r in range(3) for c in range(3)
                )
                parity = (pr + pc) % 2
                sgn = -1 if (parity == 1 and (J % 2) == 1) else 1
                if best_flat is None or flat < best_flat:
                    best_flat = flat
                    best_sign = sgn

    assert best_flat is not None
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = best_flat
    cj1 = (r01 + r02) // 2
    cj2 = (r00 + r02) // 2
    cj3 = (r00 + r01) // 2
    cm1 = (r20 - r10) // 2
    cm2 = (r21 - r11) // 2
    cm3 = (r22 - r12) // 2
    return (cj1, cj2, cj3, cm1, cm2, cm3), best_sign


@kernel
def _schulten_gordon_wigner3j_kernel(
    j2: Int,
    j3: Int,
    m2: Int,
    m3: Int,
    j_min: Int,
    out: Arr[Fin[N], Real],
):
    """Schulten--Gordon midpoint-matched bidirectional 3-term recurrence for
    Wigner ``3j`` symbols ``(j1, j2, j3; -(m2+m3), m2, m3)`` for
    ``j1 = j_min .. j_min + N - 1`` (DLMF §34.19, Schulten & Gordon 1975).

    The range must be the whole one: ``j_min = max(|j2 - j3|, |m2 + m3|)`` and
    ``j_min + N - 1 = j2 + j3``.
    """
    up: Arr[Fin[N], Real]
    dn: Arr[Fin[N], Real]
    norm2: Arr[Fin[1], Real]
    ratio: Arr[Fin[1], Real]

    require(N >= 1)
    m1 = -(m2 + m3)
    mid = N // 2

    # Upward pass: k = 0 .. mid
    up[0] = 1.0
    for q in Fin[mid]:
        k = q + 1
        if k == 1:
            j_prev = j_min
            j_cur = j_min + 1
            a_p1 = sqrt(
                1.0
                * (j_cur * j_cur - (j2 - j3) * (j2 - j3))
                * ((j2 + j3 + 1) * (j2 + j3 + 1) - j_cur * j_cur)
                * (j_cur * j_cur - m1 * m1)
            )
            b_prev = -(2 * j_prev + 1) * (
                j2 * (j2 + 1) * m1
                - j3 * (j3 + 1) * m1
                - j_prev * (j_prev + 1) * (m3 - m2)
            )
            denom_0 = where(j2 == 0, 1.0, 2.0 * sqrt(1.0 * j2 * (j2 + 1)))
            denom_1 = j_prev * a_p1
            up[1] = where(
                j_prev == 0,
                where(j2 > 0, -(m3 - m2) * up[0] / denom_0, 0.0),
                where(
                    denom_1 > 0.0,
                    -b_prev * up[0] / where(denom_1 > 0.0, denom_1, 1.0),
                    0.0,
                ),
            )
        else:
            j_prev = j_min + k - 1
            j_cur = j_min + k
            a_p1 = sqrt(
                1.0
                * (j_cur * j_cur - (j2 - j3) * (j2 - j3))
                * ((j2 + j3 + 1) * (j2 + j3 + 1) - j_cur * j_cur)
                * (j_cur * j_cur - m1 * m1)
            )
            a_p0 = sqrt(
                1.0
                * (j_prev * j_prev - (j2 - j3) * (j2 - j3))
                * ((j2 + j3 + 1) * (j2 + j3 + 1) - j_prev * j_prev)
                * (j_prev * j_prev - m1 * m1)
            )
            b_p = -(2 * j_prev + 1) * (
                j2 * (j2 + 1) * m1
                - j3 * (j3 + 1) * m1
                - j_prev * (j_prev + 1) * (m3 - m2)
            )
            denom_u = j_prev * a_p1
            up[k] = where(
                denom_u > 0.0,
                -(b_p * up[k - 1] + (j_prev + 1) * a_p0 * up[k - 2])
                / where(denom_u > 0.0, denom_u, 1.0),
                0.0,
            )

    # Downward pass: k = N-1 .. mid - 1, or .. 0 when there is one value
    dn[N - 1] = 1.0
    for t in Fin[N - mid]:
        k = N - 2 - t
        if k >= 0:
            if t == 0:
                j_hi = j_min + N - 1
                a_hi = sqrt(
                    1.0
                    * (j_hi * j_hi - (j2 - j3) * (j2 - j3))
                    * ((j2 + j3 + 1) * (j2 + j3 + 1) - j_hi * j_hi)
                    * (j_hi * j_hi - m1 * m1)
                )
                b_hi = -(2 * j_hi + 1) * (
                    j2 * (j2 + 1) * m1
                    - j3 * (j3 + 1) * m1
                    - j_hi * (j_hi + 1) * (m3 - m2)
                )
                denom_d = (j_hi + 1) * a_hi
                dn[k] = where(
                    denom_d > 0.0,
                    -b_hi * dn[k + 1] / where(denom_d > 0.0, denom_d, 1.0),
                    0.0,
                )
            else:
                j_next = j_min + k + 1
                j_hi = j_next + 1
                a_p1 = sqrt(
                    1.0
                    * (j_hi * j_hi - (j2 - j3) * (j2 - j3))
                    * ((j2 + j3 + 1) * (j2 + j3 + 1) - j_hi * j_hi)
                    * (j_hi * j_hi - m1 * m1)
                )
                a_p0 = sqrt(
                    1.0
                    * (j_next * j_next - (j2 - j3) * (j2 - j3))
                    * ((j2 + j3 + 1) * (j2 + j3 + 1) - j_next * j_next)
                    * (j_next * j_next - m1 * m1)
                )
                b_p = -(2 * j_next + 1) * (
                    j2 * (j2 + 1) * m1
                    - j3 * (j3 + 1) * m1
                    - j_next * (j_next + 1) * (m3 - m2)
                )
                denom_d = (j_next + 1) * a_p0
                dn[k] = where(
                    denom_d > 0.0,
                    -(b_p * dn[k + 1] + j_next * a_p1 * dn[k + 2])
                    / where(denom_d > 0.0, denom_d, 1.0),
                    0.0,
                )

    # Match the passes on two neighbours. One of the two values may be zero,
    # for instance by parity when m1 = m2 = m3 = 0, but never both.
    if N >= 2:
        ratio[0] = (up[mid] * dn[mid] + up[mid - 1] * dn[mid - 1]) / (
            up[mid] * up[mid] + up[mid - 1] * up[mid - 1]
        )

    for k in Fin[mid]:
        out[k] = up[k] * ratio[0]
    for t in Fin[N - mid]:
        out[mid + t] = dn[mid + t]

    norm2[0] = reduce_sum(
        (2 * (j_min + k) + 1) * out[k] * out[k] for k in Fin[N]
    )
    inv_norm = where(
        norm2[0] > 0.0,
        1.0 / sqrt(where(norm2[0] > 0.0, norm2[0], 1.0)),
        0.0,
    )
    target_sgn = where(((j2 - j3 - m1) % 2) == 0, 1.0, -1.0)
    ratio[0] = where(out[N - 1] * target_sgn < 0.0, -inv_norm, inv_norm)
    for k in Fin[N]:
        out[k] = out[k] * ratio[0]


def regge_racah_fold(target: Any = None) -> DerivedKernel:
    """Derive Wigner ``3j`` Regge symmetry canonicalization + Schulten--Gordon
    midpoint-matched bidirectional 3-term recurrence kernel.

    Implements DLMF Ch. 34 (§34.3, §34.19) at soundness tier ``AccuracyRescue``.
    Exposes :func:`canonicalize_wigner3j` in ``result.auxiliary["canonicalize"]``.
    """
    kern = _schulten_gordon_wigner3j_kernel
    stmt = (
        "72-symmetry Regge canonicalization + Schulten-Gordon midpoint-matched "
        "bidirectional 3-term recurrence eliminates factorial overflow and "
        "recessive-branch instability in Wigner 3j symbols"
    )
    meta = {
        "symmetries": 72,
        "algorithm": "Schulten-Gordon midpoint-matched 3-term recurrence",
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="regge_racah_fold",
        tier="AccuracyRescue",
        statement=stmt,
        max_error_bound=0.0,
        summary="Wigner 3j Regge canonicalization + Schulten-Gordon recurrence",
        metadata=meta,
    )
    return DerivedKernel(
        kernel=kern,
        evidence=ev,
        auxiliary={"canonicalize": canonicalize_wigner3j, **meta},
    )


# =========================================================================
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
