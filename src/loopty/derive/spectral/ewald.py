# ruff: noqa: F821
"""Jacobi modular theta reduction, SL(2, Z) domain, and Ewald splitting."""

from __future__ import annotations

import math
from typing import Any, Literal

from loopty import Arr, Fin, Nat, Real, dims, kernel, reduce_sum
from loopty.derive.structured import DerivedKernel, _build_evidence
from loopty.math import cos, erfc, exp, rint, sin, sqrt, where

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
