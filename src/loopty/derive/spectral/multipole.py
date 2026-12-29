# ruff: noqa: F821
"""Addition-theorem multipole separation and Wigner 3j Regge-Racah folding."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import numpy as np

from loopty import Arr, Fin, Int, Nat, Real, kernel, reduce_sum, require
from loopty.derive.structured import DerivedKernel, _build_evidence
from loopty.math import sqrt, where

from .ewald import (
    NS,
    NT,
    P_DIM,
    N,
)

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
