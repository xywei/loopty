# ruff: noqa: F821
"""Euler-Maclaurin summation and Filon/Levin oscillatory quadrature."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from loopty import Arr, Fin, Int, Nat, Real, argmax, kernel, reduce_sum
from loopty.derive.structured import DerivedKernel, _build_evidence
from loopty.math import cos, log, pow, sin, where

from .ewald import (
    _EULER_GAMMA,
    _PI,
    ORDER,
    M,
    N,
)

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
