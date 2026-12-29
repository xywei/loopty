# ruff: noqa: F821
"""Low-rank updates (Woodbury, Broyden, L-BFGS) and Toeplitz/Vandermonde."""

from __future__ import annotations

from typing import Any, Literal

from loopty import Arr, Fin, Int, Real, argmax, kernel, reduce_sum
from loopty.math import where

from .core import (
    DerivedKernel,
    K,
    M,
    N,
    _build_evidence,
)

#    - Cyclic tridiagonal Thomas O(N) via Sherman-Morrison corner split
#    - General rank-k Woodbury & rank-1 Sherman-Morrison
#    - Broyden rank-1 Jacobian & inverse-Jacobian updates
#    - L-BFGS two-loop recursion O(mN)
# =========================================================================


@kernel
def _cyclic_tridiag_thomas_kernel(
    a: Arr[Fin[N], Real],
    b: Arr[Fin[N], Real],
    c: Arr[Fin[N], Real],
    rhs: Arr[Fin[N], Real],
    x: Arr[Fin[N], Real],
):
    """O(N) cyclic (periodic) tridiagonal solver via Sherman--Morrison split.

    Matrix layout (NR §2.7.4):
    - ``a[1..N-1]``: subdiagonal, ``a[0] = alpha = A[N-1, 0]`` (bottom-left corner)
    - ``b[0..N-1]``: main diagonal
    - ``c[0..N-2]``: superdiagonal, ``c[N-1] = beta = A[0, N-1]`` (top-right corner)
    """
    bb: Arr[Fin[N], Real]
    cp: Arr[Fin[N], Real]
    dp: Arr[Fin[N], Real]
    zp: Arr[Fin[N], Real]
    y: Arr[Fin[N], Real]
    z: Arr[Fin[N], Real]
    gam: Arr[Fin[1], Real]
    fact: Arr[Fin[1], Real]

    for i in Fin[N]:
        if i == 0:
            gam[0] = where(b[0] == 0.0, -1.0, -b[0])

    for i in Fin[N]:
        if i == 0:
            bb[i] = b[0] - gam[0]
        elif i == N - 1:
            bb[i] = b[N - 1] - (a[0] * c[N - 1]) / gam[0]
        else:
            bb[i] = b[i]

    # Single shared Thomas forward sweep for both RHS r and rank-1 vector u
    # where u = [gamma, 0, ..., 0, alpha]^T.
    for i in Fin[N]:
        u_i = where(i == 0, gam[0], where(i == N - 1, a[0], 0.0))
        if i == 0:
            cp[i] = c[0] / bb[0]
            dp[i] = rhs[0] / bb[0]
            zp[i] = u_i / bb[0]
        else:
            denom = bb[i] - a[i] * cp[i - 1]
            cp[i] = where(i < N - 1, c[i] / denom, 0.0)
            dp[i] = (rhs[i] - a[i] * dp[i - 1]) / denom
            zp[i] = (u_i - a[i] * zp[i - 1]) / denom

    # Back-substitution for y = A_tilde^{-1} rhs and z = A_tilde^{-1} u
    for t in Fin[N]:
        idx = N - 1 - t
        if t == 0:
            y[idx] = dp[idx]
            z[idx] = zp[idx]
        else:
            y[idx] = dp[idx] - cp[idx] * y[idx + 1]
            z[idx] = zp[idx] - cp[idx] * z[idx + 1]

    # Sherman-Morrison combination with v = [1, 0, ..., 0, beta / gamma]^T
    for i in Fin[N]:
        if i == 0:
            fact[0] = (y[0] + c[N - 1] * y[N - 1] / gam[0]) / (
                1.0 + z[0] + c[N - 1] * z[N - 1] / gam[0]
            )
    for i in Fin[N]:
        x[i] = y[i] - fact[0] * z[i]


@kernel
def _sherman_morrison_rank1_kernel(
    y: Arr[Fin[N], Real],
    z: Arr[Fin[N], Real],
    v: Arr[Fin[N], Real],
    x: Arr[Fin[N], Real],
):
    """Sherman--Morrison rank-1 update: ``x = y - ((v^T y) / (1 + v^T z)) z``.

    Inputs ``y = A^{-1} b`` and ``z = A^{-1} u`` yield ``(A + u v^T)^{-1} b``.
    """
    vy: Arr[Fin[1], Real]
    vz: Arr[Fin[1], Real]
    vy[0] = reduce_sum(v[j] * y[j] for j in Fin[N])
    vz[0] = reduce_sum(v[j] * z[j] for j in Fin[N])
    scale = vy[0] / (1.0 + vz[0])
    for i in Fin[N]:
        x[i] = y[i] - scale * z[i]


@kernel
def _woodbury_rank_k_kernel(
    y: Arr[Fin[N], Real],
    Z: Arr[Fin[N], Fin[K], Real],
    V: Arr[Fin[N], Fin[K], Real],
    C_inv: Arr[Fin[K], Fin[K], Real],
    x: Arr[Fin[N], Real],
):
    """General rank-k Sherman--Morrison--Woodbury solve.

    Given ``y = A^{-1} b`` and ``Z = A^{-1} U``, solves the ``K x K`` Schur
    capacitance system ``(C^{-1} + V^T Z) w = V^T y`` via partial-pivoting
    Gaussian elimination and outputs ``x = y - Z w = (A + U C V^T)^{-1} b``.
    """
    S: Arr[Fin[K], Fin[K], Real]
    rhs_k: Arr[Fin[K], Real]
    w: Arr[Fin[K], Real]
    row_tmp: Arr[Fin[K], Real]
    fac_col: Arr[Fin[K], Real]
    rhs_tmp: Arr[Fin[1], Real]
    piv_idx: Arr[Fin[1], Int]

    # Assemble capacitance matrix S = C_inv + V^T Z and rhs_k = V^T y
    for p in Fin[K]:
        rhs_k[p] = reduce_sum(V[i, p] * y[i] for i in Fin[N])
        for q in Fin[K]:
            S[p, q] = C_inv[p, q] + reduce_sum(V[i, p] * Z[i, q] for i in Fin[N])

    # Partial-pivoting Gaussian elimination on K x K Schur system
    for k in Fin[K]:
        piv_idx[0] = argmax(
            where(r >= k, abs(S[r, k]), -1.0) for r in Fin[K]
        )
        for r in Fin[K]:
            if r == piv_idx[0] and r != k:
                for q in Fin[K]:
                    row_tmp[q] = S[k, q]
                for q in Fin[K]:
                    S[k, q] = S[r, q]
                for q in Fin[K]:
                    S[r, q] = row_tmp[q]
                rhs_tmp[0] = rhs_k[k]
                rhs_k[k] = rhs_k[r]
                rhs_k[r] = rhs_tmp[0]
        for r in Fin[K]:
            if r > k:
                fac_col[r] = S[r, k] / S[k, k]
        for r in Fin[K]:
            if r > k:
                for q in Fin[K]:
                    if q > k:
                        S[r, q] = S[r, q] - fac_col[r] * S[k, q]
                S[r, k] = 0.0
                rhs_k[r] = rhs_k[r] - fac_col[r] * rhs_k[k]

    # Back-substitution for w
    for t in Fin[K]:
        p = K - 1 - t
        # the columns after p, which are the entries of w stored so far
        acc = reduce_sum(S[p, p + 1 + s] * w[p + 1 + s] for s in Fin[t])
        w[p] = (rhs_k[p] - acc) / S[p, p]

    # Final rank-k update: x = y - Z w
    for i in Fin[N]:
        x[i] = y[i] - reduce_sum(Z[i, q] * w[q] for q in Fin[K])


@kernel
def _broyden_jacobian_kernel(
    B: Arr[Fin[N], Fin[N], Real],
    dx: Arr[Fin[N], Real],
    df: Arr[Fin[N], Real],
    B_out: Arr[Fin[N], Fin[N], Real],
):
    """Good Broyden rank-1 quasi-Newton Jacobian update (NR §9.7).

    ``B_out = B + ((df - B dx) dx^T) / (dx^T dx)``.
    """
    denom: Arr[Fin[1], Real]
    resid: Arr[Fin[N], Real]
    denom[0] = reduce_sum(dx[j] * dx[j] for j in Fin[N])
    for i in Fin[N]:
        resid[i] = df[i] - reduce_sum(B[i, j] * dx[j] for j in Fin[N])
    for i in Fin[N]:
        for j in Fin[N]:
            B_out[i, j] = B[i, j] + (resid[i] * dx[j]) / denom[0]


@kernel
def _broyden_inverse_kernel(
    H: Arr[Fin[N], Fin[N], Real],
    dx: Arr[Fin[N], Real],
    df: Arr[Fin[N], Real],
    H_out: Arr[Fin[N], Fin[N], Real],
):
    """Good Broyden inverse-Jacobian update via Sherman--Morrison (NR §9.7).

    ``H_out = H + ((dx - H df) (dx^T H)) / (dx^T H df)``.
    """
    u: Arr[Fin[N], Real]
    v: Arr[Fin[N], Real]
    denom: Arr[Fin[1], Real]
    for i in Fin[N]:
        u[i] = dx[i] - reduce_sum(H[i, j] * df[j] for j in Fin[N])
    for j in Fin[N]:
        v[j] = reduce_sum(dx[i] * H[i, j] for i in Fin[N])
    denom[0] = reduce_sum(v[j] * df[j] for j in Fin[N])
    for i in Fin[N]:
        for j in Fin[N]:
            H_out[i, j] = H[i, j] + (u[i] * v[j]) / denom[0]


@kernel
def _lbfgs_two_loop_kernel(
    S: Arr[Fin[M], Fin[N], Real],
    Y: Arr[Fin[M], Fin[N], Real],
    rho: Arr[Fin[M], Real],
    g: Arr[Fin[N], Real],
    r: Arr[Fin[N], Real],
):
    """L-BFGS two-loop recursion computing ``r = H_m g`` in ``O(m N)`` FLOPs.

    Parameters
    ----------
    S:
        Step history ``s_k = x_{k+1} - x_k`` of shape ``(M, N)`` (oldest -> newest).
    Y:
        Gradient-difference history ``y_k = g_{k+1} - g_k`` of shape ``(M, N)``.
    rho:
        Curvature reciprocals ``rho_k = 1 / (y_k^T s_k)`` of shape ``(M,)``.
    g:
        Current gradient vector of shape ``(N,)``.
    r:
        Output inverse-Hessian-vector product ``H_m g`` of shape ``(N,)``.
    """
    q: Arr[Fin[N], Real]
    alpha: Arr[Fin[M], Real]
    dot_buf: Arr[Fin[1], Real]
    gamma_buf: Arr[Fin[1], Real]

    for j in Fin[N]:
        q[j] = g[j]

    # Backward pass: k = M-1 down to 0
    for t in Fin[M]:
        k = M - 1 - t
        dot_buf[0] = rho[k] * reduce_sum(S[k, j] * q[j] for j in Fin[N])
        alpha[k] = dot_buf[0]
        for j in Fin[N]:
            q[j] = q[j] - alpha[k] * Y[k, j]

    # Initial Hessian scaling gamma = (s_{M-1}^T y_{M-1}) / (y_{M-1}^T y_{M-1})
    gamma_buf[0] = 1.0
    for k in Fin[M]:
        if k == M - 1:
            sy = reduce_sum(S[k, j] * Y[k, j] for j in Fin[N])
            yy = reduce_sum(Y[k, j] * Y[k, j] for j in Fin[N])
            gamma_buf[0] = where(yy > 0.0, sy / yy, 1.0)
    for j in Fin[N]:
        r[j] = gamma_buf[0] * q[j]

    # Forward pass: k = 0 up to M-1
    for k in Fin[M]:
        dot_buf[0] = rho[k] * reduce_sum(Y[k, j] * r[j] for j in Fin[N])
        for j in Fin[N]:
            r[j] = r[j] + S[k, j] * (alpha[k] - dot_buf[0])


def low_rank_update(
    target: Any = None,
    *,
    mode: Literal[
        "woodbury",
        "sherman_morrison",
        "cyclic_tridiag",
        "broyden",
        "broyden_inverse",
        "lbfgs",
    ] = "woodbury",
) -> DerivedKernel:
    """Derive a Sherman--Morrison--Woodbury / low-rank update Loopty ``@kernel``.

    Implements NR Ch. 2 (§2.7.3--2.7.4), Ch. 9 (§9.7), and Ch. 10 (§10.7) at
    soundness tier ``Exact``.

    Parameters
    ----------
    target:
        Optional source Loopty ``@kernel`` being rewritten (recorded in
        evidence provenance) or ``None`` for direct synthesis.
    mode:
        Specialization to emit:
        - ``"woodbury"``: general rank-$k$ ``(A + U C V^T)^{-1} b`` solver
        - ``"sherman_morrison"``: rank-1 ``(A + u v^T)^{-1} b`` update
        - ``"cyclic_tridiag"``: $O(N)$ periodic tridiagonal Thomas solver
        - ``"broyden"``: Good Broyden rank-1 Jacobian update
        - ``"broyden_inverse"``: Good Broyden rank-1 inverse-Jacobian update
        - ``"lbfgs"``: $O(mN)$ L-BFGS two-loop inverse-Hessian-vector product
    """
    specs: dict[str, tuple[Any, str, str, str]] = {
        "woodbury": (
            _woodbury_rank_k_kernel,
            (
                "(A + U C V^T)^{-1} b = A^{-1} b - "
                "A^{-1} U (C^{-1} + V^T A^{-1} U)^{-1} V^T A^{-1} b"
            ),
            "O(k^2 N + k^3)",
            (
                "General rank-k Sherman-Morrison-Woodbury solver with "
                "partial-pivoting Schur solve"
            ),
        ),
        "sherman_morrison": (
            _sherman_morrison_rank1_kernel,
            "(A + u v^T)^{-1} b = y - ((v^T y) / (1 + v^T z)) z",
            "O(N)",
            "Rank-1 Sherman-Morrison update kernel",
        ),
        "cyclic_tridiag": (
            _cyclic_tridiag_thomas_kernel,
            (
                "A_cyclic = A_tridiag + u v^T => O(N) two-sweep cyclic Thomas "
                "via Sherman-Morrison"
            ),
            "O(N)",
            "O(N) periodic (cyclic) tridiagonal Thomas solver via rank-1 corner split",
        ),
        "broyden": (
            _broyden_jacobian_kernel,
            (
                "B_{k+1} = B_k + ((df - B_k dx) dx^T) / (dx^T dx), "
                "satisfying B_{k+1} dx = df"
            ),
            "O(N^2)",
            "Good Broyden rank-1 quasi-Newton Jacobian update",
        ),
        "broyden_inverse": (
            _broyden_inverse_kernel,
            (
                "H_{k+1} = H_k + ((dx - H_k df) (dx^T H_k)) / (dx^T H_k df), "
                "satisfying H_{k+1} df = dx"
            ),
            "O(N^2)",
            "Good Broyden rank-1 inverse-Jacobian update via Sherman-Morrison",
        ),
        "lbfgs": (
            _lbfgs_two_loop_kernel,
            (
                "r = H_m g via Nocedal two-loop recursion "
                "(algebraically identical to m-step BFGS)"
            ),
            "O(m N)",
            "Matrix-free L-BFGS two-loop recursion inverse-Hessian-vector product",
        ),
    }
    if mode not in specs:
        raise ValueError(
            f"unknown low_rank_update mode {mode!r}; expected one of {sorted(specs)}"
        )
    kern, statement, complexity, summary = specs[mode]
    meta = {
        "mode": mode,
        "complexity": complexity,
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="low_rank_update",
        tier="Exact",
        statement=statement,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
    )
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary={"mode": mode})


# =========================================================================
# 2. levinson_toeplitz (NR Ch. 2 & 13, Tier: Exact)
#    - Levinson-Durbin symmetric Toeplitz O(N^2) / O(N) storage
#    - General non-symmetric Toeplitz O(N^2) / O(N) storage
#    - Björck-Pereyra Vandermonde O(N^2) (dual & primal)
# =========================================================================


@kernel
def _levinson_symmetric_kernel(
    r: Arr[Fin[N], Real],
    b: Arr[Fin[N], Real],
    x: Arr[Fin[N], Real],
):
    """Levinson--Durbin ``O(N^2)`` / ``O(N)``-storage symmetric Toeplitz solver.

    Solves ``T x = b`` where ``T[i, j] = r[|i - j|]`` (NR §2.8, GVL Alg. 4.7.2).
    """
    y: Arr[Fin[N], Real]
    y_new: Arr[Fin[N], Real]
    beta: Arr[Fin[1], Real]
    alpha: Arr[Fin[1], Real]
    mu: Arr[Fin[1], Real]

    for k in Fin[N]:
        if k == 0:
            x[0] = b[0] / r[0]
            beta[0] = r[0]
        else:
            if k == 1:
                y[0] = -r[1] / r[0]
                beta[0] = r[0] + r[1] * y[0]
            else:
                num_a = r[k] + reduce_sum(
                    r[k - 1 - j] * y[j] for j in Fin[k - 1]
                )
                alpha[0] = -num_a / beta[0]
                for j in Fin[k - 1]:
                    y_new[j] = y[j] + alpha[0] * y[k - 2 - j]
                y_new[k - 1] = alpha[0]
                for j in Fin[k]:
                    y[j] = y_new[j]
                beta[0] = beta[0] * (1.0 - alpha[0] * alpha[0])

            num_m = b[k] - reduce_sum(r[k - j] * x[j] for j in Fin[k])
            mu[0] = num_m / beta[0]
            for j in Fin[k]:
                x[j] = x[j] + mu[0] * y[k - 1 - j]
            x[k] = mu[0]


@kernel
def _levinson_general_kernel(
    col: Arr[Fin[N], Real],
    row: Arr[Fin[N], Real],
    b: Arr[Fin[N], Real],
    x: Arr[Fin[N], Real],
):
    """General (non-symmetric) Toeplitz ``O(N^2)`` / ``O(N)``-storage solver.

    Solves ``T x = b`` where ``T`` is specified by its first column ``col``
    and first row ``row`` (matching ``scipy.linalg.toeplitz(col, row)``):
    ``T[i, j] = col[i - j]`` for ``i >= j`` and ``row[j - i]`` for ``j > i``.
    """
    g: Arr[Fin[N], Real]
    h: Arr[Fin[N], Real]
    g_new: Arr[Fin[N], Real]
    h_new: Arr[Fin[N], Real]
    beta: Arr[Fin[1], Real]
    ag: Arr[Fin[1], Real]
    ah: Arr[Fin[1], Real]
    mu: Arr[Fin[1], Real]

    for m in Fin[N]:
        if m == 0:
            x[0] = b[0] / col[0]
            beta[0] = col[0]
        else:
            if m == 1:
                g[0] = -row[1] / col[0]
                h[0] = -col[1] / col[0]
                beta[0] = col[0] + col[1] * g[0]
            else:
                num_g = row[m] + reduce_sum(
                    row[j + 1] * g[j] for j in Fin[m - 1]
                )
                num_h = col[m] + reduce_sum(
                    col[j + 1] * h[j] for j in Fin[m - 1]
                )
                ag[0] = -num_g / beta[0]
                ah[0] = -num_h / beta[0]
                g_new[0] = ag[0]
                h_new[0] = ah[0]
                for j in Fin[m - 1]:
                    g_new[j + 1] = g[j] + ag[0] * h[m - 2 - j]
                    h_new[j + 1] = h[j] + ah[0] * g[m - 2 - j]
                for j in Fin[m]:
                    g[j] = g_new[j]
                    h[j] = h_new[j]
                beta[0] = beta[0] * (1.0 - ag[0] * ah[0])

            num_x = b[m] - reduce_sum(col[m - j] * x[j] for j in Fin[m])
            mu[0] = num_x / beta[0]
            for j in Fin[m]:
                x[j] = x[j] + mu[0] * g[j]
            x[m] = mu[0]


@kernel
def _bjorck_pereyra_dual_kernel(
    nodes: Arr[Fin[N], Real],
    y: Arr[Fin[N], Real],
    coeffs: Arr[Fin[N], Real],
):
    """Björck--Pereyra ``O(N^2)`` Vandermonde dual solver ``V coeffs = y``.

    Solves ``sum_{j=0}^{N-1} coeffs[j] * nodes[i]^j = y[i]`` via Newton divided
    differences followed by Newton-to-monomial conversion (NR §2.8).
    """
    for i in Fin[N]:
        coeffs[i] = y[i]

    # Stage 1: Newton divided differences
    for k in Fin[N]:
        if k < N - 1:
            for t in Fin[N]:
                i = N - 1 - t
                if i >= k + 1:
                    coeffs[i] = (coeffs[i] - coeffs[i - 1]) / (
                        nodes[i] - nodes[i - 1 - k]
                    )

    # Stage 2: Convert Newton basis to monomial basis
    for tk in Fin[N]:
        k = N - 1 - tk
        if k < N - 1:
            for i in Fin[N]:
                if i >= k and i < N - 1:
                    coeffs[i] = coeffs[i] - nodes[k] * coeffs[i + 1]


@kernel
def _bjorck_pereyra_primal_kernel(
    nodes: Arr[Fin[N], Real],
    q: Arr[Fin[N], Real],
    w: Arr[Fin[N], Real],
):
    """Björck--Pereyra ``O(N^2)`` Vandermonde primal solver ``V^T w = q``.

    Solves ``sum_{j=0}^{N-1} nodes[j]^i * w[j] = q[i]`` (quadrature / moment
    weights, NR §2.8 ``vander``). Exact transpose of the dual algorithm.
    """
    for i in Fin[N]:
        w[i] = q[i]

    # Stage 1: Transpose of monomial-to-Newton conversion
    for k in Fin[N]:
        if k < N - 1:
            for t in Fin[N]:
                i = N - 1 - t
                if i >= k + 1:
                    w[i] = w[i] - nodes[k] * w[i - 1]

    # Stage 2: Transpose of Newton divided differences
    for tk in Fin[N]:
        k = N - 1 - tk
        if k < N - 1:
            for i in Fin[N]:
                if i >= k + 1:
                    w[i] = w[i] / (nodes[i] - nodes[i - 1 - k])
            for i in Fin[N]:
                if i >= k and i < N - 1:
                    w[i] = w[i] - w[i + 1]


def levinson_toeplitz(
    target: Any = None,
    *,
    mode: Literal["symmetric", "general", "vandermonde"] = "symmetric",
    variant: Literal["dual", "primal"] = "dual",
) -> DerivedKernel:
    """Derive an ``O(N^2)`` / ``O(N)``-storage Toeplitz or Vandermonde solver.

    Implements Levinson--Durbin symmetric Toeplitz, general non-symmetric
    Toeplitz (NR §2.8, Ch. 13), and Björck--Pereyra Vandermonde solvers at
    soundness tier ``Exact``.

    Parameters
    ----------
    target:
        Optional source Loopty ``@kernel`` or ``None`` for direct synthesis.
    mode:
        - ``"symmetric"``: Levinson--Durbin for symmetric Toeplitz ``T[i,j]=r[|i-j|]``
        - ``"general"``: general Toeplitz ``T[i,j]=r[N-1+i-j]``
        - ``"vandermonde"``: Björck--Pereyra Vandermonde solver
    variant:
        Only used when ``mode="vandermonde"``: ``"dual"`` solves ``V a = y``
        (polynomial coefficients), ``"primal"`` solves ``V^T w = q`` (moments).
    """
    if mode == "symmetric":
        kern = _levinson_symmetric_kernel
        stmt = (
            "T_sym x = b (T_ij = r_{|i-j|}) solved inductively on leading principal "
            "order k = 1..N in O(N^2) FLOPs and O(N) storage"
        )
        summary = "Levinson-Durbin O(N^2) / O(N)-storage symmetric Toeplitz solver"
    elif mode == "general":
        kern = _levinson_general_kernel
        stmt = (
            "T x = b (T_ij = r_{i-j}) solved via coupled forward/backward Yule-Walker "
            "vectors (g, h) in O(N^2) FLOPs and O(N) storage"
        )
        summary = "General non-symmetric Toeplitz O(N^2) / O(N)-storage solver"
    elif mode == "vandermonde":
        if variant == "dual":
            kern = _bjorck_pereyra_dual_kernel
            stmt = (
                "V a = y (V_ij = x_i^j) solved via Björck-Pereyra Newton divided "
                "differences in O(N^2) FLOPs without forming V"
            )
            summary = "Björck-Pereyra O(N^2) Vandermonde dual solver (V a = y)"
        elif variant == "primal":
            kern = _bjorck_pereyra_primal_kernel
            stmt = (
                "V^T w = q (sum_j x_j^i w_j = q_i) solved via transposed "
                "Björck-Pereyra recurrence in O(N^2) FLOPs"
            )
            summary = "Björck-Pereyra O(N^2) Vandermonde primal solver (V^T w = q)"
        else:
            raise ValueError(
                f"unknown vandermonde variant {variant!r}; expected 'dual' or 'primal'"
            )
    else:
        raise ValueError(
            f"unknown levinson_toeplitz mode {mode!r}; expected "
            "'symmetric', 'general', or 'vandermonde'"
        )

    meta = {
        "mode": mode,
        "variant": variant if mode == "vandermonde" else None,
        "complexity": "O(N^2)",
        "storage": "O(N)",
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="levinson_toeplitz",
        tier="Exact",
        statement=stmt,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
    )
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary=meta)
