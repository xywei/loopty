# ruff: noqa: F821
"""Barycentric interpolation, Householder QR least squares, and Golub–Welsch."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Kernel, kernel, reduce_max, reduce_sum
from loopty.math import abs as l_abs
from loopty.math import sqrt, where
from loopty.schedule.batch_lift import TermKernel

from .core import (
    DerivedKernel,
    SoundnessTier,
    TransformEvidence,
    _isl_facts_checked,
    _make_fact,
    _unwrap_kernel,
)
from .orthogonal import OrthogonalPolyFamily, orthogonal_family

# ---------------------------------------------------------------------------
# 4. barycentric_interp (NR Ch. 3 & DLMF Ch. 3, Exact + AccuracyRescue)
# ---------------------------------------------------------------------------


def _floater_hormann_weights(nodes: np.ndarray, order: int) -> np.ndarray:
    """Pole-free Floater–Hormann (2007) rational barycentric weights of order ``d``."""
    x = np.asarray(nodes, dtype=np.float64)
    n = x.shape[0]
    if not (0 <= order < n):
        raise ValueError(
            f"Floater-Hormann blending order d must satisfy 0 <= d < n; "
            f"got d={order}, n={n}"
        )
    diffs = np.diff(x)
    is_equispaced = n <= 2 or bool(
        np.allclose(diffs, diffs[0], rtol=1e-12, atol=1e-14)
    )
    w = np.zeros(n, dtype=np.float64)
    if is_equispaced:
        for k in range(n):
            i_min = max(0, k - order)
            i_max = min(k, n - 1 - order)
            s = 0.0
            for i in range(i_min, i_max + 1):
                s += math.comb(order, k - i)
            w[k] = ((-1.0) ** (k - order)) * s
        return w

    for k in range(n):
        i_min = max(0, k - order)
        i_max = min(k, n - 1 - order)
        total = 0.0
        for i in range(i_min, i_max + 1):
            prod = 1.0
            for j in range(i, i + order + 1):
                if j != k:
                    prod *= 1.0 / (x[k] - x[j])
            total += ((-1.0) ** i) * prod
        w[k] = total
    return w


def barycentric_nodes_and_weights(
    n: int,
    *,
    kind: str = "chebyshev_2nd",
    interval: tuple[float, float] = (-1.0, 1.0),
    order: int = 3,
    nodes: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute interpolation nodes & barycentric weights on ``interval``."""
    a, b = float(interval[0]), float(interval[1])
    key = kind.strip().lower().replace("-", "_")

    if key in ("chebyshev_1st", "cheb1"):
        if n < 1:
            raise ValueError(f"n must be >= 1; got {n}")
        j = np.arange(n, dtype=np.float64)
        theta = (2.0 * j + 1.0) * math.pi / (2.0 * n)
        x_std = np.cos(theta)
        w = ((-1.0) ** j) * np.sin(theta)
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_std
        return x, w

    if key in ("chebyshev_2nd", "cheb2"):
        if n < 2:
            raise ValueError(f"chebyshev_2nd requires n >= 2; got {n}")
        j = np.arange(n, dtype=np.float64)
        x_std = np.cos(j * math.pi / (n - 1))
        w = (-1.0) ** j
        w[0] *= 0.5
        w[-1] *= 0.5
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_std
        return x, w

    if key in ("gauss_legendre", "legendre"):
        if n < 1:
            raise ValueError(f"n must be >= 1; got {n}")
        x_std, quad_w = _golub_welsch_nodes_weights(orthogonal_family("legendre"), n)
        j = np.arange(n, dtype=np.float64)
        w = ((-1.0) ** j) * np.sqrt(np.maximum(0.0, 1.0 - x_std * x_std) * quad_w)
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_std
        return x, w

    if key in ("floater_hormann", "fh"):
        if nodes is not None:
            x = np.asarray(nodes, dtype=np.float64)
        else:
            if n < 2:
                raise ValueError(f"floater_hormann requires n >= 2; got {n}")
            x = np.linspace(a, b, n, dtype=np.float64)
        w = _floater_hormann_weights(x, order=order)
        return x, w

    if key in ("general", "lagrange"):
        if nodes is None:
            raise ValueError("kind='general' requires explicit `nodes`.")
        x = np.asarray(nodes, dtype=np.float64)
        m = x.shape[0]
        span = max(float(np.max(x) - np.min(x)), 1e-30)
        cap = 4.0 / span
        w = np.ones(m, dtype=np.float64)
        for j in range(m):
            prod = 1.0
            for k in range(m):
                if k != j:
                    prod *= cap * (x[j] - x[k])
            w[j] = 1.0 / prod
        return x, w

    raise ValueError(
        f"Unknown barycentric node/weight kind {kind!r}; expected one of "
        "'chebyshev_1st', 'chebyshev_2nd', 'gauss_legendre', "
        "'floater_hormann', 'general'."
    )


@kernel
def _barycentric_eval_kernel(
    nodes: Arr[Fin[n], Real],  # noqa: F821
    weights: Arr[Fin[n], Real],  # noqa: F821
    values: Arr[Fin[n], Real],  # noqa: F821
    xq: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[m], Real],  # noqa: F821
):
    for i in out.dom:
        if nodes.dom.size > 0:
            has_hit = reduce_sum(
                where(xq[i] == nodes[j], 1.0, 0.0) for j in nodes.dom
            )
            hit_val = reduce_sum(
                where(xq[i] == nodes[j], values[j], 0.0) for j in nodes.dom
            )
            num = reduce_sum(
                where(
                    xq[i] == nodes[j],
                    0.0,
                    (weights[j] / where(xq[i] == nodes[j], 1.0, xq[i] - nodes[j]))
                    * values[j],
                )
                for j in nodes.dom
            )
            den = reduce_sum(
                where(
                    xq[i] == nodes[j],
                    0.0,
                    weights[j] / where(xq[i] == nodes[j], 1.0, xq[i] - nodes[j]),
                )
                for j in nodes.dom
            )
            out[i] = where(
                has_hit > 0.5,
                hit_val,
                num / where(has_hit > 0.5, 1.0, den),
            )
        else:
            out[i] = 0.0


def barycentric_interp(
    target: Kernel | TermKernel | None = None,
    *,
    weights: str = "chebyshev_2nd",
    n: int | None = None,
    interval: tuple[float, float] = (-1.0, 1.0),
    order: int = 3,
    nodes: Sequence[float] | np.ndarray | None = None,
) -> DerivedKernel:
    """Compile O(n) backward-stable second-form barycentric interpolation kernel.

    Supports Chebyshev 1st & 2nd kind (closed-form weights), Gauss–Legendre
    (via Golub–Welsch), pole-free Floater–Hormann rational weights of arbitrary
    order ``d``, and general capacity-scaled Lagrange nodes, with exact
    node-coincidence guard (``x == x_j -> y_j``).
    """
    src_kernel = _unwrap_kernel(target) if target is not None else None
    aux: dict[str, Any] = {
        "weights_kind": weights,
        "interval": interval,
        "order": order,
    }
    bound_args: dict[str, Any] = {}
    if n is not None or nodes is not None:
        n_eff = int(len(nodes)) if nodes is not None else int(n)  # type: ignore[arg-type]
        nd, wt = barycentric_nodes_and_weights(
            n_eff, kind=weights, interval=interval, order=order, nodes=nodes
        )
        aux["nodes"] = nd
        aux["weights"] = wt
        bound_args = {"nodes": nd, "weights": wt}

    derived_knl = _barycentric_eval_kernel
    isl_facts = _isl_facts_checked(derived_knl)
    bary_fact = _make_fact(
        "barycentric-higham-stability",
        f"barycentric_{weights}_d{order}",
        f"the second barycentric formula with {weights} weights gives the interpolant "
        "through the nodes, and is stable for good nodes (Berrut and Trefethen 2004, "
        "Higham 2004)",
        provenance={
            "weights_kind": weights,
            "order": order,
            "theorem": "Berrut-Trefethen (2004) / Higham (2004) backward stability",
            "node_coincidence_guard": "exact branchless x == x_j -> y_j",
        },
    )
    evidence = TransformEvidence(
        name="barycentric_interp",
        tier=SoundnessTier.EXACT_ACCURACY_RESCUE.value,
        max_error_bound=1e-14,
        ledger_facts=(*isl_facts, bary_fact),
        summary=(
            f"O(n) second-form barycentric interpolation ({weights}, "
            "branchless exact node-coincidence guard)"
        ),
        metadata={"weights": weights, "order": order, "interval": interval},
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux=aux,
        bound_args=bound_args,
    )


# ---------------------------------------------------------------------------
# 5. qr_least_squares (NR Ch. 2, 15, 19, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------


@kernel
def _householder_qr_lsq_kernel(
    a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
):
    r_mat: Arr[Fin[m], Fin[n], Real]  # noqa: F821
    rhs: Arr[Fin[m], Real]  # noqa: F821
    v: Arr[Fin[m], Real]  # noqa: F821
    scale: Arr[Fin[n], Real]  # noqa: F821
    norm_arr: Arr[Fin[n], Real]  # noqa: F821
    beta: Arr[Fin[n], Real]  # noqa: F821
    dot_r: Arr[Fin[n], Real]  # noqa: F821
    dot_b: Arr[Fin[n], Real]  # noqa: F821

    for i, j in r_mat.dom:
        r_mat[i, j] = a[i, j]
    for i in rhs.dom:
        rhs[i] = b[i]
    for j in x.dom:
        x[j] = 0.0

    if rhs.dom.size >= x.dom.size and rhs.dom.size > 0:
        for k in x.dom:
            scale[k] = reduce_max(
                where(i >= k, l_abs(r_mat[i, k]), 0.0) for i in rhs.dom
            )
            inv_s = where(
                scale[k] > 0.0, 1.0 / where(scale[k] > 0.0, scale[k], 1.0), 0.0
            )
            norm_arr[k] = scale[k] * sqrt(
                reduce_sum(
                    where(
                        i >= k,
                        (r_mat[i, k] * inv_s) * (r_mat[i, k] * inv_s),
                        0.0,
                    )
                    for i in rhs.dom
                )
            )
            rkk = r_mat[k, k]
            signed_norm = where(rkk >= 0.0, norm_arr[k], -norm_arr[k])
            v0 = rkk + signed_norm
            for i in rhs.dom:
                if i < k:
                    v[i] = 0.0
                elif i == k:
                    v[i] = v0
                else:
                    v[i] = r_mat[i, k]
            vtv = reduce_sum(where(i >= k, v[i] * v[i], 0.0) for i in rhs.dom)
            beta[k] = where(vtv > 0.0, 2.0 / where(vtv > 0.0, vtv, 1.0), 0.0)

            for j in x.dom:
                if j >= k:
                    dot_r[j] = reduce_sum(
                        where(i >= k, v[i] * r_mat[i, j], 0.0) for i in rhs.dom
                    )
                    for i in rhs.dom:
                        if i >= k:
                            r_mat[i, j] = r_mat[i, j] - beta[k] * dot_r[j] * v[i]

            dot_b[k] = reduce_sum(
                where(i >= k, v[i] * rhs[i], 0.0) for i in rhs.dom
            )
            for i in rhs.dom:
                if i >= k:
                    rhs[i] = rhs[i] - beta[k] * dot_b[k] * v[i]

        for step in x.dom:
            row = x.dom.size - 1 - step
            rem_sum = reduce_sum(
                where(col > row, r_mat[row, col] * x[col], 0.0) for col in x.dom
            )
            diag = r_mat[row, row]
            x[row] = (rhs[row] - rem_sum) / where(diag != 0.0, diag, 1.0)


@kernel
def _tikhonov_qr_lsq_kernel(
    a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    reg_l: Arr[Fin[p], Fin[n], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    sqrt_lam: Real,
    x: Arr[Fin[n], Real],  # noqa: F821
):
    r_mat: Arr[Fin[m + p], Fin[n], Real]  # noqa: F821
    rhs: Arr[Fin[m + p], Real]  # noqa: F821
    v: Arr[Fin[m + p], Real]  # noqa: F821
    scale: Arr[Fin[n], Real]  # noqa: F821
    norm_arr: Arr[Fin[n], Real]  # noqa: F821
    beta: Arr[Fin[n], Real]  # noqa: F821
    dot_r: Arr[Fin[n], Real]  # noqa: F821
    dot_b: Arr[Fin[n], Real]  # noqa: F821

    for i, j in r_mat.dom:
        if i < b.dom.size:
            r_mat[i, j] = a[i, j]
        else:
            r_mat[i, j] = sqrt_lam * reg_l[i - b.dom.size, j]
    for i in rhs.dom:
        if i < b.dom.size:
            rhs[i] = b[i]
        else:
            rhs[i] = 0.0
    for j in x.dom:
        x[j] = 0.0

    if rhs.dom.size >= x.dom.size and rhs.dom.size > 0:
        for k in x.dom:
            scale[k] = reduce_max(
                where(i >= k, l_abs(r_mat[i, k]), 0.0) for i in rhs.dom
            )
            inv_s = where(
                scale[k] > 0.0, 1.0 / where(scale[k] > 0.0, scale[k], 1.0), 0.0
            )
            norm_arr[k] = scale[k] * sqrt(
                reduce_sum(
                    where(
                        i >= k,
                        (r_mat[i, k] * inv_s) * (r_mat[i, k] * inv_s),
                        0.0,
                    )
                    for i in rhs.dom
                )
            )
            rkk = r_mat[k, k]
            signed_norm = where(rkk >= 0.0, norm_arr[k], -norm_arr[k])
            v0 = rkk + signed_norm
            for i in rhs.dom:
                if i < k:
                    v[i] = 0.0
                elif i == k:
                    v[i] = v0
                else:
                    v[i] = r_mat[i, k]
            vtv = reduce_sum(where(i >= k, v[i] * v[i], 0.0) for i in rhs.dom)
            beta[k] = where(vtv > 0.0, 2.0 / where(vtv > 0.0, vtv, 1.0), 0.0)

            for j in x.dom:
                if j >= k:
                    dot_r[j] = reduce_sum(
                        where(i >= k, v[i] * r_mat[i, j], 0.0) for i in rhs.dom
                    )
                    for i in rhs.dom:
                        if i >= k:
                            r_mat[i, j] = r_mat[i, j] - beta[k] * dot_r[j] * v[i]

            dot_b[k] = reduce_sum(
                where(i >= k, v[i] * rhs[i], 0.0) for i in rhs.dom
            )
            for i in rhs.dom:
                if i >= k:
                    rhs[i] = rhs[i] - beta[k] * dot_b[k] * v[i]

        for step in x.dom:
            row = x.dom.size - 1 - step
            rem_sum = reduce_sum(
                where(col > row, r_mat[row, col] * x[col], 0.0) for col in x.dom
            )
            diag = r_mat[row, row]
            x[row] = (rhs[row] - rem_sum) / where(diag != 0.0, diag, 1.0)


def qr_least_squares(
    target: Kernel | TermKernel | None = None,
    *,
    method: str = "householder",
    tikhonov: bool = False,
) -> DerivedKernel:
    """Replace normal equations ``(A^T A) x = A^T b`` with Householder QR.

    Avoids squaring the condition number (``kappa(A)^2 -> kappa(A)``),
    supporting both unregularized least squares and Tikhonov-regularized
    augmented systems ``[A; sqrt(lambda) L] x ~ [b; 0]``.
    """
    if method != "householder":
        raise ValueError(
            f"Unsupported qr_least_squares method {method!r}; expected 'householder'."
        )
    src_kernel = _unwrap_kernel(target) if target is not None else None
    derived_knl = (
        _tikhonov_qr_lsq_kernel if tikhonov else _householder_qr_lsq_kernel
    )
    isl_facts = _isl_facts_checked(derived_knl)
    cond_fact = _make_fact(
        "qr-conditioning-rescue",
        f"householder_qr_{'tikhonov' if tikhonov else 'standard'}",
        "Householder QR gives the least-squares solution, with an error that grows "
        "with the condition number and not with its square (Golub and Van Loan, "
        "Theorem 5.3.1)",
        provenance={
            "method": method,
            "tikhonov": tikhonov,
            "theorem": (
                "Golub-Van Loan Thm 5.3.1: Householder QR backward-stable with "
                "O(eps * kappa(A)) instead of normal-equations O(eps * kappa(A)^2)"
            ),
        },
    )
    evidence = TransformEvidence(
        name="qr_least_squares",
        tier=SoundnessTier.ACCURACY_RESCUE.value,
        max_error_bound=None,
        ledger_facts=(*isl_facts, cond_fact),
        summary=(
            "Householder QR least squares "
            f"({'Tikhonov augmented [A; sqrt(lam)L]' if tikhonov else 'A x ~ b'}) "
            "avoiding A^T A (kappa^2 -> kappa)"
        ),
        metadata={"method": method, "tikhonov": tikhonov},
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={"method": method, "tikhonov": tikhonov},
    )


# ---------------------------------------------------------------------------
# 6a. golub_welsch (DLMF Ch. 18, NR Ch. 4, Tier: Exact)
# ---------------------------------------------------------------------------


def _jacobi_tridiagonal(
    fam: OrthogonalPolyFamily, n: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract monic symmetric tridiagonal Jacobi matrix ``(diag, offdiag, mu0)``."""
    if n < 1:
        raise ValueError(f"Quadrature order n must be >= 1; got {n}")
    diag = np.empty(n, dtype=np.float64)
    offdiag = np.empty(max(0, n - 1), dtype=np.float64)
    for k in range(n):
        diag[k] = -fam.B(k) / fam.A(k)
    for k in range(1, n):
        beta_k = fam.C(k) / (fam.A(k - 1) * fam.A(k))
        if beta_k < 0.0:
            raise ValueError(
                f"Invalid recurrence for Golub-Welsch: beta_{k}={beta_k} < 0"
            )
        offdiag[k - 1] = math.sqrt(beta_k)
    mu0 = float(fam.h(0)) / (fam.p0 * fam.p0)
    return diag, offdiag, mu0


def _golub_welsch_nodes_weights(
    fam: OrthogonalPolyFamily, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Gaussian quadrature ``(nodes, weights)`` via Golub–Welsch."""
    diag, offdiag, mu0 = _jacobi_tridiagonal(fam, n)
    if n == 1:
        return np.array([diag[0]], dtype=np.float64), np.array([mu0], dtype=np.float64)
    jmat = np.diag(diag) + np.diag(offdiag, k=1) + np.diag(offdiag, k=-1)
    eigvals, eigvecs = np.linalg.eigh(jmat)
    order = np.argsort(eigvals)
    nodes = eigvals[order]
    weights = mu0 * (eigvecs[0, order] ** 2)
    return nodes, weights


@kernel
def _golub_welsch_quad_kernel(
    weights: Arr[Fin[n], Real],  # noqa: F821
    fvals: Arr[Fin[b], Fin[n], Real],  # noqa: F821
    out: Arr[Fin[b], Real],  # noqa: F821
):
    for q in out.dom:
        out[q] = reduce_sum(weights[j] * fvals[q, j] for j in weights.dom)


def golub_welsch(
    target: Kernel | TermKernel | str | OrthogonalPolyFamily = "legendre",
    *,
    family: str | OrthogonalPolyFamily | None = None,
    n: int = 8,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> DerivedKernel:
    """Derive ``n``-point Gaussian quadrature nodes & weights from any orthogonal
    polynomial family's 3-term recurrence via symmetric tridiagonal Jacobi
    eigendecomposition (Golub–Welsch 1969), plus emit a compilable Loopty
    quadrature contraction kernel.
    """
    src_kernel = _unwrap_kernel(target)
    if family is None:
        if isinstance(target, (str, OrthogonalPolyFamily)):
            family = target
        else:
            family = "legendre"
    fam = orthogonal_family(family, alpha=alpha, beta=beta)
    diag, offdiag, mu0 = _jacobi_tridiagonal(fam, n)
    nodes, weights = _golub_welsch_nodes_weights(fam, n)

    moment_err = abs(float(np.sum(weights)) - mu0) / max(1.0, abs(mu0))
    derived_knl = _golub_welsch_quad_kernel
    isl_facts = _isl_facts_checked(derived_knl)
    gw_fact = _make_fact(
        "golub-welsch-gauss-rule",
        f"golub_welsch_{fam.name}_n{n}",
        f"the {n} weights for {fam.name} add up to the h(0)/p0^2 that the family "
        f"states, to {moment_err:.1e} in floating point. Nothing here compares that "
        "number, or any other moment, with an integral",
        status=Status.TESTED if moment_err <= 1e-13 else Status.REFUTED,
        decided_by="comparison in floating point",
        provenance={
            "family": fam.name,
            "n": n,
            "mu0": mu0,
            "moment0_rel_error": moment_err,
        },
    )
    exact_fact = _make_fact(
        "gauss-rule-exactness",
        f"golub_welsch_{fam.name}_n{n}",
        f"the rule for {fam.name} integrates polynomials up to degree {2 * n - 1} "
        "exactly in exact arithmetic (Golub and Welsch, 1969)",
        provenance={"family": fam.name, "degree_of_exactness": 2 * n - 1},
    )
    evidence = TransformEvidence(
        name="golub_welsch",
        tier=SoundnessTier.EXACT.value,
        max_error_bound=max(moment_err, 1e-14),
        ledger_facts=(*isl_facts, gw_fact, exact_fact),
        summary=(
            f"Golub-Welsch {n}-point Gaussian quadrature for {fam.name} "
            f"(exact for polynomials up to degree {2 * n - 1})"
        ),
        metadata={
            "family": fam.name,
            "n": n,
            "degree_of_exactness": 2 * n - 1,
            "mu0": mu0,
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={
            "nodes": nodes,
            "weights": weights,
            "jacobi_diag": diag,
            "jacobi_offdiag": offdiag,
            "mu0": mu0,
            "family": fam,
        },
        bound_args={"weights": weights},
    )
