# ruff: noqa: F821
"""Cyclic reduction, Householder WY reflectors, and iterative refinement."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from loopty import Arr, Fin, Int, Nat, Real, argmax, kernel, reduce_max, reduce_sum
from loopty.math import cast, sqrt, where

from .core import (
    DerivedKernel,
    K,
    M,
    N,
    _build_evidence,
)

#    Parallel O(log N)-depth Parallel Cyclic Reduction (PCR) tridiagonal solver
# =========================================================================


@kernel(non_polyhedral=True)
def _cyclic_reduction_tridiag_kernel(
    a: Arr[Fin[N], Real],
    b: Arr[Fin[N], Real],
    c: Arr[Fin[N], Real],
    d: Arr[Fin[N], Real],
    num_stages: Nat,
    x: Arr[Fin[N], Real],
):
    """Parallel ``O(log N)``-depth Parallel Cyclic Reduction (PCR) solver.

    At each stage ``s = 0..num_stages-1`` (stride ``h = 2^s``), every row
    ``i in Fin[N]`` eliminates its ``i - h`` and ``i + h`` couplings
    independently (zero loop-carried dependence within each stage).
    """
    a0: Arr[Fin[N], Real]
    b0: Arr[Fin[N], Real]
    c0: Arr[Fin[N], Real]
    d0: Arr[Fin[N], Real]
    a1: Arr[Fin[N], Real]
    b1: Arr[Fin[N], Real]
    c1: Arr[Fin[N], Real]
    d1: Arr[Fin[N], Real]
    h_buf: Arr[Fin[1], Int]

    for i in Fin[N]:
        a0[i] = where(i > 0, a[i], 0.0)
        b0[i] = b[i]
        c0[i] = where(i < N - 1, c[i], 0.0)
        d0[i] = d[i]

    h_buf[0] = 1
    for _ in Fin[num_stages]:
        h = h_buf[0]
        for i in Fin[N]:
            a1[i] = 0.0
            b1[i] = b0[i]
            c1[i] = 0.0
            d1[i] = d0[i]
            if h > 0 and i >= h:
                k1 = a0[i] / b0[i - h]
                a1[i] = -k1 * a0[i - h]
                b1[i] = b1[i] - k1 * c0[i - h]
                d1[i] = d1[i] - k1 * d0[i - h]
            if h > 0 and i + h < N:
                k2 = c0[i] / b0[i + h]
                c1[i] = -k2 * c0[i + h]
                b1[i] = b1[i] - k2 * a0[i + h]
                d1[i] = d1[i] - k2 * d0[i + h]
        for i in Fin[N]:
            a0[i] = a1[i]
            b0[i] = b1[i]
            c0[i] = c1[i]
            d0[i] = d1[i]
        h_buf[0] = h_buf[0] * 2

    for i in Fin[N]:
        x[i] = d0[i] / b0[i]


def cyclic_reduction(
    target: Any = None,
    *,
    max_n: int = 1024,
    num_stages: int | None = None,
) -> DerivedKernel:
    """Derive a parallel ``O(log N)``-depth cyclic-reduction tridiagonal solver.

    Implements Hockney--Jesshope Parallel Cyclic Reduction (PCR, NR Ch. 20)
    where every elimination stage ``s = 0..num_stages-1`` updates all ``N``
    rows independently (zero loop-carried dependence within each stage),
    making it directly parallelizable on SIMD/GPU targets.

    Parameters
    ----------
    target:
        Optional source Loopty ``@kernel`` or ``None`` for direct synthesis.
    max_n:
        Recommended maximum dimension used to compute ``recommended_stages``.
    num_stages:
        Optional recommended stage count ``ceil(log2(N))`` stored in
        ``result.auxiliary["num_stages"]`` (the kernel accepts any runtime
        ``num_stages: Nat`` without recompilation!).
    """
    if num_stages is None:
        if max_n < 1:
            raise ValueError(f"max_n must be >= 1, got {max_n}")
        stages = max(1, math.ceil(math.log2(max(2, max_n))))
    else:
        if num_stages < 1 or num_stages > 30:
            raise ValueError(
                f"num_stages must be in [1, 30], got {num_stages}"
            )
        stages = int(num_stages)

    kern = _cyclic_reduction_tridiag_kernel
    meta = {
        "num_stages": stages,
        "max_supported_n": 1 << stages,
        "depth": "O(log N)",
        "work": "O(N log N)",
        "parallel_per_stage": True,
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="cyclic_reduction",
        tier="Exact",
        statement=(
            "Parallel cyclic reduction eliminates distance-2^s tridiagonal couplings "
            "in ceil(log2(N)) data-parallel stages"
        ),
        max_error_bound=0.0,
        summary=(
            "O(log N)-depth parallel cyclic reduction tridiagonal solver "
            "(runtime num_stages = ceil(log2(N)))"
        ),
        metadata=meta,
    )
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary=meta)


# =========================================================================
# 4. householder_reflect (NR Ch. 11, Tier: Exact + AccuracyRescue)
#    Overflow/underflow-safe Parlett reflector + compact WY block update
# =========================================================================


@kernel
def _householder_reflector_kernel(
    x: Arr[Fin[N], Real],
    v: Arr[Fin[N], Real],
    beta_out: Arr[Fin[1], Real],
    norm_out: Arr[Fin[1], Real],
):
    """Overflow/underflow-safe Parlett Householder reflector ``(v, beta)``.

    Computes ``v`` (with ``v[0] = 1``) and ``beta`` such that
    ``(I - beta v v^T) x = [||x||_2, 0, ..., 0]^T`` without intermediate
    overflow/underflow (normalizes by ``max_i |x_i|``) and without catastrophic
    cancellation when ``x[0] > 0`` (Parlett formula ``v0 = -sigma / (x0 + mu)``).
    """
    xmax: Arr[Fin[1], Real]
    sigma: Arr[Fin[1], Real]
    v0_buf: Arr[Fin[1], Real]
    xs: Arr[Fin[N], Real]

    xmax[0] = 0.0
    for idx0 in Fin[N]:
        if idx0 == 0:
            xmax[0] = reduce_max(abs(x[i]) for i in Fin[N])
    scale = where(xmax[0] > 0.0, xmax[0], 1.0)
    for i in Fin[N]:
        xs[i] = where(xmax[0] > 0.0, x[i] / scale, 0.0)

    sigma[0] = reduce_sum(where(i > 0, xs[i] * xs[i], 0.0) for i in Fin[N])
    beta_out[0] = 0.0
    norm_out[0] = 0.0
    v0_buf[0] = 1.0

    for i in Fin[N]:
        if i == 0:
            x0 = xs[0]
            mu = sqrt(x0 * x0 + sigma[0])
            norm_out[0] = where(xmax[0] > 0.0, xmax[0] * mu, 0.0)
            v0_raw = where(x0 <= 0.0, x0 - mu, -sigma[0] / (x0 + mu))
            v0_buf[0] = where(sigma[0] == 0.0, 1.0, v0_raw)
            beta_nonzero = (2.0 * v0_buf[0] * v0_buf[0]) / (
                sigma[0] + v0_buf[0] * v0_buf[0]
            )
            beta_zero_tail = where(x0 < 0.0, 2.0, 0.0)
            beta_out[0] = where(
                xmax[0] == 0.0,
                0.0,
                where(sigma[0] == 0.0, beta_zero_tail, beta_nonzero),
            )

    for i in Fin[N]:
        if i == 0:
            v[i] = where(xmax[0] == 0.0, 0.0, 1.0)
        else:
            v[i] = where(sigma[0] == 0.0, 0.0, xs[i] / v0_buf[0])


@kernel
def _householder_compact_wy_kernel(
    V: Arr[Fin[N], Fin[K], Real],
    betas: Arr[Fin[K], Real],
    W: Arr[Fin[N], Fin[K], Real],
    Y: Arr[Fin[N], Fin[K], Real],
):
    """Assemble Bischof--Van Loan WY block factors ``(W, Y)`` from ``K``
    Householder reflectors ``(V[:, j], betas[j])``.

    Produces ``W, Y`` of shape ``(N, K)`` such that
    ``I - W Y^T = H_0 H_1 ... H_{K-1}`` where ``H_j = I - betas[j] v_j v_j^T``.
    """
    dots: Arr[Fin[K], Real]

    for i in Fin[N]:
        for j in Fin[K]:
            Y[i, j] = V[i, j]
            W[i, j] = 0.0

    for j in Fin[K]:
        for c in Fin[K]:
            dots[c] = where(
                c < j, reduce_sum(Y[i, c] * V[i, j] for i in Fin[N]), 0.0
            )
        for i in Fin[N]:
            corr = reduce_sum(
                where(c < j, W[i, c] * dots[c], 0.0) for c in Fin[K]
            )
            W[i, j] = betas[j] * (V[i, j] - corr)


@kernel
def _householder_apply_wy_kernel(
    W: Arr[Fin[N], Fin[K], Real],
    Y: Arr[Fin[N], Fin[K], Real],
    A: Arr[Fin[N], Fin[M], Real],
    A_out: Arr[Fin[N], Fin[M], Real],
):
    """Apply block Householder transform ``A_out = (I - W Y^T) A`` (BLAS-3)."""
    YtA: Arr[Fin[K], Fin[M], Real]
    for k in Fin[K]:
        for j in Fin[M]:
            YtA[k, j] = reduce_sum(Y[i, k] * A[i, j] for i in Fin[N])
    for i in Fin[N]:
        for j in Fin[M]:
            A_out[i, j] = A[i, j] - reduce_sum(W[i, k] * YtA[k, j] for k in Fin[K])


def householder_reflect(
    target: Any = None,
    *,
    mode: Literal["reflector", "compact_wy", "apply_wy"] = "reflector",
) -> DerivedKernel:
    """Derive an overflow-safe Householder reflector or compact WY block kernel.

    Implements NR Ch. 11 (§11.2) + Golub--Van Loan Alg. 5.1.1 (Parlett sign
    selection with ``max|x|`` scaling) and Bischof--Van Loan compact WY block
    accumulation ``I - W Y^T`` at soundness tier ``AccuracyRescue``.

    Parameters
    ----------
    target:
        Optional source Loopty ``@kernel`` or ``None``.
    mode:
        - ``"reflector"``: overflow-safe single reflector ``(v, beta, norm)``
        - ``"compact_wy"``: assemble ``(W, Y)`` such that
          ``I - W Y^T = H_0 ... H_{K-1}``
        - ``"apply_wy"``: BLAS-3 application ``(I - W Y^T) A``
    """
    if mode == "reflector":
        kern = _householder_reflector_kernel
        stmt = (
            "(I - beta v v^T) x = ||x||_2 e_0 with max|x|-scaling (overflow/underflow "
            "free) and Parlett v_0 = -sigma/(x_0+mu) (cancellation-free)"
        )
        summary = "Overflow-safe Parlett Householder reflector (v, beta)"
        extra: tuple[Any, ...] = (
            _householder_compact_wy_kernel,
            _householder_apply_wy_kernel,
        )
    elif mode == "compact_wy":
        kern = _householder_compact_wy_kernel
        stmt = (
            "I - W Y^T = prod_{j=0}^{K-1} (I - beta_j v_j v_j^T) via "
            "w_j = beta_j (I - W_{:j} Y_{:j}^T) v_j"
        )
        summary = "Bischof-Van Loan compact WY block Householder assembly"
        extra = (_householder_apply_wy_kernel,)
    elif mode == "apply_wy":
        kern = _householder_apply_wy_kernel
        stmt = "A_out = (I - W Y^T) A = A - W (Y^T A) (orthogonal BLAS-3 update)"
        summary = "BLAS-3 compact WY Householder block application"
        extra = ()
    else:
        raise ValueError(
            f"unknown householder_reflect mode {mode!r}; expected "
            "'reflector', 'compact_wy', or 'apply_wy'"
        )

    meta = {
        "mode": mode,
        "overflow_safe": True,
        "cancellation_free": True,
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="householder_reflect",
        tier="AccuracyRescue",
        statement=stmt,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
        extra_kernels=extra,
        lanky_known_refs=(
            "orthogonal_preserves_condition",
            "orthogonal_preserves_norm",
        ),
    )
    aux = {
        "mode": mode,
        "reflector_kernel": _householder_reflector_kernel,
        "compact_wy_kernel": _householder_compact_wy_kernel,
        "apply_wy_kernel": _householder_apply_wy_kernel,
    }
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary=aux)


# =========================================================================
# 5. iterative_refine (NR Ch. 2 §2.5, Tier: AccuracyRescue)
#    Mixed-precision FP32 LU factor/solve + FP64 residual refinement loop
# =========================================================================


def _make_iterative_refine_kernel(iterations: int) -> Any:
    """Build a self-contained mixed-precision iterative refinement ``@kernel``.

    Factorizes ``A`` once in ``float32`` (LU with partial pivoting), computes
    initial ``x`` in ``float32``, and runs ``iterations`` rounds of ``float64``
    residual ``r = b - A x`` -> ``float32`` triangular solve ``LU dx = P r`` ->
    ``float64`` update ``x += dx``.
    """

    @kernel
    def mixed_precision_iterative_refine(
        A: Arr[Fin[N], Fin[N], np.float64],
        b: Arr[Fin[N], np.float64],
        x: Arr[Fin[N], np.float64],
    ):
        LU: Arr[Fin[N], Fin[N], np.float32]
        perm: Arr[Fin[N], Int]
        row_tmp: Arr[Fin[N], np.float32]
        fac_col: Arr[Fin[N], np.float32]
        piv_idx: Arr[Fin[1], Int]
        perm_tmp: Arr[Fin[1], Int]
        r32: Arr[Fin[N], np.float32]
        y32: Arr[Fin[N], np.float32]
        dx32: Arr[Fin[N], np.float32]

        # Cast A -> FP32 and initialize permutation vector
        for i in Fin[N]:
            perm[i] = i
            for j in Fin[N]:
                LU[i, j] = cast(A[i, j], np.float32)

        # In-place FP32 LU factorization with partial pivoting
        for k in Fin[N]:
            piv_idx[0] = argmax(
                where(r >= k, abs(LU[r, k]), np.float32(-1.0)) for r in Fin[N]
            )
            for r in Fin[N]:
                if r == piv_idx[0] and r != k:
                    for j in Fin[N]:
                        row_tmp[j] = LU[k, j]
                    for j in Fin[N]:
                        LU[k, j] = LU[r, j]
                    for j in Fin[N]:
                        LU[r, j] = row_tmp[j]
                    perm_tmp[0] = perm[k]
                    perm[k] = perm[r]
                    perm[r] = perm_tmp[0]
            for r in Fin[N]:
                if r > k:
                    fac_col[r] = LU[r, k] / LU[k, k]
            for r in Fin[N]:
                if r > k:
                    LU[r, k] = fac_col[r]
                    for j in Fin[N]:
                        if j > k:
                            LU[r, j] = LU[r, j] - fac_col[r] * LU[k, j]

        # Initial FP32 solve: P b -> L y = P b -> U x0 = y
        for i in Fin[N]:
            r32[i] = cast(
                reduce_sum(where(j == perm[i], b[j], 0.0) for j in Fin[N]),
                np.float32,
            )
        for i in Fin[N]:
            s_l = reduce_sum(LU[i, j] * y32[j] for j in Fin[i])
            y32[i] = r32[i] - s_l
        for t in Fin[N]:
            i = N - 1 - t
            s_u = reduce_sum(LU[i, i + 1 + s] * dx32[i + 1 + s] for s in Fin[t])
            dx32[i] = (y32[i] - s_u) / LU[i, i]
        for i in Fin[N]:
            x[i] = cast(dx32[i], np.float64)

        # Iterative refinement loop: FP64 residual + FP32 correction + FP64 update
        for _ in Fin[iterations]:
            # Compute r = b - A x in FP64, permute & cast to FP32
            for i in Fin[N]:
                res_i = b[i] - reduce_sum(A[i, j] * x[j] for j in Fin[N])
                # Store temporarily in dx32 (we overwrite dx32 in back-solve below)
                dx32[i] = cast(res_i, np.float32)
            for i in Fin[N]:
                r32[i] = reduce_sum(
                    where(j == perm[i], dx32[j], np.float32(0.0)) for j in Fin[N]
                )
            for i in Fin[N]:
                s_l = reduce_sum(LU[i, j] * y32[j] for j in Fin[i])
                y32[i] = r32[i] - s_l
            for t in Fin[N]:
                i = N - 1 - t
                s_u = reduce_sum(
                    LU[i, i + 1 + s] * dx32[i + 1 + s] for s in Fin[t]
                )
                dx32[i] = (y32[i] - s_u) / LU[i, i]
            for i in Fin[N]:
                x[i] = x[i] + cast(dx32[i], np.float64)

    return mixed_precision_iterative_refine


def iterative_refine(
    target: Any = None,
    *,
    iterations: int = 3,
) -> DerivedKernel:
    """Derive a mixed-precision iterative refinement solver (NR Ch. 2 §2.5).

    Factorizes ``A`` once in ``FP32`` (O(N^3) at half bandwidth/twice SIMD
    width) and executes ``iterations`` ``O(N^2)`` refinement sweeps using
    ``FP64`` residuals ``r = b - A x`` and ``FP32`` triangular solves
    ``LU dx = P r``, converging to full ``FP64`` accuracy whenever
    ``kappa(A) * eps_fp32 < 1``.

    Parameters
    ----------
    target:
        Optional source Loopty ``@kernel`` or ``None``.
    iterations:
        Number of FP64-residual refinement sweeps (default ``3``).
    """
    if iterations < 0 or iterations > 20:
        raise ValueError(f"iterations must be in [0, 20], got {iterations}")
    kern = _make_iterative_refine_kernel(int(iterations))
    meta = {
        "iterations": int(iterations),
        "factor_dtype": "float32",
        "residual_dtype": "float64",
        "convergence_condition": "kappa(A) * u_fp32 < 1",
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="iterative_refine",
        tier="AccuracyRescue",
        statement=(
            f"Mixed-precision LU (FP32 factor + {iterations}x FP64 residual "
            "refinement) contracts error by O(kappa(A) * u_32) per step down to "
            "O(kappa(A) * u_64)"
        ),
        max_error_bound=0.0,
        summary=(
            f"Mixed-precision FP32-LU + {iterations}-step FP64 iterative "
            "refinement solver"
        ),
        metadata=meta,
    )
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary=meta)
