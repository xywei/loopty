# ruff: noqa: F821
"""Structured linear algebra and low-rank update derivations (Wave F).

Implements compiler-level mathematical derivations surveyed from *Numerical
Recipes* (3rd Ed., Ch. 2, 9, 10, 11, 13, 20):

- :func:`low_rank_update`: Sherman--Morrison--Woodbury solver
  ``(A + U C V^T)^{-1} b``, with built-in specializations for:
  - ``"cyclic_tridiag"``: $O(N)$ periodic tridiagonal Thomas via rank-1 corner split
  - ``"woodbury"`` / ``"sherman_morrison"``: general rank-$k$ / rank-1 update
  - ``"broyden"`` / ``"broyden_inverse"``: Broyden rank-1 quasi-Newton Jacobian update
  - ``"lbfgs"``: $O(mN)$ L-BFGS two-loop matrix-free inverse-Hessian-vector product
- :func:`levinson_toeplitz`: $O(N^2)$ / $O(N)$-storage Levinson--Durbin symmetric
  and general Toeplitz solvers, plus Björck--Pereyra $O(N^2)$ Vandermonde solvers
  (both dual polynomial-coefficient and primal moment-weight forms).
- :func:`cyclic_reduction`: $O(\\log_2 N)$-depth parallel cyclic-reduction (PCR)
  tridiagonal solver (GPU/SIMD-parallel counterpart to sequential Thomas).
- :func:`householder_reflect`: overflow/underflow-safe Parlett Householder
  reflector $(v, \\beta)$ and compact WY block representation $I - W Y^T$.
- :func:`iterative_refine`: mixed-precision linear solve (FP32 partial-pivoting
  LU factor/solve + FP64 residual refinement loop converging to FP64 accuracy in
  2--3 iterations).

Every derivation produces an executable, Native-C-compilable Loopty ``@kernel``,
verifies all ISL obligations (``0 REFUTED``), attaches structured
:class:`TransformEvidence` with Lanky ledger :class:`~lanky.ledger.Fact` records,
and registers a method wrapper in :data:`DERIVE_METHODS` for seamless attachment
to :class:`loopty.derive.Derivation`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from loopty import (
    Arr,
    Fin,
    Int,
    Nat,
    Real,
    Schedule,
    argmax,
    dims,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.derive._core import DerivationRefusal, SoundnessTier
from loopty.derive._evidence import Checked
from loopty.math import cast, sqrt, where
from loopty.verify.typing import decided_facts, refuted_text

__all__ = [
    "DERIVE_METHODS",
    "DerivedKernel",
    "PackedSparseBlock",
    "SparseCompressionError",
    "TransformEvidence",
    "cyclic_reduction",
    "householder_reflect",
    "iterative_refine",
    "levinson_toeplitz",
    "low_rank_update",
    "pack_sparse_verified",
    "sparse_matvec",
    "sparsify_table",
]

N, M, K, P = dims("N M K P")


# =========================================================================
# Shared evidence, result wrapper, ISL verifier, and Derivation adapter
# =========================================================================


@dataclass(frozen=True)
class TransformEvidence(Checked):
    """Structured soundness and verification evidence for a Wave F derivation.

    Attributes
    ----------
    name:
        Canonical transform name (e.g. ``"low_rank_update"``).
    tier:
        Soundness tier: ``"Exact"``, ``"AccuracyRescue"``, or ``"BoundedApprox"``.
    verified:
        Read off ``ledger_facts``. True only if a check that ran covers the claim and
        none failed (:class:`~loopty.derive._evidence.Checked`). An ``assumed`` claim
        gives False, with a ``refuted_count`` of 0.
    max_error_bound:
        The approximation error the transform claims (``0.0`` for ``"Exact"``
        or ``"AccuracyRescue"`` over exact reals; finite positive float for
        ``"BoundedApprox"``).
    ledger_facts:
        Tuple of :class:`lanky.ledger.Fact` records: what is known of the
        mathematics, ``assumed`` where it is taken from the literature, and the ISL
        domain and bounds facts.
    summary:
        Human-readable summary of the mathematical rewrite.
    metadata:
        Extra structured properties (e.g. complexity, mode, parameters).
    """

    name: str
    tier: str
    max_error_bound: float | None = None
    ledger_facts: tuple[Any, ...] = ()
    summary: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    lanky_known_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class DerivedKernel:
    """Result of a standalone Wave F derivation.

    Supports attribute access (``res.kernel``, ``res.evidence``,
    ``res.auxiliary``), 2-tuple unpacking (``kern, ev = fn(...)``), direct
    native execution (``res(...)``), and one-line handoff to
    :class:`~loopty.schedule.Schedule` via :meth:`schedule` / :meth:`compile`.
    """

    kernel: Any
    evidence: TransformEvidence
    auxiliary: Mapping[str, Any] = field(default_factory=dict)

    @property
    def lanky_known_refs(self) -> tuple[str, ...]:
        """Canonical ``lanky.known`` theorem references backing this derivation."""
        return self.evidence.lanky_known_refs

    def __post_init__(self) -> None:
        from loopty.backends.fast_math import mark_rounding_step

        mark_rounding_step(self.kernel, self.evidence.tier, self.evidence.name)

    def __iter__(self) -> Iterator[Any]:
        yield self.kernel
        yield self.evidence

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.kernel(*args, **kwargs)

    def schedule(self, *args: Any, **kwargs: Any) -> Schedule:
        """Create a :class:`~loopty.schedule.Schedule` for the derived kernel."""
        sched = Schedule(self.kernel, *args, **kwargs)
        sched._derivation_facts = self.evidence.ledger_facts
        return sched

    def compile(self, *args: Any, **kwargs: Any) -> Any:
        """Compile the derived kernel via :meth:`Schedule.compiled`."""
        return self.schedule().compiled(*args, **kwargs)

    def verify_isl(self) -> tuple[Any, ...]:
        """Re-run :class:`~loopty.verify.oracle.IslOracle` and assert ``0 REFUTED``."""
        checked = tuple(decided_facts(self.kernel.term))
        details = refuted_text(checked)
        if details:
            raise RuntimeError(
                f"ISL verification failed for {self.evidence.name}: {details}"
            )
        return checked


def _build_evidence(
    kern: Any,
    *,
    name: str,
    tier: str,
    statement: str,
    max_error_bound: float | None = 0.0,
    summary: str = "",
    metadata: Mapping[str, Any] | None = None,
    extra_kernels: tuple[Any, ...] = (),
    claims: tuple[Any, ...] = (),
    lanky_known_refs: Sequence[str] = (),
) -> TransformEvidence:
    """Check the indexing of ``kern`` (and any ``extra_kernels``) with isl, and write
    down what is known of the mathematics.

    Nothing here checks ``statement``, so it is ``assumed`` from the literature.
    ``claims`` are the facts of a transform that did check something, and take its
    place.
    """
    from lanky.ledger import Fact, Status

    from loopty.derive.accuracy import _resolve_lanky_known_refs

    known_refs, known_fact_ids = (
        _resolve_lanky_known_refs(*lanky_known_refs)
        if lanky_known_refs
        else ((), {})
    )
    meta_dict = dict(metadata or {})
    if known_refs:
        meta_dict.setdefault("lanky_known_refs", known_refs)
        if known_fact_ids:
            meta_dict.setdefault("lanky_known_fact_ids", known_fact_ids)

    isl_facts: list[Any] = []
    for k in (kern, *extra_kernels):
        checked = decided_facts(k.term)
        details = refuted_text(checked)
        if details:
            raise RuntimeError(
                f"{name} produced a kernel ({k.term.name}) with refuted ISL "
                f"obligations: {details}"
            )
        isl_facts.extend(checked)

    reason = "from the literature, and nothing here checks it"
    if not claims:
        claims = (
            Fact(
                id=f"derive:{name}:{kern.term.name}",
                kind=f"derive.{tier.lower()}",
                statement=f"{statement}: assumed, {reason}",
                status=Status.ASSUMED,
                decided_by=None,
                provenance={
                    "tier": tier,
                    "max_error_bound": max_error_bound,
                    **meta_dict,
                    "reason": reason,
                },
                owner=kern.term.name,
            ),
        )
    all_facts = (*claims, *isl_facts)
    return TransformEvidence(
        name=name,
        tier=tier,
        max_error_bound=max_error_bound,
        ledger_facts=all_facts,
        summary=summary or statement,
        metadata=meta_dict,
        lanky_known_refs=known_refs,
    )


def _adapt_derivation_method(fn: Callable[..., DerivedKernel]) -> Callable[..., Any]:
    """Wrap a standalone Wave F transform as a ``Derivation`` extension method.

    When invoked on a ``loopty.derive.Derivation`` instance (once Wave A lands),
    records a ``DerivationStep`` via ``_with_step`` and returns the updated
    ``Derivation``. When invoked directly on a ``Kernel`` or ``None``, returns
    the :class:`DerivedKernel`.
    """

    def method(self_or_kernel: Any, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self_or_kernel, "_with_step") and hasattr(
            self_or_kernel, "kernel"
        ):
            res = fn(self_or_kernel.kernel, *args, **kwargs)
            ev = res.evidence
            try:
                from loopty.derive._core import (
                    DerivationStep,
                    ErrorBound,
                    SoundnessTier,
                )
                from loopty.derive._evidence import bound_fact, weakest_evidence

                tier_map = {
                    "Exact": SoundnessTier.EXACT,
                    "AccuracyRescue": SoundnessTier.ACCURACY_RESCUE,
                    "BoundedApprox": SoundnessTier.BOUNDED_APPROX,
                }
                s_tier = tier_map.get(ev.tier, SoundnessTier.EXACT)
                own = bound_fact(ev.ledger_facts)
                eb = (
                    ErrorBound(
                        max_abs=float(ev.max_error_bound or 0.0),
                        domain=str(ev.metadata.get("domain", "")),
                        notes=ev.summary,
                        evidence="assumed" if own is None else own.status.value,
                    )
                    if s_tier is SoundnessTier.BOUNDED_APPROX
                    else None
                )
                step = DerivationStep(
                    name=ev.name,
                    tier=s_tier,
                    target=res.kernel.term.name,
                    axis=None,
                    proof_mode="algebraic",
                    status=weakest_evidence(ev.ledger_facts)[0],
                    summary=ev.summary,
                    facts=ev.ledger_facts,
                    error_bound=eb,
                    metadata=dict(ev.metadata),
                )
                return self_or_kernel._with_step(
                    res.kernel.term,
                    step,
                    qualname_suffix=ev.name,
                    extra_metadata=dict(res.auxiliary),
                )
            except ImportError:
                return res
        return fn(self_or_kernel, *args, **kwargs)

    method.__name__ = fn.__name__
    method.__doc__ = fn.__doc__
    return method


# =========================================================================
# 1. low_rank_update (NR Ch. 2, 9, 10, Tier: Exact)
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


# =========================================================================
# 3. cyclic_reduction (NR Ch. 20, Tier: Exact)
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


# =========================================================================
# 6. Verified Sparse-Operator Compression (pack_sparse_verified, sparse_matvec)
# =========================================================================


class SparseCompressionError(  # pyright: ignore[reportUnsafeMultipleInheritance]
    DerivationRefusal, ValueError
):
    """Structured refusal raised when sparse packing would drop modes or breach tol."""

    def __init__(
        self,
        message: str,
        *,
        dropped_columns: tuple[int, ...] = (),
        dropped_rows: tuple[int, ...] = (),
        col_norms: np.ndarray | None = None,
        min_col_norm: float = 0.0,
        max_col_norm: float = 0.0,
        dynamic_range: float = 1.0,
        max_col_rel_err: float = 0.0,
        tol: float = 0.0,
        mode: str = "relative",
        fact: Any = None,
    ) -> None:
        DerivationRefusal.__init__(self, message, fact=fact)
        self.dropped_columns = dropped_columns
        self.dropped_rows = dropped_rows
        self.col_norms = col_norms
        self.min_col_norm = min_col_norm
        self.max_col_norm = max_col_norm
        self.dynamic_range = dynamic_range
        self.max_col_rel_err = max_col_rel_err
        self.tol = tol
        self.mode = mode


@dataclass(frozen=True)
class PackedSparseBlock:
    """Row-packed sparse representation of a 2D linear operator, checked by entry.

    Stores nonzeros in padded ELLPACK form ``(val, col, nnz_per_row)`` with
    the errors that were measured and dead-mode guards.
    """

    val: np.ndarray
    col: np.ndarray
    nnz_per_row: np.ndarray
    nnz_total: int
    shape: tuple[int, int]
    mode: Literal["structural", "relative", "row_relative", "frobenius"]
    tol: float
    max_col_rel_err: float
    max_row_rel_err: float
    frobenius_rel_err: float
    dropped_columns: tuple[int, ...]
    dropped_rows: tuple[int, ...]
    min_col_norm: float
    max_col_norm: float
    column_dynamic_range: float
    tier: SoundnessTier
    certificate: Any

    @property
    def max_nnz_per_row(self) -> int:
        return int(self.val.shape[1])

    @property
    def density(self) -> float:
        total = self.shape[0] * self.shape[1]
        return self.nnz_total / total if total > 0 else 0.0

    @property
    def compression_ratio(self) -> float:
        total = self.shape[0] * self.shape[1]
        return total / max(self.nnz_total, 1)

    def to_dense(self) -> np.ndarray:
        """Reconstruct the dense matrix ``A_hat`` represented by this sparse block."""
        n_rows, n_cols = self.shape
        out = np.zeros((n_rows, n_cols), dtype=self.val.dtype)
        for i in range(n_rows):
            cnt = int(self.nnz_per_row[i])
            if cnt > 0:
                out[i, self.col[i, :cnt]] = self.val[i, :cnt]
        return out

    def matvec(self, x: Any) -> np.ndarray:
        """Compute ``A_hat @ x`` directly from ``(val, col, nnz_per_row)``."""
        x_arr = np.asarray(x)
        n_rows, n_cols = self.shape
        if x_arr.shape[0] != n_cols:
            raise ValueError(
                f"matvec input leading dimension {x_arr.shape[0]} != n_cols={n_cols}"
            )
        out_dtype = np.result_type(self.val.dtype, x_arr.dtype)
        out = np.zeros((n_rows, *x_arr.shape[1:]), dtype=out_dtype)
        if self.val.shape[1] == 0:
            return out
        # Padded entries have val == 0 and valid col == 0, so a masked sum is exact.
        mask = np.arange(self.val.shape[1])[None, :] < self.nnz_per_row[:, None]
        weights = np.where(mask, self.val, 0)
        gathered = x_arr[self.col]
        if x_arr.ndim == 1:
            return np.asarray(np.sum(weights * gathered, axis=1), dtype=out_dtype)
        expand = (slice(None), slice(None), *(None,) * (x_arr.ndim - 1))
        return np.asarray(
            np.sum(weights[expand] * gathered, axis=1), dtype=out_dtype
        )

    def summary(self) -> str:
        n_rows, n_cols = self.shape
        return (
            f"PackedSparseBlock(shape=({n_rows}, {n_cols}), mode={self.mode!r}, "
            f"tier={self.tier.value}, nnz={self.nnz_total}/{n_rows * n_cols} "
            f"({self.density * 100.0:.1f}%), max_nnz_per_row={self.max_nnz_per_row}, "
            f"max_col_rel_err={self.max_col_rel_err:.3e}, "
            f"frobenius_rel_err={self.frobenius_rel_err:.3e}, "
            f"dropped_columns={len(self.dropped_columns)}, "
            f"col_dyn_range={self.column_dynamic_range:.3e})"
        )


def pack_sparse_verified(
    matrix: Any,
    *,
    tol: float = 1e-14,
    mode: Literal["structural", "relative", "row_relative", "frobenius"] = "relative",
    structural_mask: Any = None,
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "operator",
) -> PackedSparseBlock:
    """Compress a 2D dense operator into a checked sparse block.

    Modes
    -----
    - ``"relative"`` (DEFAULT, ``SoundnessTier.BOUNDED_APPROX``):
      drops smallest entries in each column ``j`` only while the column's
      relative L2 error satisfies ``||A[:, j] - A_hat[:, j]||_2 <= tol * ||A[:, j]||_2``
      (preserving small-norm high-degree columns such as ``1/p!``).
    - ``"structural"`` (``SoundnessTier.EXACT``):
      retains every entry where ``structural_mask`` is ``True`` (or ``A != 0.0``),
      with zero numeric dropping.
    - ``"row_relative"`` (``SoundnessTier.BOUNDED_APPROX``):
      drops smallest entries per row ``i`` while
      ``||A[i, :] - A_hat[i, :]||_2 <= tol * ||A[i, :]||_2``.
    - ``"frobenius"`` (``SoundnessTier.BOUNDED_APPROX``):
      drops smallest entries globally while ``||A - A_hat||_F <= tol * ||A||_F``.

    Raises :class:`SparseCompressionError` (subclass of both
    :class:`~loopty.derive.DerivationRefusal` and :class:`ValueError`) whenever
    ``allow_dropped_columns=False`` and any nonzero column would be zeroed out,
    or whenever the requested relative error bound cannot be satisfied.
    """
    from lanky.ledger import Fact, Status

    from loopty.derive.accuracy import _unwrap_matrix_2d
    from loopty.verify.precision import _safe_l2_norm

    if mode not in ("structural", "relative", "row_relative", "frobenius"):
        raise ValueError(
            f"unknown mode {mode!r}; expected one of 'structural', 'relative', "
            "'row_relative', 'frobenius'"
        )
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not math.isfinite(float(tol))
        or float(tol) < 0.0
    ):
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")
    tol_f = float(tol)

    arr = _unwrap_matrix_2d(matrix, label=name)

    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    work = np.asarray(
        arr, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64
    )

    smask: np.ndarray | None = None
    if structural_mask is not None:
        smask = np.asarray(structural_mask, dtype=bool)
        if smask.shape != (n_rows, n_cols):
            raise ValueError(
                f"structural_mask shape {smask.shape} does not match matrix "
                f"shape {(n_rows, n_cols)}"
            )

    col_norms_raw = _safe_l2_norm(work, axis=0)
    row_norms_raw = _safe_l2_norm(work, axis=1)
    assert isinstance(col_norms_raw, np.ndarray)
    assert isinstance(row_norms_raw, np.ndarray)
    col_norms = col_norms_raw
    row_norms = row_norms_raw
    frob_norm = float(_safe_l2_norm(work))

    col_has_nz = (
        np.any(work != 0, axis=0) if n_rows > 0 else np.zeros(n_cols, dtype=bool)
    )
    row_has_nz = (
        np.any(work != 0, axis=1) if n_cols > 0 else np.zeros(n_rows, dtype=bool)
    )

    nz_cols = col_norms[np.isfinite(col_norms) & (col_norms > 0.0)]
    min_col_norm = float(np.min(nz_cols)) if nz_cols.size > 0 else 0.0
    max_col_norm = float(np.max(nz_cols)) if nz_cols.size > 0 else 0.0
    col_dyn = max_col_norm / min_col_norm if min_col_norm > 0.0 else 1.0

    base_nz = arr != 0
    keep = np.zeros((n_rows, n_cols), dtype=bool)

    def _prune_slice_l2(
        slice_work: np.ndarray,
        slice_cand: np.ndarray,
        slice_norm: float,
    ) -> np.ndarray:
        """Greedy L2-optimal pruning in power-of-two scaled coordinates."""
        kept = slice_cand.copy()
        if tol_f == 0.0 or slice_norm == 0.0 or not np.any(slice_cand):
            return kept
        abs_s = np.abs(slice_work)
        mx = float(np.max(abs_s))
        if mx == 0.0 or not math.isfinite(mx):
            return kept
        _, exp_s = math.frexp(mx)
        scaled_abs = np.ldexp(abs_s, -exp_s)
        scaled_sq = scaled_abs * scaled_abs
        scaled_norm = float(math.sqrt(float(np.sum(scaled_sq))))
        pre_dropped_sq = float(np.sum(scaled_sq[~slice_cand]))
        budget_sq = (tol_f * scaled_norm) ** 2
        rem_sq = budget_sq - pre_dropped_sq
        if rem_sq <= 0.0:
            return kept
        cand_idx = np.flatnonzero(slice_cand)
        order = cand_idx[np.argsort(scaled_sq[cand_idx], kind="mergesort")]
        acc_sq = 0.0
        dropped_here: list[int] = []
        for idx in order:
            e = float(scaled_sq[idx])
            if acc_sq + e <= rem_sq:
                kept[idx] = False
                acc_sq += e
                dropped_here.append(int(idx))
            else:
                break
        while dropped_here:
            actual_err = float(math.sqrt(float(np.sum(scaled_sq[~kept]))))
            if actual_err <= tol_f * scaled_norm:
                break
            kept[dropped_here.pop()] = True
        return kept

    if mode == "structural":
        keep = smask.copy() if smask is not None else base_nz.copy()
    else:
        cand = (base_nz & smask) if smask is not None else base_nz.copy()
        keep = cand.copy()
        if mode == "relative":
            for j in range(n_cols):
                if not col_has_nz[j]:
                    keep[:, j] = False
                    continue
                keep[:, j] = _prune_slice_l2(
                    work[:, j], cand[:, j], float(col_norms[j])
                )
        elif mode == "row_relative":
            for i in range(n_rows):
                if not row_has_nz[i]:
                    keep[i, :] = False
                    continue
                keep[i, :] = _prune_slice_l2(
                    work[i, :], cand[i, :], float(row_norms[i])
                )
        elif mode == "frobenius":
            if frob_norm > 0.0 and tol_f > 0.0:
                keep = _prune_slice_l2(
                    work.ravel(), cand.ravel(), frob_norm
                ).reshape((n_rows, n_cols))

    hat = np.where(keep, work, 0.0)
    hat_col_has_nz = (
        np.any(hat != 0, axis=0) if n_rows > 0 else np.zeros(n_cols, dtype=bool)
    )
    hat_row_has_nz = (
        np.any(hat != 0, axis=1) if n_cols > 0 else np.zeros(n_rows, dtype=bool)
    )

    dropped_columns = tuple(
        int(j) for j in range(n_cols) if col_has_nz[j] and not hat_col_has_nz[j]
    )
    dropped_rows = tuple(
        int(i) for i in range(n_rows) if row_has_nz[i] and not hat_row_has_nz[i]
    )

    diff = work - hat
    diff_col_norms_raw = _safe_l2_norm(diff, axis=0)
    diff_row_norms_raw = _safe_l2_norm(diff, axis=1)
    assert isinstance(diff_col_norms_raw, np.ndarray)
    assert isinstance(diff_row_norms_raw, np.ndarray)
    diff_col_norms = diff_col_norms_raw
    diff_row_norms = diff_row_norms_raw
    nz_col_mask = col_has_nz & (col_norms > 0.0)
    nz_row_mask = row_has_nz & (row_norms > 0.0)
    max_col_rel_err = (
        float(np.max(diff_col_norms[nz_col_mask] / col_norms[nz_col_mask]))
        if np.any(nz_col_mask)
        else 0.0
    )
    max_row_rel_err = (
        float(np.max(diff_row_norms[nz_row_mask] / row_norms[nz_row_mask]))
        if np.any(nz_row_mask)
        else 0.0
    )
    diff_frob = float(_safe_l2_norm(diff))
    frobenius_rel_err = diff_frob / frob_norm if frob_norm > 0.0 else 0.0

    def _refuse(message: str) -> None:
        raise SparseCompressionError(
            message,
            dropped_columns=dropped_columns,
            dropped_rows=dropped_rows,
            col_norms=col_norms,
            min_col_norm=min_col_norm,
            max_col_norm=max_col_norm,
            dynamic_range=col_dyn,
            max_col_rel_err=max_col_rel_err,
            tol=tol_f,
            mode=mode,
        )

    # Hard Refusals
    if mode == "structural" and smask is not None:
        omitted_nz = base_nz & ~smask
        omitted_count = int(np.count_nonzero(omitted_nz))
        if omitted_count > 0:
            worst_omitted = float(np.max(np.abs(work[omitted_nz])))
            _refuse(
                f"pack_sparse_verified({name!r}, mode='structural') refused: "
                f"structural_mask omits {omitted_count} nonzero entry/entries "
                f"(max omitted |A|={worst_omitted:.3e}, "
                f"max_col_rel_err={max_col_rel_err:.3e}). Structural mode is "
                f"EXACT and cannot drop nonzeros; widen structural_mask or use "
                f"mode='relative' with an explicit tol."
            )

    if dropped_columns and not allow_dropped_columns:
        col_details = ", ".join(
            f"col {j} (norm={col_norms[j]:.3e})" for j in dropped_columns[:8]
        )
        more = (
            f", ... (+{len(dropped_columns) - 8} more)"
            if len(dropped_columns) > 8
            else ""
        )
        _refuse(
            f"pack_sparse_verified({name!r}, mode={mode!r}, tol={tol_f:.3e}) "
            f"refused: {len(dropped_columns)} nonzero column(s) would be silently "
            f"dropped [{col_details}{more}]. Matrix column-norm dynamic range is "
            f"{col_dyn:.3e} (min_col_norm={min_col_norm:.3e}, "
            f"max_col_norm={max_col_norm:.3e}). Fix: equilibrate columns first "
            f"(equilibrate_operator / equilibrate_operator_pair), or pack with "
            f"mode='relative' or mode='structural' (or set "
            f"allow_dropped_columns=True to explicitly waive)."
        )

    if dropped_rows and not allow_dropped_rows:
        row_details = ", ".join(
            f"row {i} (norm={row_norms[i]:.3e})" for i in dropped_rows[:8]
        )
        more = (
            f", ... (+{len(dropped_rows) - 8} more)" if len(dropped_rows) > 8 else ""
        )
        _refuse(
            f"pack_sparse_verified({name!r}, mode={mode!r}, tol={tol_f:.3e}) "
            f"refused: {len(dropped_rows)} nonzero row(s) would be silently "
            f"dropped [{row_details}{more}]. Fix: equilibrate rows, or use "
            f"mode='row_relative' or mode='structural'."
        )

    tol_slack = tol_f * (1.0 + 1e-12)
    if mode == "relative" and not (max_col_rel_err <= tol_slack):
        _refuse(
            f"pack_sparse_verified({name!r}, mode='relative', tol={tol_f:.3e}) "
            f"refused: achieved max_col_rel_err={max_col_rel_err:.3e} > tol "
            f"(column dynamic_range={col_dyn:.3e}, min_col_norm={min_col_norm:.3e}, "
            f"max_col_norm={max_col_norm:.3e}); check structural_mask or "
            f"equilibrate columns."
        )
    if mode == "row_relative" and not (max_row_rel_err <= tol_slack):
        _refuse(
            f"pack_sparse_verified({name!r}, mode='row_relative', tol={tol_f:.3e}) "
            f"refused: achieved max_row_rel_err={max_row_rel_err:.3e} > tol."
        )
    if mode == "frobenius" and not (frobenius_rel_err <= tol_slack):
        _refuse(
            f"pack_sparse_verified({name!r}, mode='frobenius', tol={tol_f:.3e}) "
            f"refused: achieved frobenius_rel_err={frobenius_rel_err:.3e} > tol."
        )

    nnz_per_row = np.sum(keep, axis=1, dtype=np.int32)
    nnz_total = int(np.sum(nnz_per_row))
    max_nnz = int(np.max(nnz_per_row)) if n_rows > 0 else 0
    val = np.zeros((n_rows, max_nnz), dtype=arr.dtype)
    col = np.zeros((n_rows, max_nnz), dtype=np.int32)
    for i in range(n_rows):
        cols_i = np.flatnonzero(keep[i])
        cnt = int(cols_i.size)
        if cnt > 0:
            col[i, :cnt] = cols_i.astype(np.int32)
            val[i, :cnt] = arr[i, cols_i]

    tier = (
        SoundnessTier.EXACT
        if mode == "structural"
        else SoundnessTier.BOUNDED_APPROX
    )
    cert = Fact(
        id=f"derive:pack_sparse_verified:{name}:{mode}",
        kind="sparse-pack",
        statement=(
            (
                f"every nonzero entry of {name!r} is kept"
                if tier is SoundnessTier.EXACT
                else f"what is left of {name!r} is within tol={tol_f:.3e} of it by the "
                f"norm of mode {mode!r}, computed in floating point"
            )
            + f" (shape={(n_rows, n_cols)}, nnz={nnz_total}, "
            f"max_col_rel_err={max_col_rel_err:.3e}, "
            f"frobenius_rel_err={frobenius_rel_err:.3e}, "
            f"dropped_columns={len(dropped_columns)})"
        ),
        status=Status.DECIDED if tier is SoundnessTier.EXACT else Status.TESTED,
        decided_by="comparison of the entries",
        provenance={
            "mode": mode,
            "tol": tol_f,
            "shape": (n_rows, n_cols),
            "nnz_total": nnz_total,
            "max_nnz_per_row": max_nnz,
            "max_col_rel_err": max_col_rel_err,
            "max_row_rel_err": max_row_rel_err,
            "frobenius_rel_err": frobenius_rel_err,
            "dropped_columns": dropped_columns,
            "dropped_rows": dropped_rows,
            "column_dynamic_range": col_dyn,
        },
        owner=name,
    )
    return PackedSparseBlock(
        val=val,
        col=col,
        nnz_per_row=np.asarray(nnz_per_row, dtype=np.int32),
        nnz_total=nnz_total,
        shape=(n_rows, n_cols),
        mode=mode,
        tol=tol_f,
        max_col_rel_err=max_col_rel_err,
        max_row_rel_err=max_row_rel_err,
        frobenius_rel_err=frobenius_rel_err,
        dropped_columns=dropped_columns,
        dropped_rows=dropped_rows,
        min_col_norm=min_col_norm,
        max_col_norm=max_col_norm,
        column_dynamic_range=col_dyn,
        tier=tier,
        certificate=cert,
    )


def _make_sparse_matvec_kernel(packed: PackedSparseBlock) -> Any:
    """Build an ISL-verified ELLPACK sparse matvec kernel from ``packed``."""
    from loopty import Complex, table

    n_rows, n_cols = packed.shape
    max_nnz = packed.max_nnz_per_row
    is_cpx = np.iscomplexobj(packed.val)
    elem_sort = Complex if is_cpx else Real
    tbl_dtype = np.complex128 if is_cpx else np.float64
    zero_val = complex(0.0, 0.0) if is_cpx else 0.0

    if max_nnz == 0:

        def sparse_matvec_zero_kernel(x, y):
            for i in Fin.loop(n_rows):
                y[i] = zero_val

        sparse_matvec_zero_kernel.__annotations__ = {
            "x": Arr[Fin[n_cols], elem_sort],
            "y": Arr[Fin[n_rows], elem_sort],
        }
        return kernel(sparse_matvec_zero_kernel)

    VAL = table(np.asarray(packed.val, dtype=tbl_dtype), dtype=tbl_dtype)
    COL = table(packed.col, dtype=np.int32, sort=Fin[n_cols])
    NNZ = table(packed.nnz_per_row, dtype=np.int32)

    def sparse_matvec_kernel(x, y):
        for i in Fin.loop(n_rows):
            y[i] = reduce_sum(
                where(k < NNZ[i], VAL[i, k] * x[COL[i, k]], zero_val)
                for k in Fin.loop(max_nnz)
            )

    sparse_matvec_kernel.__annotations__ = {
        "x": Arr[Fin[n_cols], elem_sort],
        "y": Arr[Fin[n_rows], elem_sort],
    }
    return kernel(sparse_matvec_kernel)


def _packed_values(
    name: str,
    old: Any,
    new: Any,
    packed: PackedSparseBlock,
) -> Any:
    """What a comparison says of the numbers a kernel over packed rows computes.

    Without an ``old`` kernel only the entries were compared, and it is assumed.
    """
    from loopty.derive.accuracy import _ENTRIES_ONLY, _values_fact

    dropped = max(packed.max_col_rel_err, packed.frobenius_rel_err)
    return _values_fact(
        name,
        old,
        new,
        f"{new.name} multiplies by the entries that are kept",
        {"mode": packed.mode},
        {"term": None, "where": new.where or "<derive>", "owner": new.name},
        slack=dropped * packed.shape[1],
        not_compared=_ENTRIES_ONLY if old is None else "",
    )


def sparse_matvec(
    target: Any = None,
    *,
    matrix: Any,
    tol: float = 1e-14,
    mode: Literal["structural", "relative", "row_relative", "frobenius"] = "relative",
    structural_mask: Any = None,
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "sparse_matvec",
) -> DerivedKernel:
    """Derive an ISL-checked ELLPACK sparse matrix-vector ``@kernel``.

    Compresses ``matrix`` via :func:`pack_sparse_verified`, binds the column
    index table with ``sort=Fin[n_cols]`` so ``IslOracle`` statically proves
    every indirect ``x[COL[i, k]]`` read is in bounds (``0 REFUTED``), and
    attaches the measured error to :class:`TransformEvidence`.

    Refuses a kernel as ``target``: the product would replace all it computes.
    """
    source = getattr(target, "term", None)
    if source is not None:
        raise DerivationRefusal(
            f"sparse_matvec makes a kernel of its own and would drop what "
            f"{source.name!r} computes. Write sparse_matvec(matrix=...) without it, "
            f"or embed the matrix as a loopty.table W in the kernel and write "
            f"derive(k).approximate('W', tol, method='sparsify')"
        )
    packed = pack_sparse_verified(
        matrix,
        tol=tol,
        mode=mode,
        structural_mask=structural_mask,
        allow_dropped_columns=allow_dropped_columns,
        allow_dropped_rows=allow_dropped_rows,
        name=name,
    )
    kern = _make_sparse_matvec_kernel(packed)
    tier_str = "Exact" if packed.tier is SoundnessTier.EXACT else "BoundedApprox"
    if packed.tier is SoundnessTier.EXACT:
        bound: float = 0.0
    elif mode == "relative":
        bound = packed.max_col_rel_err
    elif mode == "row_relative":
        bound = packed.max_row_rel_err
    else:
        bound = packed.frobenius_rel_err

    meta = {
        "mode": mode,
        "tol": packed.tol,
        "error_mode": "rel",
        "nnz_total": packed.nnz_total,
        "max_nnz_per_row": packed.max_nnz_per_row,
        "max_col_rel_err": packed.max_col_rel_err,
        "max_row_rel_err": packed.max_row_rel_err,
        "frobenius_rel_err": packed.frobenius_rel_err,
        "dropped_columns": packed.dropped_columns,
        "dropped_rows": packed.dropped_rows,
        "column_dynamic_range": packed.column_dynamic_range,
        "packed_sparse": packed,
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="sparse_matvec",
        tier=tier_str,
        statement=packed.certificate.statement,
        max_error_bound=bound,
        summary=packed.summary(),
        metadata=meta,
        claims=(
            packed.certificate,
            _packed_values("sparse_matvec", None, kern.term, packed),
        ),
    )
    return DerivedKernel(
        kernel=kern,
        evidence=ev,
        auxiliary={"packed": packed, "packed_sparse": packed},
    )


def sparsify_table(
    kernel_or_term: Any,
    target: Any = None,
    *,
    tol: float = 1e-14,
    mode: Literal["structural", "relative", "row_relative", "frobenius"] = "relative",
    structural_mask: Any = None,
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str | None = None,
) -> DerivedKernel:
    """Sparsify a 2D constant :class:`~loopty.ir.table.Table` in-place in a kernel.

    Rewrites each ``reduce_sum`` over ``0 <= j < n_cols`` whose terms have
    ``W[row_expr, j]`` as a factor into a sum over the ELLPACK tables
    ``(W_val, W_col, W_nnz)``. The terms that stay keep their order and their
    arithmetic, and so does everything around the sum.
    Refuses with :class:`~loopty.derive.DerivationRefusal` whenever ``W`` cannot
    be safely rewritten without changing the kernel's semantics.
    """
    import dataclasses

    import islpy as isl
    from lanky.terms import Comparison, Var, render, structurally_equal

    from loopty.derive.accuracy import (
        _all_term_names,
        _fresh_name,
        _rebuild_children,
        _rebuild_term,
        _refuse_reads_left,
        _resolve_target_name,
        _resolve_term,
    )
    from loopty.ir.expr import (
        ADD_TYPES,
        EXPR_NODE_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.table import Table, table
    from loopty.ir.term import Binder, Reduction
    from loopty.ir.trace import _nodes
    from loopty.schedule.helpers import IllegalCast
    from loopty.schedule.rewrites import derived, made_kernel
    from loopty.verify.isl_bridge import find_dim_by_name

    term, origin = _resolve_term(kernel_or_term)
    target_name = _resolve_target_name(target)

    candidates: list[tuple[str, Table]] = [
        (tname, tval)
        for tname, tval in term.tables
        if isinstance(tval, Table)
        and tval.ndim == 2
        and tval.dtype.kind in ("f", "c")
    ]
    if target_name is not None:
        matched = [(n_, v_) for n_, v_ in candidates if n_ == target_name]
        if not matched:
            raise DerivationRefusal(
                f"sparsify_table() found no 2D floating constant table named "
                f"{target_name!r} in {term.name!r} (available: "
                f"{[n_ for n_, _ in candidates]})"
            )
        tbl_name, tbl_obj = matched[0]
    elif len(candidates) == 1:
        tbl_name, tbl_obj = candidates[0]
    elif len(candidates) == 0:
        raise DerivationRefusal(
            f"sparsify_table() found no 2D floating constant table in "
            f"{term.name!r}; embed the operator as a loopty.table or call "
            f"standalone sparse_matvec(matrix=...)"
        )
    else:
        raise DerivationRefusal(
            f"sparsify_table() found multiple 2D constant tables in "
            f"{term.name!r}: {[n_ for n_, _ in candidates]}; pass "
            f"`target=<table_name>`"
        )

    packed = pack_sparse_verified(
        tbl_obj.values,
        tol=tol,
        mode=mode,
        structural_mask=structural_mask,
        allow_dropped_columns=allow_dropped_columns,
        allow_dropped_rows=allow_dropped_rows,
        name=name or tbl_name,
    )
    n_rows, n_cols = packed.shape
    # One unused slot where every entry is 0, so that the kernel still reads x.
    width = max(packed.max_nnz_per_row, 1)

    used_names = _all_term_names(term)
    val_name = _fresh_name(used_names, f"{tbl_name}_val")
    used_names.add(val_name)
    col_name = _fresh_name(used_names, f"{tbl_name}_col")
    used_names.add(col_name)
    nnz_name = _fresh_name(used_names, f"{tbl_name}_nnz")
    used_names.add(nnz_name)

    zero_lit: Any = (
        complex(0.0, 0.0)
        if tbl_obj.dtype.kind == "c"
        else (np.float32(0.0) if tbl_obj.dtype == np.float32 else 0.0)
    )

    def _mentions_var(node: Any, var_name: str) -> bool:
        if isinstance(node, VAR_TYPES):
            return node.name == var_name
        if isinstance(node, Reduction):
            if var_name in node.inames:
                return False
            return _mentions_var(node.body, var_name) or (
                node.clause is not None and _mentions_var(node.clause, var_name)
            )
        if isinstance(node, tuple | list):
            return any(_mentions_var(item, var_name) for item in node)
        if isinstance(node, SUBSCRIPT_TYPES):
            return _mentions_var(node.aggregate, var_name) or _mentions_var(
                node.index, var_name
            )
        if isinstance(node, EXPR_NODE_TYPES):
            from lanky.terms import init_args

            return any(_mentions_var(arg, var_name) for arg in init_args(node))
        return False

    def _refused(why: str) -> DerivationRefusal:
        return DerivationRefusal(
            f"cannot use a sparse {tbl_name!r} in {term.name!r}: {why}. The step "
            f"rewrites reduce_sum({tbl_name}[i, j] * ... for j in Fin[n]) with "
            f"n = {n_cols}, the columns of {tbl_name!r}. Write the reads that way, "
            f"or leave the table dense"
        )

    def _reads(node: Any) -> list[Any]:
        return [
            sub
            for sub in _nodes(node)
            if isinstance(sub, SUBSCRIPT_TYPES)
            and isinstance(sub.aggregate, VAR_TYPES)
            and sub.aggregate.name == tbl_name
        ]

    def _zero_with(node: Any, read: Any) -> bool:
        """Whether ``node`` is 0 where ``read`` is, if all else is finite."""
        if isinstance(node, PRODUCT_TYPES):
            return any(_zero_with(child, read) for child in node.children)
        if isinstance(node, ADD_TYPES):
            return all(_zero_with(child, read) for child in node.children)
        if isinstance(node, QUOTIENT_TYPES):
            return _zero_with(node.numerator, read)
        return structurally_equal(node, read)

    extra_binders: list[Binder] = []
    rewrote_count = 0

    def _rewrite_reduction(red: Reduction, reads: list[Any], stmt_where: str) -> Any:
        nonlocal rewrote_count
        read = reads[0]
        row_expr, column = read.index
        what, j_name = render(read), column.name
        if not all(structurally_equal(other, read) for other in reads):
            raise _refused("one sum reads several of its cells")
        if red.op != "sum":
            raise _refused(f"{what} is read by a reduction with {red.op!r}")
        if (
            red.clause is not None
            or red.loop_domain is not None
            or red.outer is not None
            or red.unnarrowed
        ):
            raise _refused(f"the sum over {j_name} or a loop around it has conditions")
        if len(red.inames) != 1:
            raise _refused(f"the sum over {j_name} runs over other indices as well")
        if _mentions_var(row_expr, j_name):
            raise _refused(f"the row in {what} depends on {j_name}")
        if any(isinstance(node, Reduction) for node in _nodes(red.body)):
            raise _refused(f"the sum over {j_name} holds another reduction")
        if not _zero_with(red.body, read):
            raise _refused(f"a term of the sum is not 0 where {what} is 0")

        j_pos = find_dim_by_name(red.domain, isl.dim_type.set, j_name)
        outer_dom = red.domain.project_out(isl.dim_type.set, j_pos, 1)

        def _over(name: str, count: int) -> Any:
            dom = outer_dom.insert_dims(isl.dim_type.set, j_pos, 1)
            dom = dom.set_dim_name(isl.dim_type.set, j_pos, name)
            ctx = dom.get_ctx()
            dom = dom.lower_bound_val(
                isl.dim_type.set, j_pos, isl.Val.int_from_si(ctx, 0)
            )
            return dom.upper_bound_val(
                isl.dim_type.set, j_pos, isl.Val.int_from_si(ctx, count - 1)
            )

        if not red.domain.is_equal(_over(j_name, n_cols)):
            raise _refused(f"{j_name} does not run over every column at every point")

        rewrote_count += 1
        k_name = _fresh_name(used_names, f"{j_name}_sp")
        used_names.add(k_name)
        extra_binders.append(Binder(name=k_name, binder=k_name, where=stmt_where))
        k_var = Var(k_name)
        from lanky.ir import Subscript

        from loopty.ir.expr import Select

        col_read = Subscript(Var(col_name), (row_expr, k_var))
        val_read = Subscript(Var(val_name), (row_expr, k_var))

        def _packed(node: Any) -> Any:
            if structurally_equal(node, read):
                return val_read
            if isinstance(node, VAR_TYPES) and node.name == j_name:
                return col_read
            return _rebuild_children(node, _packed)

        stored = Comparison(k_var, "<", Subscript(Var(nnz_name), row_expr))
        return dataclasses.replace(
            red,
            inames=(k_name,),
            domain=_over(k_name, width),
            body=Select(stored, _packed(red.body), zero_lit),
        )

    def _rewrite_expr(node: Any, stmt_where: str) -> Any:
        reads = _reads(node)
        if not reads:
            return node
        if isinstance(node, Reduction):
            for read in reads:
                column = read.index[1]
                if isinstance(column, VAR_TYPES) and column.name in node.inames:
                    return _rewrite_reduction(node, [read, *reads], stmt_where)
        if structurally_equal(node, reads[0]):
            raise _refused(f"{render(node)} is read outside a sum over its column")
        return _rebuild_children(node, lambda ch: _rewrite_expr(ch, stmt_where))

    new_stmts = [
        dataclasses.replace(
            st,
            expr=_rewrite_expr(st.expr, st.where),
            lets=tuple(_rewrite_expr(let, st.where) for let in st.lets),
        )
        for st in term.stmts
    ]

    fill = ((0, 0), (0, width - packed.max_nnz_per_row))
    extra_tables: list[tuple[str, Table]] = [
        (val_name, table(np.pad(packed.val, fill), dtype=tbl_obj.dtype)),
        (
            col_name,
            table(np.pad(packed.col, fill), dtype=np.int32, sort=Fin[n_cols]),
        ),
        (nnz_name, table(packed.nnz_per_row, dtype=np.int32)),
    ]
    new_tables = [
        *(pair_t for pair_t in term.tables if pair_t[0] != tbl_name),
        *extra_tables,
    ]
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_sparsified",
        stmts=new_stmts,
        extra_binders=extra_binders,
        tables=new_tables,
    )
    _refuse_reads_left(new_term, tbl_name, "sparsify_table")
    if rewrote_count == 0:
        raise _refused("no statement reads it")
    try:
        derived(new_term, origin if origin is not None else term, by="sparsify_table")
    except IllegalCast as exc:
        raise DerivationRefusal(str(exc), fact=exc.fact) from exc

    origin_qual = getattr(
        origin, "qualname", getattr(origin, "__name__", term.name)
    )
    new_kern = made_kernel(
        new_term,
        origin if origin is not None else term,
        qualname=f"{origin_qual}.sparsify_table({tbl_name})",
        where=getattr(origin, "where", new_term.where),
        module=getattr(origin, "module", ""),
    )

    tier_str = "Exact" if packed.tier is SoundnessTier.EXACT else "BoundedApprox"
    if packed.tier is SoundnessTier.EXACT:
        bound: float = 0.0
    elif mode == "relative":
        bound = packed.max_col_rel_err
    elif mode == "row_relative":
        bound = packed.max_row_rel_err
    else:
        bound = packed.frobenius_rel_err

    meta = {
        "mode": mode,
        "table": tbl_name,
        "tol": packed.tol,
        "error_mode": "rel",
        "nnz_total": packed.nnz_total,
        "max_nnz_per_row": packed.max_nnz_per_row,
        "max_col_rel_err": packed.max_col_rel_err,
        "max_row_rel_err": packed.max_row_rel_err,
        "frobenius_rel_err": packed.frobenius_rel_err,
        "dropped_columns": packed.dropped_columns,
        "dropped_rows": packed.dropped_rows,
        "column_dynamic_range": packed.column_dynamic_range,
        "packed_sparse": packed,
        "source_kernel": term.name,
    }
    ev = _build_evidence(
        new_kern,
        name=f"sparsify_table({tbl_name})",
        tier=tier_str,
        statement=packed.certificate.statement,
        max_error_bound=bound,
        summary=packed.summary(),
        metadata=meta,
        claims=(
            packed.certificate,
            _packed_values(f"sparsify_table({tbl_name})", term, new_kern.term, packed),
        ),
    )
    return DerivedKernel(
        kernel=new_kern,
        evidence=ev,
        auxiliary={"packed": packed, "packed_sparse": packed},
    )


# =========================================================================
# Registry for wiring onto loopty.derive.Derivation
# =========================================================================

DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "low_rank_update": _adapt_derivation_method(low_rank_update),
    "levinson_toeplitz": _adapt_derivation_method(levinson_toeplitz),
    "cyclic_reduction": _adapt_derivation_method(cyclic_reduction),
    "householder_reflect": _adapt_derivation_method(householder_reflect),
    "iterative_refine": _adapt_derivation_method(iterative_refine),
    "sparse_matvec": _adapt_derivation_method(sparse_matvec),
}
