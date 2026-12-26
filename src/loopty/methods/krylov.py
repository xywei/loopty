"""Verified Krylov subspace linear solvers and declarative building-block kernels.

Provides ISL-verified (``0 REFUTED``) Loopty ``@kernel`` building blocks
(``axpy``, ``dot``, ``matvec``, ``arnoldi_mgs_step``, ``givens_update``) and
practical compiled solvers for symmetric and nonsymmetric linear systems:

- :func:`cg`: Conjugate Gradient for symmetric positive definite (SPD) systems
- :func:`pcg`: Preconditioned Conjugate Gradient (Jacobi or custom preconditioner)
- :func:`bicgstab`: BiConjugate Gradient Stabilized for general nonsymmetric systems
- :func:`gmres`: Restarted GMRES with Modified Gram-Schmidt + Givens Hessenberg QR
- :func:`minres`: Minimum Residual solver for symmetric indefinite systems
- :func:`lanczos`: Symmetric Lanczos tridiagonalization and Ritz eigenpairs
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    arnoldi_mgs_step: Any
    axpy: Any
    dot: Any
    givens_update: Any
    matvec: Any

__all__ = [
    "METHODS",
    "KrylovResult",
    "LanczosResult",
    "arnoldi_mgs_step",
    "axpy",
    "bicgstab",
    "cg",
    "dot",
    "givens_update",
    "gmres",
    "lanczos",
    "make_krylov_kernels",
    "matvec",
    "minres",
    "pcg",
    "register_methods",
]

_KERNEL_NAMES: frozenset[str] = frozenset(
    {"axpy", "dot", "matvec", "arnoldi_mgs_step", "givens_update"}
)


@dataclass(frozen=True)
class KrylovResult:
    """Solution summary returned by Krylov linear solvers."""

    x: Any
    converged: bool
    iterations: int
    residual_norm: float


@dataclass(frozen=True)
class LanczosResult:
    """Tridiagonalization and Ritz eigenpair summary returned by :func:`lanczos`."""

    alphas: Any
    betas: Any
    V: Any
    eigenvalues: Any
    eigenvectors: Any
    iterations: int


@lru_cache(maxsize=1)
def make_krylov_kernels() -> dict[str, Any]:
    """Lazily define and cache the declarative Krylov ``@kernel`` building blocks."""
    from loopty import Arr, Fin, Nat, Real, dims, kernel, local, reduce_sum

    m, n = dims("m n")

    @kernel
    def axpy(
        alpha: Real,
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ):
        """Vector linear combination ``out[i] = alpha * x[i] + y[i]``."""
        for i in out.dom:
            out[i] = alpha * x[i] + y[i]

    @kernel
    def dot(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        out: Arr[Fin[1], Real],
    ):
        """Euclidean inner product ``out[0] = sum_i x[i] * y[i]``."""
        for t in out.dom:
            out[t] = reduce_sum(x[i] * y[i] for i in x.dom)

    @kernel
    def matvec(
        A: Arr[Fin[m], Fin[n], Real],
        x: Arr[Fin[n], Real],
        y: Arr[Fin[m], Real],
    ):
        """Dense matrix-vector product ``y[i] = sum_j A[i, j] * x[j]``."""
        for i in y.dom:
            y[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])

    @kernel
    def arnoldi_mgs_step(
        V: Arr[Fin[m], Fin[n], Real],
        w: Arr[Fin[n], Real],
        h: Arr[Fin[m], Real],
        k_cols: Nat,
    ):
        """Modified Gram-Schmidt orthogonalization of ``w`` against ``V[:k_cols]``."""
        for j in Fin[m]:
            if j < k_cols:
                h[j] = reduce_sum(V[j, i] * w[i] for i in w.dom)
                for i2 in w.dom:
                    w[i2] = w[i2] - h[j] * V[j, i2]

    @kernel
    def givens_update(
        h: Arr[Fin[m], Real],
        cs: Arr[Fin[m], Real],
        sn: Arr[Fin[m], Real],
        k_step: Nat,
    ):
        """Apply ``k_step`` stored Givens rotations to Hessenberg column ``h``."""
        saved = local(Fin[m], Real, init=None)
        for i in Fin[m]:
            if i < k_step and i + 1 < m:
                saved[i] = cs[i] * h[i] + sn[i] * h[i + 1]
                h[i + 1] = -sn[i] * h[i] + cs[i] * h[i + 1]
                h[i] = saved[i]

    return {
        "axpy": axpy,
        "dot": dot,
        "matvec": matvec,
        "arnoldi_mgs_step": arnoldi_mgs_step,
        "givens_update": givens_update,
    }


def _schedule_krylov_bundle(target: str = "c", **opts: Any) -> dict[str, Any]:
    from loopty import Schedule

    return {
        name: Schedule(knl, target=target, **opts)
        for name, knl in make_krylov_kernels().items()
    }


@lru_cache(maxsize=4)
def _compiled_krylov_ops(target: str = "c") -> dict[str, Any]:
    """Compile and cache all Krylov building-block kernels for ``target``."""
    kernels = make_krylov_kernels()
    if target == "native":
        return kernels
    from loopty import Schedule

    return {
        name: Schedule(knl, target=target).compile()
        for name, knl in kernels.items()
    }


class _KrylovBackend:
    """Thin adapter running Krylov vector/operator steps on compiled Loopty kernels."""

    def __init__(self, target: str = "c") -> None:
        import numpy as np

        self.target = target
        self.ops = _compiled_krylov_ops(target)
        self._scalar_buf = np.zeros(1, dtype=np.float64)

    def dot(self, x: Any, y: Any) -> float:
        buf = self._scalar_buf
        buf[0] = 0.0
        if self.target == "native":
            from loopty import Arr

            out_arr = Arr.from_numpy(buf)
            self.ops["dot"](x=Arr.from_numpy(x), y=Arr.from_numpy(y), out=out_arr)
            return float(out_arr.numpy()[0])
        self.ops["dot"](x=x, y=y, out=buf)
        return float(buf[0])

    def norm(self, x: Any) -> float:
        return math.sqrt(max(0.0, self.dot(x, x)))

    def axpy(self, alpha: float, x: Any, y: Any, out: Any | None = None) -> Any:
        import numpy as np

        dst = np.empty_like(y) if out is None else out
        if self.target == "native":
            from loopty import Arr

            dst_arr = Arr.from_numpy(dst)
            self.ops["axpy"](
                alpha=float(alpha),
                x=Arr.from_numpy(x),
                y=Arr.from_numpy(y),
                out=dst_arr,
            )
            return dst_arr.numpy()
        self.ops["axpy"](alpha=float(alpha), x=x, y=y, out=dst)
        return dst

    def make_matvec(self, A: Any) -> Any:
        import numpy as np

        if callable(A):
            return lambda v: np.ascontiguousarray(A(v), dtype=np.float64)

        A_arr = np.ascontiguousarray(A, dtype=np.float64)
        if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
            raise ValueError(f"Expected square 2D matrix A, got shape {A_arr.shape}")

        def _apply(v: Any) -> Any:
            out = np.zeros(A_arr.shape[0], dtype=np.float64)
            if self.target == "native":
                from loopty import Arr

                out_arr = Arr.from_numpy(out)
                self.ops["matvec"](
                    A=Arr.from_numpy(A_arr),
                    x=Arr.from_numpy(v),
                    y=out_arr,
                )
                return out_arr.numpy()
            self.ops["matvec"](A=A_arr, x=v, y=out)
            return out

        return _apply

    def arnoldi_mgs(self, V: Any, w: Any, h: Any, k_cols: int) -> None:
        if self.target == "native":
            from loopty import Arr

            V_arr = Arr.from_numpy(V)
            w_arr = Arr.from_numpy(w)
            h_arr = Arr.from_numpy(h)
            self.ops["arnoldi_mgs_step"](
                V=V_arr, w=w_arr, h=h_arr, k_cols=int(k_cols)
            )
            w[:] = w_arr.numpy()
            h[:] = h_arr.numpy()
            return
        self.ops["arnoldi_mgs_step"](V=V, w=w, h=h, k_cols=int(k_cols))

    def givens_update(self, h: Any, cs: Any, sn: Any, k_step: int) -> None:
        if self.target == "native":
            from loopty import Arr

            h_arr = Arr.from_numpy(h)
            self.ops["givens_update"](
                h=h_arr,
                cs=Arr.from_numpy(cs),
                sn=Arr.from_numpy(sn),
                k_step=int(k_step),
            )
            h[:] = h_arr.numpy()
            return
        self.ops["givens_update"](h=h, cs=cs, sn=sn, k_step=int(k_step))


def _prepare_initial(b: Any, x0: Any | None) -> tuple[Any, Any]:
    import numpy as np

    b_vec = np.ascontiguousarray(b, dtype=np.float64)
    if b_vec.ndim != 1:
        raise ValueError(f"Expected 1D RHS vector b, got shape {b_vec.shape}")
    if x0 is None:
        x_vec = np.zeros_like(b_vec)
    else:
        x_vec = np.ascontiguousarray(x0, dtype=np.float64).copy()
        if x_vec.shape != b_vec.shape:
            raise ValueError(
                f"x0 shape {x_vec.shape} does not match b shape {b_vec.shape}"
            )
    return b_vec, x_vec


def cg(
    A: Any,
    b: Any,
    *,
    x0: Any | None = None,
    tol: float = 1e-12,
    maxiter: int | None = None,
    target: str = "c",
) -> KrylovResult:
    """Solve SPD system ``A x = b`` by CG using compiled Loopty kernels."""
    b_vec, x = _prepare_initial(b, x0)
    n = len(b_vec)
    limit = n * 10 if maxiter is None else int(maxiter)
    bk = _KrylovBackend(target=target)
    apply_A = bk.make_matvec(A)

    b_norm = bk.norm(b_vec)
    if b_norm == 0.0:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=0.0)
    thresh = tol * b_norm

    r = bk.axpy(-1.0, apply_A(x), b_vec)
    rs_old = bk.dot(r, r)
    res_norm = math.sqrt(max(0.0, rs_old))
    if res_norm <= thresh:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=res_norm)

    p = r.copy()
    iters = 0
    for it in range(1, limit + 1):
        iters = it
        Ap = apply_A(p)
        pAp = bk.dot(p, Ap)
        if pAp <= 0.0:
            break
        alpha = rs_old / pAp
        x = bk.axpy(alpha, p, x)
        r = bk.axpy(-alpha, Ap, r)
        rs_new = bk.dot(r, r)
        res_norm = math.sqrt(max(0.0, rs_new))
        if res_norm <= thresh:
            return KrylovResult(
                x=x, converged=True, iterations=it, residual_norm=res_norm
            )
        beta = rs_new / rs_old
        p = bk.axpy(beta, p, r)
        rs_old = rs_new

    return KrylovResult(x=x, converged=False, iterations=iters, residual_norm=res_norm)


def _make_preconditioner(A: Any, M: Any | None, n: int) -> Any:
    import numpy as np

    if M is None:
        if not callable(A):
            diag = np.diag(np.asarray(A, dtype=np.float64))
            inv_diag = np.where(np.abs(diag) > 0.0, 1.0 / diag, 1.0)
            return lambda r: np.ascontiguousarray(inv_diag * r, dtype=np.float64)
        return lambda r: r.copy()
    if callable(M):
        return lambda r: np.ascontiguousarray(M(r), dtype=np.float64)
    M_arr = np.asarray(M, dtype=np.float64)
    if M_arr.ndim == 1:
        if M_arr.shape[0] != n:
            raise ValueError(f"Diagonal preconditioner length {M_arr.shape[0]} != {n}")
        return lambda r: np.ascontiguousarray(M_arr * r, dtype=np.float64)
    if M_arr.ndim == 2:
        if M_arr.shape != (n, n):
            raise ValueError(f"Matrix preconditioner shape {M_arr.shape} != {(n, n)}")
        return lambda r: np.ascontiguousarray(M_arr @ r, dtype=np.float64)
    raise ValueError(f"Unsupported preconditioner M of shape {M_arr.shape}")


def pcg(
    A: Any,
    b: Any,
    *,
    M: Any | None = None,
    x0: Any | None = None,
    tol: float = 1e-12,
    maxiter: int | None = None,
    target: str = "c",
) -> KrylovResult:
    """Solve SPD system ``A x = b`` by Preconditioned Conjugate Gradient.

    ``M`` approximates ``A^{-1}`` and may be a callable ``M(r)``, a 1D diagonal
    inverse vector, a 2D dense matrix, or ``None`` (defaults to Jacobi diagonal
    preconditioning ``1 / diag(A)`` when ``A`` is dense).
    """
    b_vec, x = _prepare_initial(b, x0)
    n = len(b_vec)
    limit = n * 10 if maxiter is None else int(maxiter)
    bk = _KrylovBackend(target=target)
    apply_A = bk.make_matvec(A)
    apply_M = _make_preconditioner(A, M, n)

    b_norm = bk.norm(b_vec)
    if b_norm == 0.0:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=0.0)
    thresh = tol * b_norm

    r = bk.axpy(-1.0, apply_A(x), b_vec)
    res_norm = bk.norm(r)
    if res_norm <= thresh:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=res_norm)

    z = apply_M(r)
    p = z.copy()
    rz_old = bk.dot(r, z)
    iters = 0
    for it in range(1, limit + 1):
        iters = it
        Ap = apply_A(p)
        pAp = bk.dot(p, Ap)
        if pAp <= 0.0:
            break
        alpha = rz_old / pAp
        x = bk.axpy(alpha, p, x)
        r = bk.axpy(-alpha, Ap, r)
        res_norm = bk.norm(r)
        if res_norm <= thresh:
            return KrylovResult(
                x=x, converged=True, iterations=it, residual_norm=res_norm
            )
        z = apply_M(r)
        rz_new = bk.dot(r, z)
        if rz_old == 0.0:
            break
        beta = rz_new / rz_old
        p = bk.axpy(beta, p, z)
        rz_old = rz_new

    return KrylovResult(x=x, converged=False, iterations=iters, residual_norm=res_norm)


def bicgstab(
    A: Any,
    b: Any,
    *,
    x0: Any | None = None,
    tol: float = 1e-12,
    maxiter: int | None = None,
    target: str = "c",
) -> KrylovResult:
    """Solve nonsymmetric ``A x = b`` by BiCGSTAB using compiled Loopty kernels."""
    import numpy as np

    b_vec, x = _prepare_initial(b, x0)
    n = len(b_vec)
    limit = n * 10 if maxiter is None else int(maxiter)
    bk = _KrylovBackend(target=target)
    apply_A = bk.make_matvec(A)

    b_norm = bk.norm(b_vec)
    if b_norm == 0.0:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=0.0)
    thresh = tol * b_norm

    r = bk.axpy(-1.0, apply_A(x), b_vec)
    res_norm = bk.norm(r)
    if res_norm <= thresh:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=res_norm)

    r_hat = r.copy()
    rho_prev = 1.0
    alpha = 1.0
    omega = 1.0
    v = np.zeros_like(b_vec)
    p = np.zeros_like(b_vec)

    iters = 0
    for it in range(1, limit + 1):
        iters = it
        rho = bk.dot(r_hat, r)
        if abs(rho) < 1e-300:
            break
        if it == 1:
            p = r.copy()
        else:
            beta = (rho / rho_prev) * (alpha / omega)
            # p = r + beta * (p - omega * v)
            tmp = bk.axpy(-omega, v, p)
            p = bk.axpy(beta, tmp, r)

        v = apply_A(p)
        r_hat_v = bk.dot(r_hat, v)
        if abs(r_hat_v) < 1e-300:
            break
        alpha = rho / r_hat_v
        s = bk.axpy(-alpha, v, r)
        s_norm = bk.norm(s)
        if s_norm <= thresh:
            x = bk.axpy(alpha, p, x)
            return KrylovResult(
                x=x, converged=True, iterations=it, residual_norm=s_norm
            )

        t = apply_A(s)
        tt = bk.dot(t, t)
        if abs(tt) < 1e-300:
            break
        omega = bk.dot(t, s) / tt
        x = bk.axpy(alpha, p, x)
        x = bk.axpy(omega, s, x)
        r = bk.axpy(-omega, t, s)
        res_norm = bk.norm(r)
        if res_norm <= thresh:
            return KrylovResult(
                x=x, converged=True, iterations=it, residual_norm=res_norm
            )
        if abs(omega) < 1e-300:
            break
        rho_prev = rho

    return KrylovResult(x=x, converged=False, iterations=iters, residual_norm=res_norm)


def _solve_upper_triangular(H: Any, g: Any, k: int) -> Any:
    """Back-substitution solving ``H[:k, :k] y = g[:k]``."""
    import numpy as np

    y = np.zeros(k, dtype=np.float64)
    for i in range(k - 1, -1, -1):
        acc = float(g[i])
        for j in range(i + 1, k):
            acc -= float(H[i, j]) * float(y[j])
        y[i] = acc / float(H[i, i])
    return y


def gmres(
    A: Any,
    b: Any,
    *,
    x0: Any | None = None,
    restart: int = 30,
    tol: float = 1e-12,
    maxiter: int | None = None,
    target: str = "c",
) -> KrylovResult:
    """Solve nonsymmetric ``A x = b`` by restarted GMRES(``restart``).

    Uses compiled Loopty ``matvec``, ``arnoldi_mgs_step``, ``givens_update``,
    ``dot``, and ``axpy`` kernels at every Arnoldi step.
    """
    import numpy as np

    b_vec, x = _prepare_initial(b, x0)
    n = len(b_vec)
    m_sub = max(1, min(int(restart), n))
    limit = max(1, n * 10) if maxiter is None else int(maxiter)
    bk = _KrylovBackend(target=target)
    apply_A = bk.make_matvec(A)

    b_norm = bk.norm(b_vec)
    if b_norm == 0.0:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=0.0)
    thresh = tol * b_norm

    r = bk.axpy(-1.0, apply_A(x), b_vec)
    beta = bk.norm(r)
    if beta <= thresh:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=beta)

    total_iters = 0
    while total_iters < limit:
        V = np.zeros((m_sub + 1, n), dtype=np.float64)
        H = np.zeros((m_sub + 1, m_sub), dtype=np.float64)
        cs = np.zeros(m_sub + 1, dtype=np.float64)
        sn = np.zeros(m_sub + 1, dtype=np.float64)
        g = np.zeros(m_sub + 1, dtype=np.float64)

        V[0] = r / beta
        g[0] = beta

        k_done = 0
        for j in range(m_sub):
            if total_iters >= limit:
                break
            total_iters += 1
            k_done = j + 1

            w = apply_A(V[j])
            h_col = np.zeros(m_sub + 1, dtype=np.float64)
            bk.arnoldi_mgs(V, w, h_col, j + 1)
            h_next = bk.norm(w)
            h_col[j + 1] = h_next
            if h_next > 1e-15:
                V[j + 1] = w / h_next

            # Apply previous j Givens rotations via compiled Loopty kernel.
            if j > 0:
                bk.givens_update(h_col, cs, sn, j)

            # Compute new Givens rotation eliminating h_col[j + 1].
            denom = math.hypot(float(h_col[j]), float(h_col[j + 1]))
            if denom == 0.0:
                cs[j] = 1.0
                sn[j] = 0.0
            else:
                cs[j] = float(h_col[j]) / denom
                sn[j] = float(h_col[j + 1]) / denom

            h_col[j] = cs[j] * h_col[j] + sn[j] * h_col[j + 1]
            h_col[j + 1] = 0.0
            H[:, j] = h_col

            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]

            res_est = abs(float(g[j + 1]))
            if res_est <= thresh or h_next <= 1e-15:
                break

        if k_done > 0:
            y = _solve_upper_triangular(H, g, k_done)
            for j in range(k_done):
                x = bk.axpy(float(y[j]), V[j], x)

        r = bk.axpy(-1.0, apply_A(x), b_vec)
        beta = bk.norm(r)
        if beta <= thresh:
            return KrylovResult(
                x=x, converged=True, iterations=total_iters, residual_norm=beta
            )

    return KrylovResult(
        x=x, converged=False, iterations=total_iters, residual_norm=beta
    )


def minres(
    A: Any,
    b: Any,
    *,
    x0: Any | None = None,
    tol: float = 1e-12,
    maxiter: int | None = None,
    target: str = "c",
) -> KrylovResult:
    """Solve symmetric (possibly indefinite) ``A x = b`` via MINRES.

    Implements the Paige-Saunders 3-term Lanczos + streaming Givens QR recurrence
    using compiled Loopty ``matvec``, ``dot``, and ``axpy`` kernels.
    """
    import numpy as np

    b_vec, x = _prepare_initial(b, x0)
    n = len(b_vec)
    limit = max(1, n * 10) if maxiter is None else int(maxiter)
    bk = _KrylovBackend(target=target)
    apply_A = bk.make_matvec(A)

    b_norm = bk.norm(b_vec)
    if b_norm == 0.0:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=0.0)
    thresh = tol * b_norm

    r0 = bk.axpy(-1.0, apply_A(x), b_vec)
    beta = bk.norm(r0)
    if beta <= thresh:
        return KrylovResult(x=x, converged=True, iterations=0, residual_norm=beta)

    v_prev = np.zeros(n, dtype=np.float64)
    v = r0 / beta
    beta_prev = 0.0

    w_prev = np.zeros(n, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)

    c_prev, s_prev = 1.0, 0.0
    c, s = 1.0, 0.0
    eta = beta

    iters = 0
    for it in range(1, limit + 1):
        iters = it
        u = apply_A(v)
        if it > 1:
            u = bk.axpy(-beta_prev, v_prev, u)
        alpha = bk.dot(v, u)
        u = bk.axpy(-alpha, v, u)
        beta_next = bk.norm(u)

        # Apply previous two Givens rotations to (beta_prev, alpha, beta_next).
        eps_k = s_prev * beta_prev
        delta_bar = c_prev * beta_prev
        delta_k = c * delta_bar + s * alpha
        gamma_bar = -s * delta_bar + c * alpha

        gamma_k = math.hypot(gamma_bar, beta_next)
        if gamma_k == 0.0:
            break
        c_new = gamma_bar / gamma_k
        s_new = beta_next / gamma_k

        tau_k = c_new * eta
        eta_new = -s_new * eta

        # w_new = (v - delta_k * w - eps_k * w_prev) / gamma_k
        tmp = bk.axpy(-delta_k, w, v)
        if it > 2:
            tmp = bk.axpy(-eps_k, w_prev, tmp)
        w_new = tmp / gamma_k
        x = bk.axpy(tau_k, w_new, x)

        res_est = abs(eta_new)
        if res_est <= thresh or beta_next <= 1e-15:
            true_r = bk.axpy(-1.0, apply_A(x), b_vec)
            true_norm = bk.norm(true_r)
            if true_norm <= thresh:
                return KrylovResult(
                    x=x, converged=True, iterations=it, residual_norm=true_norm
                )
            if beta_next <= 1e-15:
                return KrylovResult(
                    x=x, converged=False, iterations=it, residual_norm=true_norm
                )

        w_prev, w = w, w_new
        c_prev, s_prev = c, s
        c, s = c_new, s_new
        v_prev, v = v, u / beta_next
        beta_prev = beta_next
        eta = eta_new

    true_r = bk.axpy(-1.0, apply_A(x), b_vec)
    true_norm = bk.norm(true_r)
    return KrylovResult(
        x=x,
        converged=true_norm <= thresh,
        iterations=iters,
        residual_norm=true_norm,
    )


def lanczos(
    A: Any,
    v0: Any | None = None,
    *,
    steps: int | None = None,
    tol: float = 1e-13,
    reorthogonalize: bool = True,
    target: str = "c",
) -> LanczosResult:
    """Symmetric Lanczos tridiagonalization ``A V_k = V_k T_k + beta_k v_{k+1} e_k^T``.

    Uses compiled Loopty ``matvec``, ``dot``, ``axpy``, and (when
    ``reorthogonalize=True``) ``arnoldi_mgs_step`` kernels to maintain orthonormal
    basis vectors and compute accurate extreme Ritz eigenpairs.
    """
    import numpy as np

    if callable(A):
        if v0 is None:
            raise ValueError("v0 must be provided when A is a callable operator")
        n = int(np.asarray(v0, dtype=np.float64).shape[0])
    else:
        A_arr = np.asarray(A, dtype=np.float64)
        if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
            raise ValueError(f"Expected square 2D matrix A, got shape {A_arr.shape}")
        n = int(A_arr.shape[0])

    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return LanczosResult(
            alphas=empty,
            betas=empty,
            V=np.empty((0, 0), dtype=np.float64),
            eigenvalues=empty,
            eigenvectors=np.empty((0, 0), dtype=np.float64),
            iterations=0,
        )

    m = n if steps is None else max(1, min(int(steps), n))
    bk = _KrylovBackend(target=target)
    apply_A = bk.make_matvec(A)

    if v0 is None:
        vec = np.ones(n, dtype=np.float64)
    else:
        vec = np.ascontiguousarray(v0, dtype=np.float64).copy()
        if vec.ndim != 1 or vec.shape[0] != n:
            raise ValueError(f"Expected 1D v0 of length {n}, got shape {vec.shape}")
    v0_norm = bk.norm(vec)
    if v0_norm == 0.0:
        raise ValueError("Starting vector v0 must be nonzero")

    V = np.zeros((m, n), dtype=np.float64)
    alphas = np.zeros(m, dtype=np.float64)
    betas = np.zeros(max(0, m - 1), dtype=np.float64)
    V[0] = vec / v0_norm

    k_done = 0
    for j in range(m):
        k_done = j + 1
        w = apply_A(V[j])
        if j > 0:
            w = bk.axpy(-float(betas[j - 1]), V[j - 1], w)
        alpha_j = bk.dot(V[j], w)
        alphas[j] = alpha_j
        w = bk.axpy(-alpha_j, V[j], w)

        if reorthogonalize:
            h_tmp = np.zeros(m, dtype=np.float64)
            bk.arnoldi_mgs(V, w, h_tmp, j + 1)

        if j + 1 < m:
            beta_j = bk.norm(w)
            if beta_j <= tol:
                break
            betas[j] = beta_j
            V[j + 1] = w / beta_j

    alphas_k = alphas[:k_done].copy()
    betas_k = betas[: max(0, k_done - 1)].copy()
    V_k = V[:k_done].copy()

    T = np.diag(alphas_k)
    if k_done > 1:
        T = T + np.diag(betas_k, 1) + np.diag(betas_k, -1)
    evals, evecs_T = np.linalg.eigh(T)
    ritz_vecs = V_k.T @ evecs_T
    return LanczosResult(
        alphas=alphas_k,
        betas=betas_k,
        V=V_k,
        eigenvalues=evals,
        eigenvectors=ritz_vecs,
        iterations=k_done,
    )


def _ref_linear_solve(A: Any, b: Any, **_kwargs: Any) -> Any:
    import numpy as np

    return np.linalg.solve(
        np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64)
    )


def _ref_lanczos_eigs(A: Any, v0: Any | None = None, **_kwargs: Any) -> Any:
    import numpy as np

    return np.linalg.eigvalsh(np.asarray(A, dtype=np.float64))


METHODS: dict[str, Method] = {
    "cg": Method(
        name="cg",
        domain="krylov",
        summary="Conjugate Gradient solver for SPD linear systems.",
        kernel=make_krylov_kernels,
        spec=MethodSpec(
            lanky_ref="lanky.known.distribute",
            preconditions=(
                "A is symmetric positive definite (A = A^T, x^T A x > 0 for x != 0)",
                "b has shape (n,)",
            ),
            invariants=(
                "search directions are A-conjugate: p_i^T A p_j = 0 for i != j",
                "residuals are mutually orthogonal: r_i^T r_j = 0 for i != j",
                "A-norm error ||x - x_*||_A decreases monotonically each iteration",
            ),
        ),
        reference=_ref_linear_solve,
        schedule_builder=_schedule_krylov_bundle,
        complexity="O(k (nnz(A) + 5 n)) flops for k iterations",
        runner=cg,
    ),
    "pcg": Method(
        name="pcg",
        domain="krylov",
        summary="Preconditioned Conjugate Gradient solver for SPD systems.",
        kernel=make_krylov_kernels,
        spec=MethodSpec(
            lanky_ref="lanky.known.distribute",
            preconditions=(
                "A is symmetric positive definite",
                "Preconditioner M is symmetric positive definite approximating A^{-1}",
            ),
            invariants=(
                "M-preconditioned residuals satisfy r_i^T M r_j = 0 for i != j",
                "search directions are A-conjugate: p_i^T A p_j = 0 for i != j",
            ),
        ),
        reference=_ref_linear_solve,
        schedule_builder=_schedule_krylov_bundle,
        complexity="O(k (nnz(A) + cost(M) + 6 n)) flops for k iterations",
        runner=pcg,
    ),
    "bicgstab": Method(
        name="bicgstab",
        domain="krylov",
        summary="BiCGSTAB Krylov solver for general nonsymmetric linear systems.",
        kernel=make_krylov_kernels,
        spec=MethodSpec(
            lanky_ref="lanky.known.sum_of_sums",
            preconditions=(
                "A is a nonsingular n x n real linear operator",
                "b has shape (n,)",
            ),
            invariants=(
                "combines BiCG Petrov-Galerkin step with degree-1 GMRES stabilization",
                "converges to ||b - A x||_2 <= tol * ||b||_2 absent breakdown",
            ),
        ),
        reference=_ref_linear_solve,
        schedule_builder=_schedule_krylov_bundle,
        complexity="O(k (2 nnz(A) + 12 n)) flops for k iterations",
        runner=bicgstab,
    ),
    "gmres": Method(
        name="gmres",
        domain="krylov",
        summary=(
            "Restarted GMRES(m) with Modified Gram-Schmidt Arnoldi "
            "and Givens Hessenberg QR."
        ),
        kernel=make_krylov_kernels,
        spec=MethodSpec(
            lanky_ref="lanky.known.orthogonal_preserves_norm",
            lanky_fallbacks=("lanky.known.sum_exchange",),
            preconditions=(
                "A is a nonsingular n x n real linear operator",
                "restart >= 1",
            ),
            invariants=(
                "Arnoldi basis columns satisfy V_m^T V_m = I_m",
                "minimizes Euclidean residual ||b - A x||_2 over x_0 + K_k(A, r_0)",
                "Givens rotations preserve ||beta e_1 - H_k y||_2 exactly",
            ),
        ),
        reference=_ref_linear_solve,
        schedule_builder=_schedule_krylov_bundle,
        complexity="O(k nnz(A) + k^2 n) flops per restart cycle of length k",
        runner=gmres,
    ),
    "minres": Method(
        name="minres",
        domain="krylov",
        summary=(
            "Minimum Residual (MINRES) solver for symmetric indefinite linear systems."
        ),
        kernel=make_krylov_kernels,
        spec=MethodSpec(
            lanky_ref="lanky.known.orthogonal_preserves_norm",
            lanky_fallbacks=("lanky.known.sum_exchange",),
            preconditions=(
                "A is symmetric (A = A^T), possibly indefinite, and nonsingular",
                "b has shape (n,)",
            ),
            invariants=(
                "minimizes Euclidean residual ||b - A x||_2 over x_0 + K_k(A, r_0)",
                "3-term symmetric Lanczos recurrence with O(n) storage",
            ),
        ),
        reference=_ref_linear_solve,
        schedule_builder=_schedule_krylov_bundle,
        complexity="O(k (nnz(A) + 9 n)) flops for k iterations, O(n) memory",
        runner=minres,
    ),
    "lanczos": Method(
        name="lanczos",
        domain="krylov",
        summary=(
            "Symmetric Lanczos tridiagonalization and extreme Ritz eigenpairs."
        ),
        kernel=make_krylov_kernels,
        spec=MethodSpec(
            lanky_ref="lanky.known.orthogonal_preserves_norm",
            lanky_fallbacks=("lanky.known.sum_exchange",),
            preconditions=(
                "A is symmetric (A = A^T) of shape (n, n)",
                "optional starting vector v0 is nonzero of shape (n,)",
            ),
            invariants=(
                "orthonormal Krylov basis: V_k V_k^T = I_k",
                "tridiagonal projection: V_k A V_k^T = T_k",
                "Ritz eigenvalues approximate extreme eigenvalues of A",
            ),
        ),
        reference=_ref_lanczos_eigs,
        schedule_builder=_schedule_krylov_bundle,
        complexity="O(k (nnz(A) + k n)) flops with reorthogonalization",
        runner=lambda A, v0=None, *, target="c", **kw: lanczos(
            A, v0, target=target, **kw
        ).eigenvalues,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all Krylov solvers in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name in _KERNEL_NAMES:
        knl = make_krylov_kernels()[name]
        globals()[name] = knl
        return knl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
