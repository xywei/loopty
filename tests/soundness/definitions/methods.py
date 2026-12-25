"""Soundness definitions for every ``@kernel`` shipped in :mod:`loopty.methods`."""

from __future__ import annotations

import numpy as np

from loopty import Rows
from loopty.methods import krylov, linalg, ml, sparse, special, stencil
from soundness.library import close, defines, run, sizes


@defines("krylov.axpy", "krylov.dot", "krylov.matvec")
def krylov_blas() -> None:
    for n, rng in sizes(7, 25):
        x = rng.normal(size=n)
        y = rng.normal(size=n)
        alpha = float(rng.normal())
        got_axpy = run(
            krylov.axpy, alpha=alpha, x=x, y=y, out=np.zeros(n)
        )["out"]
        close(got_axpy, alpha * x + y)

        got_dot = run(krylov.dot, x=x, y=y, out=np.zeros(1))["out"]
        close(got_dot[0], float(np.dot(x, y)))

        m = max(1, n // 2 + 1)
        A = rng.normal(size=(m, n))
        got_mv = run(krylov.matvec, A=A, x=x, y=np.zeros(m))["y"]
        close(got_mv, A @ x)


@defines("krylov.arnoldi_mgs_step", "krylov.givens_update")
def krylov_arnoldi_and_givens() -> None:
    rng = np.random.default_rng(17)
    n, m = 9, 4
    Q, _ = np.linalg.qr(rng.normal(size=(n, m)))
    V = np.ascontiguousarray(Q.T)
    w0 = rng.normal(size=n)
    got = run(
        krylov.arnoldi_mgs_step,
        V=V,
        w=w0.copy(),
        h=np.zeros(m),
        k_cols=3,
    )
    # Orthogonalized residual w is orthogonal to V[:3] and reconstructs w0.
    close(V[:3] @ got["w"], np.zeros(3))
    close(got["w"] + V[:3].T @ got["h"][:3], w0)

    # Givens rotations preserve Euclidean norm of Hessenberg column.
    h0 = rng.normal(size=m + 1)
    angles = rng.uniform(-np.pi, np.pi, size=m + 1)
    cs = np.cos(angles)
    sn = np.sin(angles)
    got_g = run(
        krylov.givens_update, h=h0.copy(), cs=cs, sn=sn, k_step=m
    )["h"]
    close(float(np.linalg.norm(got_g)), float(np.linalg.norm(h0)))


@defines("linalg.gemv", "linalg.gemm")
def linalg_blas() -> None:
    for n, rng in sizes(5, 13):
        m = n + 2
        k = max(1, n - 1)
        A = rng.normal(size=(m, n))
        x = rng.normal(size=n)
        got_mv = run(linalg.gemv, A=A, x=x, y=np.zeros(m))["y"]
        close(got_mv, A @ x)

        A2 = rng.normal(size=(m, k))
        B2 = rng.normal(size=(k, n))
        got_mm = run(linalg.gemm, A=A2, B=B2, C=np.zeros((m, n)))["C"]
        close(got_mm, A2 @ B2)


@defines("linalg.trsv_lower", "linalg.cholesky", "linalg.qr_mgs")
def linalg_factorizations() -> None:
    for n, rng in sizes(4, 8):
        if n == 0:
            continue
        M = rng.normal(size=(n, n))
        L = np.tril(M)
        np.fill_diagonal(L, np.abs(np.diag(L)) + 2.0)
        b = rng.normal(size=n)
        x = run(linalg.trsv_lower, L=L, b=b, x=np.zeros(n))["x"]
        close(L @ x, b)

        A_spd = M @ M.T + n * np.eye(n)
        L_chol = run(linalg.cholesky, A=A_spd, L=np.zeros((n, n)))["L"]
        close(L_chol @ L_chol.T, A_spd)
        close(np.triu(L_chol, k=1), np.zeros((n, n)))

        A_tall = rng.normal(size=(n + 3, n))
        out_qr = run(
            linalg.qr_mgs,
            A=A_tall,
            Q=np.zeros((n + 3, n)),
            R=np.zeros((n, n)),
        )
        close(out_qr["Q"] @ out_qr["R"], A_tall)
        close(out_qr["Q"].T @ out_qr["Q"], np.eye(n))
        close(np.tril(out_qr["R"], k=-1), np.zeros((n, n)))


@defines("sparse.spmv_csr")
def sparse_spmv() -> None:
    rng = np.random.default_rng(23)
    dense = rng.normal(size=(8, 7))
    dense[np.abs(dense) < 0.7] = 0.0
    dense[2, :] = 0.0
    csr = sparse.csr_from_dense(dense)
    x = rng.normal(size=7)
    off32 = csr["col"].offsets.astype(np.int32)
    got = run(
        sparse.spmv_csr,
        interpreted=False,
        cnt=csr["cnt"].numpy(),
        col=Rows(csr["col"].numpy(), offsets=off32),
        val=Rows(csr["val"].numpy(), offsets=off32),
        x=x,
        y=np.zeros(8),
    )["y"]
    close(got, dense @ x)


@defines("special.horner")
def special_horner() -> None:
    rng = np.random.default_rng(31)
    xs = rng.uniform(-2.0, 2.0, size=12)
    for deg in (0, 3, 6):
        coeffs = rng.normal(size=deg + 1)
        got = run(
            special.horner,
            coeffs=coeffs,
            x=xs,
            out=np.zeros_like(xs),
        )["out"]
        want = np.array(
            [sum(coeffs[k] * (float(xv) ** k) for k in range(deg + 1)) for xv in xs]
        )
        close(got, want)


@defines("special.exp1_vec", "special.ein_vec", "special.owens_t_vec")
def special_functions() -> None:
    import scipy.special as sp

    x_pos = np.array([0.05, 0.5, 1.0, 2.5, 8.0, 25.0])
    got_e1 = run(
        special.make_exp1_kernel(),
        interpreted=False,
        x=x_pos,
        out=np.zeros_like(x_pos),
    )["out"]
    close(got_e1, sp.exp1(x_pos), 1e-12)

    x_ein = np.array([0.0, 0.2, 1.0, 3.0])
    got_ein = run(
        special.make_ein_kernel(),
        interpreted=False,
        x=x_ein,
        out=np.zeros_like(x_ein),
    )["out"]
    want_ein = np.where(
        x_ein == 0.0,
        0.0,
        sp.exp1(np.where(x_ein == 0.0, 1.0, x_ein))
        + np.euler_gamma
        + np.log(np.where(x_ein == 0.0, 1.0, x_ein)),
    )
    close(got_ein, want_ein, 1e-12)

    h = np.array([-1.5, 0.0, 0.75, 2.0])
    a = np.array([-2.0, 0.5, 1.5, -0.25])
    got_t = run(
        special.make_owens_t_kernel(),
        interpreted=False,
        h=h,
        a=a,
        out=np.zeros_like(h),
    )["out"]
    close(got_t, sp.owens_t(h, a), 1e-12)


@defines("stencil.stencil_1d", "stencil.jacobi_2d")
def stencils() -> None:
    for n, rng in sizes(5, 16):
        u1 = rng.normal(size=n)
        got1 = run(
            stencil.stencil_1d,
            u=u1,
            out=np.zeros(n),
            c_left=0.25,
            c_center=0.5,
            c_right=0.25,
        )["out"]
        want1 = u1.copy()
        if n > 2:
            want1[1:-1] = 0.25 * u1[:-2] + 0.5 * u1[1:-1] + 0.25 * u1[2:]
        close(got1, want1)

    rng2 = np.random.default_rng(41)
    u2 = rng2.normal(size=(7, 9))
    got2 = run(stencil.jacobi_2d, u=u2, out=np.zeros_like(u2))["out"]
    want2 = u2.copy()
    want2[1:-1, 1:-1] = 0.25 * (
        u2[:-2, 1:-1] + u2[2:, 1:-1] + u2[1:-1, :-2] + u2[1:-1, 2:]
    )
    close(got2, want2)


@defines("ml.relu_vec")
def ml_relu() -> None:
    for n, rng in sizes(6, 19):
        x = rng.normal(size=n)
        got = run(ml.relu, x=x, out=np.zeros(n))["out"]
        close(got, np.maximum(x, 0.0))
