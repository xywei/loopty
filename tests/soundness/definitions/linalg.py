"""Independent soundness definitions for ``loopty.stdlib.linalg`` primitives."""

from __future__ import annotations

import numpy as np

from loopty.stdlib import linalg
from soundness.library import close, defines, run


def _spd_batch(batch: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(100 + batch * 17 + n * 31 + seed)
    m = rng.uniform(-1.0, 1.0, (batch, n, n))
    a = np.matmul(m, m.transpose(0, 2, 1)) + (n + 2.0) * np.eye(n)[None, :, :]
    return np.ascontiguousarray(a, dtype=np.float64)


def _diag_dom_batch(batch: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(200 + batch * 19 + n * 29 + seed)
    a = rng.uniform(-1.0, 1.0, (batch, n, n))
    a += (n + 4.0) * np.eye(n)[None, :, :]
    return np.ascontiguousarray(a, dtype=np.float64)


@defines("linalg.batched_gemm", "linalg.batched_matvec")
def linalg_gemm_and_matvec() -> None:
    rng = np.random.default_rng(11)
    for nb, m, k, n in ((0, 2, 2, 2), (2, 3, 0, 2), (2, 3, 4, 2)):
        a = np.ascontiguousarray(rng.uniform(-2.0, 2.0, (nb, m, k)), dtype=np.float64)
        b = np.ascontiguousarray(rng.uniform(-2.0, 2.0, (nb, k, n)), dtype=np.float64)
        got = run(
            linalg.batched_gemm,
            a=a,
            b=b,
            out=np.zeros((nb, m, n), dtype=np.float64),
        )
        want = np.matmul(a, b)
        close(got["out"], want, 1e-11)

        x = np.ascontiguousarray(rng.uniform(-2.0, 2.0, (nb, k)), dtype=np.float64)
        got_mv = run(
            linalg.batched_matvec,
            a=a,
            x=x,
            out=np.zeros((nb, m), dtype=np.float64),
        )
        want_mv = np.einsum("bmk,bk->bm", a, x)
        close(got_mv["out"], want_mv, 1e-11)


@defines(
    "linalg.batched_cholesky",
    "linalg.batched_trsm_lower",
    "linalg.batched_trsm_upper",
    "linalg.batched_cholesky_solve",
)
def linalg_cholesky_and_trsm() -> None:
    rng = np.random.default_rng(22)
    for nb, n, nrhs in ((0, 2, 1), (1, 1, 1), (2, 3, 2)):
        a = _spd_batch(nb, n)
        rhs = np.ascontiguousarray(
            rng.uniform(-2.0, 2.0, (nb, n, nrhs)), dtype=np.float64
        )
        got_chol = run(
            linalg.batched_cholesky,
            a=a,
            out=np.zeros((nb, n, n), dtype=np.float64),
        )
        l_mat = got_chol["out"]
        if nb > 0:
            close(np.matmul(l_mat, l_mat.transpose(0, 2, 1)), a, 1e-11)
            for bi in range(nb):
                assert np.all(np.diag(l_mat[bi]) > 0.0)
                close(np.triu(l_mat[bi], k=1), np.zeros((n, n)), 0.0)

        got_low = run(
            linalg.batched_trsm_lower,
            l_mat=l_mat,
            rhs=rhs,
            out=np.zeros((nb, n, nrhs), dtype=np.float64),
        )
        if nb > 0:
            close(np.matmul(l_mat, got_low["out"]), rhs, 1e-11)

        u_mat = np.ascontiguousarray(l_mat.transpose(0, 2, 1), dtype=np.float64)
        got_up = run(
            linalg.batched_trsm_upper,
            u_mat=u_mat,
            rhs=got_low["out"],
            out=np.zeros((nb, n, nrhs), dtype=np.float64),
        )
        if nb > 0:
            close(np.matmul(a, got_up["out"]), rhs, 1e-11)

        got_solve = run(
            linalg.batched_cholesky_solve,
            a=a,
            rhs=rhs,
            out=np.zeros((nb, n, nrhs), dtype=np.float64),
        )
        if nb > 0:
            close(np.matmul(a, got_solve["out"]), rhs, 1e-11)


@defines("linalg.batched_lu_nopivot", "linalg.batched_lu_solve")
def linalg_lu() -> None:
    rng = np.random.default_rng(33)
    for nb, n, nrhs in ((0, 2, 1), (1, 1, 1), (2, 3, 2)):
        a = _diag_dom_batch(nb, n)
        rhs = np.ascontiguousarray(
            rng.uniform(-2.0, 2.0, (nb, n, nrhs)), dtype=np.float64
        )
        got_lu = run(
            linalg.batched_lu_nopivot,
            a=a,
            l_out=np.zeros((nb, n, n), dtype=np.float64),
            u_out=np.zeros((nb, n, n), dtype=np.float64),
        )
        l_mat = got_lu["l_out"]
        u_mat = got_lu["u_out"]
        if nb > 0:
            close(np.matmul(l_mat, u_mat), a, 1e-11)
            for bi in range(nb):
                close(np.diag(l_mat[bi]), np.ones(n), 1e-12)
                close(np.triu(l_mat[bi], k=1), np.zeros((n, n)), 0.0)
                close(np.tril(u_mat[bi], k=-1), np.zeros((n, n)), 0.0)

        got_solve = run(
            linalg.batched_lu_solve,
            a=a,
            rhs=rhs,
            out=np.zeros((nb, n, nrhs), dtype=np.float64),
        )
        if nb > 0:
            close(np.matmul(a, got_solve["out"]), rhs, 1e-11)


@defines("linalg.batched_qr_mgs", "linalg.batched_qr_solve")
def linalg_qr() -> None:
    rng = np.random.default_rng(44)
    for nb, m, n, nrhs in ((0, 3, 2, 1), (2, 3, 3, 2), (2, 5, 3, 2)):
        a = np.ascontiguousarray(rng.uniform(-2.0, 2.0, (nb, m, n)), dtype=np.float64)
        if m == n and nb > 0:
            a += (n + 2.0) * np.eye(n)[None, :, :]
        rhs = np.ascontiguousarray(
            rng.uniform(-2.0, 2.0, (nb, m, nrhs)), dtype=np.float64
        )
        got_qr = run(
            linalg.batched_qr_mgs,
            a=a,
            q_out=np.zeros((nb, m, n), dtype=np.float64),
            r_out=np.zeros((nb, n, n), dtype=np.float64),
        )
        q_mat = got_qr["q_out"]
        r_mat = got_qr["r_out"]
        if nb > 0:
            close(np.matmul(q_mat, r_mat), a, 1e-11)
            close(
                np.matmul(q_mat.transpose(0, 2, 1), q_mat),
                np.broadcast_to(np.eye(n), (nb, n, n)),
                1e-11,
            )
            for bi in range(nb):
                close(np.tril(r_mat[bi], k=-1), np.zeros((n, n)), 0.0)

        got_solve = run(
            linalg.batched_qr_solve,
            a=a,
            rhs=rhs,
            out=np.zeros((nb, n, nrhs), dtype=np.float64),
        )
        if nb > 0:
            # Normal equations: A^T (A X - B) = 0 holds for both square & least-squares.
            resid = np.matmul(a, got_solve["out"]) - rhs
            normal_resid = np.matmul(a.transpose(0, 2, 1), resid)
            close(normal_resid, np.zeros_like(normal_resid), 1e-10)
