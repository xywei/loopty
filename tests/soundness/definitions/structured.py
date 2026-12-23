"""Solvers and updates: the equation the result has to satisfy."""

from __future__ import annotations

import numpy as np

from loopty.derive import structured as lib
from soundness.library import close, defines, run, sizes


def _tridiagonal(below, middle, above) -> np.ndarray:
    n = len(middle)
    full = np.zeros((n, n))
    for i in range(n):
        full[i, i] += middle[i]
        if i > 0:
            full[i, i - 1] += below[i]
        if i + 1 < n:
            full[i, i + 1] += above[i]
    return full


@defines("structured.cyclic_tridiag_thomas_kernel")
def cyclic() -> None:
    # below three unknowns the corners fall on the other diagonals
    for n in (3, 4, 9, 40):
        rng = np.random.default_rng(n)
        a, c, rhs = rng.uniform(-1, 1, (3, n))
        b = rng.uniform(3, 4, n)
        full = _tridiagonal(a, b, c)
        full[n - 1, 0] += a[0]
        full[0, n - 1] += c[n - 1]
        x = run(lib._cyclic_tridiag_thomas_kernel, a=a, b=b, c=c, rhs=rhs,
                x=np.zeros(n))["x"]
        close(full @ x, rhs)


@defines("structured.sherman_morrison_rank1_kernel")
def rank_one() -> None:
    for n, rng in sizes(7, 30):
        A = np.eye(n) * 5 + rng.uniform(-1, 1, (n, n)) / max(n, 1)
        u, v, b = rng.uniform(-1, 1, (3, n))
        x = run(lib._sherman_morrison_rank1_kernel, y=np.linalg.solve(A, b),
                z=np.linalg.solve(A, u), v=v, x=np.zeros(n))["x"]
        close((A + np.outer(u, v)) @ x, b)


@defines("structured.woodbury_rank_k_kernel")
def rank_k() -> None:
    for n, rng in sizes(9, 30):
        for k in (0, 1, 2, 5):
            A = np.eye(n) * 5 + rng.uniform(-1, 1, (n, n)) / max(n, 1)
            U, V = rng.uniform(-1, 1, (2, n, k))
            C = np.eye(k) + rng.uniform(-0.2, 0.2, (k, k))
            b = rng.uniform(-1, 1, n)
            x = run(lib._woodbury_rank_k_kernel, y=np.linalg.solve(A, b),
                    Z=np.linalg.solve(A, U), V=V, C_inv=np.linalg.inv(C),
                    x=np.zeros(n))["x"]
            close((A + U @ C @ V.T) @ x, b, 1e-9)


@defines("structured.broyden_jacobian_kernel", "structured.broyden_inverse_kernel")
def broyden() -> None:
    # B' dx = df, and B' - B sees dx only: these two conditions fix the update
    for n, rng in sizes(7, 20):
        B = np.eye(n) * 3 + rng.uniform(-0.2, 0.2, (n, n))
        dx, df = rng.uniform(1, 2, (2, n))
        new = run(lib._broyden_jacobian_kernel, B=B, dx=dx, df=df, B_out=B)["B_out"]
        close(new @ dx, df)
        away = np.eye(n) - np.outer(dx, dx) / max(dx @ dx, 1)
        close((new - B) @ away, np.zeros((n, n)))
        inverse = run(lib._broyden_inverse_kernel, H=np.linalg.inv(B), dx=dx, df=df,
                      H_out=B)["H_out"]
        close(inverse @ new, np.eye(n), 1e-9)


@defines("structured.lbfgs_two_loop_kernel")
def lbfgs() -> None:
    # the update of H by each pair, written with matrices
    for n, rng in sizes(8):
        for m in (0, 1, 2, 5):
            S = rng.uniform(1, 2, (m, n))
            Y = S * rng.uniform(1, 2, (m, n))
            rho = np.array([1 / (y @ s) if n else 1.0 for s, y in zip(S, Y,
                                                                    strict=True)])
            g = rng.uniform(-1, 1, n)
            H = np.eye(n)
            if m and n:
                H *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
            for s, y, r in zip(S, Y, rho, strict=True):
                left = np.eye(n) - r * np.outer(s, y)
                H = left @ H @ left.T + r * np.outer(s, s)
            got = run(lib._lbfgs_two_loop_kernel, S=S, Y=Y, rho=rho, g=g,
                      r=np.zeros(n))["r"]
            close(got, H @ g)


@defines("structured.levinson_symmetric_kernel", "structured.levinson_general_kernel")
def toeplitz() -> None:
    for n, rng in sizes(3, 12, 40):
        col, row, b = rng.uniform(-1, 1, (3, n)) / max(n, 1)
        col[:1] = row[:1] = 4.0
        for right in (row, col):
            full = np.array([
                [col[i - j] if i >= j else right[j - i] for j in range(n)]
                for i in range(n)
            ]).reshape(n, n)
            x = run(lib._levinson_general_kernel, col=col, row=right, b=b,
                    x=np.zeros(n))["x"]
            close(full @ x, b)
        x = run(lib._levinson_symmetric_kernel, r=col, b=b, x=np.zeros(n))["x"]
        close(full @ x, b)


@defines("structured.bjorck_pereyra_dual_kernel",
         "structured.bjorck_pereyra_primal_kernel")
def vandermonde() -> None:
    for n, rng in sizes(3, 9):
        nodes = np.linspace(-1, 1, n) + rng.uniform(0, 0.1, n)
        y = rng.uniform(-1, 1, n)
        c = run(lib._bjorck_pereyra_dual_kernel, nodes=nodes, y=y,
                coeffs=np.zeros(n))["coeffs"]
        # the polynomial through the points
        close([sum(c[k] * t**k for k in range(n)) for t in nodes], y, 1e-9)
        w = run(lib._bjorck_pereyra_primal_kernel, nodes=nodes, q=y,
                w=np.zeros(n))["w"]
        # the weights with these moments
        close([sum(w * nodes**k) for k in range(n)], y, 1e-9)


@defines("structured.cyclic_reduction_tridiag_kernel")
def reduction() -> None:
    for n, rng in sizes(3, 7, 16, 25):
        a, c, d = rng.uniform(-1, 1, (3, n))
        b = rng.uniform(3, 4, n)
        x = run(lib._cyclic_reduction_tridiag_kernel, a=a, b=b, c=c, d=d,
                num_stages=max(n - 1, 0).bit_length(), x=np.zeros(n))["x"]
        close(_tridiagonal(a, b, c) @ x, d)


@defines("structured.householder_reflector_kernel",
         "structured.householder_compact_wy_kernel",
         "structured.householder_apply_wy_kernel")
def reflectors() -> None:
    for n, rng in sizes(5, 12):
        for scale in (1.0, 1e200, 1e-200) if n else ():
            x = rng.uniform(-1, 1, n) * scale
            out = run(lib._householder_reflector_kernel, x=x, v=np.zeros(n),
                      beta_out=np.zeros(1), norm_out=np.zeros(1))
            v, beta = out["v"], out["beta_out"][0]
            close((x - beta * v * (v @ x)) / scale,
                  np.eye(n)[0] * np.linalg.norm(x / scale))
            close(out["norm_out"][0] / scale, np.linalg.norm(x / scale))
        for k in (0, 1, 3):
            V = rng.uniform(-1, 1, (n, k))
            betas = np.array([2 / max(v @ v, 1e-9) for v in V.T])
            wy = run(lib._householder_compact_wy_kernel, V=V, betas=betas,
                     W=np.zeros((n, k)), Y=np.zeros((n, k)))
            product = np.eye(n)
            for v, beta in zip(V.T, betas, strict=True):
                product = product @ (np.eye(n) - beta * np.outer(v, v))
            for m in (0, 1, 4):
                A = rng.uniform(-1, 1, (n, m))
                out = run(lib._householder_apply_wy_kernel, W=wy["W"], Y=wy["Y"], A=A,
                          A_out=np.zeros((n, m)))
                close(out["A_out"], product @ A)


@defines("structured.mixed_precision_iterative_refine")
def refined() -> None:
    kernel = lib.iterative_refine(iterations=3).kernel
    for n, rng in sizes(3, 12):
        A = rng.uniform(-1, 1, (n, n))[::-1] + np.eye(n)[::-1] * 3
        b = rng.uniform(-1, 1, n)
        close(A @ run(kernel, A=A, b=b, x=np.zeros(n))["x"], b, 1e-13)
