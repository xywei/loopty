"""Soundness definitions for every ``@kernel`` shipped in :mod:`loopty.methods`."""

from __future__ import annotations

import numpy as np

from loopty import Rows
from loopty.methods import (
    fft,
    flash_attention,
    krylov,
    linalg,
    ml,
    ode,
    quadrature,
    sparse,
    special,
    stencil,
)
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
    off64 = csr["col"].offsets.astype(np.int64)
    got = run(
        sparse.spmv_csr,
        interpreted=False,
        cnt=csr["cnt"].numpy(),
        col=Rows(csr["col"].numpy(), offsets=off64),
        val=Rows(csr["val"].numpy(), offsets=off64),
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


@defines("fft.fwht_stage", "fft.radix2_fft_stage", "fft.dft_1d", "fft.dct_ii_1d")
def fft_transforms() -> None:
    rng = np.random.default_rng(53)
    for nb, h in ((1, 1), (2, 4), (3, 2)):
        x = rng.normal(size=(nb, 2, h))
        got_fwht = run(fft.fwht_stage, x=x, out=np.zeros_like(x))["out"]
        want_fwht = np.stack([x[:, 0, :] + x[:, 1, :], x[:, 0, :] - x[:, 1, :]], axis=1)
        close(got_fwht, want_fwht)

        xr = rng.normal(size=(nb, 2, h))
        xi = rng.normal(size=(nb, 2, h))
        angles = -np.pi * np.arange(h) / h
        wr = np.cos(angles)
        wi = np.sin(angles)
        got_r2 = run(
            fft.radix2_fft_stage,
            xr=xr,
            xi=xi,
            wr=wr,
            wi=wi,
            outr=np.zeros_like(xr),
            outi=np.zeros_like(xi),
        )
        u = xr[:, 0, :] + 1j * xi[:, 0, :]
        v = (wr + 1j * wi)[np.newaxis, :] * (xr[:, 1, :] + 1j * xi[:, 1, :])
        want_c = np.stack([u + v, u - v], axis=1)
        close(got_r2["outr"], want_c.real)
        close(got_r2["outi"], want_c.imag)

    for n in (1, 4, 7):
        xr = rng.normal(size=n)
        xi = rng.normal(size=n)
        got_dft = run(
            fft.dft_1d,
            xr=xr,
            xi=xi,
            angle_step=-2.0 * np.pi / n,
            outr=np.zeros(n),
            outi=np.zeros(n),
        )
        want_dft = np.fft.fft(xr + 1j * xi)
        close(got_dft["outr"], want_dft.real)
        close(got_dft["outi"], want_dft.imag)

        x_real = rng.normal(size=n)
        got_dct = run(
            fft.dct_ii_1d,
            x=x_real,
            angle_step=np.pi / n,
            out=np.zeros(n),
        )["out"]
        k = np.arange(n)[:, np.newaxis]
        j = np.arange(n)[np.newaxis, :]
        want_dct = 2.0 * (np.cos(np.pi * (j + 0.5) * k / n) @ x_real)
        close(got_dct, want_dct)


@defines(
    "ode.rk4_stage_state",
    "ode.rk4_step",
    "ode.velocity_verlet_position",
    "ode.velocity_verlet_step",
    "ode.gauss_legendre_quad",
)
def ode_and_gl_kernels() -> None:
    for n, rng in sizes(5, 11):
        y = rng.normal(size=n)
        k1 = rng.normal(size=n)
        k2 = rng.normal(size=n)
        k3 = rng.normal(size=n)
        k4 = rng.normal(size=n)
        dt = 0.125

        got_stage = run(
            ode.rk4_stage_state, y=y, k=k1, alpha=0.5 * dt, out=np.zeros(n)
        )["out"]
        close(got_stage, y + 0.5 * dt * k1)

        got_rk4 = run(
            ode.rk4_step, y=y, k1=k1, k2=k2, k3=k3, k4=k4, dt=dt, y_next=np.zeros(n)
        )["y_next"]
        close(got_rk4, y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

        q = rng.normal(size=n)
        v = rng.normal(size=n)
        a_old = rng.normal(size=n)
        a_new = rng.normal(size=n)
        got_pos = run(
            ode.velocity_verlet_position, q=q, v=v, a=a_old, dt=dt, q_next=np.zeros(n)
        )["q_next"]
        close(got_pos, q + dt * v + 0.5 * dt * dt * a_old)

        got_vv = run(
            ode.velocity_verlet_step,
            q=q,
            v=v,
            a_old=a_old,
            a_new=a_new,
            dt=dt,
            q_next=np.zeros(n),
            v_next=np.zeros(n),
        )
        close(got_vv["q_next"], q + dt * v + 0.5 * dt * dt * a_old)
        close(got_vv["v_next"], v + 0.5 * dt * (a_old + a_new))

    rng = np.random.default_rng(61)
    for m, p in ((1, 4), (3, 6)):
        f = rng.normal(size=(m, p))
        _, w = ode.gauss_legendre_nodes_weights(p)
        scale = rng.uniform(0.2, 1.5, size=m)
        got_q = run(
            ode.gauss_legendre_quad, f=f, w=w, scale=scale, out=np.zeros(m)
        )["out"]
        close(got_q, scale * (f @ w))


@defines("quadrature.legendre_weights_from_moments", "quadrature.weighted_quadrature")
def quadrature_kernels() -> None:
    rng = np.random.default_rng(67)
    for n in (1, 4, 8):
        t_nodes, gl_w_m11 = ode.gauss_legendre_nodes_weights(n)
        nodes = 0.5 * (t_nodes + 1.0)
        gl_w = 0.5 * gl_w_m11
        P = quadrature.shifted_legendre_table(nodes, n)
        moments = quadrature.legendre_moments_power(n, -0.5)
        got_w = run(
            quadrature.legendre_weights_from_moments,
            gl_w=gl_w,
            P=P,
            moments=moments,
            weights=np.zeros(n),
        )["weights"]
        want_w = gl_w * (((2.0 * np.arange(n) + 1.0) * moments) @ P)
        close(got_w, want_w)

        f = rng.normal(size=(3, n))
        got_val = run(
            quadrature.weighted_quadrature, f=f, weights=got_w, out=np.zeros(3)
        )["out"]
        close(got_val, f @ got_w)


@defines(
    "flash_attention.flash_attention_dense",
    "flash_attention.flash_attention_causal",
    "flash_attention.fa_wmma_qk_tile",
    "flash_attention.fa_wmma_pv_tile",
    "flash_attention.flash_attention_pipelined_bh",
)
def flash_attention_kernels() -> None:
    rng = np.random.default_rng(73)
    B, H, N, D = 1, 2, 6, 4
    q = rng.normal(size=(B, H, N, D))
    k = rng.normal(size=(B, H, N, D))
    v = rng.normal(size=(B, H, N, D))
    scale = float(D**-0.5)

    # Independent plain NumPy scaled dot-product attention definitions.
    scores = np.einsum("bhid,bhjd->bhij", q, k) * scale
    scores_dense = scores - np.max(scores, axis=-1, keepdims=True)
    probs_dense = np.exp(scores_dense)
    probs_dense = probs_dense / np.sum(probs_dense, axis=-1, keepdims=True)
    want_dense = np.einsum("bhij,bhjd->bhid", probs_dense, v)

    causal_mask = np.triu(np.ones((N, N), dtype=bool), k=1)
    scores_causal = np.where(causal_mask, -np.inf, scores)
    scores_causal = scores_causal - np.max(scores_causal, axis=-1, keepdims=True)
    probs_causal = np.where(causal_mask, 0.0, np.exp(scores_causal))
    probs_causal = probs_causal / np.sum(probs_causal, axis=-1, keepdims=True)
    want_causal = np.einsum("bhij,bhjd->bhid", probs_causal, v)

    got_dense = run(
        flash_attention.make_flash_attention_dense_kernel("float64"),
        interpreted=False,
        q=q,
        k=k,
        v=v,
        scale=scale,
        o=np.zeros_like(q),
    )["o"]
    close(got_dense, want_dense, 1e-11)

    got_causal = run(
        flash_attention.make_flash_attention_causal_kernel("float64"),
        interpreted=False,
        q=q,
        k=k,
        v=v,
        scale=scale,
        o=np.zeros_like(q),
    )["o"]
    close(got_causal, want_causal, 1e-11)

    # WMMA tile GEMM kernels (FP32 inputs/outputs).
    q_tile = rng.normal(size=(4, 4)).astype(np.float32)
    k_t_tile = rng.normal(size=(4, 4)).astype(np.float32)
    got_qk = run(
        flash_attention.make_wmma_qk_tile_kernel("float32"),
        interpreted=False,
        q_tile=q_tile,
        k_t_tile=k_t_tile,
        s_tile=np.zeros((4, 4), dtype=np.float32),
    )["s_tile"]
    close(got_qk, q_tile @ k_t_tile, 1e-5)

    p_tile = rng.normal(size=(4, 4)).astype(np.float32)
    v_tile = rng.normal(size=(4, 4)).astype(np.float32)
    got_pv = run(
        flash_attention.make_wmma_pv_tile_kernel("float32"),
        interpreted=False,
        p_tile=p_tile,
        v_tile=v_tile,
        o_tile=np.zeros((4, 4), dtype=np.float32),
    )["o_tile"]
    close(got_pv, p_tile @ v_tile, 1e-5)

    # Batched non-polyhedral LIR FlashAttention-2 kernel (dense & causal).
    knl_pipe = flash_attention.make_flash_attention_pipelined_kernel("float64")
    q_bh = np.ascontiguousarray(q.reshape(B * H, N, D))
    k_bh = np.ascontiguousarray(k.reshape(B * H, N, D))
    v_bh = np.ascontiguousarray(v.reshape(B * H, N, D))
    for is_causal, want in ((0, want_dense), (1, want_causal)):
        got_pipe = run(
            knl_pipe,
            interpreted=False,
            n_bh=B * H,
            n_seq=N,
            d_head=D,
            br=4,
            bc=4,
            is_causal=is_causal,
            q=q_bh,
            k=k_bh,
            v=v_bh,
            scale=scale,
            o=np.zeros_like(q_bh),
        )["o"]
        close(got_pipe, want.reshape(B * H, N, D), 1e-11)
