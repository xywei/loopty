# SPDX-License-Identifier: MIT
"""Even/odd 3D Kronecker parity-folded tensor sweep builder and kernel factory."""

from __future__ import annotations

from loopty.ir.lir import (
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRFor,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRVar,
    optimize_lir,
    verify_lir,
)

from .builder import (
    _build_standard_sweep_body,
    _c_f64,
    _c_i64,
    _emit_tiled_gemm_2d,
    _fadd,
    _fmul,
    _fsub,
    _iadd,
    _imul,
    _isub,
    _validate_q,
)


def _build_parity_folded_sweep_body(
    q: int, *, parallel_boxes: bool, dt: LIRType
) -> tuple[LIRStmt, ...]:
    """Build 3D factored even/odd parity-folded contraction body (2x fewer FLOPs)."""
    q2 = q * q
    h = q // 2
    q_e = (q + 1) // 2
    q_o = h
    is_odd = (q % 2) == 1

    b_var = LIRVar("b", I64)
    m_var = LIRVar("m", I64)
    B_var = LIRVar("B", I64)
    M_var = LIRVar("M", I64)

    box_body: list[LIRStmt] = [
        # f_hat holds 3D parity-transformed F[b] in [even (0..q_e), odd (q_e..q)] order
        LIRAlloc("f_hat", dt, shape=(q2, q), address_space=AddressSpace.PRIVATE),
        LIRAlloc("a_buf", dt, shape=(q2, q), address_space=AddressSpace.PRIVATE),
        LIRAlloc("c_buf", dt, shape=(q, q2), address_space=AddressSpace.PRIVATE),
        LIRAlloc(
            "u_hat",
            dt,
            shape=(q, q2),
            address_space=AddressSpace.PRIVATE,
            init=_c_f64(0.0, dt),
        ),
        LIRAlloc("tze_t", dt, shape=(q_e, q_e), address_space=AddressSpace.PRIVATE),
        LIRAlloc("tzo_t", dt, shape=(q_o, q_o), address_space=AddressSpace.PRIVATE),
        LIRAlloc("tye", dt, shape=(q_e, q_e), address_space=AddressSpace.PRIVATE),
        LIRAlloc("tyo", dt, shape=(q_o, q_o), address_space=AddressSpace.PRIVATE),
        LIRAlloc("txe_w", dt, shape=(q_e, q_e), address_space=AddressSpace.PRIVATE),
        LIRAlloc("txo_w", dt, shape=(q_o, q_o), address_space=AddressSpace.PRIVATE),
    ]

    # --- Forward 3D parity butterfly ONCE before m loop: F[b] -> f_hat ---
    # Step F1 (z-axis): F[b, r, s, t] -> a_buf[r*q + s, e/o]
    r_v = LIRVar("fr", I64)
    s_v = LIRVar("fs", I64)
    t_v = LIRVar("ft", I64)
    rs_idx = _iadd(_imul(r_v, _c_i64(q)), s_v)
    z_fold_body: list[LIRStmt] = [
        LIRFor(
            "ft",
            0,
            h,
            body=(
                LIRLet("v0", LIRLoad("F", (b_var, r_v, s_v, t_v), dt), dt),
                LIRLet(
                    "v1",
                    LIRLoad("F", (b_var, r_v, s_v, _isub(_c_i64(q - 1), t_v)), dt),
                    dt,
                ),
                LIRStore(
                    "a_buf",
                    (rs_idx, t_v),
                    _fadd(LIRVar("v0", dt), LIRVar("v1", dt), dt),
                    AddressSpace.PRIVATE,
                ),
                LIRStore(
                    "a_buf",
                    (rs_idx, _iadd(_c_i64(q_e), t_v)),
                    _fsub(LIRVar("v0", dt), LIRVar("v1", dt), dt),
                    AddressSpace.PRIVATE,
                ),
            ),
        )
    ]
    if is_odd:
        z_fold_body.append(
            LIRStore(
                "a_buf",
                (rs_idx, _c_i64(h)),
                LIRLoad("F", (b_var, r_v, s_v, _c_i64(h)), dt),
                AddressSpace.PRIVATE,
            )
        )
    box_body.append(
        LIRFor(
            "fr",
            0,
            q,
            body=(LIRFor("fs", 0, q, body=tuple(z_fold_body)),),
        )
    )

    # Step F2 (y-axis): a_buf[r*q + s, p] -> c_buf[r, (e/o)*q + p]
    p_v = LIRVar("fp", I64)
    y_fold_inner: list[LIRStmt] = [
        LIRFor(
            "fs",
            0,
            h,
            body=(
                LIRFor(
                    "fp",
                    0,
                    q,
                    body=(
                        LIRLet(
                            "y0",
                            LIRLoad(
                                "a_buf",
                                (_iadd(_imul(r_v, _c_i64(q)), s_v), p_v),
                                dt,
                                AddressSpace.PRIVATE,
                            ),
                            dt,
                        ),
                        LIRLet(
                            "y1",
                            LIRLoad(
                                "a_buf",
                                (
                                    _iadd(
                                        _imul(r_v, _c_i64(q)),
                                        _isub(_c_i64(q - 1), s_v),
                                    ),
                                    p_v,
                                ),
                                dt,
                                AddressSpace.PRIVATE,
                            ),
                            dt,
                        ),
                        LIRStore(
                            "c_buf",
                            (r_v, _iadd(_imul(s_v, _c_i64(q)), p_v)),
                            _fadd(LIRVar("y0", dt), LIRVar("y1", dt), dt),
                            AddressSpace.PRIVATE,
                        ),
                        LIRStore(
                            "c_buf",
                            (
                                r_v,
                                _iadd(_imul(_iadd(_c_i64(q_e), s_v), _c_i64(q)), p_v),
                            ),
                            _fsub(LIRVar("y0", dt), LIRVar("y1", dt), dt),
                            AddressSpace.PRIVATE,
                        ),
                    ),
                ),
            ),
        )
    ]
    if is_odd:
        y_fold_inner.append(
            LIRFor(
                "fp",
                0,
                q,
                body=(
                    LIRStore(
                        "c_buf",
                        (r_v, _iadd(_c_i64(h * q), p_v)),
                        LIRLoad(
                            "a_buf",
                            (_iadd(_imul(r_v, _c_i64(q)), _c_i64(h)), p_v),
                            dt,
                            AddressSpace.PRIVATE,
                        ),
                        AddressSpace.PRIVATE,
                    ),
                ),
            )
        )
    box_body.append(LIRFor("fr", 0, q, body=tuple(y_fold_inner)))

    # Step F3 (x-axis): c_buf[r, s*q + p] -> f_hat[(e/o)*q + s, p]
    x_fold_inner: list[LIRStmt] = [
        LIRFor(
            "fr",
            0,
            h,
            body=(
                LIRFor(
                    "fs",
                    0,
                    q,
                    body=(
                        LIRFor(
                            "fp",
                            0,
                            q,
                            body=(
                                LIRLet(
                                    "x0",
                                    LIRLoad(
                                        "c_buf",
                                        (r_v, _iadd(_imul(s_v, _c_i64(q)), p_v)),
                                        dt,
                                        AddressSpace.PRIVATE,
                                    ),
                                    dt,
                                ),
                                LIRLet(
                                    "x1",
                                    LIRLoad(
                                        "c_buf",
                                        (
                                            _isub(_c_i64(q - 1), r_v),
                                            _iadd(_imul(s_v, _c_i64(q)), p_v),
                                        ),
                                        dt,
                                        AddressSpace.PRIVATE,
                                    ),
                                    dt,
                                ),
                                LIRStore(
                                    "f_hat",
                                    (_iadd(_imul(r_v, _c_i64(q)), s_v), p_v),
                                    _fadd(LIRVar("x0", dt), LIRVar("x1", dt), dt),
                                    AddressSpace.PRIVATE,
                                ),
                                LIRStore(
                                    "f_hat",
                                    (
                                        _iadd(
                                            _imul(_iadd(_c_i64(q_e), r_v), _c_i64(q)),
                                            s_v,
                                        ),
                                        p_v,
                                    ),
                                    _fsub(LIRVar("x0", dt), LIRVar("x1", dt), dt),
                                    AddressSpace.PRIVATE,
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
    ]
    if is_odd:
        x_fold_inner.append(
            LIRFor(
                "fs",
                0,
                q,
                body=(
                    LIRFor(
                        "fp",
                        0,
                        q,
                        body=(
                            LIRStore(
                                "f_hat",
                                (_iadd(_c_i64(h * q), s_v), p_v),
                                LIRLoad(
                                    "c_buf",
                                    (_c_i64(h), _iadd(_imul(s_v, _c_i64(q)), p_v)),
                                    dt,
                                    AddressSpace.PRIVATE,
                                ),
                                AddressSpace.PRIVATE,
                            ),
                        ),
                    ),
                ),
            )
        )
    box_body.extend(x_fold_inner)

    # --- Inside term loop m = 0 .. M - 1 (ZERO butterflies!) ---
    m_body: list[LIRStmt] = [
        LIRLet("wm", LIRLoad("w", (m_var,), dt), dt),
        LIRLet("half_wm", _fmul(_c_f64(0.5, dt), LIRVar("wm", dt), dt), dt),
    ]
    wm_v = LIRVar("wm", dt)
    half_wm_v = LIRVar("half_wm", dt)
    half_c = _c_f64(0.5, dt)

    # Build folded half-size operators: tze_t, tzo_t, tye, tyo, txe_w, txo_w
    oi = LIRVar("oi", I64)
    oj = LIRVar("oj", I64)
    mirror_j = _isub(_c_i64(q - 1), oj)

    # Even blocks (q_e x q_e): rows oi in 0..q_e, cols oj in 0..h (plus h if odd)
    even_col_stmts: list[LIRStmt] = [
        LIRFor(
            "oj",
            0,
            h,
            body=(
                LIRStore(
                    "tze_t",
                    (oj, oi),
                    _fmul(
                        half_c,
                        _fadd(
                            LIRLoad("Tz", (m_var, oi, oj), dt),
                            LIRLoad("Tz", (m_var, oi, mirror_j), dt),
                            dt,
                        ),
                        dt,
                    ),
                    AddressSpace.PRIVATE,
                ),
                LIRStore(
                    "tye",
                    (oi, oj),
                    _fmul(
                        half_c,
                        _fadd(
                            LIRLoad("Ty", (m_var, oi, oj), dt),
                            LIRLoad("Ty", (m_var, oi, mirror_j), dt),
                            dt,
                        ),
                        dt,
                    ),
                    AddressSpace.PRIVATE,
                ),
                LIRStore(
                    "txe_w",
                    (oi, oj),
                    _fmul(
                        half_wm_v,
                        _fadd(
                            LIRLoad("Tx", (m_var, oi, oj), dt),
                            LIRLoad("Tx", (m_var, oi, mirror_j), dt),
                            dt,
                        ),
                        dt,
                    ),
                    AddressSpace.PRIVATE,
                ),
            ),
        )
    ]
    if is_odd:
        even_col_stmts.extend(
            [
                LIRStore(
                    "tze_t",
                    (_c_i64(h), oi),
                    LIRLoad("Tz", (m_var, oi, _c_i64(h)), dt),
                    AddressSpace.PRIVATE,
                ),
                LIRStore(
                    "tye",
                    (oi, _c_i64(h)),
                    LIRLoad("Ty", (m_var, oi, _c_i64(h)), dt),
                    AddressSpace.PRIVATE,
                ),
                LIRStore(
                    "txe_w",
                    (oi, _c_i64(h)),
                    _fmul(wm_v, LIRLoad("Tx", (m_var, oi, _c_i64(h)), dt), dt),
                    AddressSpace.PRIVATE,
                ),
            ]
        )
    m_body.append(LIRFor("oi", 0, q_e, body=tuple(even_col_stmts)))

    # Odd blocks (h x h)
    m_body.append(
        LIRFor(
            "oi",
            0,
            q_o,
            body=(
                LIRFor(
                    "oj",
                    0,
                    q_o,
                    body=(
                        LIRStore(
                            "tzo_t",
                            (oj, oi),
                            _fmul(
                                half_c,
                                _fsub(
                                    LIRLoad("Tz", (m_var, oi, oj), dt),
                                    LIRLoad("Tz", (m_var, oi, mirror_j), dt),
                                    dt,
                                ),
                                dt,
                            ),
                            AddressSpace.PRIVATE,
                        ),
                        LIRStore(
                            "tyo",
                            (oi, oj),
                            _fmul(
                                half_c,
                                _fsub(
                                    LIRLoad("Ty", (m_var, oi, oj), dt),
                                    LIRLoad("Ty", (m_var, oi, mirror_j), dt),
                                    dt,
                                ),
                                dt,
                            ),
                            AddressSpace.PRIVATE,
                        ),
                        LIRStore(
                            "txo_w",
                            (oi, oj),
                            _fmul(
                                half_wm_v,
                                _fsub(
                                    LIRLoad("Tx", (m_var, oi, oj), dt),
                                    LIRLoad("Tx", (m_var, oi, mirror_j), dt),
                                    dt,
                                ),
                                dt,
                            ),
                            AddressSpace.PRIVATE,
                        ),
                    ),
                ),
            ),
        )
    )

    # Stage 1 (z): a_buf[:, 0..q_e] = f_hat[:, 0..q_e] @ tze_t
    #              a_buf[:, q_e..q] = f_hat[:, q_e..q] @ tzo_t
    m_body.extend(
        _emit_tiled_gemm_2d(
            tag="s1e",
            m_dim=q2,
            n_dim=q_e,
            k_dim=q_e,
            a_buf="f_hat",
            b_buf="tze_t",
            c_buf="a_buf",
            a_col_offset=0,
            c_col_offset=0,
            dt=dt,
            zero_c=True,
        )
    )
    m_body.extend(
        _emit_tiled_gemm_2d(
            tag="s1o",
            m_dim=q2,
            n_dim=q_o,
            k_dim=q_o,
            a_buf="f_hat",
            b_buf="tzo_t",
            c_buf="a_buf",
            a_col_offset=q_e,
            c_col_offset=q_e,
            dt=dt,
            zero_c=True,
        )
    )

    # Stage 2 (y): for r in 0..q (FULL contiguous width q along k!):
    #   c_buf[r, 0..q_e, :] = tye @ a_buf[r*q + 0..q_e, :]
    #   c_buf[r, q_e..q, :] = tyo @ a_buf[r*q + q_e..q, :]
    sr_v = LIRVar("sr", I64)
    s2_body: list[LIRStmt] = []
    s2_body.extend(
        _emit_tiled_gemm_2d(
            tag="s2e",
            m_dim=q_e,
            n_dim=q,
            k_dim=q_e,
            a_buf="tye",
            b_buf="a_buf",
            c_buf="c_buf",
            b_row_offset=0,
            c_row_offset=0,
            dt=dt,
            zero_c=True,
            c_is_3d_slice=(sr_v, q),
            a_is_row_offset_expr=_imul(sr_v, _c_i64(q)),
        )
    )
    s2_body.extend(
        _emit_tiled_gemm_2d(
            tag="s2o",
            m_dim=q_o,
            n_dim=q,
            k_dim=q_o,
            a_buf="tyo",
            b_buf="a_buf",
            c_buf="c_buf",
            b_row_offset=q_e,
            c_row_offset=q_e,
            dt=dt,
            zero_c=True,
            c_is_3d_slice=(sr_v, q),
            a_is_row_offset_expr=_imul(sr_v, _c_i64(q)),
        )
    )
    m_body.append(LIRFor("sr", 0, q, body=tuple(s2_body)))

    # Stage 3 (x): FULL contiguous width q^2!
    #   u_hat[0..q_e, :] += txe_w @ c_buf[0..q_e, :]
    #   u_hat[q_e..q, :] += txo_w @ c_buf[q_e..q, :]
    m_body.extend(
        _emit_tiled_gemm_2d(
            tag="s3e",
            m_dim=q_e,
            n_dim=q2,
            k_dim=q_e,
            a_buf="txe_w",
            b_buf="c_buf",
            c_buf="u_hat",
            b_row_offset=0,
            c_row_offset=0,
            dt=dt,
            zero_c=False,
        )
    )
    m_body.extend(
        _emit_tiled_gemm_2d(
            tag="s3o",
            m_dim=q_o,
            n_dim=q2,
            k_dim=q_o,
            a_buf="txo_w",
            b_buf="c_buf",
            c_buf="u_hat",
            b_row_offset=q_e,
            c_row_offset=q_e,
            dt=dt,
            zero_c=False,
        )
    )

    box_body.append(LIRFor("m", 0, M_var, body=tuple(m_body)))

    # --- Inverse 3D parity butterfly ONCE after m loop: u_hat -> U[b] += ... ---
    ui_v = LIRVar("ui", I64)
    uj_v = LIRVar("uj", I64)
    uk_v = LIRVar("uk", I64)

    # Step U1 (unfold x): u_hat[e/o, jk] -> c_buf[i, jk]
    jk_v = LIRVar("ujk", I64)
    x_unfold: list[LIRStmt] = [
        LIRFor(
            "ui",
            0,
            h,
            body=(
                LIRFor(
                    "ujk",
                    0,
                    q2,
                    body=(
                        LIRLet(
                            "xe",
                            LIRLoad("u_hat", (ui_v, jk_v), dt, AddressSpace.PRIVATE),
                            dt,
                        ),
                        LIRLet(
                            "xo",
                            LIRLoad(
                                "u_hat",
                                (_iadd(_c_i64(q_e), ui_v), jk_v),
                                dt,
                                AddressSpace.PRIVATE,
                            ),
                            dt,
                        ),
                        LIRStore(
                            "c_buf",
                            (ui_v, jk_v),
                            _fadd(LIRVar("xe", dt), LIRVar("xo", dt), dt),
                            AddressSpace.PRIVATE,
                        ),
                        LIRStore(
                            "c_buf",
                            (_isub(_c_i64(q - 1), ui_v), jk_v),
                            _fsub(LIRVar("xe", dt), LIRVar("xo", dt), dt),
                            AddressSpace.PRIVATE,
                        ),
                    ),
                ),
            ),
        )
    ]
    if is_odd:
        x_unfold.append(
            LIRFor(
                "ujk",
                0,
                q2,
                body=(
                    LIRStore(
                        "c_buf",
                        (_c_i64(h), jk_v),
                        LIRLoad("u_hat", (_c_i64(h), jk_v), dt, AddressSpace.PRIVATE),
                        AddressSpace.PRIVATE,
                    ),
                ),
            )
        )
    box_body.extend(x_unfold)

    # Step U2 (unfold y): c_buf[i, (e/o)*q + k] -> a_buf[i*q + j, k]
    y_unfold_inner: list[LIRStmt] = [
        LIRFor(
            "uj",
            0,
            h,
            body=(
                LIRFor(
                    "uk",
                    0,
                    q,
                    body=(
                        LIRLet(
                            "ye",
                            LIRLoad(
                                "c_buf",
                                (ui_v, _iadd(_imul(uj_v, _c_i64(q)), uk_v)),
                                dt,
                                AddressSpace.PRIVATE,
                            ),
                            dt,
                        ),
                        LIRLet(
                            "yo",
                            LIRLoad(
                                "c_buf",
                                (
                                    ui_v,
                                    _iadd(
                                        _imul(_iadd(_c_i64(q_e), uj_v), _c_i64(q)),
                                        uk_v,
                                    ),
                                ),
                                dt,
                                AddressSpace.PRIVATE,
                            ),
                            dt,
                        ),
                        LIRStore(
                            "a_buf",
                            (_iadd(_imul(ui_v, _c_i64(q)), uj_v), uk_v),
                            _fadd(LIRVar("ye", dt), LIRVar("yo", dt), dt),
                            AddressSpace.PRIVATE,
                        ),
                        LIRStore(
                            "a_buf",
                            (
                                _iadd(
                                    _imul(ui_v, _c_i64(q)),
                                    _isub(_c_i64(q - 1), uj_v),
                                ),
                                uk_v,
                            ),
                            _fsub(LIRVar("ye", dt), LIRVar("yo", dt), dt),
                            AddressSpace.PRIVATE,
                        ),
                    ),
                ),
            ),
        )
    ]
    if is_odd:
        y_unfold_inner.append(
            LIRFor(
                "uk",
                0,
                q,
                body=(
                    LIRStore(
                        "a_buf",
                        (_iadd(_imul(ui_v, _c_i64(q)), _c_i64(h)), uk_v),
                        LIRLoad(
                            "c_buf",
                            (ui_v, _iadd(_c_i64(h * q), uk_v)),
                            dt,
                            AddressSpace.PRIVATE,
                        ),
                        AddressSpace.PRIVATE,
                    ),
                ),
            )
        )
    box_body.append(LIRFor("ui", 0, q, body=tuple(y_unfold_inner)))

    # Step U3 (unfold z + accumulate into U[b, i, j, k])
    ij_idx = _iadd(_imul(ui_v, _c_i64(q)), uj_v)
    z_unfold_inner: list[LIRStmt] = [
        LIRFor(
            "uk",
            0,
            h,
            body=(
                LIRLet(
                    "ze",
                    LIRLoad("a_buf", (ij_idx, uk_v), dt, AddressSpace.PRIVATE),
                    dt,
                ),
                LIRLet(
                    "zo",
                    LIRLoad(
                        "a_buf",
                        (ij_idx, _iadd(_c_i64(q_e), uk_v)),
                        dt,
                        AddressSpace.PRIVATE,
                    ),
                    dt,
                ),
                LIRStore(
                    "U",
                    (b_var, ui_v, uj_v, uk_v),
                    _fadd(LIRVar("ze", dt), LIRVar("zo", dt), dt),
                    AddressSpace.GLOBAL,
                    op="+",
                ),
                LIRStore(
                    "U",
                    (b_var, ui_v, uj_v, _isub(_c_i64(q - 1), uk_v)),
                    _fsub(LIRVar("ze", dt), LIRVar("zo", dt), dt),
                    AddressSpace.GLOBAL,
                    op="+",
                ),
            ),
        )
    ]
    if is_odd:
        z_unfold_inner.append(
            LIRStore(
                "U",
                (b_var, ui_v, uj_v, _c_i64(h)),
                LIRLoad("a_buf", (ij_idx, _c_i64(h)), dt, AddressSpace.PRIVATE),
                AddressSpace.GLOBAL,
                op="+",
            )
        )
    box_body.append(
        LIRFor(
            "ui",
            0,
            q,
            body=(LIRFor("uj", 0, q, body=tuple(z_unfold_inner)),),
        )
    )

    return (
        LIRFor(
            "b",
            0,
            B_var,
            body=tuple(box_body),
            parallel=parallel_boxes,
        ),
    )


def make_tensor_sweep_3d_kernel(
    q: int,
    *,
    parity_fold: bool = False,
    parallel_boxes: bool = True,
    optimize: bool = True,
    dtype: LIRType = F64,
    name: str | None = None,
) -> LIRKernel:
    """Generate a zero-``loopy`` batched 3D separable tensor contraction LIRKernel.

    Parameters
    ----------
    q:
        1D tensor order ``q >= 2`` (typical FMM / Box-DMK orders:
        ``4, 6, 8, 10, 12, 16``).
    parity_fold:
        If True, emits the exact 3D factored even/odd parity-folded contraction
        for centrosymmetric operators ``T[m, q-1-i, q-1-r] == T[m, i, r]``,
        cutting multiply-add FLOPs by ``2x``.
    parallel_boxes:
        If True, marks the outer box loop ``parallel=True`` (emits OpenMP
        ``#pragma omp parallel for schedule(static)`` in C99).
    optimize:
        If True (default), runs :func:`~loopty.ir.lir.optimize_lir` to hoist
        2D scalar register accumulators and shared loads across all three
        contraction stages.
    dtype:
        Scalar floating type (:data:`~loopty.ir.lir.F64` or ``F32``).
    name:
        Optional exported C symbol name.
    """
    q_int = _validate_q(q)
    if not isinstance(dtype, LIRType) or not dtype.is_float or dtype.is_vector:
        raise ValueError(f"Expected scalar floating LIRType, got {dtype!r}")

    suffix = "_parity" if parity_fold else ""
    kname = name if name is not None else f"tensor_sweep_3d_q{q_int}{suffix}"

    B_var = LIRVar("B", I64)
    M_var = LIRVar("M", I64)
    q_c = _c_i64(q_int)

    params = (
        LIRParam("F", dtype, shape=(B_var, q_c, q_c, q_c), readonly=True),
        LIRParam("Tx", dtype, shape=(M_var, q_c, q_c), readonly=True),
        LIRParam("Ty", dtype, shape=(M_var, q_c, q_c), readonly=True),
        LIRParam("Tz", dtype, shape=(M_var, q_c, q_c), readonly=True),
        LIRParam("w", dtype, shape=(M_var,), readonly=True),
        LIRParam("U", dtype, shape=(B_var, q_c, q_c, q_c), readonly=False),
        LIRParam("B", I64),
        LIRParam("M", I64),
    )

    body = (
        _build_parity_folded_sweep_body(
            q_int, parallel_boxes=parallel_boxes, dt=dtype
        )
        if parity_fold
        else _build_standard_sweep_body(
            q_int, parallel_boxes=parallel_boxes, dt=dtype
        )
    )

    kernel = LIRKernel(name=kname, params=params, body=body)
    if optimize:
        kernel = optimize_lir(kernel)

    errors = verify_lir(kernel)
    if errors:
        joined = "; ".join(errors)
        raise RuntimeError(
            f"Internal LIR verification failed for {kernel.name!r}: {joined}"
        )
    return kernel
