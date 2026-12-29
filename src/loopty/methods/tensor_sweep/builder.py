# SPDX-License-Identifier: MIT
"""LIR expression builders, 2D register-tiled GEMM, and standard 3D tensor sweep."""

from __future__ import annotations

from loopty.ir.lir import (
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRLet,
    LIRLoad,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRVar,
)


def _validate_q(q: int) -> int:
    if isinstance(q, bool) or not isinstance(q, int) or q < 2:
        raise ValueError(f"Order q must be an integer >= 2, got {q!r}")
    return q


def _c_i64(val: int) -> LIRConst:
    return LIRConst(val, I64)


def _c_f64(val: float, dt: LIRType = F64) -> LIRConst:
    return LIRConst(float(val), dt)


def _iadd(a: LIRExpr, b: LIRExpr) -> LIRBinary:
    return LIRBinary("+", a, b, I64)


def _isub(a: LIRExpr, b: LIRExpr) -> LIRBinary:
    return LIRBinary("-", a, b, I64)


def _imul(a: LIRExpr, b: LIRExpr) -> LIRBinary:
    return LIRBinary("*", a, b, I64)


def _fadd(a: LIRExpr, b: LIRExpr, dt: LIRType = F64) -> LIRBinary:
    return LIRBinary("+", a, b, dt)


def _fsub(a: LIRExpr, b: LIRExpr, dt: LIRType = F64) -> LIRBinary:
    return LIRBinary("-", a, b, dt)


def _fmul(a: LIRExpr, b: LIRExpr, dt: LIRType = F64) -> LIRBinary:
    return LIRBinary("*", a, b, dt)


def _choose_register_tile(m_dim: int, n_dim: int) -> tuple[int, int]:
    """Select ``(mr, nr)`` matching ``optimize_lir``'s AVX2 register-tile constraints.

    ``_promote_register_accumulators`` promotes ``2 <= mr <= 12``,
    ``2 <= nr <= 16``, ``mr * nr <= 64``. On x86_64 AVX2 (16 ``ymm`` regs,
    4 ``f64`` lanes/reg), preferring ``nr in (8, 4)`` (2 or 1 full ``ymm``
    vectors) guarantees clean SLP ``vfmadd231pd`` vectorization with zero
    register spills across both power-of-2 and non-power-of-2 orders (with a
    2-wide ``xmm`` tail when ``n_dim % 4 == 2``, e.g. ``q = 6, 10``).
    """
    # Prefer AVX2-aligned widths (8 or 4) whenever n_dim >= 4 so SLP packs
    # full 256-bit ymm FMA vectors with zero horizontal shuffles.
    if n_dim >= 8 and (n_dim % 8 == 0 or n_dim % 8 == 2):
        nr = 8
    elif n_dim >= 4:
        nr = 4
    elif n_dim >= 2:
        nr = n_dim
    else:
        nr = 1

    max_mr = min(12, 32 // max(nr, 1))
    max_mr = max(2, min(max_mr, 64 // max(nr, 1)))
    mr_pref = (4, 6, 3, 2, 5)
    mr = 1
    for cand in mr_pref:
        if cand <= m_dim and cand <= max_mr and m_dim % cand == 0:
            mr = cand
            break
    if mr == 1:
        for cand in (4, 3, 2):
            if cand <= m_dim and cand <= max_mr:
                mr = cand
                break
    return mr, nr


def _emit_tiled_gemm_2d(
    *,
    tag: str,
    m_dim: int,
    n_dim: int,
    k_dim: int,
    a_buf: str,
    b_buf: str,
    c_buf: str,
    a_row_offset: int = 0,
    a_col_offset: int = 0,
    b_row_offset: int = 0,
    b_col_offset: int = 0,
    c_row_offset: int = 0,
    c_col_offset: int = 0,
    a_space: AddressSpace = AddressSpace.PRIVATE,
    b_space: AddressSpace = AddressSpace.PRIVATE,
    c_space: AddressSpace = AddressSpace.PRIVATE,
    dt: LIRType = F64,
    zero_c: bool = False,
    c_is_3d_slice: tuple[LIRExpr, int] | None = None,
    a_is_row_offset_expr: LIRExpr | None = None,
) -> list[LIRStmt]:
    """Emit a 2D tiled ``C += A @ B`` nest structured for ``optimize_lir()``.

    When ``c_is_3d_slice = (outer_row_expr, row_stride)``, ``C`` is indexed as
    ``c_buf[outer_row_expr, (c_row_offset + i) * row_stride + (c_col_offset + j)]``
    (matching Stage 2's ``C[r, j * q + k]`` layout).
    When ``a_is_row_offset_expr`` is provided, ``A`` is indexed as
    ``a_buf[a_is_row_offset_expr + a_row_offset + k, ...]`` (wait: for Stage 2,
    ``A`` is ``Ty[j, s]`` and ``B`` is ``a_buf[r*q + s, k]``!).
    """
    stmts: list[LIRStmt] = []
    mr, nr = _choose_register_tile(m_dim, n_dim)
    m_full = (m_dim // mr) * mr if mr >= 2 else 0
    n_full = (n_dim // nr) * nr if nr >= 2 else 0

    def _c_indices(i_expr: LIRExpr, j_expr: LIRExpr) -> tuple[LIRExpr, ...]:
        row_e = _iadd(_c_i64(c_row_offset), i_expr) if c_row_offset else i_expr
        col_e = _iadd(_c_i64(c_col_offset), j_expr) if c_col_offset else j_expr
        if c_is_3d_slice is not None:
            outer_r, stride = c_is_3d_slice
            return (outer_r, _iadd(_imul(row_e, _c_i64(stride)), col_e))
        return (row_e, col_e)

    def _a_load(i_expr: LIRExpr, k_expr: LIRExpr) -> LIRLoad:
        row_e = _iadd(_c_i64(a_row_offset), i_expr) if a_row_offset else i_expr
        col_e = _iadd(_c_i64(a_col_offset), k_expr) if a_col_offset else k_expr
        return LIRLoad(a_buf, (row_e, col_e), dt, a_space)

    def _b_load(k_expr: LIRExpr, j_expr: LIRExpr) -> LIRLoad:
        row_e = _iadd(_c_i64(b_row_offset), k_expr) if b_row_offset else k_expr
        if a_is_row_offset_expr is not None:
            row_e = _iadd(a_is_row_offset_expr, row_e)
        col_e = _iadd(_c_i64(b_col_offset), j_expr) if b_col_offset else j_expr
        return LIRLoad(b_buf, (row_e, col_e), dt, b_space)

    if zero_c:
        zi = f"{tag}_zi"
        zj = f"{tag}_zj"
        stmts.append(
            LIRFor(
                zi,
                0,
                m_dim,
                body=(
                    LIRFor(
                        zj,
                        0,
                        n_dim,
                        body=(
                            LIRStore(
                                c_buf,
                                _c_indices(LIRVar(zi, I64), LIRVar(zj, I64)),
                                _c_f64(0.0, dt),
                                c_space,
                            ),
                        ),
                        vector_lanes=4 if n_dim >= 4 else 1,
                    ),
                ),
            )
        )

    def _emit_scalar_rect(
        suffix: str, m_lo: int, m_hi: int, n_lo: int, n_hi: int
    ) -> None:
        if m_lo >= m_hi or n_lo >= n_hi:
            return
        iv = f"{tag}_{suffix}_i"
        jv = f"{tag}_{suffix}_j"
        kv = f"{tag}_{suffix}_k"
        stmts.append(
            LIRFor(
                iv,
                m_lo,
                m_hi,
                body=(
                    LIRFor(
                        kv,
                        0,
                        k_dim,
                        body=(
                            LIRLet(
                                f"{tag}_{suffix}_av",
                                _a_load(LIRVar(iv, I64), LIRVar(kv, I64)),
                                dt,
                            ),
                            LIRFor(
                                jv,
                                n_lo,
                                n_hi,
                                body=(
                                    LIRStore(
                                        c_buf,
                                        _c_indices(
                                            LIRVar(iv, I64), LIRVar(jv, I64)
                                        ),
                                        _fmul(
                                            LIRVar(f"{tag}_{suffix}_av", dt),
                                            _b_load(
                                                LIRVar(kv, I64), LIRVar(jv, I64)
                                            ),
                                            dt,
                                        ),
                                        c_space,
                                        op="+",
                                    ),
                                ),
                                vector_lanes=4 if (n_hi - n_lo) >= 4 else 1,
                            ),
                        ),
                    ),
                ),
            )
        )

    # Interior register-tiled region matching optimize_lir's accumulator promotion.
    if m_full > 0 and n_full > 0:
        m0_name = f"{tag}_m0"
        n0_name = f"{tag}_n0"
        k_name = f"{tag}_k"
        mi_name = f"{tag}_mi"
        nj_name = f"{tag}_nj"

        m0_v = LIRVar(m0_name, I64)
        n0_v = LIRVar(n0_name, I64)
        k_v = LIRVar(k_name, I64)
        mi_v = LIRVar(mi_name, I64)
        nj_v = LIRVar(nj_name, I64)

        i_idx = mi_v if m_full == mr else _iadd(m0_v, mi_v)
        j_idx = nj_v if n_full == nr else _iadd(n0_v, nj_v)

        inner_k = LIRFor(
            k_name,
            0,
            k_dim,
            body=(
                LIRFor(
                    mi_name,
                    0,
                    mr,
                    body=(
                        LIRFor(
                            nj_name,
                            0,
                            nr,
                            body=(
                                LIRStore(
                                    c_buf,
                                    _c_indices(i_idx, j_idx),
                                    _fmul(_a_load(i_idx, k_v), _b_load(k_v, j_idx), dt),
                                    c_space,
                                    op="+",
                                ),
                            ),
                            vector_lanes=4 if nr >= 4 else 1,
                            unroll=nr,
                        ),
                    ),
                    unroll=mr,
                ),
            ),
        )
        nest: LIRStmt = inner_k
        if n_full > nr:
            nest = LIRFor(n0_name, 0, n_full, step=nr, body=(nest,))
        if m_full > mr:
            nest = LIRFor(m0_name, 0, m_full, step=mr, body=(nest,))
        stmts.append(nest)

        # Clean tail strips for dimensions not divisible by (mr, nr).
        _emit_scalar_rect("ntail", 0, m_full, n_full, n_dim)
        _emit_scalar_rect("mtail", m_full, m_dim, 0, n_dim)
    else:
        _emit_scalar_rect("full", 0, m_dim, 0, n_dim)

    return stmts


def _build_standard_sweep_body(
    q: int, *, parallel_boxes: bool, dt: LIRType
) -> tuple[LIRStmt, ...]:
    """Build standard (non-folded) 3-stage contraction body inside box loop."""
    q2 = q * q
    b_var = LIRVar("b", I64)
    m_var = LIRVar("m", I64)
    B_var = LIRVar("B", I64)
    M_var = LIRVar("M", I64)

    box_body: list[LIRStmt] = [
        # L1/L2-resident thread-private working tiles for box b
        LIRAlloc("f_loc", dt, shape=(q2, q), address_space=AddressSpace.PRIVATE),
        LIRAlloc("a_buf", dt, shape=(q2, q), address_space=AddressSpace.PRIVATE),
        LIRAlloc("c_buf", dt, shape=(q, q2), address_space=AddressSpace.PRIVATE),
        LIRAlloc(
            "u_loc",
            dt,
            shape=(q, q2),
            address_space=AddressSpace.PRIVATE,
            init=_c_f64(0.0, dt),
        ),
        LIRAlloc("tz_t", dt, shape=(q, q), address_space=AddressSpace.PRIVATE),
        LIRAlloc("ty_loc", dt, shape=(q, q), address_space=AddressSpace.PRIVATE),
        LIRAlloc("tx_w", dt, shape=(q, q), address_space=AddressSpace.PRIVATE),
    ]

    # Copy F[b, r, s, t] once into cache-hot 2D f_loc[r*q + s, t]
    r_v = LIRVar("fr", I64)
    s_v = LIRVar("fs", I64)
    t_v = LIRVar("ft", I64)
    box_body.append(
        LIRFor(
            "fr",
            0,
            q,
            body=(
                LIRFor(
                    "fs",
                    0,
                    q,
                    body=(
                        LIRFor(
                            "ft",
                            0,
                            q,
                            body=(
                                LIRStore(
                                    "f_loc",
                                    (_iadd(_imul(r_v, _c_i64(q)), s_v), t_v),
                                    LIRLoad("F", (b_var, r_v, s_v, t_v), dt),
                                    AddressSpace.PRIVATE,
                                ),
                            ),
                            vector_lanes=4 if q >= 4 else 1,
                        ),
                    ),
                ),
            ),
        )
    )

    # Inside term loop m = 0 .. M - 1:
    m_body: list[LIRStmt] = [
        LIRLet("wm", LIRLoad("w", (m_var,), dt), dt),
    ]
    wm_v = LIRVar("wm", dt)

    # Pack small q x q operator tiles: tz_t[t, k] = Tz[m, k, t],
    # ty_loc[j, s] = Ty[m, j, s], tx_w[i, r] = w[m] * Tx[m, i, r]
    p1 = LIRVar("p1", I64)
    p2 = LIRVar("p2", I64)
    m_body.append(
        LIRFor(
            "p1",
            0,
            q,
            body=(
                LIRFor(
                    "p2",
                    0,
                    q,
                    body=(
                        LIRStore(
                            "tz_t",
                            (p2, p1),
                            LIRLoad("Tz", (m_var, p1, p2), dt),
                            AddressSpace.PRIVATE,
                        ),
                        LIRStore(
                            "ty_loc",
                            (p1, p2),
                            LIRLoad("Ty", (m_var, p1, p2), dt),
                            AddressSpace.PRIVATE,
                        ),
                        LIRStore(
                            "tx_w",
                            (p1, p2),
                            _fmul(wm_v, LIRLoad("Tx", (m_var, p1, p2), dt), dt),
                            AddressSpace.PRIVATE,
                        ),
                    ),
                ),
            ),
        )
    )

    # Stage 1: a_buf[rs, k] = sum_t f_loc[rs, t] * tz_t[t, k]
    m_body.extend(
        _emit_tiled_gemm_2d(
            tag="s1",
            m_dim=q2,
            n_dim=q,
            k_dim=q,
            a_buf="f_loc",
            b_buf="tz_t",
            c_buf="a_buf",
            dt=dt,
            zero_c=True,
        )
    )

    # Stage 2: for r in 0..q: c_buf[r, j*q + k] = sum_s ty_loc[j, s] * a_buf[r*q + s, k]
    sr_v = LIRVar("sr", I64)
    s2_inner = _emit_tiled_gemm_2d(
        tag="s2",
        m_dim=q,
        n_dim=q,
        k_dim=q,
        a_buf="ty_loc",
        b_buf="a_buf",
        c_buf="c_buf",
        dt=dt,
        zero_c=True,
        c_is_3d_slice=(sr_v, q),
        a_is_row_offset_expr=_imul(sr_v, _c_i64(q)),
    )
    m_body.append(LIRFor("sr", 0, q, body=tuple(s2_inner)))

    # Stage 3: u_loc[i, jk] += sum_r tx_w[i, r] * c_buf[r, jk]
    m_body.extend(
        _emit_tiled_gemm_2d(
            tag="s3",
            m_dim=q,
            n_dim=q2,
            k_dim=q,
            a_buf="tx_w",
            b_buf="c_buf",
            c_buf="u_loc",
            dt=dt,
            zero_c=False,
        )
    )

    box_body.append(LIRFor("m", 0, M_var, body=tuple(m_body)))

    # Writeback once: U[b, i, j, k] += u_loc[i, j*q + k]
    ui_v = LIRVar("ui", I64)
    uj_v = LIRVar("uj", I64)
    uk_v = LIRVar("uk", I64)
    box_body.append(
        LIRFor(
            "ui",
            0,
            q,
            body=(
                LIRFor(
                    "uj",
                    0,
                    q,
                    body=(
                        LIRFor(
                            "uk",
                            0,
                            q,
                            body=(
                                LIRStore(
                                    "U",
                                    (b_var, ui_v, uj_v, uk_v),
                                    LIRLoad(
                                        "u_loc",
                                        (ui_v, _iadd(_imul(uj_v, _c_i64(q)), uk_v)),
                                        dt,
                                        AddressSpace.PRIVATE,
                                    ),
                                    AddressSpace.GLOBAL,
                                    op="+",
                                ),
                            ),
                            vector_lanes=4 if q >= 4 else 1,
                        ),
                    ),
                ),
            ),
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
