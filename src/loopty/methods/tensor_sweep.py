# SPDX-License-Identifier: MIT
"""High-throughput batched 3D separable tensor contraction sweep.

Evaluates the 3-stage separable tensor contraction accumulated over ``M`` terms
and ``B`` 3D boxes of order ``q``:

.. math::

    U[b, i, j, k] \\mathrel{+}= \\sum_{m=0}^{M-1} w_m
        \\sum_{r, s, t = 0}^{q-1}
        T_x[m, i, r] \\, T_y[m, j, s] \\, T_z[m, k, t] \\, F[b, r, s, t]

using a 3-stage factorization (``6 B M q^4`` standard FLOPs):

1. ``A[r, s, k] = sum_t F[b, r, s, t] * T_z[m, k, t]``
2. ``C[r, j, k] = sum_s T_y[m, j, s] * A[r, s, k]``
3. ``U[b, i, j, k] += sum_r (w_m * T_x[m, i, r]) * C[r, j, k]``

When the 1D operators are centrosymmetric
(``T[m, q - 1 - i, q - 1 - r] == T[m, i, r]``), setting ``parity_fold=True``
applies the exact 3D even/odd Kronecker parity factorization

.. math::

    T_x \\otimes T_y \\otimes T_z
    = (P_x^{-1} \\otimes P_y^{-1} \\otimes P_z^{-1})
      \\big(\\mathrm{diag}(T_x^+, T_x^-)
            \\otimes \\mathrm{diag}(T_y^+, T_y^-)
            \\otimes \\mathrm{diag}(T_z^+, T_z^-)\\big)
      (P_x \\otimes P_y \\otimes P_z),

factoring the 3D forward and inverse butterflies **outside** the ``m`` loop and
cutting all three contraction stages to ``3 B M q^4`` FLOPs (exact ``2x`` FLOP
reduction with machine-precision equivalence).

Backends supported by :class:`TensorSweep3DExecutor`:

- ``backend="lir"``: zero-dependency Loopty LIR C99+OpenMP backend optimized
  with :func:`~loopty.ir.lir.optimize_lir` (2D register-accumulator FMA
  hoisting, thread-private L1/L2-resident ``q^3`` scratch tiles, compiled via
  :func:`~loopty.backends.aot.build_library`).
- ``backend="blas"``: batched BLAS-3 ``dgemm`` backend using SciPy/OpenBLAS
  ``dgemm`` (executing single-threaded BLAS per OpenMP thread over boxes when
  ``scipy.linalg.cython_blas`` is available, with automatic fallback to
  NumPy's BLAS-backed ``matmul``).

Design invariants:
- **Zero ``loopy`` imports** (eager or lazy).
- **Zero eager ``islpy`` / ``scipy`` imports**.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from loopty.ir.lir import (
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRVar,
    emit_c,
    optimize_lir,
    verify_lir,
)

__all__ = [
    "TensorSweep3DExecutor",
    "make_tensor_sweep_3d_kernel",
    "tensor_contract_3d",
]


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


# ---------------------------------------------------------------------------
# Optional Batched BLAS-3 Backend (SciPy/OpenBLAS dgemm inside OpenMP)
# ---------------------------------------------------------------------------


_BLAS_OMP_C_TEMPLATE = r"""
#include <stddef.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef void (*loopty_dgemm_fn)(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha,
    const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta,
    double *c, const int *ldc
);

/* Row-major C(m x n) = alpha * A(m x k) @ B(k x n) + beta * C
 * via column-major Fortran dgemm: C^T(n x m) = B^T(n x k) @ A^T(k x m). */
static inline void rm_dgemm(
    loopty_dgemm_fn dgemm,
    int trans_a, int trans_b,
    int m, int n, int k,
    double alpha,
    const double *A, int lda,
    const double *B, int ldb,
    double beta,
    double *C, int ldc
) {
    char ta = trans_b ? 'T' : 'N';
    char tb = trans_a ? 'T' : 'N';
    dgemm(&ta, &tb, &n, &m, &k, &alpha, B, &ldb, A, &lda, &beta, C, &ldc);
}

void loopty_blas_sweep_3d_q{Q}(
    loopty_dgemm_fn dgemm,
    const double * __restrict__ F,
    const double * __restrict__ Tx,
    const double * __restrict__ Ty,
    const double * __restrict__ Tz,
    const double * __restrict__ w,
    double * __restrict__ U,
    int64_t B,
    int64_t M
) {
    const int q = {Q};
    const int q2 = {Q2};
    const int q3 = {Q3};
    const double one = 1.0;
    const double zero = 0.0;
{OMP_PRAGMA}
    for (int64_t b = 0; b < B; ++b) {
        double A[{Q3}];
        double C[{Q3}];
        double u_loc[{Q3}];
        const double *Fb = F + b * q3;
        double *Ub = U + b * q3;
        for (int idx = 0; idx < q3; ++idx) u_loc[idx] = 0.0;

        for (int64_t m = 0; m < M; ++m) {
            const double *Txm = Tx + m * q2;
            const double *Tym = Ty + m * q2;
            const double *Tzm = Tz + m * q2;
            const double wm = w[m];

            /* Stage 1: A(q^2, q) = Fb(q^2, q) @ Tzm^T(q, q) */
            rm_dgemm(dgemm, 0, 1, q2, q, q, one, Fb, q, Tzm, q, zero, A, q);

            /* Stage 2: for r in 0..q: C[r](q, q) = Tym(q, q) @ A[r](q, q) */
            for (int r = 0; r < q; ++r) {
                rm_dgemm(
                    dgemm, 0, 0, q, q, q, one,
                    Tym, q, A + r * q2, q, zero, C + r * q2, q
                );
            }

            /* Stage 3: u_loc(q, q^2) += wm * Txm(q, q) @ C(q, q^2) */
            rm_dgemm(dgemm, 0, 0, q, q2, q, wm, Txm, q, C, q2, one, u_loc, q2);
        }

        for (int idx = 0; idx < q3; ++idx) Ub[idx] += u_loc[idx];
    }
}

void loopty_blas_sweep_3d_parity_q{Q}(
    loopty_dgemm_fn dgemm,
    const double * __restrict__ F,
    const double * __restrict__ Tx,
    const double * __restrict__ Ty,
    const double * __restrict__ Tz,
    const double * __restrict__ w,
    double * __restrict__ U,
    int64_t B,
    int64_t M
) {
    const int q = {Q};
    const int q2 = {Q2};
    const int q3 = {Q3};
    const int h = {H};
    const int q_e = {QE};
    const int q_o = {QO};
    const double one = 1.0;
    const double zero = 0.0;
{OMP_PRAGMA}
    for (int64_t b = 0; b < B; ++b) {
        double f_hat[{Q3}];
        double A[{Q3}];
        double C[{Q3}];
        double u_hat[{Q3}];
        double tze[{QE2}], tzo[{QO2}], tye[{QE2}], tyo[{QO2}], txe[{QE2}], txo[{QO2}];
        const double *Fb = F + b * q3;
        double *Ub = U + b * q3;
        for (int idx = 0; idx < q3; ++idx) u_hat[idx] = 0.0;

        /* Forward 3D parity butterfly: z -> y -> x */
        for (int r = 0; r < q; ++r) {
            for (int s = 0; s < q; ++s) {
                const int rs = r * q + s;
                const double *src = Fb + rs * q;
                double *dst = A + rs * q;
                for (int t = 0; t < h; ++t) {
                    const double v0 = src[t], v1 = src[q - 1 - t];
                    dst[t] = v0 + v1;
                    dst[q_e + t] = v0 - v1;
                }
                if (q & 1) dst[h] = src[h];
            }
        }
        for (int r = 0; r < q; ++r) {
            for (int s = 0; s < h; ++s) {
                const double *a0 = A + (r * q + s) * q;
                const double *a1 = A + (r * q + (q - 1 - s)) * q;
                double *ce = C + (r * q + s) * q;
                double *co = C + (r * q + q_e + s) * q;
                for (int p = 0; p < q; ++p) {
                    ce[p] = a0[p] + a1[p];
                    co[p] = a0[p] - a1[p];
                }
            }
            if (q & 1) {
                const double *am = A + (r * q + h) * q;
                double *cm = C + (r * q + h) * q;
                for (int p = 0; p < q; ++p) cm[p] = am[p];
            }
        }
        for (int r = 0; r < h; ++r) {
            const double *c0 = C + r * q2;
            const double *c1 = C + (q - 1 - r) * q2;
            double *fe = f_hat + r * q2;
            double *fo = f_hat + (q_e + r) * q2;
            for (int sp = 0; sp < q2; ++sp) {
                fe[sp] = c0[sp] + c1[sp];
                fo[sp] = c0[sp] - c1[sp];
            }
        }
        if (q & 1) {
            const double *cm = C + h * q2;
            double *fm = f_hat + h * q2;
            for (int sp = 0; sp < q2; ++sp) fm[sp] = cm[sp];
        }

        for (int64_t m = 0; m < M; ++m) {
            const double *Txm = Tx + m * q2;
            const double *Tym = Ty + m * q2;
            const double *Tzm = Tz + m * q2;
            const double wm = w[m];
            const double hwm = 0.5 * wm;

            for (int i = 0; i < q_e; ++i) {
                for (int j = 0; j < h; ++j) {
                    const int jm = q - 1 - j;
                    tze[i * q_e + j] = 0.5 * (Tzm[i * q + j] + Tzm[i * q + jm]);
                    tye[i * q_e + j] = 0.5 * (Tym[i * q + j] + Tym[i * q + jm]);
                    txe[i * q_e + j] = hwm * (Txm[i * q + j] + Txm[i * q + jm]);
                }
                if (q & 1) {
                    tze[i * q_e + h] = Tzm[i * q + h];
                    tye[i * q_e + h] = Tym[i * q + h];
                    txe[i * q_e + h] = wm * Txm[i * q + h];
                }
            }
            for (int i = 0; i < q_o; ++i) {
                for (int j = 0; j < q_o; ++j) {
                    const int jm = q - 1 - j;
                    tzo[i * q_o + j] = 0.5 * (Tzm[i * q + j] - Tzm[i * q + jm]);
                    tyo[i * q_o + j] = 0.5 * (Tym[i * q + j] - Tym[i * q + jm]);
                    txo[i * q_o + j] = hwm * (Txm[i * q + j] - Txm[i * q + jm]);
                }
            }

            /* Stage 1 (z): strided sub-blocks of f_hat -> A */
            rm_dgemm(dgemm, 0, 1, q2, q_e, q_e, one, f_hat, q, tze, q_e, zero, A, q);
            rm_dgemm(
                dgemm, 0, 1, q2, q_o, q_o, one,
                f_hat + q_e, q, tzo, q_o, zero, A + q_e, q
            );

            /* Stage 2 (y): full width q */
            for (int r = 0; r < q; ++r) {
                rm_dgemm(
                    dgemm, 0, 0, q_e, q, q_e, one,
                    tye, q_e, A + r * q2, q, zero, C + r * q2, q
                );
                rm_dgemm(
                    dgemm, 0, 0, q_o, q, q_o, one,
                    tyo, q_o, A + r * q2 + q_e * q, q,
                    zero, C + r * q2 + q_e * q, q
                );
            }

            /* Stage 3 (x): full width q^2 */
            rm_dgemm(dgemm, 0, 0, q_e, q2, q_e, one, txe, q_e, C, q2, one, u_hat, q2);
            rm_dgemm(
                dgemm, 0, 0, q_o, q2, q_o, one,
                txo, q_o, C + q_e * q2, q2, one, u_hat + q_e * q2, q2
            );
        }

        /* Inverse 3D parity butterfly: x -> y -> z + accumulate into Ub */
        for (int i = 0; i < h; ++i) {
            const double *ue = u_hat + i * q2;
            const double *uo = u_hat + (q_e + i) * q2;
            double *c0 = C + i * q2;
            double *c1 = C + (q - 1 - i) * q2;
            for (int jk = 0; jk < q2; ++jk) {
                c0[jk] = ue[jk] + uo[jk];
                c1[jk] = ue[jk] - uo[jk];
            }
        }
        if (q & 1) {
            const double *um = u_hat + h * q2;
            double *cm = C + h * q2;
            for (int jk = 0; jk < q2; ++jk) cm[jk] = um[jk];
        }
        for (int i = 0; i < q; ++i) {
            for (int j = 0; j < h; ++j) {
                const double *ce = C + (i * q + j) * q;
                const double *co = C + (i * q + q_e + j) * q;
                double *a0 = A + (i * q + j) * q;
                double *a1 = A + (i * q + (q - 1 - j)) * q;
                for (int k = 0; k < q; ++k) {
                    a0[k] = ce[k] + co[k];
                    a1[k] = ce[k] - co[k];
                }
            }
            if (q & 1) {
                const double *cm = C + (i * q + h) * q;
                double *am = A + (i * q + h) * q;
                for (int k = 0; k < q; ++k) am[k] = cm[k];
            }
        }
        for (int i = 0; i < q; ++i) {
            for (int j = 0; j < q; ++j) {
                const int ij = i * q + j;
                const double *src = A + ij * q;
                double *dst = Ub + ij * q;
                for (int k = 0; k < h; ++k) {
                    const double ze = src[k], zo = src[q_e + k];
                    dst[k] += ze + zo;
                    dst[q - 1 - k] += ze - zo;
                }
                if (q & 1) dst[h] += src[h];
            }
        }
    }
}
"""


def _extract_scipy_dgemm_ptr() -> int | None:
    """Return the C function pointer to Fortran ``dgemm_`` from SciPy if available."""
    try:
        import scipy.linalg.cython_blas as cblas
    except Exception:
        return None
    cap = cblas.__pyx_capi__.get("dgemm")
    if cap is None:
        return None
    pycap_get = ctypes.pythonapi.PyCapsule_GetPointer
    pycap_get.restype = ctypes.c_void_p
    pycap_get.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pycap_name = ctypes.pythonapi.PyCapsule_GetName
    pycap_name.restype = ctypes.c_char_p
    pycap_name.argtypes = [ctypes.py_object]
    cname = pycap_name(cap)
    ptr = pycap_get(cap, cname)
    return int(ptr) if ptr else None


def _try_set_openblas_single_thread() -> tuple[Any, int] | None:
    """Best-effort pin OpenBLAS to 1 internal thread when running inside OpenMP."""
    for lib_name in ("libopenblas.so", "libopenblas.so.0", "libopenblas.dylib"):
        try:
            lib = ctypes.CDLL(lib_name)
            get_fn = getattr(lib, "openblas_get_num_threads", None)
            set_fn = getattr(lib, "openblas_set_num_threads", None)
            if get_fn is not None and set_fn is not None:
                get_fn.restype = ctypes.c_int
                set_fn.argtypes = [ctypes.c_int]
                prev = int(get_fn())
                set_fn(1)
                return (set_fn, prev)
        except OSError:
            continue
    return None


@lru_cache(maxsize=32)
def _compile_blas_omp_driver(
    q: int, *, parallel_boxes: bool, openmp: bool
) -> tuple[ctypes.CDLL, str] | None:
    """Compile the thin OpenMP BLAS-3 ``dgemm`` driver if a C compiler is available."""
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc is None:
        return None

    h = q // 2
    q_e = (q + 1) // 2
    q_o = h
    omp_pragma = (
        "#ifdef _OPENMP\n#pragma omp parallel for schedule(static)\n#endif"
        if (parallel_boxes and openmp)
        else ""
    )
    src = (
        _BLAS_OMP_C_TEMPLATE.replace("{Q}", str(q))
        .replace("{Q2}", str(q * q))
        .replace("{Q3}", str(q * q * q))
        .replace("{H}", str(h))
        .replace("{QE}", str(q_e))
        .replace("{QO}", str(q_o))
        .replace("{QE2}", str(max(1, q_e * q_e)))
        .replace("{QO2}", str(max(1, q_o * q_o)))
        .replace("{OMP_PRAGMA}", omp_pragma)
    )
    key = hashlib.sha256(f"{cc}:{src}".encode()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / f"loopty_blas_sweep_{key}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    c_path = cache_dir / f"blas_sweep_q{q}.c"
    so_path = cache_dir / f"libblas_sweep_q{q}.so"
    if not so_path.is_file():
        c_path.write_text(src, encoding="utf-8")
        flags = ["-O3", "-march=native", "-std=c99", "-shared", "-fPIC"]
        if parallel_boxes and openmp:
            flags.append("-fopenmp")
        cmd = [cc, *flags, str(c_path), "-o", str(so_path), "-lm"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            # Retry without -march=native or -fopenmp on restricted toolchains
            cmd_fb = [
                cc,
                "-O3",
                "-std=c99",
                "-shared",
                "-fPIC",
                str(c_path),
                "-o",
                str(so_path),
                "-lm",
            ]
            proc = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                return None

    cdll = ctypes.CDLL(str(so_path))
    argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    for sym in (f"loopty_blas_sweep_3d_q{q}", f"loopty_blas_sweep_3d_parity_q{q}"):
        fn = getattr(cdll, sym)
        fn.argtypes = argtypes
        fn.restype = None
    return cdll, str(so_path)


def _numpy_blas_sweep(
    F: Any,
    Tx: Any,
    Ty: Any,
    Tz: Any,
    w: Any,
    U: Any,
    *,
    parity_fold: bool,
) -> Any:
    """Fallback batched BLAS-3 sweep using NumPy's BLAS-backed ``matmul``."""
    import numpy as np

    B, q, _, _ = F.shape
    M = w.shape[0]
    q2 = q * q
    # Chunk over B so intermediate (chunk, q, q, q) stays L2/L3-resident.
    chunk = max(1, min(B, max(1, (262144 // max(q * q * q, 1)))))

    if not parity_fold:
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            nb = b1 - b0
            Fb = F[b0:b1]
            u_acc = np.zeros((nb, q, q, q), dtype=np.float64)
            Fb_2d = Fb.reshape(nb * q2, q)
            for m in range(M):
                # Stage 1: (nb*q^2, q) @ (q, q) -> (nb, q, q, q)
                A = (Fb_2d @ Tz[m].T).reshape(nb, q, q, q)
                # Stage 2: (nb, q, q, q): Ty[m] @ A along axis 2
                # Transpose to (nb, r, k, s) -> (nb*q^2, q) @ Ty[m].T -> (nb, r, k, j)
                C = (
                    np.ascontiguousarray(A.transpose(0, 1, 3, 2)).reshape(nb * q2, q)
                    @ Ty[m].T
                ).reshape(nb, q, q, q)
                # Stage 3: transpose to (nb, j, k, r) -> (nb*q^2, q) @ (w*Tx)^T
                u_acc += (
                    (
                        np.ascontiguousarray(C.transpose(0, 3, 2, 1)).reshape(
                            nb * q2, q
                        )
                        @ (w[m] * Tx[m]).T
                    )
                    .reshape(nb, q, q, q)
                    .transpose(0, 3, 1, 2)
                )
            U[b0:b1] += u_acc
        return U

    # Parity-folded fallback via NumPy BLAS
    h = q // 2
    q_e = (q + 1) // 2
    is_odd = (q % 2) == 1

    def _fold_op(T: Any) -> tuple[Any, Any]:
        Te = np.empty((q_e, q_e), dtype=np.float64)
        To = np.empty((h, h), dtype=np.float64)
        Te[:, :h] = 0.5 * (T[:q_e, :h] + T[:q_e, q - 1 : q - 1 - h : -1])
        if is_odd:
            Te[:, h] = T[:q_e, h]
        To[:, :] = 0.5 * (T[:h, :h] - T[:h, q - 1 : q - 1 - h : -1])
        return Te, To

    def _fold_axis(arr: Any, axis: int) -> Any:
        out = np.empty_like(arr)
        sl_f = [slice(None)] * arr.ndim
        sl_b = [slice(None)] * arr.ndim
        sl_e = [slice(None)] * arr.ndim
        sl_o = [slice(None)] * arr.ndim
        sl_f[axis] = slice(0, h)
        sl_b[axis] = slice(q - 1, q - 1 - h, -1)
        sl_e[axis] = slice(0, h)
        sl_o[axis] = slice(q_e, q_e + h)
        out[tuple(sl_e)] = arr[tuple(sl_f)] + arr[tuple(sl_b)]
        out[tuple(sl_o)] = arr[tuple(sl_f)] - arr[tuple(sl_b)]
        if is_odd:
            sl_m = [slice(None)] * arr.ndim
            sl_m[axis] = h
            out[tuple(sl_m)] = arr[tuple(sl_m)]
        return out

    def _unfold_axis(arr: Any, axis: int) -> Any:
        out = np.empty_like(arr)
        sl_f = [slice(None)] * arr.ndim
        sl_b = [slice(None)] * arr.ndim
        sl_e = [slice(None)] * arr.ndim
        sl_o = [slice(None)] * arr.ndim
        sl_f[axis] = slice(0, h)
        sl_b[axis] = slice(q - 1, q - 1 - h, -1)
        sl_e[axis] = slice(0, h)
        sl_o[axis] = slice(q_e, q_e + h)
        out[tuple(sl_f)] = arr[tuple(sl_e)] + arr[tuple(sl_o)]
        out[tuple(sl_b)] = arr[tuple(sl_e)] - arr[tuple(sl_o)]
        if is_odd:
            sl_m = [slice(None)] * arr.ndim
            sl_m[axis] = h
            out[tuple(sl_m)] = arr[tuple(sl_m)]
        return out

    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        nb = b1 - b0
        Fh = _fold_axis(_fold_axis(_fold_axis(F[b0:b1], 3), 2), 1)
        Uh = np.zeros((nb, q, q, q), dtype=np.float64)
        for m in range(M):
            Txe, Txo = _fold_op(Tx[m])
            Tye, Tyo = _fold_op(Ty[m])
            Tze, Tzo = _fold_op(Tz[m])
            A = np.empty((nb, q, q, q), dtype=np.float64)
            A[:, :, :, :q_e] = Fh[:, :, :, :q_e] @ Tze.T
            A[:, :, :, q_e:] = Fh[:, :, :, q_e:] @ Tzo.T
            C = np.empty((nb, q, q, q), dtype=np.float64)
            C[:, :, :q_e, :] = np.matmul(Tye, A[:, :, :q_e, :])
            C[:, :, q_e:, :] = np.matmul(Tyo, A[:, :, q_e:, :])
            Uh[:, :q_e, :, :] += np.matmul(
                w[m] * Txe, C[:, :q_e, :, :].reshape(nb, q_e, q2)
            ).reshape(nb, q_e, q, q)
            Uh[:, q_e:, :, :] += np.matmul(
                w[m] * Txo, C[:, q_e:, :, :].reshape(nb, h, q2)
            ).reshape(nb, h, q, q)
        U[b0:b1] += _unfold_axis(_unfold_axis(_unfold_axis(Uh, 1), 2), 3)
    return U


# ---------------------------------------------------------------------------
# High-Level Executor & Convenience API
# ---------------------------------------------------------------------------


def _default_lir_cflags() -> tuple[str, ...]:
    """Return compiler-aware FMA/SLP flags for outer-product LIR register tiles.

    GCC's loop vectorizer otherwise tries to vectorize short power-of-2
    reduction loops (``k < 8`` or ``k < 16``) horizontally across ``k`` with
    strided transposes, preventing clean SLP ``vfmadd231pd`` emission across
    ``optimize_lir()``'s hoisted register accumulators.
    """
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or ""
    flags: list[str] = ["-ffp-contract=fast", "-fno-math-errno"]
    if cc:
        try:
            ver = subprocess.run(
                [cc, "--version"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            ).stdout.lower()
            if "gcc" in ver or "free software foundation" in ver:
                if "clang" not in ver:
                    flags.extend(
                        [
                            "-fno-tree-loop-vectorize",
                            "--param",
                            "max-completely-peel-times=1",
                        ]
                    )
        except OSError:
            pass
    return tuple(flags)


class TensorSweep3DExecutor:
    """Compiled executor for batched 3D separable tensor contractions.

    Supports both:

    - ``backend="lir"`` (default): compiles :func:`make_tensor_sweep_3d_kernel`
      via :func:`~loopty.backends.aot.build_library` and executes the resulting
      zero-dependency C99+OpenMP shared library through
      :class:`~loopty.backends.aot.AOTLibrary`.
    - ``backend="blas"``: executes the same 3-stage contraction (with or without
      exact 3D parity folding) via batched BLAS-3 ``dgemm`` (using SciPy's
      ``cython_blas`` ``dgemm`` pointer inside OpenMP with single-threaded
      OpenBLAS per thread, falling back cleanly to NumPy BLAS ``matmul``).
    """

    def __init__(
        self,
        q: int,
        *,
        backend: Literal["lir", "blas"] = "lir",
        parity_fold: bool = False,
        parallel_boxes: bool = True,
        openmp: bool = True,
        verify_readback: bool = True,
        build_dir: str | Path | None = None,
        extra_flags: Sequence[str] = (),
    ) -> None:
        self.q = _validate_q(q)
        if backend not in ("lir", "blas"):
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'lir' or 'blas'"
            )
        self.backend: Literal["lir", "blas"] = backend
        self.parity_fold = bool(parity_fold)
        self.parallel_boxes = bool(parallel_boxes)
        self.openmp = bool(openmp)

        self._kernel = make_tensor_sweep_3d_kernel(
            self.q,
            parity_fold=self.parity_fold,
            parallel_boxes=self.parallel_boxes,
        )
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._artifact: Any = None
        self._library: Any = None
        self._handle: Any = None
        self._blas_cdll: ctypes.CDLL | None = None
        self._blas_fn: Any = None
        self._dgemm_ptr: int | None = None

        if self.backend == "lir":
            from loopty.backends.aot import AOTLibrary, build_library

            if build_dir is None:
                self._tmpdir = tempfile.TemporaryDirectory(
                    prefix=f"loopty_tsweep_q{self.q}_"
                )
                out_dir = Path(self._tmpdir.name)
            else:
                out_dir = Path(build_dir)
            lib_name = (
                f"tsweep_3d_q{self.q}_{'parity' if self.parity_fold else 'std'}"
            )
            eff_flags = (
                tuple(extra_flags) if extra_flags else _default_lir_cflags()
            )
            self._artifact = build_library(
                self._kernel,
                out_dir,
                name=lib_name,
                openmp=self.openmp and self.parallel_boxes,
                opt_level=3,
                march_native=True,
                verify_readback=verify_readback,
                build_shared=True,
                build_static=False,
                extra_flags=eff_flags,
            )
            assert self._artifact.shared_lib_path is not None
            self._library = AOTLibrary.load(self._artifact.shared_lib_path)
            self._handle = self._library[self._kernel.name]
        else:
            dgemm_ptr = _extract_scipy_dgemm_ptr()
            if dgemm_ptr is not None:
                compiled = _compile_blas_omp_driver(
                    self.q,
                    parallel_boxes=self.parallel_boxes,
                    openmp=self.openmp,
                )
                if compiled is not None:
                    self._blas_cdll, _ = compiled
                    sym = (
                        f"loopty_blas_sweep_3d_parity_q{self.q}"
                        if self.parity_fold
                        else f"loopty_blas_sweep_3d_q{self.q}"
                    )
                    self._blas_fn = getattr(self._blas_cdll, sym)
                    self._dgemm_ptr = dgemm_ptr

    @property
    def kernel(self) -> LIRKernel:
        """Underlying :class:`~loopty.ir.lir.LIRKernel`."""
        return self._kernel

    @property
    def c_source(self) -> str:
        """Emitted standalone C99 source for the LIR kernel."""
        return emit_c(
            self._kernel,
            openmp=self.openmp and self.parallel_boxes,
        )

    @property
    def artifact(self) -> Any:
        """Built ``AOTBuildArtifact`` (when ``backend='lir'``)."""
        return self._artifact

    @property
    def library(self) -> Any:
        """Loaded :class:`~loopty.backends.aot.AOTLibrary` (for ``backend='lir'``)."""
        return self._library

    @property
    def blas_mode(self) -> str:
        """Describe the active BLAS execution mode (for diagnostics/benchmarks)."""
        if self.backend == "lir":
            return "lir"
        return "openmp_cython_dgemm" if self._blas_fn is not None else "numpy_matmul"

    def close(self) -> None:
        """Release any temporary AOT build directory created by this executor."""
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> TensorSweep3DExecutor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __call__(
        self,
        F: Any,
        Tx: Any,
        Ty: Any,
        Tz: Any,
        w: Any,
        out: Any | None = None,
    ) -> Any:
        """Execute ``U += sum_m w[m] (Tx[m] x Ty[m] x Tz[m]) F`` and return ``U``."""
        import numpy as np

        F_arr = np.ascontiguousarray(F, dtype=np.float64)
        Tx_arr = np.ascontiguousarray(Tx, dtype=np.float64)
        Ty_arr = np.ascontiguousarray(Ty, dtype=np.float64)
        Tz_arr = np.ascontiguousarray(Tz, dtype=np.float64)
        w_arr = np.ascontiguousarray(w, dtype=np.float64)

        q = self.q
        if F_arr.ndim != 4 or F_arr.shape[1:] != (q, q, q):
            raise ValueError(
                f"Expected F shape (B, {q}, {q}, {q}), got {F_arr.shape}"
            )
        B = int(F_arr.shape[0])
        if w_arr.ndim != 1:
            raise ValueError(f"Expected 1D w shape (M,), got {w_arr.shape}")
        M = int(w_arr.shape[0])
        expected_t = (M, q, q)
        for tname, tarr in (("Tx", Tx_arr), ("Ty", Ty_arr), ("Tz", Tz_arr)):
            if tarr.shape != expected_t:
                raise ValueError(
                    f"Expected {tname} shape {expected_t}, got {tarr.shape}"
                )

        if out is None:
            U_arr = np.zeros((B, q, q, q), dtype=np.float64)
        else:
            if not isinstance(out, np.ndarray):
                raise TypeError(
                    f"out must be a numpy.ndarray, got {type(out).__name__}"
                )
            if out.shape != (B, q, q, q) or out.dtype != np.float64:
                raise ValueError(
                    f"Expected out shape {(B, q, q, q)} with float64 dtype, "
                    f"got shape={out.shape}, dtype={out.dtype}"
                )
            if not out.flags.c_contiguous:
                raise ValueError("out array must be C-contiguous")
            U_arr = out

        if B == 0 or M == 0:
            return U_arr

        if self.backend == "lir":
            self._handle(
                F=F_arr,
                Tx=Tx_arr,
                Ty=Ty_arr,
                Tz=Tz_arr,
                w=w_arr,
                U=U_arr,
                B=B,
                M=M,
            )
            return U_arr

        if self._blas_fn is not None and self._dgemm_ptr is not None:
            prev_omp_env = os.environ.get("OPENBLAS_NUM_THREADS")
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            restore_openblas = _try_set_openblas_single_thread()
            try:
                self._blas_fn(
                    ctypes.c_void_p(self._dgemm_ptr),
                    ctypes.c_void_p(int(F_arr.ctypes.data)),
                    ctypes.c_void_p(int(Tx_arr.ctypes.data)),
                    ctypes.c_void_p(int(Ty_arr.ctypes.data)),
                    ctypes.c_void_p(int(Tz_arr.ctypes.data)),
                    ctypes.c_void_p(int(w_arr.ctypes.data)),
                    ctypes.c_void_p(int(U_arr.ctypes.data)),
                    ctypes.c_int64(B),
                    ctypes.c_int64(M),
                )
            finally:
                if restore_openblas is not None:
                    set_fn, prev_nt = restore_openblas
                    set_fn(prev_nt)
                if prev_omp_env is None:
                    os.environ.pop("OPENBLAS_NUM_THREADS", None)
                else:
                    os.environ["OPENBLAS_NUM_THREADS"] = prev_omp_env
            return U_arr

        return _numpy_blas_sweep(
            F_arr,
            Tx_arr,
            Ty_arr,
            Tz_arr,
            w_arr,
            U_arr,
            parity_fold=self.parity_fold,
        )

    apply = __call__


@lru_cache(maxsize=32)
def _cached_executor(
    q: int,
    backend: Literal["lir", "blas"],
    parity_fold: bool,
    parallel_boxes: bool,
) -> TensorSweep3DExecutor:
    return TensorSweep3DExecutor(
        q,
        backend=backend,
        parity_fold=parity_fold,
        parallel_boxes=parallel_boxes,
    )


def tensor_contract_3d(
    F: Any,
    Tx: Any,
    Ty: Any,
    Tz: Any,
    w: Any,
    out: Any | None = None,
    *,
    backend: Literal["lir", "blas"] = "lir",
    parity_fold: bool = False,
    parallel_boxes: bool = True,
) -> Any:
    """Evaluate batched 3D separable tensor contraction using a cached executor.

    Computes
    ``U[b,i,j,k] += sum_m w[m] sum_{r,s,t} Tx[m,i,r] Ty[m,j,s] Tz[m,k,t] F[b,r,s,t]``.
    """
    import numpy as np

    F_arr = np.asarray(F)
    if (
        F_arr.ndim != 4
        or F_arr.shape[1] != F_arr.shape[2]
        or F_arr.shape[2] != F_arr.shape[3]
    ):
        raise ValueError(
            f"Expected F shape (B, q, q, q) with cubic boxes, got {F_arr.shape}"
        )
    q = int(F_arr.shape[1])
    ex = _cached_executor(q, backend, bool(parity_fold), bool(parallel_boxes))
    return ex(F_arr, Tx, Ty, Tz, w, out=out)
