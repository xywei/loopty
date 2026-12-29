# SPDX-License-Identifier: MIT
"""Thread-private small-matrix SPD/HPD Cholesky ``L L^H`` solve in LIR."""

from __future__ import annotations

from typing import Any

from loopty.ir.lir import (
    BOOL,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRBreak,
    LIRCall,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRVar,
)
from loopty.linalg._helpers import (
    _add,
    _conj_expr,
    _div,
    _from_real,
    _mul,
    _norm2_expr,
    _real_const,
    _real_expr,
    _sub,
    _validate_dim,
    _validate_scalar_dtype,
    _verify_generated,
    _zero,
)

__all__ = [
    "emit_small_cholesky_solve_stmts",
    "small_cholesky_solve",
]


def emit_small_cholesky_solve_stmts(
    *,
    l_buf: str,
    x_buf: str,
    k: int,
    dtype: LIRType,
    prefix: str = "chs",
) -> tuple[LIRStmt, ...]:
    """Emit in-place Cholesky triangular solves ``L y = b`` then ``L^H x = y``."""
    priv = AddressSpace.PRIVATE
    k_c = LIRConst(k, I64)
    i_v = LIRVar(f"{prefix}_i", I64)
    j_v = LIRVar(f"{prefix}_j", I64)
    step_v = LIRVar(f"{prefix}_step", I64)
    acc_name = f"{prefix}_acc"
    acc_v = LIRVar(acc_name, dtype)

    fwd_loop = LIRFor(
        f"{prefix}_i",
        LIRConst(0, I64),
        k_c,
        body=(
            LIRAlloc(
                acc_name,
                dtype,
                shape=(),
                address_space=priv,
                init=LIRLoad(x_buf, (i_v,), dtype, priv),
            ),
            LIRFor(
                f"{prefix}_j",
                LIRConst(0, I64),
                i_v,
                body=(
                    LIRStore(
                        acc_name,
                        (),
                        _mul(
                            LIRLoad(l_buf, (i_v, j_v), dtype, priv),
                            LIRLoad(x_buf, (j_v,), dtype, priv),
                            dtype,
                        ),
                        priv,
                        op="-",
                    ),
                ),
            ),
            LIRStore(
                x_buf,
                (i_v,),
                _div(acc_v, LIRLoad(l_buf, (i_v, i_v), dtype, priv), dtype),
                priv,
            ),
        ),
    )

    bi_name = f"{prefix}_bi"
    bi_v = LIRVar(bi_name, I64)
    bwd_loop = LIRFor(
        f"{prefix}_step",
        LIRConst(0, I64),
        k_c,
        body=(
            LIRLet(bi_name, _sub(LIRConst(k - 1, I64), step_v, I64), I64),
            LIRAlloc(
                acc_name,
                dtype,
                shape=(),
                address_space=priv,
                init=LIRLoad(x_buf, (bi_v,), dtype, priv),
            ),
            LIRFor(
                f"{prefix}_j",
                _add(bi_v, LIRConst(1, I64), I64),
                k_c,
                body=(
                    LIRStore(
                        acc_name,
                        (),
                        _mul(
                            _conj_expr(LIRLoad(l_buf, (j_v, bi_v), dtype, priv)),
                            LIRLoad(x_buf, (j_v,), dtype, priv),
                            dtype,
                        ),
                        priv,
                        op="-",
                    ),
                ),
            ),
            LIRStore(
                x_buf,
                (bi_v,),
                _div(acc_v, LIRLoad(l_buf, (bi_v, bi_v), dtype, priv), dtype),
                priv,
            ),
        ),
    )
    return (fwd_loop, bwd_loop)


def small_cholesky_solve(
    k: int,
    *,
    n_rhs: int = 1,
    dtype: Any = F64,
    batched: bool = True,
    parallel: bool = True,
    with_info: bool = False,
    name: str | None = None,
) -> LIRKernel:
    """Build a verified SPD/HPD small-matrix Cholesky ``L L^H`` solve kernel.

    Reads only the lower triangle of ``A`` (real SPD or complex Hermitian PD),
    factors into thread-private ``chol_l[k, k]``, detects non-SPD pivots via
    ``LIRIf`` + ``LIRBreak``, and solves ``L L^H x = b`` with zero heap
    allocation, safe inside ``#pragma omp parallel for``.
    """
    k_val = _validate_dim(k, "k")
    rhs_val = _validate_dim(n_rhs, "n_rhs")
    dt = _validate_scalar_dtype(dtype)
    cdt = dt.component_type
    kname = name or (
        f"small_cholesky_solve_k{k_val}_{dt.scalar}"
        + (f"_r{rhs_val}" if rhs_val > 1 else "")
        + ("" if batched else "_single")
    )

    priv = AddressSpace.PRIVATE
    k_c = LIRConst(k_val, I64)
    rhs_c = LIRConst(rhs_val, I64)
    nb_v = LIRVar("n_blocks", I64)
    blk_v = LIRVar("blk", I64)
    i_v = LIRVar("i", I64)
    j_v = LIRVar("j", I64)
    p_v = LIRVar("p", I64)
    r_v = LIRVar("r", I64)

    a_shape: tuple[LIRExpr, ...] = (nb_v, k_c, k_c) if batched else (k_c, k_c)
    if rhs_val == 1:
        b_shape: tuple[LIRExpr, ...] = (nb_v, k_c) if batched else (k_c,)
    else:
        b_shape = (nb_v, k_c, rhs_c) if batched else (k_c, rhs_c)

    params: list[LIRParam] = [
        LIRParam("A", dt, shape=a_shape, readonly=True),
        LIRParam("b", dt, shape=b_shape, readonly=True),
        LIRParam("out", dt, shape=b_shape, readonly=False),
    ]
    if with_info:
        info_shape: tuple[LIRExpr, ...] = (nb_v,) if batched else (LIRConst(1, I64),)
        params.append(LIRParam("info", I64, shape=info_shape, readonly=False))
    if batched:
        params.append(LIRParam("n_blocks", I64))

    def _a_idx(ri: LIRExpr, ci: LIRExpr) -> tuple[LIRExpr, ...]:
        return (blk_v, ri, ci) if batched else (ri, ci)

    def _b_idx(ri: LIRExpr, rhs_i: LIRExpr | None = None) -> tuple[LIRExpr, ...]:
        if rhs_val == 1:
            return (blk_v, ri) if batched else (ri,)
        assert rhs_i is not None
        return (blk_v, ri, rhs_i) if batched else (ri, rhs_i)

    # Column-wise Cholesky factorization: A = L L^H
    diag_s_v = LIRVar("diag_s", cdt)
    diag_r_v = LIRVar("diag_r", cdt)
    diag_dt_v = LIRVar("diag_dt", dt)
    off_s_v = LIRVar("off_s", dt)

    chol_factor = LIRFor(
        "j",
        LIRConst(0, I64),
        k_c,
        body=(
            LIRAlloc(
                "diag_s",
                cdt,
                shape=(),
                address_space=priv,
                init=_real_expr(LIRLoad("A", _a_idx(j_v, j_v), dt)),
            ),
            LIRFor(
                "p",
                LIRConst(0, I64),
                j_v,
                body=(
                    LIRStore(
                        "diag_s",
                        (),
                        _norm2_expr(LIRLoad("chol_l", (j_v, p_v), dt, priv)),
                        priv,
                        op="-",
                    ),
                ),
            ),
            LIRIf(
                cond=LIRBinary("<=", diag_s_v, _real_const(0.0, dt), BOOL),
                then_body=(
                    LIRStore("info_loc", (), _add(j_v, LIRConst(1, I64), I64), priv),
                    LIRBreak(),
                ),
            ),
            LIRLet("diag_r", LIRCall("sqrt", (diag_s_v,), cdt), cdt),
            LIRLet("diag_dt", _from_real(diag_r_v, dt), dt),
            LIRStore("chol_l", (j_v, j_v), diag_dt_v, priv),
            LIRFor(
                "i",
                _add(j_v, LIRConst(1, I64), I64),
                k_c,
                body=(
                    LIRAlloc(
                        "off_s",
                        dt,
                        shape=(),
                        address_space=priv,
                        init=LIRLoad("A", _a_idx(i_v, j_v), dt),
                    ),
                    LIRFor(
                        "p",
                        LIRConst(0, I64),
                        j_v,
                        body=(
                            LIRStore(
                                "off_s",
                                (),
                                _mul(
                                    LIRLoad("chol_l", (i_v, p_v), dt, priv),
                                    _conj_expr(LIRLoad("chol_l", (j_v, p_v), dt, priv)),
                                    dt,
                                ),
                                priv,
                                op="-",
                            ),
                        ),
                    ),
                    LIRStore("chol_l", (i_v, j_v), _div(off_s_v, diag_dt_v, dt), priv),
                ),
            ),
        ),
    )

    solve_stmts = emit_small_cholesky_solve_stmts(
        l_buf="chol_l", x_buf="x_loc", k=k_val, dtype=dt
    )

    if rhs_val == 1:
        rhs_solve_block: tuple[LIRStmt, ...] = (
            LIRFor(
                "i",
                LIRConst(0, I64),
                k_c,
                body=(
                    LIRStore("x_loc", (i_v,), LIRLoad("b", _b_idx(i_v), dt), priv),
                ),
            ),
            *solve_stmts,
            LIRFor(
                "i",
                LIRConst(0, I64),
                k_c,
                body=(
                    LIRStore("out", _b_idx(i_v), LIRLoad("x_loc", (i_v,), dt, priv)),
                ),
            ),
        )
        zero_out_block: tuple[LIRStmt, ...] = (
            LIRFor(
                "i",
                LIRConst(0, I64),
                k_c,
                body=(LIRStore("out", _b_idx(i_v), _zero(dt)),),
            ),
        )
    else:
        rhs_solve_block = (
            LIRFor(
                "r",
                LIRConst(0, I64),
                rhs_c,
                body=(
                    LIRFor(
                        "i",
                        LIRConst(0, I64),
                        k_c,
                        body=(
                            LIRStore(
                                "x_loc",
                                (i_v,),
                                LIRLoad("b", _b_idx(i_v, r_v), dt),
                                priv,
                            ),
                        ),
                    ),
                    *solve_stmts,
                    LIRFor(
                        "i",
                        LIRConst(0, I64),
                        k_c,
                        body=(
                            LIRStore(
                                "out",
                                _b_idx(i_v, r_v),
                                LIRLoad("x_loc", (i_v,), dt, priv),
                            ),
                        ),
                    ),
                ),
            ),
        )
        zero_out_block = (
            LIRFor(
                "i",
                LIRConst(0, I64),
                k_c,
                body=(
                    LIRFor(
                        "r",
                        LIRConst(0, I64),
                        rhs_c,
                        body=(LIRStore("out", _b_idx(i_v, r_v), _zero(dt)),),
                    ),
                ),
            ),
        )

    block_body: list[LIRStmt] = [
        LIRAlloc("chol_l", dt, shape=(k_c, k_c), address_space=priv, init=_zero(dt)),
        LIRAlloc("x_loc", dt, shape=(k_c,), address_space=priv),
        LIRAlloc("info_loc", I64, shape=(), address_space=priv, init=LIRConst(0, I64)),
        chol_factor,
        LIRIf(
            cond=LIRBinary("==", LIRVar("info_loc", I64), LIRConst(0, I64), BOOL),
            then_body=rhs_solve_block,
            else_body=zero_out_block,
        ),
    ]
    if with_info:
        info_idx = (blk_v,) if batched else (LIRConst(0, I64),)
        block_body.append(LIRStore("info", info_idx, LIRVar("info_loc", I64)))

    top_body: tuple[LIRStmt, ...] = (
        (
            LIRFor(
                "blk",
                LIRConst(0, I64),
                nb_v,
                parallel=parallel,
                body=tuple(block_body),
            ),
        )
        if batched
        else tuple(block_body)
    )
    return _verify_generated(
        LIRKernel(name=kname, params=tuple(params), body=top_body)
    )
