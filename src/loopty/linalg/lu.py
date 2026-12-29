# SPDX-License-Identifier: MIT
"""Thread-private partial-pivoted small-matrix LU solve and inversion in LIR.

Emits verified :class:`~loopty.ir.lir.LIRKernel` ASTs using stack-allocated
``AddressSpace.PRIVATE`` scratch arrays, ``LIRIf`` / ``LIRBreak`` early exit on
singular pivots, and native real/complex LIR arithmetic (``F32``/``F64``/
``C64``/``C128``), safe inside ``#pragma omp parallel for`` with zero ``malloc``.
"""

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
    _abs_expr,
    _add,
    _div,
    _mul,
    _one,
    _real_const,
    _sub,
    _validate_dim,
    _validate_scalar_dtype,
    _verify_generated,
    _zero,
)

__all__ = [
    "emit_small_lu_factor_stmts",
    "emit_small_lu_solve_stmts",
    "small_inv",
    "small_lu_solve",
]


def emit_small_lu_factor_stmts(
    *,
    lu_buf: str,
    piv_buf: str,
    info_var: str,
    k: int,
    dtype: LIRType,
    prefix: str = "lu",
) -> tuple[LIRStmt, ...]:
    """Emit in-place partial-pivoted LU factorization on private ``lu_buf[k, k]``.

    Expects ``lu_buf`` (shape ``(k, k)``, ``PRIVATE``), ``piv_buf`` (shape ``(k,)``,
    ``I64``, ``PRIVATE``), and scalar ``info_var`` (``I64``, ``PRIVATE``, init ``0``)
    to be allocated and initialized in scope. Sets ``info_var = col + 1`` and
    exits via :class:`LIRBreak` if an exact zero pivot is encountered.
    """
    cdt = dtype.component_type
    k_c = LIRConst(k, I64)
    col_v = LIRVar(f"{prefix}_col", I64)
    row_v = LIRVar(f"{prefix}_row", I64)
    j_v = LIRVar(f"{prefix}_j", I64)

    piv_row_name = f"{prefix}_piv_row"
    max_val_name = f"{prefix}_max_val"
    cand_name = f"{prefix}_cand"
    tmp_name = f"{prefix}_tmp"
    piv_tmp_name = f"{prefix}_ptmp"
    diag_name = f"{prefix}_diag"
    fac_name = f"{prefix}_fac"

    piv_row_v = LIRVar(piv_row_name, I64)
    max_val_v = LIRVar(max_val_name, cdt)
    cand_v = LIRVar(cand_name, cdt)
    tmp_v = LIRVar(tmp_name, dtype)
    piv_tmp_v = LIRVar(piv_tmp_name, I64)
    diag_v = LIRVar(diag_name, dtype)
    fac_v = LIRVar(fac_name, dtype)

    priv = AddressSpace.PRIVATE

    # 1. Partial-pivot search over rows [col, k)
    pivot_search = LIRFor(
        f"{prefix}_row",
        col_v,
        k_c,
        body=(
            LIRLet(
                cand_name,
                _abs_expr(LIRLoad(lu_buf, (row_v, col_v), dtype, priv)),
                cdt,
            ),
            LIRIf(
                cond=LIRBinary(">", cand_v, max_val_v, BOOL),
                then_body=(
                    LIRStore(max_val_name, (), cand_v, priv),
                    LIRStore(piv_row_name, (), row_v, priv),
                ),
            ),
        ),
    )

    # 2. Singular check -> record 1-based column and break early
    singular_guard = LIRIf(
        cond=LIRBinary("==", max_val_v, _real_const(0.0, dtype), BOOL),
        then_body=(
            LIRStore(
                info_var,
                (),
                _add(col_v, LIRConst(1, I64), I64),
                priv,
            ),
            LIRBreak(),
        ),
    )

    # 3. Row swap in lu_buf and piv_buf when piv_row != col
    row_swap = LIRIf(
        cond=LIRBinary("!=", piv_row_v, col_v, BOOL),
        then_body=(
            LIRFor(
                f"{prefix}_j",
                LIRConst(0, I64),
                k_c,
                body=(
                    LIRLet(
                        tmp_name,
                        LIRLoad(lu_buf, (col_v, j_v), dtype, priv),
                        dtype,
                    ),
                    LIRStore(
                        lu_buf,
                        (col_v, j_v),
                        LIRLoad(lu_buf, (piv_row_v, j_v), dtype, priv),
                        priv,
                    ),
                    LIRStore(lu_buf, (piv_row_v, j_v), tmp_v, priv),
                ),
            ),
            LIRLet(
                piv_tmp_name,
                LIRLoad(piv_buf, (col_v,), I64, priv),
                I64,
            ),
            LIRStore(
                piv_buf,
                (col_v,),
                LIRLoad(piv_buf, (piv_row_v,), I64, priv),
                priv,
            ),
            LIRStore(piv_buf, (piv_row_v,), piv_tmp_v, priv),
        ),
    )

    # 4. Gaussian elimination for rows [col + 1, k)
    col_p1 = _add(col_v, LIRConst(1, I64), I64)
    elim_loop = LIRFor(
        f"{prefix}_row",
        col_p1,
        k_c,
        body=(
            LIRLet(
                fac_name,
                _div(
                    LIRLoad(lu_buf, (row_v, col_v), dtype, priv),
                    diag_v,
                    dtype,
                ),
                dtype,
            ),
            LIRStore(lu_buf, (row_v, col_v), fac_v, priv),
            LIRFor(
                f"{prefix}_j",
                col_p1,
                k_c,
                body=(
                    LIRStore(
                        lu_buf,
                        (row_v, j_v),
                        _mul(
                            fac_v,
                            LIRLoad(lu_buf, (col_v, j_v), dtype, priv),
                            dtype,
                        ),
                        priv,
                        op="-",
                    ),
                ),
            ),
        ),
    )

    return (
        LIRFor(
            f"{prefix}_col",
            LIRConst(0, I64),
            k_c,
            body=(
                LIRAlloc(piv_row_name, I64, shape=(), address_space=priv, init=col_v),
                LIRAlloc(
                    max_val_name,
                    cdt,
                    shape=(),
                    address_space=priv,
                    init=_real_const(-1.0, dtype),
                ),
                pivot_search,
                singular_guard,
                row_swap,
                LIRLet(
                    diag_name,
                    LIRLoad(lu_buf, (col_v, col_v), dtype, priv),
                    dtype,
                ),
                elim_loop,
            ),
        ),
    )


def emit_small_lu_solve_stmts(
    *,
    lu_buf: str,
    x_buf: str,
    k: int,
    dtype: LIRType,
    prefix: str = "lus",
) -> tuple[LIRStmt, ...]:
    """Emit in-place forward (unit ``L``) + backward (``U``) solve on ``x_buf[k]``."""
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
                            LIRLoad(lu_buf, (i_v, j_v), dtype, priv),
                            LIRLoad(x_buf, (j_v,), dtype, priv),
                            dtype,
                        ),
                        priv,
                        op="-",
                    ),
                ),
            ),
            LIRStore(x_buf, (i_v,), acc_v, priv),
        ),
    )

    bwd_i_name = f"{prefix}_bi"
    bwd_i_v = LIRVar(bwd_i_name, I64)
    bwd_loop = LIRFor(
        f"{prefix}_step",
        LIRConst(0, I64),
        k_c,
        body=(
            LIRLet(
                bwd_i_name,
                _sub(LIRConst(k - 1, I64), step_v, I64),
                I64,
            ),
            LIRAlloc(
                acc_name,
                dtype,
                shape=(),
                address_space=priv,
                init=LIRLoad(x_buf, (bwd_i_v,), dtype, priv),
            ),
            LIRFor(
                f"{prefix}_j",
                _add(bwd_i_v, LIRConst(1, I64), I64),
                k_c,
                body=(
                    LIRStore(
                        acc_name,
                        (),
                        _mul(
                            LIRLoad(lu_buf, (bwd_i_v, j_v), dtype, priv),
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
                (bwd_i_v,),
                _div(
                    acc_v,
                    LIRLoad(lu_buf, (bwd_i_v, bwd_i_v), dtype, priv),
                    dtype,
                ),
                priv,
            ),
        ),
    )
    return (fwd_loop, bwd_loop)


def small_lu_solve(
    k: int,
    *,
    n_rhs: int = 1,
    dtype: Any = F64,
    batched: bool = True,
    parallel: bool = True,
    with_info: bool = False,
    name: str | None = None,
) -> LIRKernel:
    """Build a verified partial-pivoted small-matrix LU solve :class:`LIRKernel`.

    Solves ``A x = b`` on ``k x k`` real or complex blocks using thread-private
    stack scratch (``lu[k, k]``, ``piv[k]``, ``x_loc[k]``), safe inside
    ``#pragma omp parallel for`` with zero heap allocation.

    Parameters
    ----------
    k:
        Matrix block dimension (``k >= 1``).
    n_rhs:
        Number of right-hand sides per block (default ``1`` -> 1D ``b``/``out``
        per block; ``n_rhs > 1`` -> 2D ``(k, n_rhs)`` per block).
    dtype:
        Real or complex scalar type (``F64``, ``F32``, ``C128``, ``C64`` or
        NumPy/string alias).
    batched:
        If ``True`` (default), processes ``n_blocks`` independent systems over
        leading batch axis with optional OpenMP parallelism.
    parallel:
        Mark the outer batch loop ``parallel=True`` when ``batched=True``.
    with_info:
        If ``True``, writes a per-block ``I64`` status ``info`` (``0`` on
        success, 1-based pivot index on exact singularity).
    name:
        Optional C symbol name.
    """
    k_val = _validate_dim(k, "k")
    rhs_val = _validate_dim(n_rhs, "n_rhs")
    dt = _validate_scalar_dtype(dtype)
    kname = name or (
        f"small_lu_solve_k{k_val}_{dt.scalar}"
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

    # Copy A -> lu, init piv[i] = i
    copy_a = LIRFor(
        "i",
        LIRConst(0, I64),
        k_c,
        body=(
            LIRStore("piv", (i_v,), i_v, priv),
            LIRFor(
                "j",
                LIRConst(0, I64),
                k_c,
                body=(
                    LIRStore(
                        "lu", (i_v, j_v), LIRLoad("A", _a_idx(i_v, j_v), dt), priv
                    ),
                ),
            ),
        ),
    )

    factor_stmts = emit_small_lu_factor_stmts(
        lu_buf="lu", piv_buf="piv", info_var="info_loc", k=k_val, dtype=dt
    )
    solve_stmts = emit_small_lu_solve_stmts(
        lu_buf="lu", x_buf="x_loc", k=k_val, dtype=dt
    )

    if rhs_val == 1:
        rhs_solve_block: tuple[LIRStmt, ...] = (
            LIRFor(
                "i",
                LIRConst(0, I64),
                k_c,
                body=(
                    LIRStore(
                        "x_loc",
                        (i_v,),
                        LIRLoad("b", _b_idx(LIRLoad("piv", (i_v,), I64, priv)), dt),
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
                        _b_idx(i_v),
                        LIRLoad("x_loc", (i_v,), dt, priv),
                    ),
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
                                LIRLoad(
                                    "b",
                                    _b_idx(LIRLoad("piv", (i_v,), I64, priv), r_v),
                                    dt,
                                ),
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
        LIRAlloc("lu", dt, shape=(k_c, k_c), address_space=priv),
        LIRAlloc("piv", I64, shape=(k_c,), address_space=priv),
        LIRAlloc("x_loc", dt, shape=(k_c,), address_space=priv),
        LIRAlloc("info_loc", I64, shape=(), address_space=priv, init=LIRConst(0, I64)),
        copy_a,
        *factor_stmts,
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


def small_inv(
    k: int,
    *,
    dtype: Any = F64,
    batched: bool = True,
    parallel: bool = True,
    with_info: bool = False,
    name: str | None = None,
) -> LIRKernel:
    """Build a verified small-matrix inversion :class:`LIRKernel` via pivoted LU.

    Computes ``out[blk] = inv(A[blk])`` for ``k x k`` real or complex blocks
    using thread-private stack scratch (``lu[k, k]``, ``piv[k]``, ``col_buf[k]``),
    safe inside ``#pragma omp parallel for`` with zero heap allocation.
    """
    k_val = _validate_dim(k, "k")
    dt = _validate_scalar_dtype(dtype)
    kname = name or (
        f"small_inv_k{k_val}_{dt.scalar}" + ("" if batched else "_single")
    )

    priv = AddressSpace.PRIVATE
    k_c = LIRConst(k_val, I64)
    nb_v = LIRVar("n_blocks", I64)
    blk_v = LIRVar("blk", I64)
    i_v = LIRVar("i", I64)
    j_v = LIRVar("j", I64)
    c_v = LIRVar("c", I64)

    mat_shape: tuple[LIRExpr, ...] = (nb_v, k_c, k_c) if batched else (k_c, k_c)
    params: list[LIRParam] = [
        LIRParam("A", dt, shape=mat_shape, readonly=True),
        LIRParam("out", dt, shape=mat_shape, readonly=False),
    ]
    if with_info:
        info_shape: tuple[LIRExpr, ...] = (nb_v,) if batched else (LIRConst(1, I64),)
        params.append(LIRParam("info", I64, shape=info_shape, readonly=False))
    if batched:
        params.append(LIRParam("n_blocks", I64))

    def _m_idx(ri: LIRExpr, ci: LIRExpr) -> tuple[LIRExpr, ...]:
        return (blk_v, ri, ci) if batched else (ri, ci)

    copy_a = LIRFor(
        "i",
        LIRConst(0, I64),
        k_c,
        body=(
            LIRStore("piv", (i_v,), i_v, priv),
            LIRFor(
                "j",
                LIRConst(0, I64),
                k_c,
                body=(
                    LIRStore(
                        "lu", (i_v, j_v), LIRLoad("A", _m_idx(i_v, j_v), dt), priv
                    ),
                ),
            ),
        ),
    )

    factor_stmts = emit_small_lu_factor_stmts(
        lu_buf="lu", piv_buf="piv", info_var="info_loc", k=k_val, dtype=dt
    )
    solve_stmts = emit_small_lu_solve_stmts(
        lu_buf="lu", x_buf="col_buf", k=k_val, dtype=dt
    )

    inv_cols = LIRFor(
        "c",
        LIRConst(0, I64),
        k_c,
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                k_c,
                body=(
                    LIRIf(
                        cond=LIRBinary(
                            "==", LIRLoad("piv", (i_v,), I64, priv), c_v, BOOL
                        ),
                        then_body=(LIRStore("col_buf", (i_v,), _one(dt), priv),),
                        else_body=(LIRStore("col_buf", (i_v,), _zero(dt), priv),),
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
                        _m_idx(i_v, c_v),
                        LIRLoad("col_buf", (i_v,), dt, priv),
                    ),
                ),
            ),
        ),
    )

    zero_out = LIRFor(
        "i",
        LIRConst(0, I64),
        k_c,
        body=(
            LIRFor(
                "j",
                LIRConst(0, I64),
                k_c,
                body=(LIRStore("out", _m_idx(i_v, j_v), _zero(dt)),),
            ),
        ),
    )

    block_body: list[LIRStmt] = [
        LIRAlloc("lu", dt, shape=(k_c, k_c), address_space=priv),
        LIRAlloc("piv", I64, shape=(k_c,), address_space=priv),
        LIRAlloc("col_buf", dt, shape=(k_c,), address_space=priv),
        LIRAlloc("info_loc", I64, shape=(), address_space=priv, init=LIRConst(0, I64)),
        copy_a,
        *factor_stmts,
        LIRIf(
            cond=LIRBinary("==", LIRVar("info_loc", I64), LIRConst(0, I64), BOOL),
            then_body=(inv_cols,),
            else_body=(zero_out,),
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
