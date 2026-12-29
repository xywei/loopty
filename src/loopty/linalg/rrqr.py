# SPDX-License-Identifier: MIT
"""Thread-private Column-Pivoted Householder QR & Strong-RRQR ID in LIR.

Computes a rank-revealing Interpolative Decomposition (ID) for small ``m x n``
real or complex blocks::

    A[:, :] ≈ A[:, piv[:r]] @ interp[:r, :]

using thread-private stack scratch (``r_mat``, ``piv``, ``v_vec``, ``t_mat``),
exact column-norm pivoting, phase-aligned Householder reflectors, optional
Gu-Eisenstat bounded-entry Strong-RRQR swap refinement (``|T_{ij}| <= f``),
and ``LIRIf`` / ``LIRBreak`` early rank truncation. Zero ``malloc``, zero raw C
strings, verified by :func:`~loopty.ir.lir.verify_lir`, safe inside
``#pragma omp parallel for``.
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
    LIRWhile,
)
from loopty.linalg._helpers import (
    _abs_expr,
    _add,
    _conj_expr,
    _div,
    _from_real,
    _mul,
    _neg,
    _norm2_expr,
    _one,
    _real_const,
    _sub,
    _validate_dim,
    _validate_scalar_dtype,
    _verify_generated,
    _zero,
)

__all__ = ["small_rrqr_id"]


def _emit_householder_step(
    *,
    r_buf: str,
    v_buf: str,
    col_var: LIRExpr,
    m_c: LIRConst,
    n_c: LIRConst,
    dt: LIRType,
    prefix: str,
) -> tuple[LIRStmt, ...]:
    """Apply one Householder reflection zeroing ``r_buf[col+1:m, col]``."""
    priv = AddressSpace.PRIVATE
    cdt = dt.component_type
    i_v = LIRVar(f"{prefix}_i", I64)
    j_v = LIRVar(f"{prefix}_j", I64)
    col_p1 = _add(col_var, LIRConst(1, I64), I64)

    n2_name = f"{prefix}_n2"
    nx_name = f"{prefix}_nx"
    x0_name = f"{prefix}_x0"
    alpha_name = f"{prefix}_alpha"
    vn2_name = f"{prefix}_vn2"
    beta_name = f"{prefix}_beta"
    dot_name = f"{prefix}_dot"
    scale_name = f"{prefix}_scale"

    n2_v = LIRVar(n2_name, cdt)
    nx_v = LIRVar(nx_name, cdt)
    x0_v = LIRVar(x0_name, dt)
    alpha_v = LIRVar(alpha_name, dt)
    vn2_v = LIRVar(vn2_name, cdt)
    beta_v = LIRVar(beta_name, cdt)
    dot_v = LIRVar(dot_name, dt)
    scale_v = LIRVar(scale_name, dt)

    if dt.is_complex:
        ax0_name = f"{prefix}_ax0"
        ax0_v = LIRVar(ax0_name, cdt)
        choose_alpha: LIRStmt = LIRIf(
            cond=LIRBinary(">", ax0_v, _real_const(0.0, dt), BOOL),
            then_body=(
                LIRStore(
                    alpha_name,
                    (),
                    _neg(
                        _mul(
                            _div(x0_v, _from_real(ax0_v, dt), dt),
                            _from_real(nx_v, dt),
                            dt,
                        )
                    ),
                    priv,
                ),
            ),
            else_body=(
                LIRStore(alpha_name, (), _neg(_from_real(nx_v, dt)), priv),
            ),
        )
        alpha_setup: tuple[LIRStmt, ...] = (
            LIRLet(ax0_name, _abs_expr(x0_v), cdt),
            LIRAlloc(alpha_name, dt, shape=(), address_space=priv, init=_zero(dt)),
            choose_alpha,
        )
    else:
        alpha_setup = (
            LIRAlloc(alpha_name, dt, shape=(), address_space=priv, init=_zero(dt)),
            LIRIf(
                cond=LIRBinary(">=", x0_v, _real_const(0.0, dt), BOOL),
                then_body=(LIRStore(alpha_name, (), _neg(nx_v), priv),),
                else_body=(LIRStore(alpha_name, (), nx_v, priv),),
            ),
        )

    apply_body: tuple[LIRStmt, ...] = (
        LIRLet(beta_name, _div(_real_const(2.0, dt), vn2_v, cdt), cdt),
        LIRFor(
            f"{prefix}_j",
            col_p1,
            n_c,
            body=(
                LIRAlloc(dot_name, dt, shape=(), address_space=priv, init=_zero(dt)),
                LIRFor(
                    f"{prefix}_i",
                    col_var,
                    m_c,
                    body=(
                        LIRStore(
                            dot_name,
                            (),
                            _mul(
                                _conj_expr(LIRLoad(v_buf, (i_v,), dt, priv)),
                                LIRLoad(r_buf, (i_v, j_v), dt, priv),
                                dt,
                            ),
                            priv,
                            op="+",
                        ),
                    ),
                ),
                LIRLet(scale_name, _mul(_from_real(beta_v, dt), dot_v, dt), dt),
                LIRFor(
                    f"{prefix}_i",
                    col_var,
                    m_c,
                    body=(
                        LIRStore(
                            r_buf,
                            (i_v, j_v),
                            _mul(scale_v, LIRLoad(v_buf, (i_v,), dt, priv), dt),
                            priv,
                            op="-",
                        ),
                    ),
                ),
            ),
        ),
    )

    return (
        LIRAlloc(
            n2_name, cdt, shape=(), address_space=priv, init=_real_const(0.0, dt)
        ),
        LIRFor(
            f"{prefix}_i",
            col_var,
            m_c,
            body=(
                LIRStore(
                    n2_name,
                    (),
                    _norm2_expr(LIRLoad(r_buf, (i_v, col_var), dt, priv)),
                    priv,
                    op="+",
                ),
            ),
        ),
        LIRLet(nx_name, LIRCall("sqrt", (n2_v,), cdt), cdt),
        LIRIf(
            cond=LIRBinary(">", nx_v, _real_const(0.0, dt), BOOL),
            then_body=(
                LIRLet(x0_name, LIRLoad(r_buf, (col_var, col_var), dt, priv), dt),
                *alpha_setup,
                LIRStore(v_buf, (col_var,), _sub(x0_v, alpha_v, dt), priv),
                LIRAlloc(
                    vn2_name,
                    cdt,
                    shape=(),
                    address_space=priv,
                    init=_norm2_expr(LIRLoad(v_buf, (col_var,), dt, priv)),
                ),
                LIRFor(
                    f"{prefix}_i",
                    col_p1,
                    m_c,
                    body=(
                        LIRStore(
                            v_buf,
                            (i_v,),
                            LIRLoad(r_buf, (i_v, col_var), dt, priv),
                            priv,
                        ),
                        LIRStore(
                            vn2_name,
                            (),
                            _norm2_expr(LIRLoad(v_buf, (i_v,), dt, priv)),
                            priv,
                            op="+",
                        ),
                    ),
                ),
                LIRIf(
                    cond=LIRBinary(">", vn2_v, _real_const(0.0, dt), BOOL),
                    then_body=apply_body,
                ),
                LIRStore(r_buf, (col_var, col_var), alpha_v, priv),
                LIRFor(
                    f"{prefix}_i",
                    col_p1,
                    m_c,
                    body=(LIRStore(r_buf, (i_v, col_var), _zero(dt), priv),),
                ),
            ),
        ),
    )


def _emit_triangular_t_solve(
    *,
    r_buf: str,
    t_buf: str,
    rank_v: LIRVar,
    n_c: LIRConst,
    dt: LIRType,
    prefix: str,
) -> tuple[LIRStmt, ...]:
    """Solve upper-triangular ``R_{11} T = R_{12}`` into ``t_buf[0:rank, rank:n]``."""
    priv = AddressSpace.PRIVATE
    q_v = LIRVar(f"{prefix}_q", I64)
    step_v = LIRVar(f"{prefix}_step", I64)
    i_name = f"{prefix}_i"
    i_v = LIRVar(i_name, I64)
    j_v = LIRVar(f"{prefix}_j", I64)
    acc_name = f"{prefix}_acc"
    acc_v = LIRVar(acc_name, dt)

    return (
        LIRFor(
            f"{prefix}_q",
            rank_v,
            n_c,
            body=(
                LIRFor(
                    f"{prefix}_step",
                    LIRConst(0, I64),
                    rank_v,
                    body=(
                        LIRLet(
                            i_name,
                            _sub(_sub(rank_v, LIRConst(1, I64), I64), step_v, I64),
                            I64,
                        ),
                        LIRAlloc(
                            acc_name,
                            dt,
                            shape=(),
                            address_space=priv,
                            init=LIRLoad(r_buf, (i_v, q_v), dt, priv),
                        ),
                        LIRFor(
                            f"{prefix}_j",
                            _add(i_v, LIRConst(1, I64), I64),
                            rank_v,
                            body=(
                                LIRStore(
                                    acc_name,
                                    (),
                                    _mul(
                                        LIRLoad(r_buf, (i_v, j_v), dt, priv),
                                        LIRLoad(t_buf, (j_v, q_v), dt, priv),
                                        dt,
                                    ),
                                    priv,
                                    op="-",
                                ),
                            ),
                        ),
                        LIRStore(
                            t_buf,
                            (i_v, q_v),
                            _div(acc_v, LIRLoad(r_buf, (i_v, i_v), dt, priv), dt),
                            priv,
                        ),
                    ),
                ),
            ),
        ),
    )


def small_rrqr_id(
    m: int,
    n: int,
    *,
    max_rank: int | None = None,
    dtype: Any = F64,
    batched: bool = True,
    parallel: bool = True,
    strong_f_bound: float | None = 2.0,
    name: str | None = None,
) -> LIRKernel:
    """Build a verified Column-Pivoted Householder / Strong-RRQR ID :class:`LIRKernel`.

    For each ``m x n`` matrix block ``A[blk]`` and relative tolerance ``tol``,
    computes:

    - ``rank_out[blk]``: numerical rank ``r <= max_rank``;
    - ``piv_out[blk, 0:n]``: column permutation with skeletons ``piv[:r]``;
    - ``interp_out[blk, 0:max_rank, 0:n]``: interpolation matrix satisfying
      ``A[blk] ≈ A[blk][:, piv[:r]] @ interp_out[blk, :r, :]`` to ``O(tol)``.

    When ``strong_f_bound`` is set (default ``2.0``, must be ``> 1.0``), runs
    bounded Gu-Eisenstat Strong-RRQR column-swap refinement whenever
    ``max(|T_{ij}|) > strong_f_bound`` so interpolation weights stay bounded.
    """
    m_val = _validate_dim(m, "m")
    n_val = _validate_dim(n, "n")
    k_lim = (
        min(m_val, n_val)
        if max_rank is None
        else _validate_dim(max_rank, "max_rank")
    )
    k_lim = min(k_lim, m_val, n_val)
    dt = _validate_scalar_dtype(dtype)
    cdt = dt.component_type
    if strong_f_bound is not None and strong_f_bound <= 1.0:
        raise ValueError(
            f"strong_f_bound must be > 1.0 or None, got {strong_f_bound!r}"
        )
    kname = name or (
        f"small_rrqr_id_{m_val}x{n_val}_r{k_lim}_{dt.scalar}"
        + ("" if batched else "_single")
    )

    priv = AddressSpace.PRIVATE
    m_c = LIRConst(m_val, I64)
    n_c = LIRConst(n_val, I64)
    kl_c = LIRConst(k_lim, I64)
    nb_v = LIRVar("n_blocks", I64)
    blk_v = LIRVar("blk", I64)
    tol_v = LIRVar("tol", cdt)
    i_v = LIRVar("i", I64)
    j_v = LIRVar("j", I64)
    k_v = LIRVar("k", I64)

    a_shape: tuple[LIRExpr, ...] = (nb_v, m_c, n_c) if batched else (m_c, n_c)
    rank_shape: tuple[LIRExpr, ...] = (nb_v,) if batched else (LIRConst(1, I64),)
    piv_shape: tuple[LIRExpr, ...] = (nb_v, n_c) if batched else (n_c,)
    interp_shape: tuple[LIRExpr, ...] = (nb_v, kl_c, n_c) if batched else (kl_c, n_c)

    params: list[LIRParam] = [
        LIRParam("A", dt, shape=a_shape, readonly=True),
        LIRParam("tol", cdt),
        LIRParam("rank_out", I64, shape=rank_shape, readonly=False),
        LIRParam("piv_out", I64, shape=piv_shape, readonly=False),
        LIRParam("interp_out", dt, shape=interp_shape, readonly=False),
    ]
    if batched:
        params.append(LIRParam("n_blocks", I64))

    def _a_idx(ri: LIRExpr, ci: LIRExpr) -> tuple[LIRExpr, ...]:
        return (blk_v, ri, ci) if batched else (ri, ci)

    def _p_idx(ci: LIRExpr) -> tuple[LIRExpr, ...]:
        return (blk_v, ci) if batched else (ci,)

    def _interp_idx(ri: LIRExpr, ci: LIRExpr) -> tuple[LIRExpr, ...]:
        return (blk_v, ri, ci) if batched else (ri, ci)

    # 1. Initialize r_mat <- A, piv[j] = j
    init_block = (
        LIRFor(
            "j",
            LIRConst(0, I64),
            n_c,
            body=(
                LIRStore("piv", (j_v,), j_v, priv),
                LIRFor(
                    "i",
                    LIRConst(0, I64),
                    m_c,
                    body=(
                        LIRStore(
                            "r_mat",
                            (i_v, j_v),
                            LIRLoad("A", _a_idx(i_v, j_v), dt),
                            priv,
                        ),
                    ),
                ),
            ),
        ),
    )

    # 2. Column-pivoted Householder QR loop
    p_col_v = LIRVar("p_col", I64)
    max_n2_v = LIRVar("max_n2", cdt)
    cn2_v = LIRVar("cn2", cdt)
    max_norm_v = LIRVar("max_norm", cdt)
    ref_norm_v = LIRVar("ref_norm", cdt)
    rank_loc_v = LIRVar("rank_loc", I64)

    col_norm_search = LIRFor(
        "j",
        k_v,
        n_c,
        body=(
            LIRAlloc(
                "cn2", cdt, shape=(), address_space=priv, init=_real_const(0.0, dt)
            ),
            LIRFor(
                "i",
                k_v,
                m_c,
                body=(
                    LIRStore(
                        "cn2",
                        (),
                        _norm2_expr(LIRLoad("r_mat", (i_v, j_v), dt, priv)),
                        priv,
                        op="+",
                    ),
                ),
            ),
            LIRIf(
                cond=LIRBinary(">", cn2_v, max_n2_v, BOOL),
                then_body=(
                    LIRStore("max_n2", (), cn2_v, priv),
                    LIRStore("p_col", (), j_v, priv),
                ),
            ),
        ),
    )

    col_swap = LIRIf(
        cond=LIRBinary("!=", p_col_v, k_v, BOOL),
        then_body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                m_c,
                body=(
                    LIRLet("sw_v", LIRLoad("r_mat", (i_v, k_v), dt, priv), dt),
                    LIRStore(
                        "r_mat",
                        (i_v, k_v),
                        LIRLoad("r_mat", (i_v, p_col_v), dt, priv),
                        priv,
                    ),
                    LIRStore("r_mat", (i_v, p_col_v), LIRVar("sw_v", dt), priv),
                ),
            ),
            LIRLet("sw_p", LIRLoad("piv", (k_v,), I64, priv), I64),
            LIRStore("piv", (k_v,), LIRLoad("piv", (p_col_v,), I64, priv), priv),
            LIRStore("piv", (p_col_v,), LIRVar("sw_p", I64), priv),
        ),
    )

    hh_step = _emit_householder_step(
        r_buf="r_mat",
        v_buf="v_vec",
        col_var=k_v,
        m_c=m_c,
        n_c=n_c,
        dt=dt,
        prefix="hh",
    )

    cpqr_loop = LIRFor(
        "k",
        LIRConst(0, I64),
        kl_c,
        body=(
            LIRAlloc("p_col", I64, shape=(), address_space=priv, init=k_v),
            LIRAlloc(
                "max_n2", cdt, shape=(), address_space=priv, init=_real_const(-1.0, dt)
            ),
            col_norm_search,
            LIRLet("max_norm", LIRCall("sqrt", (max_n2_v,), cdt), cdt),
            LIRIf(
                cond=LIRBinary("==", k_v, LIRConst(0, I64), BOOL),
                then_body=(LIRStore("ref_norm", (), max_norm_v, priv),),
            ),
            LIRIf(
                cond=LIRBinary(
                    "||",
                    LIRBinary("==", max_norm_v, _real_const(0.0, dt), BOOL),
                    LIRBinary(
                        "&&",
                        LIRBinary(">", ref_norm_v, _real_const(0.0, dt), BOOL),
                        LIRBinary("<=", max_norm_v, _mul(tol_v, ref_norm_v, cdt), BOOL),
                        BOOL,
                    ),
                    BOOL,
                ),
                then_body=(LIRBreak(),),
            ),
            col_swap,
            *hh_step,
            LIRStore("rank_loc", (), LIRConst(1, I64), priv, op="+"),
        ),
    )

    # 3. Solve R_{11} T = R_{12}
    t_solve_1 = _emit_triangular_t_solve(
        r_buf="r_mat",
        t_buf="t_mat",
        rank_v=rank_loc_v,
        n_c=n_c,
        dt=dt,
        prefix="ts1",
    )

    # 4. Optional Strong-RRQR bounded-entry swap refinement (|T_{ij}| <= f_bound)
    refine_stmts: tuple[LIRStmt, ...] = ()
    if strong_f_bound is not None:
        max_t_v = LIRVar("max_t", cdt)
        best_i_v = LIRVar("best_i", I64)
        best_q_v = LIRVar("best_q", I64)
        val_t_v = LIRVar("val_t", cdt)
        rk_v = LIRVar("rk", I64)
        hh_re = _emit_householder_step(
            r_buf="r_mat",
            v_buf="v_vec",
            col_var=rk_v,
            m_c=m_c,
            n_c=n_c,
            dt=dt,
            prefix="hhr",
        )
        t_solve_2 = _emit_triangular_t_solve(
            r_buf="r_mat",
            t_buf="t_mat",
            rank_v=rank_loc_v,
            n_c=n_c,
            dt=dt,
            prefix="ts2",
        )
        refine_stmts = (
            LIRIf(
                cond=LIRBinary(
                    "&&",
                    LIRBinary(">", rank_loc_v, LIRConst(0, I64), BOOL),
                    LIRBinary("<", rank_loc_v, n_c, BOOL),
                    BOOL,
                ),
                then_body=(
                    LIRWhile(
                        cond=LIRConst(True, BOOL),
                        max_iters=LIRConst(max(4, 2 * k_lim), I64),
                        body=(
                            LIRAlloc(
                                "max_t",
                                cdt,
                                shape=(),
                                address_space=priv,
                                init=_real_const(0.0, dt),
                            ),
                            LIRAlloc(
                                "best_i",
                                I64,
                                shape=(),
                                address_space=priv,
                                init=LIRConst(0, I64),
                            ),
                            LIRAlloc(
                                "best_q",
                                I64,
                                shape=(),
                                address_space=priv,
                                init=rank_loc_v,
                            ),
                            LIRFor(
                                "i",
                                LIRConst(0, I64),
                                rank_loc_v,
                                body=(
                                    LIRFor(
                                        "j",
                                        rank_loc_v,
                                        n_c,
                                        body=(
                                            LIRLet(
                                                "val_t",
                                                _abs_expr(
                                                    LIRLoad(
                                                        "t_mat", (i_v, j_v), dt, priv
                                                    )
                                                ),
                                                cdt,
                                            ),
                                            LIRIf(
                                                cond=LIRBinary(
                                                    ">", val_t_v, max_t_v, BOOL
                                                ),
                                                then_body=(
                                                    LIRStore(
                                                        "max_t", (), val_t_v, priv
                                                    ),
                                                    LIRStore("best_i", (), i_v, priv),
                                                    LIRStore("best_q", (), j_v, priv),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                            LIRIf(
                                cond=LIRBinary(
                                    "<=",
                                    max_t_v,
                                    _real_const(float(strong_f_bound), dt),
                                    BOOL,
                                ),
                                then_body=(LIRBreak(),),
                            ),
                            # Swap best_i and best_q in piv, rebuild permuted A, re-QR
                            LIRLet(
                                "sp_tmp", LIRLoad("piv", (best_i_v,), I64, priv), I64
                            ),
                            LIRStore(
                                "piv",
                                (best_i_v,),
                                LIRLoad("piv", (best_q_v,), I64, priv),
                                priv,
                            ),
                            LIRStore(
                                "piv", (best_q_v,), LIRVar("sp_tmp", I64), priv
                            ),
                            LIRFor(
                                "j",
                                LIRConst(0, I64),
                                n_c,
                                body=(
                                    LIRLet(
                                        "src_c",
                                        LIRLoad("piv", (j_v,), I64, priv),
                                        I64,
                                    ),
                                    LIRFor(
                                        "i",
                                        LIRConst(0, I64),
                                        m_c,
                                        body=(
                                            LIRStore(
                                                "r_mat",
                                                (i_v, j_v),
                                                LIRLoad(
                                                    "A",
                                                    _a_idx(i_v, LIRVar("src_c", I64)),
                                                    dt,
                                                ),
                                                priv,
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                            LIRFor(
                                "rk",
                                LIRConst(0, I64),
                                rank_loc_v,
                                body=hh_re,
                            ),
                            *t_solve_2,
                        ),
                    ),
                ),
            ),
        )

    # 5. Scatter outputs: rank_out, piv_out, interp_out
    rank_idx = (blk_v,) if batched else (LIRConst(0, I64),)
    write_outputs: tuple[LIRStmt, ...] = (
        LIRStore("rank_out", rank_idx, rank_loc_v),
        LIRFor(
            "j",
            LIRConst(0, I64),
            n_c,
            body=(
                LIRStore("piv_out", _p_idx(j_v), LIRLoad("piv", (j_v,), I64, priv)),
            ),
        ),
        LIRFor(
            "i",
            LIRConst(0, I64),
            kl_c,
            body=(
                LIRFor(
                    "j",
                    LIRConst(0, I64),
                    n_c,
                    body=(LIRStore("interp_out", _interp_idx(i_v, j_v), _zero(dt)),),
                ),
            ),
        ),
        LIRFor(
            "i",
            LIRConst(0, I64),
            rank_loc_v,
            body=(
                LIRStore(
                    "interp_out",
                    _interp_idx(i_v, LIRLoad("piv", (i_v,), I64, priv)),
                    _one(dt),
                ),
                LIRFor(
                    "j",
                    rank_loc_v,
                    n_c,
                    body=(
                        LIRStore(
                            "interp_out",
                            _interp_idx(i_v, LIRLoad("piv", (j_v,), I64, priv)),
                            LIRLoad("t_mat", (i_v, j_v), dt, priv),
                        ),
                    ),
                ),
            ),
        ),
    )

    block_body: tuple[LIRStmt, ...] = (
        LIRAlloc("r_mat", dt, shape=(m_c, n_c), address_space=priv),
        LIRAlloc("piv", I64, shape=(n_c,), address_space=priv),
        LIRAlloc("v_vec", dt, shape=(m_c,), address_space=priv, init=_zero(dt)),
        LIRAlloc("t_mat", dt, shape=(kl_c, n_c), address_space=priv, init=_zero(dt)),
        LIRAlloc("rank_loc", I64, shape=(), address_space=priv, init=LIRConst(0, I64)),
        LIRAlloc(
            "ref_norm", cdt, shape=(), address_space=priv, init=_real_const(0.0, dt)
        ),
        *init_block,
        cpqr_loop,
        LIRIf(
            cond=LIRBinary(
                "&&",
                LIRBinary(">", rank_loc_v, LIRConst(0, I64), BOOL),
                LIRBinary("<", rank_loc_v, n_c, BOOL),
                BOOL,
            ),
            then_body=t_solve_1,
        ),
        *refine_stmts,
        *write_outputs,
    )

    top_body: tuple[LIRStmt, ...] = (
        (
            LIRFor(
                "blk",
                LIRConst(0, I64),
                nb_v,
                parallel=parallel,
                body=block_body,
            ),
        )
        if batched
        else block_body
    )
    return _verify_generated(
        LIRKernel(name=kname, params=tuple(params), body=top_body)
    )
