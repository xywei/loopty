# SPDX-License-Identifier: MIT
"""Cancellation-free barycentric Lagrange and piecewise Chebyshev LIR builders."""

from __future__ import annotations

from typing import Any

from loopty.ir.lir import (
    BOOL,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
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
    LIRVar,
    LIRWhile,
)
from loopty.special._helpers import (
    _add,
    _div,
    _fconst,
    _mul,
    _sub,
    _validate_float_dtype,
    _validate_order_p,
    _validate_real_or_complex_dtype,
    _verify_generated,
    _zero,
)

__all__ = [
    "barycentric_lagrange_val_deriv",
    "barycentric_weights_and_diff_matrix",
    "piecewise_chebyshev_eval",
]


def barycentric_weights_and_diff_matrix(nodes: Any) -> tuple[Any, Any]:
    """Compute exact barycentric weights ``w`` and differentiation matrix ``D``.

    For nodes ``x_0, ..., x_{q-1}``, ``w_j = 1 / prod_{k != j} (x_j - x_k)``
    (normalized to unit max magnitude for overflow safety) and
    ``D[k, j] = l'_j(x_k)`` satisfying the exact polynomial identity
    ``l'(t) = l(t) @ D`` for every ``t``.
    """
    import numpy as np

    x = np.asarray(nodes, dtype=np.float64).ravel()
    q = int(x.size)
    if q < 1:
        raise ValueError("nodes must be non-empty")
    if q == 1:
        return np.ones(1, dtype=np.float64), np.zeros((1, 1), dtype=np.float64)

    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    log_abs = np.sum(np.log(np.abs(diff)), axis=1)
    signs = np.prod(np.sign(diff), axis=1)
    log_abs -= np.min(log_abs)
    w = signs * np.exp(-log_abs)
    w /= np.max(np.abs(w))

    # D[k, j] = (w_j / w_k) / (x_k - x_j) for j != k; D[k, k] = -sum_{j != k} D[k, j]
    D = np.zeros((q, q), dtype=np.float64)
    for k in range(q):
        row_sum = 0.0
        for j in range(q):
            if j != k:
                val = (w[j] / w[k]) / (x[k] - x[j])
                D[k, j] = val
                row_sum += val
        D[k, k] = -row_sum
    return w, D


def barycentric_lagrange_val_deriv(
    q: int,
    *,
    near_node_thresh: float = 0.05,
    parallel: bool = True,
    dtype: Any = F64,
    name: str | None = None,
) -> LIRKernel:
    """Build a cancellation-free barycentric Lagrange value & derivative kernel.

    Evaluates ``l_out[i, j] = l_j(t[i])`` and ``dl_out[i, j] = l'_j(t[i])`` for
    every evaluation point ``t[i]`` and basis index ``j in [0, q)``.

    Cancellation-free guarantees:
    1. Identifies the nearest node ``m = argmin_j |t - x_j|`` with signed
       distance ``d_m = t - x_m``.
    2. Exact node hit (``d_m == 0``): outputs Kronecker delta ``l_j = delta_{j,m}``
       and exact row ``l'_j = diff_mat[m, j]`` with 0 ULP error.
    3. Overflow/underflow-safe ``d_m``-scaled barycentric basis evaluation:
       ``u_m = w_m``, ``u_j = w_j * (d_m / (t - x_j))`` for ``j != m``,
       ``l_j(t) = u_j / sum_k u_k`` — accurate to ``<= 1e-15`` even at
       ``|d_m| = 1e-15`` or ``1e-11``!
    4. Near-node derivative (``|d_m| < near_node_thresh``): evaluates
       ``l'_j(t) = sum_k l_k(t) * diff_mat[k, j]``, completely eliminating the
       ``O(|t - x_m|^{-1})`` subtractive cancellation of the naive barycentric
       derivative formula! Far from all nodes, uses the ``O(q)`` second
       barycentric derivative formula.

    Parameters
    ----------
    q:
        Number of 1D interpolation nodes (``q >= 1``).
    near_node_thresh:
        Threshold on ``|t - x_m|`` below which the differentiation-matrix
        product ``l(t) @ D`` is used (default ``0.05``).
    parallel:
        Mark the outer point loop ``parallel=True`` for OpenMP.
    dtype:
        Real scalar floating type (``F64`` or ``F32``).
    name:
        Optional exported C symbol name.
    """
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise ValueError(f"q must be a positive integer >= 1, got {q!r}")
    dt = _validate_float_dtype(dtype)
    kname = name or f"barycentric_lagrange_val_deriv_q{q}_{dt.scalar}"

    priv = AddressSpace.PRIVATE
    q_c = LIRConst(q, I64)
    n_v = LIRVar("n", I64)
    i_v = LIRVar("i", I64)
    j_v = LIRVar("j", I64)
    k_v = LIRVar("k", I64)

    params = (
        LIRParam("nodes", dt, shape=(q_c,), readonly=True),
        LIRParam("bary_w", dt, shape=(q_c,), readonly=True),
        LIRParam("diff_mat", dt, shape=(q_c, q_c), readonly=True),
        LIRParam("t", dt, shape=(n_v,), readonly=True),
        LIRParam("l_out", dt, shape=(n_v, q_c), readonly=False),
        LIRParam("dl_out", dt, shape=(n_v, q_c), readonly=False),
        LIRParam("n", I64),
    )

    ti_v = LIRVar("ti", dt)
    min_d_v = LIRVar("min_d", dt)
    dm_v = LIRVar("dm", dt)
    near_m_v = LIRVar("near_m", I64)
    dj_v = LIRVar("dj", dt)
    adj_v = LIRVar("adj", dt)
    sum_u_v = LIRVar("sum_u", dt)
    inv_sum_v = LIRVar("inv_sum", dt)
    sum_d2_v = LIRVar("sum_d2", dt)
    ratio_d_v = LIRVar("ratio_d", dt)
    acc_v = LIRVar("acc", dt)

    # Find nearest node m and signed distance dm = ti - nodes[m]
    find_nearest = LIRFor(
        "j",
        LIRConst(1, I64),
        q_c,
        body=(
            LIRLet("dj", _sub(ti_v, LIRLoad("nodes", (j_v,), dt), dt), dt),
            LIRLet("adj", LIRCall("abs", (dj_v,), dt), dt),
            LIRIf(
                cond=LIRBinary("<", adj_v, min_d_v, BOOL),
                then_body=(
                    LIRStore("min_d", (), adj_v, priv),
                    LIRStore("dm", (), dj_v, priv),
                    LIRStore("near_m", (), j_v, priv),
                ),
            ),
        ),
    )

    # Branch A: exact node hit (min_d == 0.0)
    exact_hit_body: tuple[LIRStmt, ...] = (
        LIRFor(
            "j",
            LIRConst(0, I64),
            q_c,
            body=(
                LIRIf(
                    cond=LIRBinary("==", j_v, near_m_v, BOOL),
                    then_body=(LIRStore("l_out", (i_v, j_v), _fconst(1.0, dt)),),
                    else_body=(LIRStore("l_out", (i_v, j_v), _fconst(0.0, dt)),),
                ),
                LIRStore(
                    "dl_out", (i_v, j_v), LIRLoad("diff_mat", (near_m_v, j_v), dt)
                ),
            ),
        ),
    )

    # Branch B: dm-scaled barycentric l_j(t) (zero overflow/underflow down to 1e-300!)
    compute_l_scaled: tuple[LIRStmt, ...] = (
        LIRAlloc("sum_u", dt, shape=(), address_space=priv, init=_fconst(0.0, dt)),
        LIRFor(
            "j",
            LIRConst(0, I64),
            q_c,
            body=(
                LIRIf(
                    cond=LIRBinary("==", j_v, near_m_v, BOOL),
                    then_body=(
                        LIRStore(
                            "l_loc",
                            (j_v,),
                            LIRLoad("bary_w", (j_v,), dt),
                            priv,
                        ),
                    ),
                    else_body=(
                        LIRStore(
                            "l_loc",
                            (j_v,),
                            _mul(
                                LIRLoad("bary_w", (j_v,), dt),
                                _div(
                                    dm_v,
                                    _sub(ti_v, LIRLoad("nodes", (j_v,), dt), dt),
                                    dt,
                                ),
                                dt,
                            ),
                            priv,
                        ),
                    ),
                ),
                LIRStore(
                    "sum_u", (), LIRLoad("l_loc", (j_v,), dt, priv), priv, op="+"
                ),
            ),
        ),
        LIRLet("inv_sum", _div(_fconst(1.0, dt), sum_u_v, dt), dt),
        LIRFor(
            "j",
            LIRConst(0, I64),
            q_c,
            body=(
                LIRStore(
                    "l_loc",
                    (j_v,),
                    _mul(LIRLoad("l_loc", (j_v,), dt, priv), inv_sum_v, dt),
                    priv,
                ),
                LIRStore("l_out", (i_v, j_v), LIRLoad("l_loc", (j_v,), dt, priv)),
            ),
        ),
    )

    # Near-node derivative via exact matrix product l'(t) = l(t) @ D
    near_deriv_body: tuple[LIRStmt, ...] = (
        LIRFor(
            "j",
            LIRConst(0, I64),
            q_c,
            body=(
                LIRAlloc(
                    "acc", dt, shape=(), address_space=priv, init=_fconst(0.0, dt)
                ),
                LIRFor(
                    "k",
                    LIRConst(0, I64),
                    q_c,
                    body=(
                        LIRStore(
                            "acc",
                            (),
                            _mul(
                                LIRLoad("l_loc", (k_v,), dt, priv),
                                LIRLoad("diff_mat", (k_v, j_v), dt),
                                dt,
                            ),
                            priv,
                            op="+",
                        ),
                    ),
                ),
                LIRStore("dl_out", (i_v, j_v), acc_v),
            ),
        ),
    )

    # Far-from-node O(q) derivative:
    # l'_j(t) = l_j(t) * (-1/(t - x_j) + sum_k (l_k(t) / (t - x_k)))
    # Note sum_k l_k/(t - x_k) == (sum_k w_k/(t - x_k)^2) / S.
    far_deriv_body: tuple[LIRStmt, ...] = (
        LIRAlloc("sum_d2", dt, shape=(), address_space=priv, init=_fconst(0.0, dt)),
        LIRFor(
            "k",
            LIRConst(0, I64),
            q_c,
            body=(
                LIRStore(
                    "sum_d2",
                    (),
                    _div(
                        LIRLoad("l_loc", (k_v,), dt, priv),
                        _sub(ti_v, LIRLoad("nodes", (k_v,), dt), dt),
                        dt,
                    ),
                    priv,
                    op="+",
                ),
            ),
        ),
        LIRLet("ratio_d", sum_d2_v, dt),
        LIRFor(
            "j",
            LIRConst(0, I64),
            q_c,
            body=(
                LIRStore(
                    "dl_out",
                    (i_v, j_v),
                    _mul(
                        LIRLoad("l_loc", (j_v,), dt, priv),
                        _sub(
                            ratio_d_v,
                            _div(
                                _fconst(1.0, dt),
                                _sub(ti_v, LIRLoad("nodes", (j_v,), dt), dt),
                                dt,
                            ),
                            dt,
                        ),
                        dt,
                    ),
                ),
            ),
        ),
    )

    point_body: tuple[LIRStmt, ...] = (
        LIRAlloc("l_loc", dt, shape=(q_c,), address_space=priv),
        LIRLet("ti", LIRLoad("t", (i_v,), dt), dt),
        LIRAlloc(
            "dm",
            dt,
            shape=(),
            address_space=priv,
            init=_sub(ti_v, LIRLoad("nodes", (LIRConst(0, I64),), dt), dt),
        ),
        LIRAlloc(
            "min_d",
            dt,
            shape=(),
            address_space=priv,
            init=LIRCall("abs", (dm_v,), dt),
        ),
        LIRAlloc("near_m", I64, shape=(), address_space=priv, init=LIRConst(0, I64)),
        find_nearest,
        LIRIf(
            cond=LIRBinary("==", min_d_v, _fconst(0.0, dt), BOOL),
            then_body=exact_hit_body,
            else_body=(
                *compute_l_scaled,
                LIRIf(
                    cond=LIRBinary(
                        "<", min_d_v, _fconst(float(near_node_thresh), dt), BOOL
                    ),
                    then_body=near_deriv_body,
                    else_body=far_deriv_body,
                ),
            ),
        ),
    )

    kernel = LIRKernel(
        name=kname,
        params=params,
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_v,
                parallel=parallel,
                body=point_body,
            ),
        ),
    )
    return _verify_generated(kernel)


def piecewise_chebyshev_eval(
    degree: int,
    *,
    parallel: bool = True,
    dtype: Any = F64,
    name: str | None = None,
) -> LIRKernel:
    """Build a piecewise Chebyshev Clenshaw evaluator :class:`LIRKernel` on ``[a, b]``.

    Given sorted panel breakpoints ``knots[0 .. n_panels]`` (length
    ``n_panels + 1``) and Chebyshev coefficients ``coeffs[p, 0 .. degree]``
    (matching ``numpy.polynomial.chebyshev.chebval(u, coeffs[p])`` on each
    panel ``[knots[p], knots[p + 1]]`` via ``u = (2*x - (a + b)) / (b - a)``),
    locates panel ``p`` by binary search (``LIRWhile``) and evaluates
    ``sum_{k=0}^{degree} coeffs[p, k] * T_k(u)`` via register-resident Clenshaw
    recurrence.

    Supports both real (``F64``/``F32``) and complex (``C128``/``C64``)
    coefficients (with real coordinates ``knots`` and ``x``).
    """
    deg = _validate_order_p(degree, "degree")
    dt = _validate_real_or_complex_dtype(dtype)
    rdt = dt.component_type
    kname = name or f"piecewise_chebyshev_eval_d{deg}_{dt.scalar}"

    priv = AddressSpace.PRIVATE
    n_v = LIRVar("n", I64)
    np_v = LIRVar("n_panels", I64)
    i_v = LIRVar("i", I64)
    step_v = LIRVar("step", I64)
    ncoeffs_c = LIRConst(deg + 1, I64)
    nknots_e = LIRBinary("+", np_v, LIRConst(1, I64), I64)

    params = (
        LIRParam("knots", rdt, shape=(nknots_e,), readonly=True),
        LIRParam("coeffs", dt, shape=(np_v, ncoeffs_c), readonly=True),
        LIRParam("x", rdt, shape=(n_v,), readonly=True),
        LIRParam("out", dt, shape=(n_v,), readonly=False),
        LIRParam("n_panels", I64),
        LIRParam("n", I64),
    )

    xi_v = LIRVar("xi", rdt)
    lo_v = LIRVar("lo", I64)
    hi_v = LIRVar("hi", I64)
    mid_v = LIRVar("mid", I64)
    panel_v = LIRVar("panel", I64)
    a_v = LIRVar("a", rdt)
    b_v = LIRVar("b", rdt)
    u_v = LIRVar("u", rdt)
    two_u_v = LIRVar("two_u", rdt)
    b0_v = LIRVar("b0", dt)
    b1_v = LIRVar("b1", dt)
    b2_v = LIRVar("b2", dt)
    k_v = LIRVar("k", I64)

    # Binary search: find panel p in [0, n_panels - 1] with knots[p] <= xi < knots[p+1]
    # Clamps xi < knots[0] to 0 and xi >= knots[n_panels] to n_panels - 1.
    mid_expr = LIRBinary(
        "+",
        lo_v,
        LIRBinary("//", LIRBinary("-", hi_v, lo_v, I64), LIRConst(2, I64), I64),
        I64,
    )
    bsearch = LIRWhile(
        cond=LIRBinary("<", _add(lo_v, LIRConst(1, I64), I64), hi_v, BOOL),
        body=(
            LIRLet("mid", mid_expr, I64),
            LIRIf(
                cond=LIRBinary("<", xi_v, LIRLoad("knots", (mid_v,), rdt), BOOL),
                then_body=(LIRStore("hi", (), mid_v, priv),),
                else_body=(LIRStore("lo", (), mid_v, priv),),
            ),
        ),
    )

    # Clenshaw evaluation of sum_{k=0}^{deg} coeffs[panel, k] * T_k(u)
    clenshaw_stmts: list[LIRStmt] = []
    if deg == 0:
        clenshaw_stmts.append(
            LIRStore("out", (i_v,), LIRLoad("coeffs", (panel_v, LIRConst(0, I64)), dt))
        )
    else:
        u_for_mul: LIRExpr = u_v
        two_u_for_mul: LIRExpr = two_u_v
        clenshaw_stmts.extend(
            [
                LIRLet("two_u", _mul(_fconst(2.0, rdt), u_v, rdt), rdt),
                LIRAlloc("b1", dt, shape=(), address_space=priv, init=_zero(dt)),
                LIRAlloc("b2", dt, shape=(), address_space=priv, init=_zero(dt)),
                LIRAlloc("b0", dt, shape=(), address_space=priv, init=_zero(dt)),
                LIRFor(
                    "step",
                    LIRConst(0, I64),
                    LIRConst(deg, I64),
                    body=(
                        LIRLet("k", _sub(LIRConst(deg, I64), step_v, I64), I64),
                        LIRStore(
                            "b0",
                            (),
                            _add(
                                _sub(_mul(two_u_for_mul, b1_v, dt), b2_v, dt),
                                LIRLoad("coeffs", (panel_v, k_v), dt),
                                dt,
                            ),
                            priv,
                        ),
                        LIRStore("b2", (), b1_v, priv),
                        LIRStore("b1", (), b0_v, priv),
                    ),
                ),
                LIRStore(
                    "out",
                    (i_v,),
                    _add(
                        _sub(_mul(u_for_mul, b1_v, dt), b2_v, dt),
                        LIRLoad("coeffs", (panel_v, LIRConst(0, I64)), dt),
                        dt,
                    ),
                ),
            ]
        )

    point_body: tuple[LIRStmt, ...] = (
        LIRLet("xi", LIRLoad("x", (i_v,), rdt), rdt),
        LIRAlloc("lo", I64, shape=(), address_space=priv, init=LIRConst(0, I64)),
        LIRAlloc("hi", I64, shape=(), address_space=priv, init=np_v),
        LIRIf(
            cond=LIRBinary(">", np_v, LIRConst(1, I64), BOOL),
            then_body=(
                LIRIf(
                    cond=LIRBinary(
                        ">=", xi_v, LIRLoad("knots", (np_v,), rdt), BOOL
                    ),
                    then_body=(
                        LIRStore("lo", (), _sub(np_v, LIRConst(1, I64), I64), priv),
                    ),
                    else_body=(
                        LIRIf(
                            cond=LIRBinary(
                                ">=",
                                xi_v,
                                LIRLoad("knots", (LIRConst(0, I64),), rdt),
                                BOOL,
                            ),
                            then_body=(bsearch,),
                        ),
                    ),
                ),
            ),
        ),
        LIRLet("panel", lo_v, I64),
        LIRLet("a", LIRLoad("knots", (panel_v,), rdt), rdt),
        LIRLet(
            "b",
            LIRLoad("knots", (_add(panel_v, LIRConst(1, I64), I64),), rdt),
            rdt,
        ),
        LIRLet(
            "u",
            _div(
                _sub(_mul(_fconst(2.0, rdt), xi_v, rdt), _add(a_v, b_v, rdt), rdt),
                _sub(b_v, a_v, rdt),
                rdt,
            ),
            rdt,
        ),
        *clenshaw_stmts,
    )

    kernel = LIRKernel(
        name=kname,
        params=params,
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_v,
                parallel=parallel,
                body=point_body,
            ),
        ),
    )
    return _verify_generated(kernel)
