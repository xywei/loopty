# SPDX-License-Identifier: MIT
"""Downward Miller spherical Bessel j_n(x), y_n(x), i_n(x), k_n(x) in LIR."""

from __future__ import annotations

import math
from typing import Any, Literal

from loopty.ir.lir import (
    BOOL,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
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
from loopty.special._helpers import (
    _add,
    _div,
    _fconst,
    _mul,
    _sub,
    _validate_float_dtype,
    _validate_order_p,
    _verify_generated,
)

__all__ = ["miller_sph_bessel"]


def _emit_miller_jn_stmts(
    *,
    p: int,
    extra_terms: int,
    dt: LIRType,
    i_var: LIRVar,
    xi: LIRVar,
    out_buf: str,
) -> tuple[LIRStmt, ...]:
    """Emit downward Miller recurrence for ``j_0(x) .. j_p(x)`` with rescaling."""
    priv = AddressSpace.PRIVATE
    p_c = LIRConst(p, I64)
    p1_c = LIRConst(p + 1, I64)

    inv_x = LIRVar("j_inv_x", dt)
    x2 = LIRVar("j_x2", dt)
    j0_v = LIRVar("j0_ex", dt)
    j1_v = LIRVar("j1_ex", dt)
    m_start_v = LIRVar("m_start", I64)
    n_guard_v = LIRVar("n_guard", I64)
    step_v = LIRVar("j_step", I64)
    m_v = LIRVar("j_m", I64)
    r_v = LIRVar("j_r", I64)
    fn_v = LIRVar("f_next", dt)
    fc_v = LIRVar("f_curr", dt)
    fp_v = LIRVar("f_prev", dt)
    scale_v = LIRVar("j_scale", dt)

    zero_branch: tuple[LIRStmt, ...] = (
        LIRStore(out_buf, (i_var, LIRConst(0, I64)), _fconst(1.0, dt)),
        LIRFor(
            "j_m",
            LIRConst(1, I64),
            p1_c,
            body=(LIRStore(out_buf, (i_var, m_v), _fconst(0.0, dt)),),
        ),
    )

    # Exact j_0(x) and j_1(x) with small-x Taylor series (x < 1e-2)
    taylor_j0 = _add(
        _fconst(1.0, dt),
        _mul(
            x2,
            _add(
                _fconst(-1.0 / 6.0, dt),
                _mul(
                    x2,
                    _add(
                        _fconst(1.0 / 120.0, dt),
                        _mul(x2, _fconst(-1.0 / 5040.0, dt), dt),
                        dt,
                    ),
                    dt,
                ),
                dt,
            ),
            dt,
        ),
        dt,
    )
    taylor_j1 = _mul(
        xi,
        _add(
            _fconst(1.0 / 3.0, dt),
            _mul(
                x2,
                _add(
                    _fconst(-1.0 / 30.0, dt),
                    _mul(
                        x2,
                        _add(
                            _fconst(1.0 / 840.0, dt),
                            _mul(x2, _fconst(-1.0 / 45360.0, dt), dt),
                            dt,
                        ),
                        dt,
                    ),
                    dt,
                ),
                dt,
            ),
            dt,
        ),
        dt,
    )
    direct_j0 = _mul(LIRCall("sin", (xi,), dt), inv_x, dt)
    direct_j1 = _mul(_sub(j0_v, LIRCall("cos", (xi,), dt), dt), inv_x, dt)

    nonzero_body: list[LIRStmt] = [
        LIRLet("j_inv_x", _div(_fconst(1.0, dt), xi, dt), dt),
        LIRLet("j_x2", _mul(xi, xi, dt), dt),
        LIRAlloc("j0_ex", dt, shape=(), address_space=priv, init=_fconst(1.0, dt)),
        LIRAlloc("j1_ex", dt, shape=(), address_space=priv, init=_fconst(0.0, dt)),
        LIRIf(
            cond=LIRBinary("<", xi, _fconst(1.0e-2, dt), BOOL),
            then_body=(
                LIRStore("j0_ex", (), taylor_j0, priv),
                LIRStore("j1_ex", (), taylor_j1, priv),
            ),
            else_body=(
                LIRStore("j0_ex", (), direct_j0, priv),
                LIRStore("j1_ex", (), direct_j1, priv),
            ),
        ),
    ]

    if p == 0:
        nonzero_body.append(LIRStore(out_buf, (i_var, LIRConst(0, I64)), j0_v))
    else:
        # Dynamic start M = p + extra_terms + floor(x)
        m_start_expr = _add(
            LIRConst(p + extra_terms, I64),
            LIRCast(LIRCall("floor", (xi,), dt), I64),
            I64,
        )
        rescale_thresh = _fconst(1.0e100, dt)
        rescale_fac = _fconst(1.0e-200, dt)

        # Guard downward steps: m = m_start down to p + 1
        guard_m_expr = _sub(m_start_v, step_v, I64)
        two_m_p1_guard = LIRCast(
            _add(_mul(LIRConst(2, I64), m_v, I64), LIRConst(1, I64), I64), dt
        )
        guard_loop = LIRFor(
            "j_step",
            LIRConst(0, I64),
            n_guard_v,
            body=(
                LIRLet("j_m", guard_m_expr, I64),
                LIRLet(
                    "f_prev",
                    _sub(_mul(_mul(two_m_p1_guard, inv_x, dt), fc_v, dt), fn_v, dt),
                    dt,
                ),
                LIRStore("f_next", (), fc_v, priv),
                LIRStore("f_curr", (), fp_v, priv),
                LIRIf(
                    cond=LIRBinary(
                        ">", LIRCall("abs", (fc_v,), dt), rescale_thresh, BOOL
                    ),
                    then_body=(
                        LIRStore("f_curr", (), rescale_fac, priv, op="*"),
                        LIRStore("f_next", (), rescale_fac, priv, op="*"),
                    ),
                ),
            ),
        )

        # Recording downward steps: m = p down to 0
        rec_m_expr = _sub(p_c, step_v, I64)
        two_m_p1_rec = LIRCast(
            _add(_mul(LIRConst(2, I64), m_v, I64), LIRConst(1, I64), I64), dt
        )
        rec_loop = LIRFor(
            "j_step",
            LIRConst(0, I64),
            p1_c,
            body=(
                LIRLet("j_m", rec_m_expr, I64),
                LIRStore("j_buf", (m_v,), fc_v, priv),
                LIRIf(
                    cond=LIRBinary(">", m_v, LIRConst(0, I64), BOOL),
                    then_body=(
                        LIRLet(
                            "f_prev",
                            _sub(
                                _mul(_mul(two_m_p1_rec, inv_x, dt), fc_v, dt),
                                fn_v,
                                dt,
                            ),
                            dt,
                        ),
                        LIRStore("f_next", (), fc_v, priv),
                        LIRStore("f_curr", (), fp_v, priv),
                        LIRIf(
                            cond=LIRBinary(
                                ">", LIRCall("abs", (fc_v,), dt), rescale_thresh, BOOL
                            ),
                            then_body=(
                                LIRStore("f_curr", (), rescale_fac, priv, op="*"),
                                LIRStore("f_next", (), rescale_fac, priv, op="*"),
                                LIRFor(
                                    "j_r",
                                    m_v,
                                    p1_c,
                                    body=(
                                        LIRStore(
                                            "j_buf", (r_v,), rescale_fac, priv, op="*"
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )

        # Zero-safe normalization: use whichever of |j0|, |j1| is larger
        norm_if = LIRIf(
            cond=LIRBinary(
                ">=",
                LIRCall("abs", (j0_v,), dt),
                LIRCall("abs", (j1_v,), dt),
                BOOL,
            ),
            then_body=(
                LIRStore(
                    "j_scale",
                    (),
                    _div(j0_v, LIRLoad("j_buf", (LIRConst(0, I64),), dt, priv), dt),
                    priv,
                ),
            ),
            else_body=(
                LIRStore(
                    "j_scale",
                    (),
                    _div(j1_v, LIRLoad("j_buf", (LIRConst(1, I64),), dt, priv), dt),
                    priv,
                ),
            ),
        )

        nonzero_body.extend(
            [
                LIRAlloc("j_buf", dt, shape=(p1_c,), address_space=priv),
                LIRLet("m_start", m_start_expr, I64),
                LIRLet("n_guard", _sub(m_start_v, p_c, I64), I64),
                LIRAlloc(
                    "f_next", dt, shape=(), address_space=priv, init=_fconst(0.0, dt)
                ),
                LIRAlloc(
                    "f_curr", dt, shape=(), address_space=priv, init=_fconst(1.0, dt)
                ),
                guard_loop,
                rec_loop,
                LIRAlloc(
                    "j_scale", dt, shape=(), address_space=priv, init=_fconst(1.0, dt)
                ),
                norm_if,
                LIRFor(
                    "j_m",
                    LIRConst(0, I64),
                    p1_c,
                    body=(
                        LIRStore(
                            out_buf,
                            (i_var, m_v),
                            _mul(LIRLoad("j_buf", (m_v,), dt, priv), scale_v, dt),
                        ),
                    ),
                ),
            ]
        )

    return (
        LIRIf(
            cond=LIRBinary("==", xi, _fconst(0.0, dt), BOOL),
            then_body=zero_branch,
            else_body=tuple(nonzero_body),
        ),
    )


def _emit_yn_stmts(
    *, p: int, dt: LIRType, i_var: LIRVar, xi: LIRVar, out_buf: str
) -> tuple[LIRStmt, ...]:
    """Emit unconditionally stable upward recurrence for ``y_0(x) .. y_p(x)``."""
    priv = AddressSpace.PRIVATE
    inv_x = LIRVar("y_inv_x", dt)
    y0_v = LIRVar("y0", dt)
    y1_v = LIRVar("y1", dt)
    y2_v = LIRVar("y2", dt)
    m_v = LIRVar("y_m", I64)

    stmts: list[LIRStmt] = [
        LIRLet("y_inv_x", _div(_fconst(1.0, dt), xi, dt), dt),
        LIRAlloc(
            "y0",
            dt,
            shape=(),
            address_space=priv,
            init=_mul(_sub(_fconst(0.0, dt), LIRCall("cos", (xi,), dt), dt), inv_x, dt),
        ),
        LIRStore(out_buf, (i_var, LIRConst(0, I64)), y0_v),
    ]
    if p >= 1:
        stmts.append(
            LIRAlloc(
                "y1",
                dt,
                shape=(),
                address_space=priv,
                init=_sub(
                    _mul(y0_v, inv_x, dt),
                    _mul(LIRCall("sin", (xi,), dt), inv_x, dt),
                    dt,
                ),
            )
        )
        stmts.append(LIRStore(out_buf, (i_var, LIRConst(1, I64)), y1_v))
    if p >= 2:
        stmts.append(
            LIRAlloc("y2", dt, shape=(), address_space=priv, init=_fconst(0.0, dt))
        )
        two_m_p1 = LIRCast(
            _add(_mul(LIRConst(2, I64), m_v, I64), LIRConst(1, I64), I64), dt
        )
        stmts.append(
            LIRFor(
                "y_m",
                LIRConst(1, I64),
                LIRConst(p, I64),
                body=(
                    LIRStore(
                        "y2",
                        (),
                        _sub(_mul(_mul(two_m_p1, inv_x, dt), y1_v, dt), y0_v, dt),
                        priv,
                    ),
                    LIRStore(
                        out_buf,
                        (i_var, _add(m_v, LIRConst(1, I64), I64)),
                        y2_v,
                    ),
                    LIRStore("y0", (), y1_v, priv),
                    LIRStore("y1", (), y2_v, priv),
                ),
            )
        )
    return tuple(stmts)


def _emit_modified_in_stmts(
    *, p: int, extra_terms: int, dt: LIRType, i_var: LIRVar, xi: LIRVar, out_buf: str
) -> tuple[LIRStmt, ...]:
    """Emit downward Miller ratio recurrence for modified ``i_0(x) .. i_p(x)``."""
    priv = AddressSpace.PRIVATE
    p_c = LIRConst(p, I64)
    p1_c = LIRConst(p + 1, I64)
    inv_x = LIRVar("i_inv_x", dt)
    x2 = LIRVar("i_x2", dt)
    i0_v = LIRVar("i0_val", dt)
    top_m_v = LIRVar("i_top_m", I64)
    n_guard_v = LIRVar("i_n_guard", I64)
    m_half_v = LIRVar("i_m_half", dt)
    ratio_v = LIRVar("i_ratio", dt)
    step_v = LIRVar("i_step", I64)
    deg_v = LIRVar("i_deg", I64)
    i_cur_v = LIRVar("i_cur", dt)

    zero_branch: tuple[LIRStmt, ...] = (
        LIRStore(out_buf, (i_var, LIRConst(0, I64)), _fconst(1.0, dt)),
        LIRFor(
            "i_deg",
            LIRConst(1, I64),
            p1_c,
            body=(LIRStore(out_buf, (i_var, deg_v), _fconst(0.0, dt)),),
        ),
    )

    taylor_i0 = _add(
        _fconst(1.0, dt),
        _mul(
            x2,
            _add(
                _fconst(1.0 / 6.0, dt),
                _mul(
                    x2,
                    _add(
                        _fconst(1.0 / 120.0, dt),
                        _mul(x2, _fconst(1.0 / 5040.0, dt), dt),
                        dt,
                    ),
                    dt,
                ),
                dt,
            ),
            dt,
        ),
        dt,
    )

    nz_body: list[LIRStmt] = [
        LIRLet("i_inv_x", _div(_fconst(1.0, dt), xi, dt), dt),
        LIRLet("i_x2", _mul(xi, xi, dt), dt),
        LIRAlloc("i0_val", dt, shape=(), address_space=priv, init=_fconst(1.0, dt)),
        LIRIf(
            cond=LIRBinary("<", xi, _fconst(1.0e-2, dt), BOOL),
            then_body=(LIRStore("i0_val", (), taylor_i0, priv),),
            else_body=(
                LIRStore(
                    "i0_val", (), _mul(LIRCall("sinh", (xi,), dt), inv_x, dt), priv
                ),
            ),
        ),
        LIRStore(out_buf, (i_var, LIRConst(0, I64)), i0_v),
    ]

    if p >= 1:
        top_m_expr = _add(
            LIRConst(p + extra_terms, I64),
            LIRCast(LIRCall("floor", (xi,), dt), I64),
            I64,
        )
        seed_expr = _div(
            xi,
            _add(
                m_half_v,
                LIRCall("sqrt", (_add(_mul(m_half_v, m_half_v, dt), x2, dt),), dt),
                dt,
            ),
            dt,
        )
        two_m_guard = LIRCast(
            _add(
                _mul(LIRConst(2, I64), _sub(top_m_v, step_v, I64), I64),
                LIRConst(1, I64),
                I64,
            ),
            dt,
        )
        two_deg_p3 = LIRCast(
            _add(_mul(LIRConst(2, I64), deg_v, I64), LIRConst(3, I64), I64), dt
        )
        nz_body.extend(
            [
                LIRLet("i_top_m", top_m_expr, I64),
                LIRLet("i_n_guard", _sub(top_m_v, p_c, I64), I64),
                LIRLet(
                    "i_m_half",
                    _add(LIRCast(top_m_v, dt), _fconst(0.5, dt), dt),
                    dt,
                ),
                LIRAlloc("i_ratio", dt, shape=(), address_space=priv, init=seed_expr),
                LIRFor(
                    "i_step",
                    LIRConst(0, I64),
                    n_guard_v,
                    body=(
                        LIRStore(
                            "i_ratio",
                            (),
                            _div(
                                _fconst(1.0, dt),
                                _add(_mul(two_m_guard, inv_x, dt), ratio_v, dt),
                                dt,
                            ),
                            priv,
                        ),
                    ),
                ),
                LIRFor(
                    "i_step",
                    LIRConst(0, I64),
                    p_c,
                    body=(
                        LIRLet("i_deg", _sub(LIRConst(p - 1, I64), step_v, I64), I64),
                        LIRStore(
                            "i_ratio",
                            (),
                            _div(
                                _fconst(1.0, dt),
                                _add(_mul(two_deg_p3, inv_x, dt), ratio_v, dt),
                                dt,
                            ),
                            priv,
                        ),
                        LIRStore(
                            out_buf,
                            (i_var, _add(deg_v, LIRConst(1, I64), I64)),
                            ratio_v,
                        ),
                    ),
                ),
                LIRAlloc("i_cur", dt, shape=(), address_space=priv, init=i0_v),
                LIRFor(
                    "i_deg",
                    LIRConst(1, I64),
                    p1_c,
                    body=(
                        LIRStore(
                            "i_cur",
                            (),
                            _mul(i_cur_v, LIRLoad(out_buf, (i_var, deg_v), dt), dt),
                            priv,
                        ),
                        LIRStore(out_buf, (i_var, deg_v), i_cur_v),
                    ),
                ),
            ]
        )

    return (
        LIRIf(
            cond=LIRBinary("==", xi, _fconst(0.0, dt), BOOL),
            then_body=zero_branch,
            else_body=tuple(nz_body),
        ),
    )


def _emit_modified_kn_stmts(
    *, p: int, dt: LIRType, i_var: LIRVar, xi: LIRVar, out_buf: str
) -> tuple[LIRStmt, ...]:
    """Emit unconditionally stable upward recurrence for modified ``k_0 .. k_p``."""
    priv = AddressSpace.PRIVATE
    inv_x = LIRVar("k_inv_x", dt)
    k0_v = LIRVar("k0", dt)
    k1_v = LIRVar("k1", dt)
    k2_v = LIRVar("k2", dt)
    m_v = LIRVar("k_m", I64)

    exp_neg_x = LIRCall("exp", (_sub(_fconst(0.0, dt), xi, dt),), dt)
    stmts: list[LIRStmt] = [
        LIRLet("k_inv_x", _div(_fconst(1.0, dt), xi, dt), dt),
        LIRAlloc(
            "k0",
            dt,
            shape=(),
            address_space=priv,
            init=_mul(_mul(_fconst(0.5 * math.pi, dt), exp_neg_x, dt), inv_x, dt),
        ),
        LIRStore(out_buf, (i_var, LIRConst(0, I64)), k0_v),
    ]
    if p >= 1:
        stmts.append(
            LIRAlloc(
                "k1",
                dt,
                shape=(),
                address_space=priv,
                init=_mul(k0_v, _add(_fconst(1.0, dt), inv_x, dt), dt),
            )
        )
        stmts.append(LIRStore(out_buf, (i_var, LIRConst(1, I64)), k1_v))
    if p >= 2:
        stmts.append(
            LIRAlloc("k2", dt, shape=(), address_space=priv, init=_fconst(0.0, dt))
        )
        two_m_p1 = LIRCast(
            _add(_mul(LIRConst(2, I64), m_v, I64), LIRConst(1, I64), I64), dt
        )
        stmts.append(
            LIRFor(
                "k_m",
                LIRConst(1, I64),
                LIRConst(p, I64),
                body=(
                    LIRStore(
                        "k2",
                        (),
                        _add(k0_v, _mul(_mul(two_m_p1, inv_x, dt), k1_v, dt), dt),
                        priv,
                    ),
                    LIRStore(
                        out_buf,
                        (i_var, _add(m_v, LIRConst(1, I64), I64)),
                        k2_v,
                    ),
                    LIRStore("k0", (), k1_v, priv),
                    LIRStore("k1", (), k2_v, priv),
                ),
            )
        )
    return tuple(stmts)


def miller_sph_bessel(
    order_p: int,
    *,
    kind: Literal["j", "jy", "ik", "i", "k"] = "j",
    extra_terms: int = 48,
    parallel: bool = True,
    dtype: Any = F64,
    name: str | None = None,
) -> LIRKernel:
    """Build a downward Miller spherical Bessel :class:`LIRKernel`.

    Matches ``scipy.special.spherical_jn``, ``spherical_yn``, ``spherical_in``,
    and ``spherical_kn`` for ``l = 0, 1, ..., order_p`` across all ``x``:

    - ``kind="j"``: outputs ``j_out[i, l] = j_l(x[i])`` via dynamic-start
      downward Miller recurrence with overflow rescaling and zero-safe
      ``j_0``/``j_1`` normalization (accurate even at ``x = pi`` where
      ``j_0(pi) = 0`` and at ``x = 0``).
    - ``kind="jy"``: outputs ``j_out`` and ``y_out`` (spherical Neumann ``y_l``).
    - ``kind="ik"``: outputs modified spherical Bessel ``i_out`` (downward
      continued-fraction ratio recurrence) and ``k_out`` (upward recurrence).
    - ``kind="i"`` / ``kind="k"``: single modified spherical Bessel output.
    """
    p = _validate_order_p(order_p)
    if kind not in ("j", "jy", "ik", "i", "k"):
        raise ValueError(
            f"kind must be one of ('j', 'jy', 'ik', 'i', 'k'), got {kind!r}"
        )
    if (
        isinstance(extra_terms, bool)
        or not isinstance(extra_terms, int)
        or extra_terms < 1
    ):
        raise ValueError(f"extra_terms must be >= 1, got {extra_terms!r}")
    dt = _validate_float_dtype(dtype)
    kname = name or f"miller_sph_bessel_{kind}_p{p}_{dt.scalar}"

    n_v = LIRVar("n", I64)
    i_v = LIRVar("i", I64)
    p1_c = LIRConst(p + 1, I64)
    xi = LIRVar("xi", dt)

    params: list[LIRParam] = [LIRParam("x", dt, shape=(n_v,), readonly=True)]
    if kind in ("j", "jy"):
        params.append(LIRParam("j_out", dt, shape=(n_v, p1_c), readonly=False))
    if kind == "jy":
        params.append(LIRParam("y_out", dt, shape=(n_v, p1_c), readonly=False))
    if kind in ("ik", "i"):
        params.append(LIRParam("i_out", dt, shape=(n_v, p1_c), readonly=False))
    if kind in ("ik", "k"):
        params.append(LIRParam("k_out", dt, shape=(n_v, p1_c), readonly=False))
    params.append(LIRParam("n", I64))

    body: list[LIRStmt] = [LIRLet("xi", LIRLoad("x", (i_v,), dt), dt)]
    if kind in ("j", "jy"):
        body.extend(
            _emit_miller_jn_stmts(
                p=p, extra_terms=extra_terms, dt=dt, i_var=i_v, xi=xi, out_buf="j_out"
            )
        )
    if kind == "jy":
        body.extend(_emit_yn_stmts(p=p, dt=dt, i_var=i_v, xi=xi, out_buf="y_out"))
    if kind in ("ik", "i"):
        body.extend(
            _emit_modified_in_stmts(
                p=p, extra_terms=extra_terms, dt=dt, i_var=i_v, xi=xi, out_buf="i_out"
            )
        )
    if kind in ("ik", "k"):
        body.extend(
            _emit_modified_kn_stmts(p=p, dt=dt, i_var=i_v, xi=xi, out_buf="k_out")
        )

    kernel = LIRKernel(
        name=kname,
        params=tuple(params),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_v,
                parallel=parallel,
                body=tuple(body),
            ),
        ),
    )
    return _verify_generated(kernel)
