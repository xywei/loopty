# SPDX-License-Identifier: MIT
"""Trig-free 3D regular (``R_n^m``) and singular (``S_n^m``) solid harmonics in LIR."""

from __future__ import annotations

import math
from typing import Any, Literal

from loopty.ir.lir import (
    C64,
    C128,
    F32,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRCall,
    LIRConst,
    LIRFor,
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

__all__ = [
    "solid_harmonic_count",
    "solid_harmonic_index",
    "solid_harmonics",
    "solid_harmonics_regular",
    "solid_harmonics_singular",
]


def solid_harmonic_count(order_p: int) -> int:
    """Return the packed number of ``(n, m)`` modes with ``0 <= m <= n <= order_p``."""
    p = _validate_order_p(order_p)
    return (p + 1) * (p + 2) // 2


def solid_harmonic_index(n: int, m: int) -> int:
    """Return packed triangular index ``n * (n + 1) // 2 + m`` for ``0 <= m <= n``."""
    if (
        isinstance(n, bool)
        or isinstance(m, bool)
        or not isinstance(n, int)
        or not isinstance(m, int)
    ):
        raise ValueError(f"n and m must be integers, got ({n!r}, {m!r})")
    if n < 0 or m < 0 or m > n:
        raise ValueError(f"Expected 0 <= m <= n, got (n={n}, m={m})")
    return n * (n + 1) // 2 + m


def _emit_solid_harmonic_recurrence(
    *,
    p: int,
    normalization: str,
    dt: LIRType,
    complex_dt: LIRType | None,
    i_var: LIRVar,
    x_expr: LIRVar,
    y_expr: LIRVar,
    z_expr: LIRVar,
    r2_expr: LIRVar,
    seed_re: LIRVar | LIRConst,
    out_prefix: str,
    out_complex_buf: str | None,
    out_re_buf: str | None,
    out_im_buf: str | None,
) -> tuple[LIRStmt, ...]:
    """Emit trig-free Cartesian solid-harmonic recurrence for ``0 <= m <= n <= p``."""
    priv = AddressSpace.PRIVATE
    stmts: list[LIRStmt] = []

    rmm_re_n = f"{out_prefix}_rmm_re"
    rmm_im_n = f"{out_prefix}_rmm_im"
    stmts.append(LIRAlloc(rmm_re_n, dt, shape=(), address_space=priv, init=seed_re))
    stmts.append(
        LIRAlloc(rmm_im_n, dt, shape=(), address_space=priv, init=_fconst(0.0, dt))
    )
    rmm_re = LIRVar(rmm_re_n, dt)
    rmm_im = LIRVar(rmm_im_n, dt)

    reg_names = (
        "next_re",
        "next_im",
        "r0_re",
        "r0_im",
        "r1_re",
        "r1_im",
        "r2_re",
        "r2_im",
    )
    if p >= 1:
        for rn in reg_names:
            stmts.append(
                LIRAlloc(
                    f"{out_prefix}_{rn}",
                    dt,
                    shape=(),
                    address_space=priv,
                    init=_fconst(0.0, dt),
                )
            )
    next_re = LIRVar(f"{out_prefix}_next_re", dt)
    next_im = LIRVar(f"{out_prefix}_next_im", dt)
    r0_re = LIRVar(f"{out_prefix}_r0_re", dt)
    r0_im = LIRVar(f"{out_prefix}_r0_im", dt)
    r1_re = LIRVar(f"{out_prefix}_r1_re", dt)
    r1_im = LIRVar(f"{out_prefix}_r1_im", dt)
    r2_re = LIRVar(f"{out_prefix}_r2_re", dt)
    r2_im = LIRVar(f"{out_prefix}_r2_im", dt)

    def _store_mode(idx_c: LIRConst, re_v: LIRVar, im_v: LIRVar) -> None:
        if out_complex_buf is not None and complex_dt is not None:
            stmts.append(
                LIRStore(
                    out_complex_buf,
                    (i_var, idx_c),
                    LIRCall("cmplx", (re_v, im_v), complex_dt),
                )
            )
        else:
            assert out_re_buf is not None and out_im_buf is not None
            stmts.append(LIRStore(out_re_buf, (i_var, idx_c), re_v))
            stmts.append(LIRStore(out_im_buf, (i_var, idx_c), im_v))

    for m in range(p + 1):
        if m > 0:
            c_sec = (
                -math.sqrt((2 * m + 1) / (2 * m))
                if normalization == "orthonormal"
                else -math.sqrt((2 * m - 1) / (2 * m))
            )
            c_sec_c = _fconst(c_sec, dt)
            stmts.append(
                LIRStore(
                    f"{out_prefix}_next_re",
                    (),
                    _mul(
                        c_sec_c,
                        _sub(_mul(x_expr, rmm_re, dt), _mul(y_expr, rmm_im, dt), dt),
                        dt,
                    ),
                    priv,
                )
            )
            stmts.append(
                LIRStore(
                    f"{out_prefix}_next_im",
                    (),
                    _mul(
                        c_sec_c,
                        _add(_mul(x_expr, rmm_im, dt), _mul(y_expr, rmm_re, dt), dt),
                        dt,
                    ),
                    priv,
                )
            )
            stmts.append(LIRStore(rmm_re_n, (), next_re, priv))
            stmts.append(LIRStore(rmm_im_n, (), next_im, priv))

        _store_mode(LIRConst(solid_harmonic_index(m, m), I64), rmm_re, rmm_im)

        if m + 1 <= p:
            c_sub = (
                math.sqrt(2 * m + 3)
                if normalization == "orthonormal"
                else math.sqrt(2 * m + 1)
            )
            c_sub_z = _mul(_fconst(c_sub, dt), z_expr, dt)
            stmts.append(LIRStore(f"{out_prefix}_r0_re", (), rmm_re, priv))
            stmts.append(LIRStore(f"{out_prefix}_r0_im", (), rmm_im, priv))
            stmts.append(
                LIRStore(f"{out_prefix}_r1_re", (), _mul(c_sub_z, r0_re, dt), priv)
            )
            stmts.append(
                LIRStore(f"{out_prefix}_r1_im", (), _mul(c_sub_z, r0_im, dt), priv)
            )
            _store_mode(LIRConst(solid_harmonic_index(m + 1, m), I64), r1_re, r1_im)

            for deg in range(m + 2, p + 1):
                denom = (deg - m) * (deg + m)
                if normalization == "orthonormal":
                    a_lm = math.sqrt(((2 * deg + 1) * (2 * deg - 1)) / denom)
                    b_lm = math.sqrt(
                        ((2 * deg + 1) * (deg - m - 1) * (deg + m - 1))
                        / ((2 * deg - 3) * denom)
                    )
                else:
                    a_lm = (2 * deg - 1) / math.sqrt(denom)
                    b_lm = math.sqrt(((deg - m - 1) * (deg + m - 1)) / denom)

                az = _mul(_fconst(a_lm, dt), z_expr, dt)
                br2 = _mul(_fconst(b_lm, dt), r2_expr, dt)
                stmts.append(
                    LIRStore(
                        f"{out_prefix}_r2_re",
                        (),
                        _sub(_mul(az, r1_re, dt), _mul(br2, r0_re, dt), dt),
                        priv,
                    )
                )
                stmts.append(
                    LIRStore(
                        f"{out_prefix}_r2_im",
                        (),
                        _sub(_mul(az, r1_im, dt), _mul(br2, r0_im, dt), dt),
                        priv,
                    )
                )
                _store_mode(
                    LIRConst(solid_harmonic_index(deg, m), I64), r2_re, r2_im
                )
                stmts.append(LIRStore(f"{out_prefix}_r0_re", (), r1_re, priv))
                stmts.append(LIRStore(f"{out_prefix}_r0_im", (), r1_im, priv))
                stmts.append(LIRStore(f"{out_prefix}_r1_re", (), r2_re, priv))
                stmts.append(LIRStore(f"{out_prefix}_r1_im", (), r2_im, priv))

    return tuple(stmts)


def solid_harmonics(
    order_p: int,
    *,
    kind: Literal["regular", "singular", "both"] = "regular",
    normalization: Literal["orthonormal", "schmidt"] = "orthonormal",
    complex_output: bool = True,
    parallel: bool = True,
    dtype: Any = F64,
    name: str | None = None,
) -> LIRKernel:
    """Build a trig-free 3D Cartesian solid-harmonics :class:`LIRKernel`.

    Computes regular ``R_n^m(x, y, z) = r^n Y_n^m(theta, phi)`` and/or singular
    ``S_n^m(x, y, z) = r^{-(n+1)} Y_n^m(theta, phi)`` for all packed modes
    ``0 <= m <= n <= order_p`` at index ``n * (n + 1) // 2 + m``.

    The singular solid harmonics use the exact Kelvin-transform identity
    ``S_n^m(x, y, z) = (1 / r) * R_n^m(x / r^2, y / r^2, z / r^2)``, avoiding
    all trigonometric calls and remaining exact on the polar ``z``-axis
    ``(0, 0, +/- z)``.
    """
    p = _validate_order_p(order_p)
    if kind not in ("regular", "singular", "both"):
        raise ValueError(
            f"kind must be 'regular', 'singular', or 'both', got {kind!r}"
        )
    if normalization not in ("orthonormal", "schmidt"):
        raise ValueError(
            f"normalization must be 'orthonormal' or 'schmidt', got {normalization!r}"
        )
    dt = _validate_float_dtype(dtype)
    cdt = C64 if dt == F32 else C128
    kname = name or f"solid_harmonics_{kind}_p{p}_{dt.scalar}"

    n_v = LIRVar("n", I64)
    i_v = LIRVar("i", I64)
    nmodes_c = LIRConst(solid_harmonic_count(p), I64)

    params: list[LIRParam] = [
        LIRParam("x", dt, shape=(n_v,), readonly=True),
        LIRParam("y", dt, shape=(n_v,), readonly=True),
        LIRParam("z", dt, shape=(n_v,), readonly=True),
    ]
    if kind in ("regular", "both"):
        if complex_output:
            params.append(
                LIRParam(
                    "reg_out" if kind == "both" else "out",
                    cdt,
                    shape=(n_v, nmodes_c),
                    readonly=False,
                )
            )
        else:
            pfx = "reg_" if kind == "both" else "out_"
            params.append(
                LIRParam(f"{pfx}re", dt, shape=(n_v, nmodes_c), readonly=False)
            )
            params.append(
                LIRParam(f"{pfx}im", dt, shape=(n_v, nmodes_c), readonly=False)
            )
    if kind in ("singular", "both"):
        if complex_output:
            params.append(
                LIRParam(
                    "sing_out" if kind == "both" else "out",
                    cdt,
                    shape=(n_v, nmodes_c),
                    readonly=False,
                )
            )
        else:
            pfx = "sing_" if kind == "both" else "out_"
            params.append(
                LIRParam(f"{pfx}re", dt, shape=(n_v, nmodes_c), readonly=False)
            )
            params.append(
                LIRParam(f"{pfx}im", dt, shape=(n_v, nmodes_c), readonly=False)
            )
    params.append(LIRParam("n", I64))

    xi = LIRVar("xi", dt)
    yi = LIRVar("yi", dt)
    zi = LIRVar("zi", dt)
    r2 = LIRVar("r2", dt)
    r00_val = 1.0 / math.sqrt(4.0 * math.pi) if normalization == "orthonormal" else 1.0

    body: list[LIRStmt] = [
        LIRLet("xi", LIRLoad("x", (i_v,), dt), dt),
        LIRLet("yi", LIRLoad("y", (i_v,), dt), dt),
        LIRLet("zi", LIRLoad("z", (i_v,), dt), dt),
        LIRLet(
            "r2",
            _add(_add(_mul(xi, xi, dt), _mul(yi, yi, dt), dt), _mul(zi, zi, dt), dt),
            dt,
        ),
    ]

    if kind in ("regular", "both"):
        body.extend(
            _emit_solid_harmonic_recurrence(
                p=p,
                normalization=normalization,
                dt=dt,
                complex_dt=cdt if complex_output else None,
                i_var=i_v,
                x_expr=xi,
                y_expr=yi,
                z_expr=zi,
                r2_expr=r2,
                seed_re=_fconst(r00_val, dt),
                out_prefix="reg",
                out_complex_buf=(
                    ("reg_out" if kind == "both" else "out") if complex_output else None
                ),
                out_re_buf=(
                    None
                    if complex_output
                    else ("reg_re" if kind == "both" else "out_re")
                ),
                out_im_buf=(
                    None
                    if complex_output
                    else ("reg_im" if kind == "both" else "out_im")
                ),
            )
        )

    if kind in ("singular", "both"):
        inv_r2 = LIRVar("inv_r2", dt)
        inv_r = LIRVar("inv_r", dt)
        sx = LIRVar("sx", dt)
        sy = LIRVar("sy", dt)
        sz = LIRVar("sz", dt)
        s00 = LIRVar("s00", dt)
        body.extend(
            [
                LIRLet("inv_r2", _div(_fconst(1.0, dt), r2, dt), dt),
                LIRLet("inv_r", LIRCall("sqrt", (inv_r2,), dt), dt),
                LIRLet("sx", _mul(xi, inv_r2, dt), dt),
                LIRLet("sy", _mul(yi, inv_r2, dt), dt),
                LIRLet("sz", _mul(zi, inv_r2, dt), dt),
                LIRLet("s00", _mul(_fconst(r00_val, dt), inv_r, dt), dt),
            ]
        )
        body.extend(
            _emit_solid_harmonic_recurrence(
                p=p,
                normalization=normalization,
                dt=dt,
                complex_dt=cdt if complex_output else None,
                i_var=i_v,
                x_expr=sx,
                y_expr=sy,
                z_expr=sz,
                r2_expr=inv_r2,
                seed_re=s00,
                out_prefix="sing",
                out_complex_buf=(
                    ("sing_out" if kind == "both" else "out")
                    if complex_output
                    else None
                ),
                out_re_buf=(
                    None
                    if complex_output
                    else ("sing_re" if kind == "both" else "out_re")
                ),
                out_im_buf=(
                    None
                    if complex_output
                    else ("sing_im" if kind == "both" else "out_im")
                ),
            )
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


def solid_harmonics_regular(
    order_p: int,
    *,
    normalization: Literal["orthonormal", "schmidt"] = "orthonormal",
    complex_output: bool = True,
    parallel: bool = True,
    dtype: Any = F64,
    name: str | None = None,
) -> LIRKernel:
    """Convenience builder for regular 3D solid harmonics ``R_n^m(x, y, z)``."""
    return solid_harmonics(
        order_p,
        kind="regular",
        normalization=normalization,
        complex_output=complex_output,
        parallel=parallel,
        dtype=dtype,
        name=name,
    )


def solid_harmonics_singular(
    order_p: int,
    *,
    normalization: Literal["orthonormal", "schmidt"] = "orthonormal",
    complex_output: bool = True,
    parallel: bool = True,
    dtype: Any = F64,
    name: str | None = None,
) -> LIRKernel:
    """Convenience builder for singular 3D solid harmonics ``S_n^m(x, y, z)``."""
    return solid_harmonics(
        order_p,
        kind="singular",
        normalization=normalization,
        complex_output=complex_output,
        parallel=parallel,
        dtype=dtype,
        name=name,
    )
