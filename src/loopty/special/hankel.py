# SPDX-License-Identifier: MIT
"""2D cylindrical Hankel ``H_0^(1), H_1^(1)`` & Bessel ``J_0, J_1, Y_0, Y_1`` in LIR.

Uses 40-digit-derived Chebyshev expansions on ``(0, 8]`` and non-oscillatory
modulus-phase Chebyshev expansions on ``(8, inf)`` with subtraction-free
``e^{i(x - pi/4)} = e^{ix} * (1 - i) / sqrt(2)`` rotation, emitted purely as
typed LIR AST nodes (zero raw C strings, zero non-standard POSIX ``j0``/``y0``
dependencies — portable across C99, OpenCL, CUDA, and WebAssembly).
"""

from __future__ import annotations

import math
from typing import Any, Literal

from loopty.ir.lir import (
    BOOL,
    C64,
    C128,
    F32,
    F64,
    I64,
    LIRBinary,
    LIRCall,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStmt,
    LIRStore,
    LIRVar,
)
from loopty.special._helpers import (
    _add,
    _div,
    _emit_clenshaw_const,
    _fconst,
    _mul,
    _sub,
    _validate_float_dtype,
    _verify_generated,
)

__all__ = ["hankel_01"]

# 40-digit Chebyshev coefficients on u = 2*(x/8)^2 - 1 for x in (0, 8]
_C_J0: tuple[float, ...] = (
    0.15772797147489012,
    -0.008723442352852221,
    0.2651786132033368,
    -0.37009499387264977,
    0.15806710233209725,
    -0.034893769411408884,
    0.004819180069467605,
    -0.00046062616620627504,
    3.246032882100508e-05,
    -1.7619469077621507e-06,
    7.608163592418782e-08,
    -2.679253530557673e-09,
    7.848696314479465e-11,
    -1.9438346867370144e-12,
    4.1253205956090334e-14,
    -7.588507876890904e-16,
    1.2216320080758091e-17,
)

_C_J1: tuple[float, ...] = (
    0.08104484632565812,
    -0.1489751450676521,
    0.1609992623572097,
    -0.08268049176681791,
    0.022213639654966037,
    -0.003646940600769276,
    0.0004050337728354822,
    -3.255554866857259e-05,
    1.9858774049915165e-06,
    -9.521984756750436e-08,
    3.687133759097148e-09,
    -1.178026622695885e-10,
    3.160154580348003e-12,
    -7.221755239651768e-14,
    1.4232144003452538e-15,
    -2.444197228263029e-17,
    3.690677916363003e-19,
)

_C_Y0: tuple[float, ...] = (
    0.03645469809116044,
    -0.2783237094075825,
    0.2960499990207148,
    0.09825508408187864,
    -0.10755155280627783,
    0.031799074084414514,
    -0.005161397105810715,
    0.0005498525320039012,
    -4.1996983149420134e-05,
    2.4290361107923793e-06,
    -1.1049969793472957e-07,
    4.06651736597911e-09,
    -1.2374148898289854e-10,
    3.16857255289459e-12,
    -6.926956032382572e-14,
    1.3086308159058393e-15,
    -2.158215474751699e-17,
)

_C_Y1: tuple[float, ...] = (
    0.038300769852423776,
    -0.08182561412732826,
    -0.0248677076121964,
    0.047967452752746984,
    -0.01852588451089802,
    0.003680607687823511,
    -0.0004627254060293369,
    4.06940026958087e-05,
    -2.6617695125295625e-06,
    1.350602691325434e-07,
    -5.483524110336276e-09,
    1.8245086841229007e-10,
    -5.070666636591129e-12,
    1.1956162517587938e-13,
    -2.4231624427006397e-15,
    4.268126393015335e-17,
    -6.594962260226748e-19,
)

# 40-digit Chebyshev coefficients on u = 2*(8/x)^2 - 1 for x in [8, inf)
_C_M0: tuple[float, ...] = (
    0.9995206260460303,
    -0.00047649307545693994,
    2.8304085728379606e-06,
    -4.8825682232178846e-08,
    1.5627403734412493e-09,
    -7.602539665634098e-11,
    5.023861656534857e-12,
    -4.1998533942915497e-13,
    4.2325917593297526e-14,
    -4.968866282063653e-15,
    6.624924428031958e-16,
    -9.830762141521964e-17,
    1.5507200726444496e-17,
)

_C_P0: tuple[float, ...] = (
    -0.12450890431064468,
    0.0004855029960962375,
    -5.4511837345017206e-06,
    1.3558673059405963e-07,
    -5.569139890222693e-09,
    3.2609031824969817e-10,
    -2.4918807861566765e-11,
    2.3449377387101723e-12,
    -2.6096533120240857e-13,
    3.335308637565435e-14,
    -4.788769467719101e-15,
    7.585290558589373e-16,
    -1.264349871878504e-16,
)

_C_M1: tuple[float, ...] = (
    1.0014479976616384,
    0.0014425159303076867,
    -5.404894863486019e-06,
    7.459524726358688e-08,
    -2.136705111966847e-09,
    9.773676289415017e-11,
    -6.215167419341368e-12,
    5.06142443671752e-13,
    -5.0045410707165326e-14,
    5.790162842377454e-15,
    -7.631431408612713e-16,
    1.1218719688921453e-16,
    -1.756563247426733e-17,
)

_C_P1: tuple[float, ...] = (
    0.3737497860179364,
    -0.001240077714442959,
    9.925244220299056e-06,
    -2.0303690737159709e-07,
    7.535961770569013e-09,
    -4.166161271531682e-10,
    3.0701618069857256e-11,
    -2.8178499600583023e-12,
    3.079069528337799e-13,
    -3.880324064131319e-14,
    5.509348608729293e-15,
    -8.647519542336327e-16,
    1.4310541180631714e-16,
)


def hankel_01(
    *,
    kind: Literal["hankel", "bessel"] = "hankel",
    parallel: bool = True,
    dtype: Any = F64,
    name: str | None = None,
) -> LIRKernel:
    """Build a 2D cylindrical Hankel ``H_0^(1), H_1^(1)`` / Bessel :class:`LIRKernel`.

    Parameters
    ----------
    kind:
        - ``"hankel"`` (default): writes complex outputs ``h0_out`` and
          ``h1_out`` matching ``scipy.special.hankel1(0, x)`` and
          ``scipy.special.hankel1(1, x)`` for ``x > 0``.
        - ``"bessel"``: writes real outputs ``j0_out, j1_out, y0_out, y1_out``
          matching ``scipy.special.j0, j1, y0, y1`` for ``x > 0``.
    parallel:
        Mark the outer point loop ``parallel=True`` for OpenMP.
    dtype:
        Real input scalar type (``F64`` or ``F32``; complex outputs are
        ``C128`` or ``C64`` respectively).
    name:
        Optional exported C symbol name.
    """
    if kind not in ("hankel", "bessel"):
        raise ValueError(f"kind must be 'hankel' or 'bessel', got {kind!r}")
    dt = _validate_float_dtype(dtype)
    cdt = C64 if dt == F32 else C128
    kname = name or f"hankel_01_{kind}_{dt.scalar}"

    n_v = LIRVar("n", I64)
    i_v = LIRVar("i", I64)
    xi = LIRVar("xi", dt)

    params: list[LIRParam] = [LIRParam("x", dt, shape=(n_v,), readonly=True)]
    if kind == "hankel":
        params.append(LIRParam("h0_out", cdt, shape=(n_v,), readonly=False))
        params.append(LIRParam("h1_out", cdt, shape=(n_v,), readonly=False))
    else:
        params.append(LIRParam("j0_out", dt, shape=(n_v,), readonly=False))
        params.append(LIRParam("j1_out", dt, shape=(n_v,), readonly=False))
        params.append(LIRParam("y0_out", dt, shape=(n_v,), readonly=False))
        params.append(LIRParam("y1_out", dt, shape=(n_v,), readonly=False))
    params.append(LIRParam("n", I64))

    def _emit_stores(
        j0: LIRVar, j1: LIRVar, y0: LIRVar, y1: LIRVar
    ) -> tuple[LIRStmt, ...]:
        if kind == "hankel":
            return (
                LIRStore("h0_out", (i_v,), LIRCall("cmplx", (j0, y0), cdt)),
                LIRStore("h1_out", (i_v,), LIRCall("cmplx", (j1, y1), cdt)),
            )
        return (
            LIRStore("j0_out", (i_v,), j0),
            LIRStore("j1_out", (i_v,), j1),
            LIRStore("y0_out", (i_v,), y0),
            LIRStore("y1_out", (i_v,), y1),
        )

    two_over_pi = _fconst(2.0 / math.pi, dt)
    inv_sqrt2 = _fconst(math.sqrt(0.5), dt)

    # Region 1: 0 < x <= 8.0
    u1_v = LIRVar("u1", dt)
    log_half_x_v = LIRVar("log_hx", dt)
    r1_j0_v = LIRVar("r1_j0", dt)
    r1_j1c_v = LIRVar("r1_j1c", dt)
    r1_j1_v = LIRVar("r1_j1", dt)
    r1_y0c_v = LIRVar("r1_y0c", dt)
    r1_y1c_v = LIRVar("r1_y1c", dt)
    r1_y0_v = LIRVar("r1_y0", dt)
    r1_y1_v = LIRVar("r1_y1", dt)

    r1_stmts: tuple[LIRStmt, ...] = (
        LIRLet(
            "u1",
            _sub(
                _mul(_fconst(2.0 / 64.0, dt), _mul(xi, xi, dt), dt),
                _fconst(1.0, dt),
                dt,
            ),
            dt,
        ),
        LIRLet(
            "log_hx",
            _mul(
                two_over_pi,
                LIRCall("log", (_mul(_fconst(0.5, dt), xi, dt),), dt),
                dt,
            ),
            dt,
        ),
        *_emit_clenshaw_const(_C_J0, u1_v, "r1_j0", dt, prefix="cj0"),
        *_emit_clenshaw_const(_C_J1, u1_v, "r1_j1c", dt, prefix="cj1"),
        LIRLet("r1_j1", _mul(xi, r1_j1c_v, dt), dt),
        *_emit_clenshaw_const(_C_Y0, u1_v, "r1_y0c", dt, prefix="cy0"),
        LIRLet("r1_y0", _add(r1_y0c_v, _mul(log_half_x_v, r1_j0_v, dt), dt), dt),
        *_emit_clenshaw_const(_C_Y1, u1_v, "r1_y1c", dt, prefix="cy1"),
        LIRLet(
            "r1_y1",
            _sub(
                _add(_mul(xi, r1_y1c_v, dt), _mul(log_half_x_v, r1_j1_v, dt), dt),
                _div(two_over_pi, xi, dt),
                dt,
            ),
            dt,
        ),
        *_emit_stores(r1_j0_v, r1_j1_v, r1_y0_v, r1_y1_v),
    )

    # Region 2: x > 8.0 (modulus-phase with subtraction-free pi/4 rotation)
    inv_x_v = LIRVar("inv_x", dt)
    u2_v = LIRVar("u2", dt)
    amp_v = LIRVar("amp", dt)
    cx_v = LIRVar("cx", dt)
    sx_v = LIRVar("sx", dt)
    c0_base_v = LIRVar("c0_base", dt)
    s0_base_v = LIRVar("s0_base", dt)
    m0_v = LIRVar("m0", dt)
    p0_raw_v = LIRVar("p0_raw", dt)
    p0_v = LIRVar("p0", dt)
    cp0_v = LIRVar("cp0", dt)
    sp0_v = LIRVar("sp0", dt)
    a0_v = LIRVar("a0", dt)
    m1_v = LIRVar("m1", dt)
    p1_raw_v = LIRVar("p1_raw", dt)
    p1_v = LIRVar("p1", dt)
    cp1_v = LIRVar("cp1", dt)
    sp1_v = LIRVar("sp1", dt)
    a1_v = LIRVar("a1", dt)
    r2_j0_v = LIRVar("r2_j0", dt)
    r2_y0_v = LIRVar("r2_y0", dt)
    r2_j1_v = LIRVar("r2_j1", dt)
    r2_y1_v = LIRVar("r2_y1", dt)

    r2_stmts: tuple[LIRStmt, ...] = (
        LIRLet("inv_x", _div(_fconst(1.0, dt), xi, dt), dt),
        LIRLet(
            "u2",
            _sub(
                _mul(_fconst(128.0, dt), _mul(inv_x_v, inv_x_v, dt), dt),
                _fconst(1.0, dt),
                dt,
            ),
            dt,
        ),
        LIRLet("amp", LIRCall("sqrt", (_mul(two_over_pi, inv_x_v, dt),), dt), dt),
        LIRLet("cx", LIRCall("cos", (xi,), dt), dt),
        LIRLet("sx", LIRCall("sin", (xi,), dt), dt),
        # e^{i(x - pi/4)} = ((cos x + sin x) + i (sin x - cos x)) / sqrt(2)
        LIRLet("c0_base", _mul(inv_sqrt2, _add(cx_v, sx_v, dt), dt), dt),
        LIRLet("s0_base", _mul(inv_sqrt2, _sub(sx_v, cx_v, dt), dt), dt),
        *_emit_clenshaw_const(_C_M0, u2_v, "m0", dt, prefix="cm0"),
        *_emit_clenshaw_const(_C_P0, u2_v, "p0_raw", dt, prefix="cp0"),
        LIRLet("p0", _mul(p0_raw_v, inv_x_v, dt), dt),
        LIRLet("cp0", LIRCall("cos", (p0_v,), dt), dt),
        LIRLet("sp0", LIRCall("sin", (p0_v,), dt), dt),
        LIRLet("a0", _mul(amp_v, m0_v, dt), dt),
        LIRLet(
            "r2_j0",
            _mul(
                a0_v,
                _sub(_mul(c0_base_v, cp0_v, dt), _mul(s0_base_v, sp0_v, dt), dt),
                dt,
            ),
            dt,
        ),
        LIRLet(
            "r2_y0",
            _mul(
                a0_v,
                _add(_mul(s0_base_v, cp0_v, dt), _mul(c0_base_v, sp0_v, dt), dt),
                dt,
            ),
            dt,
        ),
        # e^{i(x - 3*pi/4)} = -i * e^{i(x - pi/4)} = s0_base - i * c0_base
        *_emit_clenshaw_const(_C_M1, u2_v, "m1", dt, prefix="cm1"),
        *_emit_clenshaw_const(_C_P1, u2_v, "p1_raw", dt, prefix="cp1"),
        LIRLet("p1", _mul(p1_raw_v, inv_x_v, dt), dt),
        LIRLet("cp1", LIRCall("cos", (p1_v,), dt), dt),
        LIRLet("sp1", LIRCall("sin", (p1_v,), dt), dt),
        LIRLet("a1", _mul(amp_v, m1_v, dt), dt),
        LIRLet(
            "r2_j1",
            _mul(
                a1_v,
                _add(_mul(s0_base_v, cp1_v, dt), _mul(c0_base_v, sp1_v, dt), dt),
                dt,
            ),
            dt,
        ),
        LIRLet(
            "r2_y1",
            _mul(
                a1_v,
                _sub(_mul(s0_base_v, sp1_v, dt), _mul(c0_base_v, cp1_v, dt), dt),
                dt,
            ),
            dt,
        ),
        *_emit_stores(r2_j0_v, r2_j1_v, r2_y0_v, r2_y1_v),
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
                body=(
                    LIRLet("xi", LIRLoad("x", (i_v,), dt), dt),
                    LIRIf(
                        cond=LIRBinary("<=", xi, _fconst(8.0, dt), BOOL),
                        then_body=r1_stmts,
                        else_body=r2_stmts,
                    ),
                ),
            ),
        ),
    )
    return _verify_generated(kernel)
