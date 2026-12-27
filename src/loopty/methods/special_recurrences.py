# SPDX-License-Identifier: MIT
"""Register-resident 3-term special-function recurrence LIR kernels.

Provides zero-``loopy`` :class:`~loopty.ir.lir.LIRKernel` generators for the
core multipole, target-specific ``O(p)``, and kernel-independent FMM inner
recurrences:

1. :func:`make_legendre_pl_eval_kernel`: evaluates
   ``sum_{l=0}^p c_l P_l(t_i)`` (and optionally ``sum_{l=0}^p c_l P_l'(t_i)``)
   using register-resident scalar recurrences with a pole-safe derivative
   recurrence ``P_l'(t) = t P_{l-1}'(t) + l P_{l-1}(t)`` (division-free at
   ``t = +/- 1``).
2. :func:`make_gegenbauer_cl_eval_kernel`: evaluates
   ``sum_{l=0}^p c_l C_l^{(alpha)}(t_i)`` in registers for fractional-power
   kernels.
3. :func:`make_modified_bessel_ik_ratio_kernel`: evaluates modified spherical
   Bessel functions ``i_l(x_i)`` and ``k_l(x_i)`` for ``l = 0 .. p`` via
   unconditionally stable downward ratio recurrence for ``i_l`` (Miller
   continued fraction in a single scalar register, zero scratch arrays) and
   upward 3-term recurrence for ``k_l``.
4. :func:`make_cartesian_solid_harmonics_kernel`: evaluates trig-free Cartesian
   regular solid harmonics ``R_{lm}(x_i, y_i, z_i)`` for ``0 <= m <= l <= p``
   with zero ``sin``/``cos``/``atan2``/``sqrt`` calls at runtime, immune to
   vertical ``z``-axis (``sin(theta) = 0``) and origin singularities.

Design invariants:
- **Zero ``loopy`` imports** (eager or lazy) and **zero eager ``islpy`` /
  ``scipy`` / ``numpy`` imports**.
- Every generated :class:`~loopty.ir.lir.LIRKernel` passes
  :func:`~loopty.ir.lir.verify_lir`, compiles cleanly via
  :func:`~loopty.ir.lir.emit_c`, and bundles directly into self-contained
  native libraries via :func:`~loopty.backends.aot.build_library` (including
  Proof L3 plain-C99 readback checking).
"""

from __future__ import annotations

import math
from typing import Literal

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
    verify_lir,
)

__all__ = [
    "make_cartesian_solid_harmonics_kernel",
    "make_gegenbauer_cl_eval_kernel",
    "make_legendre_pl_eval_kernel",
    "make_modified_bessel_ik_ratio_kernel",
    "solid_harmonic_count",
    "solid_harmonic_index",
]


def _validate_order_p(order_p: int) -> int:
    if isinstance(order_p, bool) or not isinstance(order_p, int) or order_p < 0:
        raise ValueError(f"order_p must be a non-negative integer, got {order_p!r}")
    return order_p


def _validate_float_dtype(dtype: LIRType) -> LIRType:
    if not isinstance(dtype, LIRType) or not dtype.is_float or dtype.is_vector:
        raise ValueError(f"Expected scalar floating LIRType (F32/F64), got {dtype!r}")
    return dtype


def _fconst(value: float, dtype: LIRType) -> LIRConst:
    return LIRConst(float(value), dtype)


def _add(a: LIRExpr, b: LIRExpr, dtype: LIRType) -> LIRBinary:
    return LIRBinary("+", a, b, dtype)


def _sub(a: LIRExpr, b: LIRExpr, dtype: LIRType) -> LIRBinary:
    return LIRBinary("-", a, b, dtype)


def _mul(a: LIRExpr, b: LIRExpr, dtype: LIRType) -> LIRBinary:
    return LIRBinary("*", a, b, dtype)


def _div(a: LIRExpr, b: LIRExpr, dtype: LIRType) -> LIRBinary:
    return LIRBinary("/", a, b, dtype)


def _verify_generated(kernel: LIRKernel) -> LIRKernel:
    errors = verify_lir(kernel)
    if errors:
        joined = "; ".join(errors)
        raise RuntimeError(
            f"Internal LIR verification failed for {kernel.name!r}: {joined}"
        )
    return kernel


def solid_harmonic_count(order_p: int) -> int:
    """Return the number of packed ``(l, m)`` modes with ``0 <= m <= l <= order_p``."""
    p = _validate_order_p(order_p)
    return (p + 1) * (p + 2) // 2


def solid_harmonic_index(l: int, m: int) -> int:  # noqa: E741
    """Return packed triangular index ``l * (l + 1) // 2 + m`` for ``0 <= m <= l``."""
    if (
        isinstance(l, bool)
        or isinstance(m, bool)
        or not isinstance(l, int)
        or not isinstance(m, int)
    ):
        raise ValueError(f"l and m must be integers, got ({l!r}, {m!r})")
    if l < 0 or m < 0 or m > l:
        raise ValueError(f"Expected 0 <= m <= l, got (l={l}, m={m})")
    return l * (l + 1) // 2 + m


# ---------------------------------------------------------------------------
# 1. Legendre Series Evaluation (with optional pole-safe derivative)
# ---------------------------------------------------------------------------


def make_legendre_pl_eval_kernel(
    order_p: int,
    *,
    with_deriv: bool = False,
    parallel: bool = True,
    dtype: LIRType = F64,
    name: str | None = None,
) -> LIRKernel:
    """Generate a register-resident Legendre series evaluation :class:`LIRKernel`.

    Evaluates, for every ``i in [0, n)``:

    .. math::

        \\text{out}[i] = \\sum_{l=0}^{p} c_l P_l(t_i),

    and when ``with_deriv=True`` also evaluates the derivative series:

    .. math::

        \\text{dout}[i] = \\sum_{l=0}^{p} c_l P_l'(t_i)

    using the division-free, pole-safe recurrence
    ``P_l'(t) = t P_{l-1}'(t) + l P_{l-1}(t)`` (exact at ``t = +/- 1``).

    All recurrence state (``p0, p1, p2, acc`` and optional ``dp1, dp2, dacc``)
    lives purely in scalar registers (zero heap or stack arrays), with an
    OpenMP-parallel outer loop over ``i`` when ``parallel=True``.

    Parameters
    ----------
    order_p:
        Maximum Legendre degree ``p >= 0``. ``coeffs`` has length ``p + 1``.
    with_deriv:
        If True, also compute the derivative sum into output buffer ``dout``.
    parallel:
        Mark the outer point loop ``LIRFor(..., parallel=True)`` for OpenMP.
    dtype:
        Scalar floating type (:data:`~loopty.ir.lir.F64` or ``F32``).
    name:
        Optional exported C symbol name.
    """
    p = _validate_order_p(order_p)
    dt = _validate_float_dtype(dtype)
    kname = (
        name
        if name is not None
        else (
            f"legendre_pl_deriv_eval_p{p}"
            if with_deriv
            else f"legendre_pl_eval_p{p}"
        )
    )

    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    ncoeffs = LIRConst(p + 1, I64)

    params: list[LIRParam] = [
        LIRParam("t", dt, shape=(n_var,), readonly=True),
        LIRParam("coeffs", dt, shape=(ncoeffs,), readonly=True),
        LIRParam("out", dt, shape=(n_var,), readonly=False),
    ]
    if with_deriv:
        params.append(LIRParam("dout", dt, shape=(n_var,), readonly=False))
    params.append(LIRParam("n", I64))

    body: list[LIRStmt] = [
        LIRLet("ti", LIRLoad("t", (i_var,), dt), dt),
        LIRAlloc(
            "p0",
            dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=_fconst(1.0, dt),
        ),
        LIRAlloc(
            "acc",
            dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=LIRLoad("coeffs", (LIRConst(0, I64),), dt),
        ),
    ]
    ti = LIRVar("ti", dt)
    p0_v = LIRVar("p0", dt)
    acc_v = LIRVar("acc", dt)

    if with_deriv:
        body.append(
            LIRAlloc(
                "dacc",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=_fconst(0.0, dt),
            )
        )
    dacc_v = LIRVar("dacc", dt)

    if p >= 1:
        body.append(
            LIRAlloc(
                "p1",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=ti,
            )
        )
        p1_v = LIRVar("p1", dt)
        c1 = LIRLoad("coeffs", (LIRConst(1, I64),), dt)
        body.append(
            LIRStore(
                "acc",
                (),
                _mul(c1, p1_v, dt),
                address_space=AddressSpace.PRIVATE,
                op="+",
            )
        )
        if with_deriv:
            body.append(
                LIRAlloc(
                    "dp1",
                    dt,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=_fconst(1.0, dt),
                )
            )
            body.append(
                LIRStore(
                    "dacc",
                    (),
                    c1,
                    address_space=AddressSpace.PRIVATE,
                    op="+",
                )
            )

    if p >= 2:
        body.append(
            LIRAlloc(
                "p2",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=_fconst(0.0, dt),
            )
        )
        p1_v = LIRVar("p1", dt)
        p2_v = LIRVar("p2", dt)
        if with_deriv:
            body.append(
                LIRAlloc(
                    "dp2",
                    dt,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=_fconst(0.0, dt),
                )
            )
        dp1_v = LIRVar("dp1", dt)
        dp2_v = LIRVar("dp2", dt)

        for deg in range(2, p + 1):
            a_coeff = _fconst((2 * deg - 1) / deg, dt)
            b_coeff = _fconst((deg - 1) / deg, dt)
            # p2 = ((2*l - 1)/l) * t * p1 - ((l - 1)/l) * p0
            next_p = _sub(
                _mul(_mul(a_coeff, ti, dt), p1_v, dt),
                _mul(b_coeff, p0_v, dt),
                dt,
            )
            body.append(
                LIRStore("p2", (), next_p, address_space=AddressSpace.PRIVATE)
            )
            c_l = LIRLoad("coeffs", (LIRConst(deg, I64),), dt)
            body.append(
                LIRStore(
                    "acc",
                    (),
                    _mul(c_l, p2_v, dt),
                    address_space=AddressSpace.PRIVATE,
                    op="+",
                )
            )
            if with_deriv:
                # Pole-safe: P_l'(t) = t * P_{l-1}'(t) + l * P_{l-1}(t)
                next_dp = _add(
                    _mul(ti, dp1_v, dt),
                    _mul(_fconst(float(deg), dt), p1_v, dt),
                    dt,
                )
                body.append(
                    LIRStore("dp2", (), next_dp, address_space=AddressSpace.PRIVATE)
                )
                body.append(
                    LIRStore(
                        "dacc",
                        (),
                        _mul(c_l, dp2_v, dt),
                        address_space=AddressSpace.PRIVATE,
                        op="+",
                    )
                )
                body.append(
                    LIRStore("dp1", (), dp2_v, address_space=AddressSpace.PRIVATE)
                )
            body.append(LIRStore("p0", (), p1_v, address_space=AddressSpace.PRIVATE))
            body.append(LIRStore("p1", (), p2_v, address_space=AddressSpace.PRIVATE))

    body.append(LIRStore("out", (i_var,), acc_v))
    if with_deriv:
        body.append(LIRStore("dout", (i_var,), dacc_v))

    kernel = LIRKernel(
        name=kname,
        params=tuple(params),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_var,
                body=tuple(body),
                parallel=parallel,
            ),
        ),
    )
    return _verify_generated(kernel)


# ---------------------------------------------------------------------------
# 2. Gegenbauer (Ultraspherical) Series Evaluation
# ---------------------------------------------------------------------------


def make_gegenbauer_cl_eval_kernel(
    order_p: int,
    *,
    parallel: bool = True,
    dtype: LIRType = F64,
    name: str | None = None,
) -> LIRKernel:
    """Generate a register-resident Gegenbauer series :class:`LIRKernel`.

    Evaluates, for every ``i in [0, n)``:

    .. math::

        \\text{out}[i] = \\sum_{l=0}^{p} c_l C_l^{(\\alpha)}(t_i)

    using the exact 3-term scalar recurrence in registers (zero stack/heap
    arrays):

    .. math::

        C_0^{(\\alpha)}(t) = 1, \\quad
        C_1^{(\\alpha)}(t) = 2\\alpha t, \\quad
        C_l^{(\\alpha)}(t) = \\frac{2(l + \\alpha - 1)}{l} t C_{l-1}^{(\\alpha)}(t)
                           - \\frac{l + 2\\alpha - 2}{l} C_{l-2}^{(\\alpha)}(t).

    Parameters
    ----------
    order_p:
        Maximum degree ``p >= 0``. ``coeffs`` has length ``p + 1``.
    parallel:
        Mark the outer point loop ``LIRFor(..., parallel=True)`` for OpenMP.
    dtype:
        Scalar floating type (:data:`~loopty.ir.lir.F64` or ``F32``).
    name:
        Optional exported C symbol name.
    """
    p = _validate_order_p(order_p)
    dt = _validate_float_dtype(dtype)
    kname = name if name is not None else f"gegenbauer_cl_eval_p{p}"

    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    alpha_v = LIRVar("alpha", dt)
    ncoeffs = LIRConst(p + 1, I64)

    params = (
        LIRParam("t", dt, shape=(n_var,), readonly=True),
        LIRParam("coeffs", dt, shape=(ncoeffs,), readonly=True),
        LIRParam("alpha", dt),
        LIRParam("out", dt, shape=(n_var,), readonly=False),
        LIRParam("n", I64),
    )

    body: list[LIRStmt] = [
        LIRLet("ti", LIRLoad("t", (i_var,), dt), dt),
        LIRLet("two_alpha", _mul(_fconst(2.0, dt), alpha_v, dt), dt),
        LIRAlloc(
            "c0",
            dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=_fconst(1.0, dt),
        ),
        LIRAlloc(
            "acc",
            dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=LIRLoad("coeffs", (LIRConst(0, I64),), dt),
        ),
    ]
    ti = LIRVar("ti", dt)
    two_alpha = LIRVar("two_alpha", dt)
    c0_v = LIRVar("c0", dt)
    acc_v = LIRVar("acc", dt)

    if p >= 1:
        body.append(
            LIRAlloc(
                "c1",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=_mul(two_alpha, ti, dt),
            )
        )
        c1_v = LIRVar("c1", dt)
        body.append(
            LIRStore(
                "acc",
                (),
                _mul(LIRLoad("coeffs", (LIRConst(1, I64),), dt), c1_v, dt),
                address_space=AddressSpace.PRIVATE,
                op="+",
            )
        )

    if p >= 2:
        body.append(
            LIRAlloc(
                "c2",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=_fconst(0.0, dt),
            )
        )
        c1_v = LIRVar("c1", dt)
        c2_v = LIRVar("c2", dt)

        for deg in range(2, p + 1):
            inv_l = _fconst(1.0 / deg, dt)
            # (2 * (l - 1 + alpha) / l) = (2*(l - 1) + 2*alpha) * (1/l)
            a_term = _mul(
                _add(_fconst(float(2 * (deg - 1)), dt), two_alpha, dt),
                inv_l,
                dt,
            )
            # ((l - 2 + 2*alpha) / l)
            b_term = _mul(
                _add(_fconst(float(deg - 2), dt), two_alpha, dt),
                inv_l,
                dt,
            )
            next_c = _sub(
                _mul(_mul(a_term, ti, dt), c1_v, dt),
                _mul(b_term, c0_v, dt),
                dt,
            )
            body.append(
                LIRStore("c2", (), next_c, address_space=AddressSpace.PRIVATE)
            )
            body.append(
                LIRStore(
                    "acc",
                    (),
                    _mul(LIRLoad("coeffs", (LIRConst(deg, I64),), dt), c2_v, dt),
                    address_space=AddressSpace.PRIVATE,
                    op="+",
                )
            )
            body.append(LIRStore("c0", (), c1_v, address_space=AddressSpace.PRIVATE))
            body.append(LIRStore("c1", (), c2_v, address_space=AddressSpace.PRIVATE))

    body.append(LIRStore("out", (i_var,), acc_v))

    kernel = LIRKernel(
        name=kname,
        params=params,
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_var,
                body=tuple(body),
                parallel=parallel,
            ),
        ),
    )
    return _verify_generated(kernel)


# ---------------------------------------------------------------------------
# 3. Modified Spherical Bessel i_l(x), k_l(x) Stable Ratio Recurrence
# ---------------------------------------------------------------------------


def make_modified_bessel_ik_ratio_kernel(
    order_p: int,
    *,
    extra_terms: int = 64,
    parallel: bool = True,
    dtype: LIRType = F64,
    name: str | None = None,
) -> LIRKernel:
    """Generate a stable register-resident modified spherical Bessel :class:`LIRKernel`.

    Evaluates modified spherical Bessel functions of the first and second kind,
    matching ``scipy.special.spherical_in(l, x)`` and
    ``scipy.special.spherical_kn(l, x)`` for ``l = 0, 1, ..., order_p`` at every
    point ``x[i] > 0``:

    - **``i_l(x)`` (downward continued-fraction ratio recurrence)**: starts at
      ``M = order_p + extra_terms`` with the asymptotic fixed-point ratio seed
      ``r_M = x / ((M + 0.5) + sqrt((M + 0.5)^2 + x^2))``, marches downward in
      a single scalar register via ``r_{m-1} = 1 / ((2m + 1)/x + r_m)`` across
      the ``extra_terms`` guard steps, stores ``r_l = i_{l+1}/i_l`` directly
      into ``i_out[i, l + 1]`` (zero scratch arrays!), computes ``i_0(x)`` via
      a Taylor branch for ``x < 1e-2`` and ``sinh(x)/x`` otherwise, and sweeps
      forward ``i_{l+1} = i_l * r_l`` in place.
    - **``k_l(x)`` (upward 3-term recurrence)**: unconditionally stable for all
      ``x > 0`` using 3 scalar registers ``k0, k1, k2``:
      ``k_0(x) = (pi / (2x)) exp(-x)``, ``k_1(x) = k_0(x) (1 + 1/x)``,
      ``k_{l+1}(x) = k_{l-1}(x) + ((2l + 1)/x) k_l(x)``.

    Parameters
    ----------
    order_p:
        Maximum Bessel order ``p >= 0``. Outputs have shape ``(n, p + 1)``.
    extra_terms:
        Number of downward Miller guard steps above ``order_p`` (default 64,
        achieving ``~1e-15`` relative accuracy across ``x in [1e-8, 100]``).
    parallel:
        Mark the outer point loop ``LIRFor(..., parallel=True)`` for OpenMP.
    dtype:
        Scalar floating type (:data:`~loopty.ir.lir.F64` or ``F32``).
    name:
        Optional exported C symbol name.
    """
    p = _validate_order_p(order_p)
    if (
        isinstance(extra_terms, bool)
        or not isinstance(extra_terms, int)
        or extra_terms < 1
    ):
        raise ValueError(f"extra_terms must be a positive integer, got {extra_terms!r}")
    dt = _validate_float_dtype(dtype)
    kname = name if name is not None else f"modified_bessel_ik_ratio_p{p}"

    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    norders = LIRConst(p + 1, I64)

    params = (
        LIRParam("x", dt, shape=(n_var,), readonly=True),
        LIRParam("i_out", dt, shape=(n_var, norders), readonly=False),
        LIRParam("k_out", dt, shape=(n_var, norders), readonly=False),
        LIRParam("n", I64),
    )

    xi = LIRVar("xi", dt)
    inv_x = LIRVar("inv_x", dt)
    x2 = LIRVar("x2", dt)
    i0_v = LIRVar("i0", dt)

    body: list[LIRStmt] = [
        LIRLet("xi", LIRLoad("x", (i_var,), dt), dt),
        LIRLet("inv_x", _div(_fconst(1.0, dt), xi, dt), dt),
        LIRLet("x2", _mul(xi, xi, dt), dt),
        LIRAlloc(
            "i0",
            dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=_fconst(1.0, dt),
        ),
        # Taylor expansion for small x < 1e-2 avoids cancellation in sinh(x)/x.
        LIRIf(
            cond=LIRBinary("<", xi, _fconst(1.0e-2, dt), BOOL),
            then_body=(
                LIRStore(
                    "i0",
                    (),
                    _add(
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
                    ),
                    address_space=AddressSpace.PRIVATE,
                ),
            ),
            else_body=(
                LIRStore(
                    "i0",
                    (),
                    _mul(LIRCall("sinh", (xi,), dt), inv_x, dt),
                    address_space=AddressSpace.PRIVATE,
                ),
            ),
        ),
        LIRStore("i_out", (i_var, LIRConst(0, I64)), i0_v),
    ]

    if p >= 1:
        top_m = p + extra_terms
        m_half = _fconst(float(top_m) + 0.5, dt)
        # Asymptotic fixed-point seed:
        # r_M = x / ((M + 0.5) + sqrt((M + 0.5)^2 + x^2))
        seed_expr = _div(
            xi,
            _add(
                m_half,
                LIRCall(
                    "sqrt",
                    (_add(_mul(m_half, m_half, dt), x2, dt),),
                    dt,
                ),
                dt,
            ),
            dt,
        )
        body.append(
            LIRAlloc(
                "ratio",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=seed_expr,
            )
        )
        ratio_v = LIRVar("ratio", dt)
        step_v = LIRVar("step", I64)
        # Guard downward steps: m = top_m - step, for step in [0, extra_terms)
        # => (2*m + 1) = (2*top_m + 1) - 2*step
        two_m_plus_1 = LIRCast(
            LIRBinary(
                "-",
                LIRConst(2 * top_m + 1, I64),
                LIRBinary("*", LIRConst(2, I64), step_v, I64),
                I64,
            ),
            dt,
        )
        body.append(
            LIRFor(
                "step",
                LIRConst(0, I64),
                LIRConst(extra_terms, I64),
                body=(
                    LIRStore(
                        "ratio",
                        (),
                        _div(
                            _fconst(1.0, dt),
                            _add(_mul(two_m_plus_1, inv_x, dt), ratio_v, dt),
                            dt,
                        ),
                        address_space=AddressSpace.PRIVATE,
                    ),
                ),
            )
        )
        # Store ratios r_l = i_{l+1} / i_l directly in i_out[i, l + 1]
        # for l = p - 1 down to 0 (no scratch buffer required).
        for deg in range(p - 1, -1, -1):
            body.append(
                LIRStore(
                    "ratio",
                    (),
                    _div(
                        _fconst(1.0, dt),
                        _add(
                            _mul(_fconst(float(2 * deg + 3), dt), inv_x, dt),
                            ratio_v,
                            dt,
                        ),
                        dt,
                    ),
                    address_space=AddressSpace.PRIVATE,
                )
            )
            body.append(LIRStore("i_out", (i_var, LIRConst(deg + 1, I64)), ratio_v))

        # Forward sweep in a single scalar register i_cur: i_{l+1} = i_l * r_l.
        body.append(
            LIRAlloc(
                "i_cur",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=i0_v,
            )
        )
        i_cur_v = LIRVar("i_cur", dt)
        for deg in range(p):
            idx_c = LIRConst(deg + 1, I64)
            body.append(
                LIRStore(
                    "i_cur",
                    (),
                    _mul(i_cur_v, LIRLoad("i_out", (i_var, idx_c), dt), dt),
                    address_space=AddressSpace.PRIVATE,
                )
            )
            body.append(LIRStore("i_out", (i_var, idx_c), i_cur_v))

    # Upward recurrence for k_l(x): unconditionally stable for all x > 0.
    half_pi = _fconst(0.5 * math.pi, dt)
    exp_neg_x = LIRCall("exp", (LIRBinary("-", _fconst(0.0, dt), xi, dt),), dt)
    body.append(
        LIRAlloc(
            "k0",
            dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=_mul(_mul(half_pi, exp_neg_x, dt), inv_x, dt),
        )
    )
    k0_v = LIRVar("k0", dt)
    body.append(LIRStore("k_out", (i_var, LIRConst(0, I64)), k0_v))

    if p >= 1:
        body.append(
            LIRAlloc(
                "k1",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=_mul(k0_v, _add(_fconst(1.0, dt), inv_x, dt), dt),
            )
        )
        k1_v = LIRVar("k1", dt)
        body.append(LIRStore("k_out", (i_var, LIRConst(1, I64)), k1_v))

    if p >= 2:
        body.append(
            LIRAlloc(
                "k2",
                dt,
                shape=(),
                address_space=AddressSpace.PRIVATE,
                init=_fconst(0.0, dt),
            )
        )
        k1_v = LIRVar("k1", dt)
        k2_v = LIRVar("k2", dt)
        for deg in range(1, p):
            # k_{l+1} = k_{l-1} + ((2*l + 1) / x) * k_l
            next_k = _add(
                k0_v,
                _mul(_mul(_fconst(float(2 * deg + 1), dt), inv_x, dt), k1_v, dt),
                dt,
            )
            body.append(
                LIRStore("k2", (), next_k, address_space=AddressSpace.PRIVATE)
            )
            body.append(LIRStore("k_out", (i_var, LIRConst(deg + 1, I64)), k2_v))
            body.append(LIRStore("k0", (), k1_v, address_space=AddressSpace.PRIVATE))
            body.append(LIRStore("k1", (), k2_v, address_space=AddressSpace.PRIVATE))

    kernel = LIRKernel(
        name=kname,
        params=params,
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_var,
                body=tuple(body),
                parallel=parallel,
            ),
        ),
    )
    return _verify_generated(kernel)


# ---------------------------------------------------------------------------
# 4. Trig-Free Cartesian Solid Harmonics R_{lm}(x, y, z)
# ---------------------------------------------------------------------------


def make_cartesian_solid_harmonics_kernel(
    order_p: int,
    *,
    normalization: Literal["orthonormal", "schmidt"] = "orthonormal",
    parallel: bool = True,
    dtype: LIRType = F64,
    name: str | None = None,
) -> LIRKernel:
    """Generate a trig-free Cartesian solid harmonics :class:`LIRKernel`.

    Evaluates regular solid harmonics ``R_l^m(x_i, y_i, z_i)`` for all packed
    non-negative orders ``0 <= m <= l <= order_p`` (stored at column index
    ``l * (l + 1) // 2 + m`` in ``out_re`` and ``out_im``) using **zero**
    trigonometric calls (``sin``/``cos``/``atan2``), **zero** divisions, and
    **zero** ``sqrt`` calls at runtime, keeping all recurrence state in scalar
    registers.

    Normalizations:
    - ``"orthonormal"`` (default):
      ``R_l^m(x, y, z) = r^l Y_l^m(theta, phi)``, matching
      ``r**l * scipy.special.sph_harm_y(l, m, theta, phi)`` (including
      Condon-Shortley phase ``(-1)^m``) while remaining exact on the vertical
      ``z``-axis ``(0, 0, +/- z)`` and at the origin ``(0, 0, 0)``.
    - ``"schmidt"``:
      ``sqrt(4 pi / (2l + 1)) * r^l Y_l^m(theta, phi)`` (FMM Racah/Schmidt
      normalization with ``R_0^0 = 1``).

    Negative ``m`` modes follow by conjugate symmetry
    ``R_l^{-m} = (-1)^m conj(R_l^m)``.
    """
    p = _validate_order_p(order_p)
    dt = _validate_float_dtype(dtype)
    if normalization not in ("orthonormal", "schmidt"):
        raise ValueError(
            f"normalization must be 'orthonormal' or 'schmidt', got {normalization!r}"
        )
    kname = name if name is not None else f"cartesian_solid_harmonics_p{p}"

    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    nmodes = solid_harmonic_count(p)
    nmodes_c = LIRConst(nmodes, I64)

    params = (
        LIRParam("x", dt, shape=(n_var,), readonly=True),
        LIRParam("y", dt, shape=(n_var,), readonly=True),
        LIRParam("z", dt, shape=(n_var,), readonly=True),
        LIRParam("out_re", dt, shape=(n_var, nmodes_c), readonly=False),
        LIRParam("out_im", dt, shape=(n_var, nmodes_c), readonly=False),
        LIRParam("n", I64),
    )

    xi = LIRVar("xi", dt)
    yi = LIRVar("yi", dt)
    zi = LIRVar("zi", dt)
    r2 = LIRVar("r2", dt)

    r00_const = (
        1.0 / math.sqrt(4.0 * math.pi)
        if normalization == "orthonormal"
        else 1.0
    )

    body: list[LIRStmt] = [
        LIRLet("xi", LIRLoad("x", (i_var,), dt), dt),
        LIRLet("yi", LIRLoad("y", (i_var,), dt), dt),
        LIRLet("zi", LIRLoad("z", (i_var,), dt), dt),
        LIRLet(
            "r2",
            _add(_add(_mul(xi, xi, dt), _mul(yi, yi, dt), dt), _mul(zi, zi, dt), dt),
            dt,
        ),
        LIRAlloc(
            "rmm_re",
            dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=_fconst(r00_const, dt),
        ),
        LIRAlloc(
            "rmm_im",
            dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=_fconst(0.0, dt),
        ),
    ]
    rmm_re = LIRVar("rmm_re", dt)
    rmm_im = LIRVar("rmm_im", dt)

    if p >= 1:
        for reg_name in (
            "next_re",
            "next_im",
            "r0_re",
            "r0_im",
            "r1_re",
            "r1_im",
            "r2_re",
            "r2_im",
        ):
            body.append(
                LIRAlloc(
                    reg_name,
                    dt,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=_fconst(0.0, dt),
                )
            )

    next_re = LIRVar("next_re", dt)
    next_im = LIRVar("next_im", dt)
    r0_re = LIRVar("r0_re", dt)
    r0_im = LIRVar("r0_im", dt)
    r1_re = LIRVar("r1_re", dt)
    r1_im = LIRVar("r1_im", dt)
    r2_re = LIRVar("r2_re", dt)
    r2_im = LIRVar("r2_im", dt)

    for m in range(p + 1):
        if m > 0:
            # Sectorial step: R_m^m = c_sec * (x + i y) * R_{m-1}^{m-1}
            if normalization == "orthonormal":
                c_sec = -math.sqrt((2 * m + 1) / (2 * m))
            else:
                c_sec = -math.sqrt((2 * m - 1) / (2 * m))
            c_sec_expr = _fconst(c_sec, dt)
            body.append(
                LIRStore(
                    "next_re",
                    (),
                    _mul(
                        c_sec_expr,
                        _sub(_mul(xi, rmm_re, dt), _mul(yi, rmm_im, dt), dt),
                        dt,
                    ),
                    address_space=AddressSpace.PRIVATE,
                )
            )
            body.append(
                LIRStore(
                    "next_im",
                    (),
                    _mul(
                        c_sec_expr,
                        _add(_mul(xi, rmm_im, dt), _mul(yi, rmm_re, dt), dt),
                        dt,
                    ),
                    address_space=AddressSpace.PRIVATE,
                )
            )
            body.append(
                LIRStore("rmm_re", (), next_re, address_space=AddressSpace.PRIVATE)
            )
            body.append(
                LIRStore("rmm_im", (), next_im, address_space=AddressSpace.PRIVATE)
            )

        idx_mm = LIRConst(solid_harmonic_index(m, m), I64)
        body.append(LIRStore("out_re", (i_var, idx_mm), rmm_re))
        body.append(LIRStore("out_im", (i_var, idx_mm), rmm_im))

        if m + 1 <= p:
            # Sub-sectorial step: R_{m+1}^m = c_sub * z * R_m^m
            c_sub = (
                math.sqrt(2 * m + 3)
                if normalization == "orthonormal"
                else math.sqrt(2 * m + 1)
            )
            c_sub_z = _mul(_fconst(c_sub, dt), zi, dt)
            body.append(
                LIRStore("r0_re", (), rmm_re, address_space=AddressSpace.PRIVATE)
            )
            body.append(
                LIRStore("r0_im", (), rmm_im, address_space=AddressSpace.PRIVATE)
            )
            body.append(
                LIRStore(
                    "r1_re",
                    (),
                    _mul(c_sub_z, r0_re, dt),
                    address_space=AddressSpace.PRIVATE,
                )
            )
            body.append(
                LIRStore(
                    "r1_im",
                    (),
                    _mul(c_sub_z, r0_im, dt),
                    address_space=AddressSpace.PRIVATE,
                )
            )
            idx_m1 = LIRConst(solid_harmonic_index(m + 1, m), I64)
            body.append(LIRStore("out_re", (i_var, idx_m1), r1_re))
            body.append(LIRStore("out_im", (i_var, idx_m1), r1_im))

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

                az = _mul(_fconst(a_lm, dt), zi, dt)
                br2 = _mul(_fconst(b_lm, dt), r2, dt)
                body.append(
                    LIRStore(
                        "r2_re",
                        (),
                        _sub(_mul(az, r1_re, dt), _mul(br2, r0_re, dt), dt),
                        address_space=AddressSpace.PRIVATE,
                    )
                )
                body.append(
                    LIRStore(
                        "r2_im",
                        (),
                        _sub(_mul(az, r1_im, dt), _mul(br2, r0_im, dt), dt),
                        address_space=AddressSpace.PRIVATE,
                    )
                )
                idx_lm = LIRConst(solid_harmonic_index(deg, m), I64)
                body.append(LIRStore("out_re", (i_var, idx_lm), r2_re))
                body.append(LIRStore("out_im", (i_var, idx_lm), r2_im))
                body.append(
                    LIRStore("r0_re", (), r1_re, address_space=AddressSpace.PRIVATE)
                )
                body.append(
                    LIRStore("r0_im", (), r1_im, address_space=AddressSpace.PRIVATE)
                )
                body.append(
                    LIRStore("r1_re", (), r2_re, address_space=AddressSpace.PRIVATE)
                )
                body.append(
                    LIRStore("r1_im", (), r2_im, address_space=AddressSpace.PRIVATE)
                )

    kernel = LIRKernel(
        name=kname,
        params=params,
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_var,
                body=tuple(body),
                parallel=parallel,
            ),
        ),
    )
    return _verify_generated(kernel)
