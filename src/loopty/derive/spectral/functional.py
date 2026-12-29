# ruff: noqa: F821
"""Declarative functional reductions for hypergeometric, Gamma, and Bessel."""

from __future__ import annotations

import math
from typing import Any, Literal

from loopty import Arr, Fin, Nat, Real, kernel
from loopty.derive.structured import DerivedKernel, _build_evidence
from loopty.math import erfc, exp, pow, sin, sqrt, where

from .ewald import (
    _INV_SQRT_PI,
    _PI,
    _TWO_PI,
    N,
)

# 2. functional_reduce (DLMF Ch. 5, 13, 15, 22, 25)
#    Kummer 1F1, Pfaff/Euler/Mobius 2F1, Gamma reflection & duplication,
#    and exponential_scale_factor (erfcx, scaled Bessel I_0)
# =========================================================================


@kernel
def _kummer_first_kernel(
    a: Real,
    b: Real,
    z: Arr[Fin[N], Real],
    max_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Kummer ``M(a, b, z) = exp(z) M(b - a, b, -z)`` for ``z < 0``."""
    term: Arr[Fin[1], Real]
    acc: Arr[Fin[1], Real]
    for i in Fin[N]:
        zi = z[i]
        neg = zi < 0.0
        a_eff = where(neg, b - a, a)
        z_eff = where(neg, -zi, zi)
        term[0] = 1.0
        acc[0] = 1.0
        for k in Fin[max_terms]:
            term[0] = term[0] * (a_eff + k) * z_eff / ((b + k) * (k + 1.0))
            acc[0] = acc[0] + term[0]
        out[i] = where(neg, exp(zi) * acc[0], acc[0])


@kernel
def _hypergeom_pfaff_kernel(
    a: Real,
    b: Real,
    c: Real,
    z: Arr[Fin[N], Real],
    max_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Pfaff transformation ``_2F_1(a,b;c;z) = (1-z)^{-a} _2F_1(a,c-b;c;z/(z-1))``."""
    term: Arr[Fin[1], Real]
    acc: Arr[Fin[1], Real]
    for i in Fin[N]:
        zi = z[i]
        use_pfaff = zi < 0.0
        b_eff = where(use_pfaff, c - b, b)
        w = where(use_pfaff, zi / (zi - 1.0), zi)
        pref = where(use_pfaff, pow(1.0 - zi, -a), 1.0)
        term[0] = 1.0
        acc[0] = 1.0
        for k in Fin[max_terms]:
            term[0] = term[0] * (a + k) * (b_eff + k) * w / ((c + k) * (k + 1.0))
            acc[0] = acc[0] + term[0]
        out[i] = pref * acc[0]


@kernel
def _hypergeom_euler_kernel(
    a: Real,
    b: Real,
    c: Real,
    z: Arr[Fin[N], Real],
    max_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Euler transformation ``_2F_1(a,b;c;z) = (1-z)^{c-a-b} _2F_1(c-a,c-b;c;z)``."""
    term: Arr[Fin[1], Real]
    acc: Arr[Fin[1], Real]
    for i in Fin[N]:
        zi = z[i]
        a1 = c - a
        b1 = c - b
        pref = pow(1.0 - zi, c - a - b)
        term[0] = 1.0
        acc[0] = 1.0
        for k in Fin[max_terms]:
            term[0] = term[0] * (a1 + k) * (b1 + k) * zi / ((c + k) * (k + 1.0))
            acc[0] = acc[0] + term[0]
        out[i] = pref * acc[0]


def _lanczos_gamma_expr(z: Any) -> Any:
    """Lanczos g=7, n=9 approximation for ``Gamma(z)`` on ``Re(z) >= 0.5``."""
    coeffs = (
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    )
    zm1 = z - 1.0
    x = coeffs[0]
    for idx in range(1, len(coeffs)):
        x = x + coeffs[idx] / (zm1 + float(idx))
    t = zm1 + 7.5
    return math.sqrt(_TWO_PI) * pow(t, zm1 + 0.5) * exp(-t) * x


def _gamma_refl_expr(z: Any) -> Any:
    """Reflection-safe ``Gamma(z)`` expression for non-integer real ``z``."""
    g_hi = _lanczos_gamma_expr(where(z >= 0.5, z, 1.0 - z))
    s_pi = where(z >= 0.5, 1.0, sin(_PI * z))
    return where(z >= 0.5, g_hi, _PI / (s_pi * g_hi))


@kernel
def _hypergeom_mobius_kernel(
    a: Real,
    b: Real,
    c: Real,
    z: Arr[Fin[N], Real],
    max_terms: Nat,
    out: Arr[Fin[N], Real],
):
    """Full Möbius reduction for ``_2F_1(a, b; c; z)`` mapping real ``z < 1``
    into ``|w| <= 0.5`` via Pfaff + DLMF §15.8.4 ``(1 - u)`` connection.
    """
    t1: Arr[Fin[1], Real]
    s1: Arr[Fin[1], Real]
    t2: Arr[Fin[1], Real]
    s2: Arr[Fin[1], Real]

    for i in Fin[N]:
        zi = z[i]
        neg = zi < 0.0
        b_eff = where(neg, c - b, b)
        u = where(neg, zi / (zi - 1.0), zi)
        pfaff_pref = where(neg, pow(1.0 - zi, -a), 1.0)

        high = u > 0.5
        w = where(high, 1.0 - u, u)

        c1 = where(high, a + b_eff - c + 1.0, c)
        t1[0] = 1.0
        s1[0] = 1.0
        for k in Fin[max_terms]:
            t1[0] = t1[0] * (a + k) * (b_eff + k) * w / ((c1 + k) * (k + 1.0))
            s1[0] = s1[0] + t1[0]

        a2 = c - a
        b2 = c - b_eff
        c2 = c - a - b_eff + 1.0
        t2[0] = 1.0
        s2[0] = 1.0
        for k in Fin[max_terms]:
            t2[0] = t2[0] * (a2 + k) * (b2 + k) * w / ((c2 + k) * (k + 1.0))
            s2[0] = s2[0] + t2[0]

        d_ab = c - a - b_eff
        gc_val = _gamma_refl_expr(c)
        coeff1 = (gc_val * _gamma_refl_expr(d_ab)) / (
            _gamma_refl_expr(a2) * _gamma_refl_expr(b2)
        )
        coeff2 = (gc_val * _gamma_refl_expr(-d_ab)) / (
            _gamma_refl_expr(a) * _gamma_refl_expr(b_eff)
        )
        w_safe = where(w > 0.0, w, 1.0)
        high_val = coeff1 * s1[0] + coeff2 * pow(w_safe, d_ab) * s2[0]
        out[i] = pfaff_pref * where(high, high_val, s1[0])


@kernel
def _gamma_reflection_kernel(z: Arr[Fin[N], Real], out: Arr[Fin[N], Real]):
    """Gamma function via Euler reflection ``Gamma(z) Gamma(1-z) = pi / sin(pi z)``."""
    for i in Fin[N]:
        out[i] = _gamma_refl_expr(z[i])


@kernel
def _gamma_duplication_kernel(z: Arr[Fin[N], Real], out: Arr[Fin[N], Real]):
    """Legendre duplication ``Gamma(2z) = 2^{2z-1} pi^{-1/2} Gamma(z) Gamma(z+1/2)``."""
    for i in Fin[N]:
        zi = z[i]
        out[i] = (
            pow(2.0, 2.0 * zi - 1.0)
            * _INV_SQRT_PI
            * _gamma_refl_expr(zi)
            * _gamma_refl_expr(zi + 0.5)
        )


@kernel
def _erfcx_scaled_kernel(x: Arr[Fin[N], Real], out: Arr[Fin[N], Real]):
    """Overflow-free ``erfcx(x) = exp(x^2) * erfc(x)`` via Laplace CF (DLMF §7.9.3)."""
    denom: Arr[Fin[1], Real]
    depth = 28
    for i in Fin[N]:
        xi = x[i]
        large = xi > 4.0
        x_lo = where(large, 0.0, xi)
        direct_val = exp(x_lo * x_lo) * erfc(x_lo)

        x_hi = where(large, xi, 4.0)
        denom[0] = x_hi
        # Symbolic-style single loop using 28-step CF (no branches inside)
        for t in Fin.unrolled(depth):
            k = depth - t
            denom[0] = x_hi + (0.5 * k) / denom[0]
        cf_val = _INV_SQRT_PI / denom[0]
        out[i] = where(large, cf_val, direct_val)


@kernel
def _bessel_i0e_scaled_kernel(
    x: Arr[Fin[N], Real],
    out: Arr[Fin[N], Real],
    series_terms: Nat,
):
    """Overflow-free scaled modified Bessel ``exp(-|x|) * I_0(x)``."""
    term: Arr[Fin[1], Real]
    acc: Arr[Fin[1], Real]
    asym_t: Arr[Fin[1], Real]
    asym_s: Arr[Fin[1], Real]
    for i in Fin[N]:
        ax = abs(x[i])
        large = ax > 15.0

        ax_lo = where(large, 1.0, ax)
        q2 = 0.25 * ax_lo * ax_lo
        term[0] = 1.0
        acc[0] = 1.0
        for k in Fin[series_terms]:
            term[0] = term[0] * q2 / ((k + 1.0) * (k + 1.0))
            acc[0] = acc[0] + term[0]
        small_val = exp(-ax_lo) * acc[0]

        ax_hi = where(large, ax, 15.0)
        inv_8x = 1.0 / (8.0 * ax_hi)
        asym_t[0] = 1.0
        asym_s[0] = 1.0
        for k in Fin[14]:
            odd = 2.0 * k + 1.0
            asym_t[0] = asym_t[0] * (odd * odd) * inv_8x / (k + 1.0)
            asym_s[0] = asym_s[0] + asym_t[0]
        large_val = asym_s[0] / sqrt(_TWO_PI * ax_hi)
        out[i] = where(large, large_val, small_val)


def functional_reduce(
    target: Any = None,
    *,
    rule: Literal[
        "kummer_first",
        "hypergeom_pfaff",
        "hypergeom_euler",
        "hypergeom_mobius",
        "gamma_reflection",
        "gamma_duplication",
        "exponential_scale_factor",
    ] = "kummer_first",
    max_terms: int = 80,
    func: Literal["erfcx", "bessel_i0e"] = "erfcx",
) -> DerivedKernel:
    """Derive a domain-reduced special-function kernel via functional identities.

    Implements DLMF Ch. 5 (§5.5), Ch. 7 (§7.9), Ch. 13 (§13.2(vii)), and
    Ch. 15 (§15.8) at soundness tier ``AccuracyRescue``.
    """
    if rule == "kummer_first":
        kern = _kummer_first_kernel
        stmt = (
            "Kummer first transformation M(a, b, z) = exp(z) M(b-a, b, -z) "
            "eliminates alternating-sign cancellation for z < 0"
        )
        summary = "Kummer first transformation M(a,b,z) -> exp(z) M(b-a,b,-z)"
    elif rule == "hypergeom_pfaff":
        kern = _hypergeom_pfaff_kernel
        stmt = (
            "Pfaff transformation _2F_1(a,b;c;z) = (1-z)^{-a} _2F_1(a,c-b;c;z/(z-1)) "
            "maps negative z into (0, 1)"
        )
        summary = "Gauss 2F1 Pfaff Möbius reduction z -> z/(z-1)"
    elif rule == "hypergeom_euler":
        kern = _hypergeom_euler_kernel
        stmt = (
            "Euler transformation _2F_1(a,b;c;z) = (1-z)^{c-a-b} _2F_1(c-a,c-b;c;z)"
        )
        summary = "Gauss 2F1 Euler transformation"
    elif rule == "hypergeom_mobius":
        kern = _hypergeom_mobius_kernel
        stmt = (
            "Combined Pfaff + (1-u) linear Möbius reduction maps all real z < 1 "
            "into series disk |w| <= 0.5"
        )
        summary = "Gauss 2F1 full Möbius reduction into |w| <= 0.5"
    elif rule == "gamma_reflection":
        kern = _gamma_reflection_kernel
        stmt = (
            "Euler reflection Gamma(z) Gamma(1-z) = pi / sin(pi z) maps z < 0.5 "
            "to z >= 0.5"
        )
        summary = "Gamma reflection domain reduction"
    elif rule == "gamma_duplication":
        kern = _gamma_duplication_kernel
        stmt = (
            "Legendre duplication Gamma(2z) = 2^{2z-1} pi^{-1/2} Gamma(z) Gamma(z+1/2)"
        )
        summary = "Gamma Legendre duplication reduction"
    elif rule == "exponential_scale_factor":
        if func == "erfcx":
            kern = _erfcx_scaled_kernel
            stmt = (
                "Symbolic cancellation of exp(+x^2)*erfc(x) via Laplace continued "
                "fraction avoids inf * 0 = NaN overflow for x > 26"
            )
            summary = "Overflow-free scaled erfcx(x) = exp(x^2) erfc(x)"
        elif func == "bessel_i0e":
            kern = _bessel_i0e_scaled_kernel
            stmt = (
                "Symbolic cancellation of exp(-|x|)*I_0(x) via Hankel asymptotic "
                "expansion avoids overflow for |x| > 700"
            )
            summary = "Overflow-free scaled Bessel exp(-|x|) I_0(x)"
        else:
            raise ValueError(
                f"unknown exponential_scale_factor func {func!r}; "
                "expected 'erfcx' or 'bessel_i0e'"
            )
    else:
        raise ValueError(f"unknown functional_reduce rule {rule!r}")

    meta = {
        "rule": rule,
        "func": func if rule == "exponential_scale_factor" else None,
        "max_terms": int(max_terms),
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="functional_reduce",
        tier="AccuracyRescue",
        statement=stmt,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
    )
    return DerivedKernel(kernel=kern, evidence=ev, auxiliary=meta)
