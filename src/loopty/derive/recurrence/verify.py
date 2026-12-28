"""Recurrence and polynomial-scheme verification (SymPy CAS + lanky.induction)."""

from __future__ import annotations

import math
from typing import Any, Literal

from loopty.derive._core import DerivationRefusal

from .families import (
    AssocLegendreP,
    ChebyshevT,
    ChebyshevU,
    FourierCosSin,
    LegendreP,
    LegendreQ,
    MonomialPower,
    RecurrenceFamily,
    SphericalBesselI,
    SphericalBesselK,
    _cas_verify_assoc_legendre_p,
    _cas_verify_chebyshev_t,
    _cas_verify_chebyshev_u,
    _cas_verify_fourier,
    _cas_verify_legendre_p,
    _cas_verify_legendre_q,
    _cas_verify_monomial,
    _cas_verify_spherical_bessel_i,
    _cas_verify_spherical_bessel_k,
    _lanky_case_monomial,
)

# ---------------------------------------------------------------------------
# Verification engine (verify="cas" default, verify="lean" via lanky.induction)
# ---------------------------------------------------------------------------


def _run_lean_case_check(case: Any, label: str) -> dict[str, Any]:
    """What ``lanky.induction.find_certificate`` found for ``case``.

    Lean is not asked, so this is no proof and it raises no status.
    """
    from lanky.induction import find_certificate

    cert = find_certificate(case)
    if not cert:
        raise DerivationRefusal(
            f"{label}: lanky.induction could not find an algebraic induction "
            "certificate for verify='lean'"
        )
    cert_repr = [
        {
            "lemma": u.lemma,
            "arguments": [str(a) for a in u.arguments],
            "multiplier": str(u.multiplier),
        }
        for u in cert
    ]
    prov: dict[str, Any] = {
        "lanky_induction_certificate": cert_repr,
        "lanky_certificate_uses": len(cert),
        "lean_ran": False,
        "lean_note": (
            f"lanky.induction found a certificate that two sequences with the "
            f"recurrence of {case.name!r} for {label} stay equal; Lean did not run"
        ),
    }

    # If LeanOracle (lanky[lean] + lean_interact) is available, record availability.
    try:
        from lanky.oracles.lean import LeanOracle

        oracle = LeanOracle()
        avail, reason = oracle.availability()
        prov["lean_oracle_available"] = bool(avail)
        if not avail:
            prov["lean_oracle_note"] = reason
    except Exception as exc:  # noqa: BLE001
        prov["lean_oracle_available"] = False
        prov["lean_oracle_note"] = str(exc)

    return prov


#: The verifiers whose work loopty knows: each simplifies the recurrence by SymPy.
_SYMPY_VERIFIERS = (
    _cas_verify_monomial,
    _cas_verify_fourier,
    _cas_verify_chebyshev_t,
    _cas_verify_chebyshev_u,
    _cas_verify_legendre_p,
    _cas_verify_assoc_legendre_p,
    _cas_verify_spherical_bessel_k,
    _cas_verify_spherical_bessel_i,
    _cas_verify_legendre_q,
)

#: The families whose recurrences those checks are written for.
_BUILT_IN_FAMILIES = (
    MonomialPower,
    FourierCosSin,
    ChebyshevT,
    ChebyshevU,
    LegendreP,
    AssocLegendreP,
    SphericalBesselK,
    SphericalBesselI,
    LegendreQ,
)


def _is_built_in(family: RecurrenceFamily) -> bool:
    """Whether ``family`` is loopty's own, with every coefficient as it was."""
    return family in _BUILT_IN_FAMILIES


def _not_the_built_in(family: RecurrenceFamily) -> str:
    return (
        "loopty checks its built-in recurrences only, and this family "
        f"({family.name}) is not one of them"
    )


def _verify_family(
    family: RecurrenceFamily,
    verify: Literal["cas", "lean"],
) -> tuple[str, str | None, dict[str, Any]]:
    """What is known of a :class:`RecurrenceFamily`: a status, by whom, and the words.

    SymPy simplifies the recurrence of a built-in family, which is ``decided`` by a
    heuristic. Without SymPy a few of them are tested at sample points. The rest,
    and a custom family, are taken as given.
    """
    if verify not in ("cas", "lean"):
        raise ValueError(f"verify must be 'cas' or 'lean', got {verify!r}")

    prov: dict[str, Any] = {"family": family.name, "verify": verify}
    status, decided_by = "assumed", None
    if family.cas_verifier is None:
        prov["reason"] = f"{family.name} has no verifier, so its recurrence is taken"
        prov["cas_summary"] = f"the custom family {family.name} was not checked"
    elif family.cas_verifier in _SYMPY_VERIFIERS and not _is_built_in(family):
        # the verifier would check the built-in coefficients, and not these
        prov["reason"] = _not_the_built_in(family)
        prov["cas_summary"] = f"the changed family {family.name} was not checked"
    else:
        try:
            ok, msg = family.cas_verifier()
            if _is_built_in(family):
                status, decided_by = "decided", "sympy"
                prov["trust_class"] = "heuristic"
                msg = f"SymPy simplifies to zero {msg}"
            else:
                prov["reason"] = (
                    f"the verifier that came with {family.name} accepts it, and "
                    "nothing here checks that verifier"
                )
                msg = f"the family's own verifier says: {msg}"
        except ModuleNotFoundError as exc:
            if exc.name != "sympy":
                raise
            ok, status, msg = _fallback_verify_family_without_sympy(family)
            if status == "tested":
                decided_by = "sample points"
            else:
                prov["reason"] = "SymPy is not installed to check the recurrence"
        if not ok:
            raise DerivationRefusal(
                f"the recurrence of {family.name} failed its check: {msg}"
            )
        prov["cas_summary"] = msg

    if verify == "cas":
        return (status, decided_by, prov)

    # verify == "lean"
    if family.lanky_case_builder is None:
        raise DerivationRefusal(
            f"verify='lean' requires {family.name}.lanky_case_builder to be defined"
        )
    case = family.lanky_case_builder()
    prov.update(_run_lean_case_check(case, family.name))
    return (status, decided_by, prov)


def _fallback_verify_family_without_sympy(
    family: RecurrenceFamily,
) -> tuple[bool, str, str]:
    """Whether a family passes at a few points, its status, and what was checked.

    This is what is left when SymPy is absent. A family with no check here is
    ``assumed``.
    """
    from fractions import Fraction

    if not _is_built_in(family):
        return (True, "assumed", f"the recurrence of {family.name} was not checked")

    if family.name == "MonomialPower":
        for x in (Fraction(1, 3), Fraction(-7, 5), Fraction(11, 4)):
            p_cur = Fraction(1)
            for k in range(1, 8):
                p_cur = x * p_cur
                if p_cur != x**k:
                    return (False, "refuted", "x * x^(k-1) is not x^k")
        return (
            True,
            "tested",
            "x * x^(k-1) = x^k at 3 rational points, for k = 1..7",
        )

    if family.name == "FourierCosSin":
        for phi in (0.37, 1.13, -2.05):
            c_prev2, c_prev1 = 1.0, math.cos(phi)
            s_prev2, s_prev1 = 0.0, math.sin(phi)
            tc = 2.0 * c_prev1
            for k in range(2, 8):
                c_k = tc * c_prev1 - c_prev2
                s_k = tc * s_prev1 - s_prev2
                if abs(c_k - math.cos(k * phi)) > 1e-13:
                    return (False, "refuted", "FourierCosSin cos check failed")
                if abs(s_k - math.sin(k * phi)) > 1e-13:
                    return (False, "refuted", "FourierCosSin sin check failed")
                c_prev2, c_prev1 = c_prev1, c_k
                s_prev2, s_prev1 = s_prev1, s_k
        return (
            True,
            "tested",
            "the recurrences of cos(k*phi) and sin(k*phi) in floating point at 3 "
            "angles, for k = 2..7",
        )

    if family.name in ("ChebyshevT", "ChebyshevU"):
        for theta in (0.41, 1.27, 2.31):
            x = math.cos(theta)
            p2 = 1.0
            p1 = x if family.name == "ChebyshevT" else 2.0 * x
            for k in range(2, 8):
                pk = 2.0 * x * p1 - p2
                ref = (
                    math.cos(k * theta)
                    if family.name == "ChebyshevT"
                    else math.sin((k + 1) * theta) / math.sin(theta)
                )
                if abs(pk - ref) > 1e-13:
                    return (False, "refuted", f"{family.name} check failed")
                p2, p1 = p1, pk
        return (
            True,
            "tested",
            f"the recurrence of {family.name} in floating point at 3 points, for "
            "k = 2..7",
        )

    return (True, "assumed", f"the recurrence of {family.name} was not checked")


def _fallback_verify_polynomial_scheme_without_sympy(
    scheme: Literal["horner", "estrin", "paterson_stockmeyer", "clenshaw"],
    *,
    block_size: int | None = None,
    family: RecurrenceFamily | None = None,
    has_cos: bool = True,
    has_sin: bool = False,
) -> tuple[str, str | None, dict[str, Any]]:
    """What a few sample points say of a scheme, when SymPy is not installed."""
    from fractions import Fraction

    prov: dict[str, Any] = {"scheme": scheme, "verify": "cas"}
    xs = (Fraction(3, 7), Fraction(-5, 11), Fraction(2, 3))
    if scheme == "horner":
        for deg in range(0, 7):
            cs = [Fraction(d * 3 + 1, d + 2) for d in range(deg)]
            for x in xs:
                direct = sum(cs[d] * (x**d) for d in range(deg))
                acc = Fraction(0)
                for t in range(deg):
                    acc = acc * x + cs[deg - 1 - t]
                if acc != direct:
                    raise DerivationRefusal(f"Horner exact Q check failed at p={deg}")
        prov["cas_summary"] = (
            "exact rational arithmetic agrees at 3 points, for p = 0..6"
        )
        return ("tested", "sample points", prov)
    if scheme == "estrin":
        for deg in range(0, 10):
            cs = [Fraction(d * 5 - 2, d + 3) for d in range(deg)]
            for x in xs:
                direct = sum(cs[d] * (x**d) for d in range(deg))
                x2 = x * x
                x4 = x2 * x2
                n_full = deg // 4
                rem = deg - 4 * n_full
                acc = Fraction(0)
                for r in range(rem):
                    acc = acc * x + cs[deg - 1 - r]
                for b in range(n_full):
                    base = 4 * (n_full - 1 - b)
                    lo = cs[base] + x * cs[base + 1]
                    hi = cs[base + 2] + x * cs[base + 3]
                    acc = acc * x4 + (lo + x2 * hi)
                if acc != direct:
                    raise DerivationRefusal(f"Estrin exact Q check failed at p={deg}")
        prov["cas_summary"] = (
            "exact rational arithmetic agrees at 3 points, for p = 0..9"
        )
        return ("tested", "sample points", prov)
    if scheme == "paterson_stockmeyer":
        m = block_size or 4
        for deg in range(0, 2 * m + 3):
            cs = [Fraction(d * 2 + 3, d + 5) for d in range(deg)]
            for x in xs:
                direct = sum(cs[d] * (x**d) for d in range(deg))
                xp = [x**j for j in range(m + 1)]
                n_full = deg // m
                rem = deg - m * n_full
                acc = sum(cs[m * n_full + j] * xp[j] for j in range(rem))
                for g in range(n_full):
                    base = m * (n_full - 1 - g)
                    blk = sum(cs[base + j] * xp[j] for j in range(m))
                    acc = acc * xp[m] + blk
                if acc != direct:
                    raise DerivationRefusal(
                        f"Paterson-Stockmeyer exact Q check failed at p={deg}, m={m}"
                    )
        prov["cas_summary"] = (
            f"exact rational arithmetic agrees at 3 points, for p = 0..{2 * m + 2}"
        )
        return ("tested", "sample points", prov)
    # clenshaw fallback
    assert family is not None
    if not _is_built_in(family):
        prov["cas_summary"] = (
            f"the backward recurrence of {family.name} was not checked"
        )
        prov["reason"] = _not_the_built_in(family)
        return ("assumed", None, prov)
    if family.name == "FourierCosSin":
        for phi in (0.43, -1.17):
            c_phi, s_phi = math.cos(phi), math.sin(phi)
            for deg in range(1, 6):
                a_s = [(d + 1) * 0.25 for d in range(deg)]
                b_s = [(d + 2) * -0.19 for d in range(deg)]
                direct = 0.0
                if has_cos:
                    direct += sum(a_s[d] * math.cos(d * phi) for d in range(deg))
                if has_sin:
                    direct += sum(b_s[d] * math.sin(d * phi) for d in range(deg))
                u = [0.0] * deg
                v = [0.0] * deg
                for t in range(deg):
                    idx = deg - 1 - t
                    if t == 0:
                        u[t], v[t] = a_s[idx], b_s[idx]
                    elif t == 1:
                        u[t] = a_s[idx] + 2.0 * c_phi * u[t - 1]
                        v[t] = b_s[idx] + 2.0 * c_phi * v[t - 1]
                    else:
                        u[t] = a_s[idx] + 2.0 * c_phi * u[t - 1] - u[t - 2]
                        v[t] = b_s[idx] + 2.0 * c_phi * v[t - 1] - v[t - 2]
                res = 0.0
                if has_cos:
                    res += u[deg - 1] if deg == 1 else (u[deg - 1] - c_phi * u[deg - 2])
                if has_sin and deg >= 2:
                    res += s_phi * v[deg - 2]
                if abs(res - direct) > 1e-13:
                    raise DerivationRefusal(
                        f"Goertzel-Clenshaw check failed at p={deg}"
                    )
        prov["cas_summary"] = (
            "floating-point arithmetic agrees at 2 angles, for p = 1..5"
        )
        return ("tested", "sample points", prov)
    prov["cas_summary"] = f"the backward recurrence of {family.name} was not checked"
    prov["reason"] = "SymPy is not installed to check the backward recurrence"
    return ("assumed", None, prov)


#: The built-in families whose backward recurrence SymPy checks below.
_CLENSHAW_CHECKED = ("FourierCosSin", "ChebyshevT", "ChebyshevU", "LegendreP")


def _verify_polynomial_scheme(
    scheme: Literal["horner", "estrin", "paterson_stockmeyer", "clenshaw"],
    verify: Literal["cas", "lean"],
    *,
    block_size: int | None = None,
    family: RecurrenceFamily | None = None,
    has_cos: bool = True,
    has_sin: bool = False,
) -> tuple[str, str | None, dict[str, Any]]:
    """What SymPy says of a scheme for the first few lengths of the sum."""
    if verify not in ("cas", "lean"):
        raise ValueError(f"verify must be 'cas' or 'lean', got {verify!r}")

    try:
        import sympy as sp
    except ModuleNotFoundError:
        if verify == "lean":
            raise DerivationRefusal(
                "verify='lean' requires sympy (lanky[cas]) for certificate search"
            ) from None
        return _fallback_verify_polynomial_scheme_without_sympy(
            scheme,
            block_size=block_size,
            family=family,
            has_cos=has_cos,
            has_sin=has_sin,
        )

    x = sp.Symbol("x", real=True)
    prov: dict[str, Any] = {"scheme": scheme, "verify": verify}
    status, decided_by = "decided", "sympy"
    prov["trust_class"] = "heuristic"

    if scheme == "horner":
        for deg in range(0, 7):
            cs = [sp.Symbol(f"c{d}") for d in range(deg)]
            direct = sum(cs[d] * x**d for d in range(deg))
            acc = sp.Integer(0)
            for t in range(deg):
                acc = acc * x + cs[deg - 1 - t]
            if sp.expand(acc - direct) != 0:
                raise DerivationRefusal(f"Horner CAS check failed at degree {deg}")
        prov["cas_summary"] = (
            "SymPy expands the difference to zero for p = 0..6, and no longer sum "
            "is checked"
        )
    elif scheme == "estrin":
        for deg in range(0, 10):
            cs = [sp.Symbol(f"c{d}") for d in range(deg)]
            direct = sum(cs[d] * x**d for d in range(deg))
            # Verify blocked Estrin-4 (symbolic) AND binary-tree Estrin (static)
            x2 = x * x
            x4 = x2 * x2
            n_full = deg // 4
            rem = deg - 4 * n_full
            acc = sp.Integer(0)
            for r in range(rem):
                acc = acc * x + cs[deg - 1 - r]
            for b in range(n_full):
                base = 4 * (n_full - 1 - b)
                lo = cs[base] + x * cs[base + 1]
                hi = cs[base + 2] + x * cs[base + 3]
                acc = acc * x4 + (lo + x2 * hi)
            if sp.expand(acc - direct) != 0:
                raise DerivationRefusal(f"Estrin CAS check failed at degree {deg}")
        prov["cas_summary"] = (
            "SymPy expands the difference to zero for p = 0..9, and no longer sum "
            "is checked"
        )
    elif scheme == "paterson_stockmeyer":
        m = block_size or 4
        for deg in range(0, 2 * m + 3):
            cs = [sp.Symbol(f"c{d}") for d in range(deg)]
            direct = sum(cs[d] * x**d for d in range(deg))
            xp = [x**j for j in range(m + 1)]
            n_full = deg // m
            rem = deg - m * n_full
            acc = sum(cs[m * n_full + j] * xp[j] for j in range(rem))
            for g in range(n_full):
                base = m * (n_full - 1 - g)
                blk = sum(cs[base + j] * xp[j] for j in range(m))
                acc = acc * xp[m] + blk
            if sp.expand(acc - direct) != 0:
                raise DerivationRefusal(
                    f"Paterson-Stockmeyer CAS check failed at degree {deg}, m={m}"
                )
        prov["cas_summary"] = (
            f"SymPy expands the difference to zero for p = 0..{2 * m + 2}, and no "
            "longer sum is checked"
        )
    elif scheme == "clenshaw":
        assert family is not None
        if not _is_built_in(family) or family.name not in _CLENSHAW_CHECKED:
            status, decided_by = "assumed", None
            del prov["trust_class"]
            prov["reason"] = (
                f"no check is written for the family {family.name}"
                if _is_built_in(family)
                else _not_the_built_in(family)
            )
            prov["cas_summary"] = (
                f"the backward recurrence of {family.name} was not checked"
            )
        elif family.name == "FourierCosSin":
            phi = sp.Symbol("phi", real=True)
            c_phi = sp.cos(phi)
            s_phi = sp.sin(phi)
            for deg in range(1, 6):
                a_s = [sp.Symbol(f"a{d}") for d in range(deg)]
                b_s = [sp.Symbol(f"b{d}") for d in range(deg)]
                direct = sp.Integer(0)
                if has_cos:
                    direct += sum(a_s[d] * sp.cos(d * phi) for d in range(deg))
                if has_sin:
                    direct += sum(b_s[d] * sp.sin(d * phi) for d in range(deg))
                u = [sp.Integer(0)] * deg
                v = [sp.Integer(0)] * deg
                for t in range(deg):
                    idx = deg - 1 - t
                    if t == 0:
                        u[t] = a_s[idx]
                        v[t] = b_s[idx]
                    elif t == 1:
                        u[t] = a_s[idx] + 2 * c_phi * u[t - 1]
                        v[t] = b_s[idx] + 2 * c_phi * v[t - 1]
                    else:
                        u[t] = a_s[idx] + 2 * c_phi * u[t - 1] - u[t - 2]
                        v[t] = b_s[idx] + 2 * c_phi * v[t - 1] - v[t - 2]
                res = sp.Integer(0)
                if has_cos:
                    res += u[deg - 1] if deg == 1 else (u[deg - 1] - c_phi * u[deg - 2])
                if has_sin and deg >= 2:
                    res += s_phi * v[deg - 2]
                if sp.simplify(sp.expand_trig(res - direct)) != 0:
                    raise DerivationRefusal(
                        f"Goertzel-Clenshaw CAS check failed at degree {deg}"
                    )
            prov["cas_summary"] = (
                "SymPy simplifies the difference to zero for p = 1..5, and no "
                "longer sum is checked"
            )
        else:
            for deg in range(1, 6):
                cs = [sp.Symbol(f"c{d}") for d in range(deg)]
                if family.name == "ChebyshevT":
                    basis = [sp.chebyshevt(d, x) for d in range(deg)]
                    alpha_f = lambda k: 2 * x  # noqa: E731
                    beta_f = lambda k: sp.Integer(-1)  # noqa: E731
                    epi_f = lambda b0, b1: b0 - x * b1  # noqa: E731
                elif family.name == "ChebyshevU":
                    basis = [sp.chebyshevu(d, x) for d in range(deg)]
                    alpha_f = lambda k: 2 * x  # noqa: E731
                    beta_f = lambda k: sp.Integer(-1)  # noqa: E731
                    epi_f = lambda b0, b1: b0  # noqa: E731
                else:
                    basis = [sp.legendre(d, x) for d in range(deg)]
                    alpha_f = lambda k: sp.Rational(2 * k + 1, k + 1) * x  # noqa: E731
                    beta_f = lambda k: -sp.Rational(k + 1, k + 2)  # noqa: E731
                    epi_f = lambda b0, b1: b0  # noqa: E731
                direct = sum(cs[d] * basis[d] for d in range(deg))
                b_arr = [sp.Integer(0)] * deg
                for t in range(deg):
                    k_idx = deg - 1 - t
                    if t == 0:
                        b_arr[t] = cs[k_idx]
                    elif t == 1:
                        b_arr[t] = cs[k_idx] + alpha_f(k_idx) * b_arr[t - 1]
                    else:
                        b_arr[t] = (
                            cs[k_idx]
                            + alpha_f(k_idx) * b_arr[t - 1]
                            + beta_f(k_idx) * b_arr[t - 2]
                        )
                res = (
                    b_arr[deg - 1]
                    if deg == 1
                    else epi_f(b_arr[deg - 1], b_arr[deg - 2])
                )
                if sp.simplify(sp.expand(res - direct)) != 0:
                    raise DerivationRefusal(
                        f"Clenshaw({family.name}) CAS check failed at degree {deg}"
                    )
            prov["cas_summary"] = (
                "SymPy simplifies the difference to zero for p = 1..5, and no "
                "longer sum is checked"
            )

    if verify == "cas":
        return (status, decided_by, prov)

    # verify == "lean": run lanky.induction certificate finder on step case
    case = (
        family.lanky_case_builder()
        if (family is not None and family.lanky_case_builder is not None)
        else _lanky_case_monomial()
    )
    prov.update(_run_lean_case_check(case, scheme))
    return (status, decided_by, prov)
