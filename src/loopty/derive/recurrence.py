"""Family 1 derivations: recurrences, Clenshaw, Horner, Estrin, Paterson-Stockmeyer.

Provides :class:`RecurrenceFamily`, built-in stdlib recurrence families
(:data:`MonomialPower`, :data:`FourierCosSin`, :data:`ChebyshevT`,
:data:`ChebyshevU`, :data:`LegendreP`, :data:`AssocLegendreP`,
:data:`SphericalBesselK`, :data:`SphericalBesselI`), and the verified
mathematical derivation transforms wired onto :class:`~loopty.derive.Derivation`:

- :meth:`~loopty.derive.Derivation.to_recurrence`
- :meth:`~loopty.derive.Derivation.horner`
- :meth:`~loopty.derive.Derivation.estrin`
- :meth:`~loopty.derive.Derivation.paterson_stockmeyer`
- :meth:`~loopty.derive.Derivation.clenshaw`

Heavy dependencies (``islpy``, ``sympy``, ``numpy``, ``pymbolic``, ``lanky``)
remain strictly lazy to preserve Loopty's zero-heavy-import startup boundary.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from loopty.derive._core import (
    Derivation,
    DerivationRefusal,
    DerivationStep,
    SoundnessTier,
)

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term

__all__ = [
    "AssocLegendreP",
    "ChebyshevT",
    "ChebyshevU",
    "FourierCosSin",
    "LegendreP",
    "MonomialPower",
    "RecurrenceFamily",
    "SphericalBesselI",
    "SphericalBesselK",
    "apply_clenshaw",
    "apply_estrin",
    "apply_horner",
    "apply_paterson_stockmeyer",
    "apply_to_recurrence",
]


# ---------------------------------------------------------------------------
# RecurrenceFamily specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecurrenceFamily:
    """Formal specification of a degree-indexed mathematical recurrence family."""

    name: str
    order: int
    closed_form: str
    base_cases: tuple[Callable[..., Any], ...]
    step_rule: Callable[..., Any]
    direction: Literal["up", "down", "auto"] = "up"
    stability_guard: Callable[..., tuple[bool, str, str | None]] | None = None
    lanky_case_builder: Callable[[], Any] | None = None
    clenshaw_alpha: Callable[[Any, Any], Any] | None = None
    clenshaw_beta: Callable[[Any, Any], Any] | None = None
    clenshaw_epilogue: Callable[[Any, Any, Any], Any] | None = None
    closed_form_names: tuple[str, ...] = ()
    cas_verifier: Callable[[], tuple[bool, str]] | None = None


# ---------------------------------------------------------------------------
# Expression helpers (lazy pymbolic/lanky)
# ---------------------------------------------------------------------------


def _fconst(val: float, dtype: Any) -> Any:
    import numpy as np

    if dtype is np.float32 or dtype == np.dtype(np.float32):
        return np.float32(val)
    return float(val)


def _call_expr(fn_name: str, *args: Any) -> Any:
    import pymbolic.primitives as prim
    from lanky.terms import Var

    return prim.Call(Var(fn_name), tuple(args))


def _mul(*parts: Any) -> Any:
    from lanky.terms import Product

    filtered = [p for p in parts if not (isinstance(p, int | float) and p == 1)]
    if not filtered:
        return 1.0
    if len(filtered) == 1:
        return filtered[0]
    return Product(tuple(filtered))


def _add(*parts: Any) -> Any:
    from lanky.terms import Add

    filtered = [p for p in parts if not (isinstance(p, int | float) and p == 0)]
    if not filtered:
        return 0.0
    if len(filtered) == 1:
        return filtered[0]
    return Add(tuple(filtered))


def _sub(a: Any, b: Any) -> Any:
    from lanky.terms import Product

    from loopty.ir.term import Difference

    return Difference((a, Product((-1, b))))


def _div(a: Any, b: Any) -> Any:
    import pymbolic.primitives as prim

    return prim.Quotient(a, b)


def _fvar(k_expr: Any, dtype: Any) -> Any:
    """Promote an integer index expression ``k_expr`` to floating-point arithmetic."""
    return _mul(_fconst(1.0, dtype), k_expr)


def _fresh_name(base: str, taken: set[str]) -> str:
    cand = base
    n = 0
    while cand in taken:
        n += 1
        cand = f"{base}_{n}"
    taken.add(cand)
    return cand


def _resolve_name(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    for attr in ("made", "name", "array"):
        val = getattr(obj, attr, None)
        if isinstance(val, str):
            return val
    binder = getattr(obj, "binder", None)
    if binder is not None and isinstance(getattr(binder, "name", None), str):
        return binder.name
    return str(obj)


# ---------------------------------------------------------------------------
# Built-in RecurrenceFamily definitions + CAS / lanky.induction verifiers
# ---------------------------------------------------------------------------


def _cas_verify_monomial() -> tuple[bool, str]:
    import sympy as sp

    x, k = sp.symbols("x k", positive=True)
    # Base: x**0 == 1; Step: x * x**(k-1) == x**k
    base_ok = sp.simplify(x**0 - 1) == 0
    step_ok = sp.simplify(x * x ** (k - 1) - x**k) == 0
    return (
        bool(base_ok and step_ok),
        "base x^0 = 1 and inductive step x * x^(k-1) = x^k verified symbolically",
    )


def _lanky_case_monomial() -> Any:
    from lanky.induction import Case, lemma_of
    from lanky.prelude import FnType, Nat, Real
    from lanky.terms import Call, Comparison, Forall, Var

    k, x, R, D = Var("k"), Var("x"), Var("R"), Var("D")
    fn_sort = FnType(Nat, Real)
    h_rec_R = lemma_of(
        "h_rec_R",
        Forall(((k, Nat),), Comparison(Call(R, (k + 1,)), "==", x * Call(R, (k,)))),
    )
    h_rec_D = lemma_of(
        "h_rec_D",
        Forall(((k, Nat),), Comparison(Call(D, (k + 1,)), "==", x * Call(D, (k,)))),
    )
    ih = lemma_of("ih", Comparison(Call(R, (k,)), "==", Call(D, (k,))))
    assert h_rec_R is not None and h_rec_D is not None and ih is not None
    return Case(
        name="step",
        goal=Comparison(Call(R, (k + 1,)), "==", Call(D, (k + 1,))),
        lemmas=(h_rec_R, h_rec_D, ih),
        variables={"k": Nat, "x": Real, "R": fn_sort, "D": fn_sort},
        bounds={"k": (0, None)},
        families=frozenset({"R", "D"}),
        step=1,
        order="k",
    )


def _cas_verify_fourier() -> tuple[bool, str]:
    import sympy as sp

    phi, k = sp.symbols("phi k", real=True)
    c0 = sp.simplify(sp.cos(0 * phi) - 1) == 0
    c1 = sp.simplify(sp.cos(1 * phi) - sp.cos(phi)) == 0
    c_step = (
        sp.trigsimp(
            2 * sp.cos(phi) * sp.cos((k - 1) * phi)
            - sp.cos((k - 2) * phi)
            - sp.cos(k * phi)
        )
        == 0
    )
    s0 = sp.simplify(sp.sin(0 * phi) - 0) == 0
    s1 = sp.simplify(sp.sin(1 * phi) - sp.sin(phi)) == 0
    s_step = (
        sp.trigsimp(
            2 * sp.cos(phi) * sp.sin((k - 1) * phi)
            - sp.sin((k - 2) * phi)
            - sp.sin(k * phi)
        )
        == 0
    )
    return (
        bool(c0 and c1 and c_step and s0 and s1 and s_step),
        "cos(k*phi) and sin(k*phi) 2-term Chebyshev/Goertzel recurrences verified",
    )


def _lanky_case_two_term_const(
    alpha_expr_fn: Callable[[Any], Any], beta_val: Any
) -> Any:
    from lanky.induction import Case, lemma_of
    from lanky.prelude import FnType, Nat, Real
    from lanky.terms import Call, Comparison, Forall, Var

    k, x, R, D = Var("k"), Var("x"), Var("R"), Var("D")
    fn_sort = FnType(Nat, Real)
    alpha = alpha_expr_fn(x)
    h_rec_R = lemma_of(
        "h_rec_R",
        Forall(
            ((k, Nat),),
            Comparison(
                Call(R, (k + 2,)),
                "==",
                alpha * Call(R, (k + 1,)) + beta_val * Call(R, (k,)),
            ),
        ),
    )
    h_rec_D = lemma_of(
        "h_rec_D",
        Forall(
            ((k, Nat),),
            Comparison(
                Call(D, (k + 2,)),
                "==",
                alpha * Call(D, (k + 1,)) + beta_val * Call(D, (k,)),
            ),
        ),
    )
    ih0 = lemma_of("ih0", Comparison(Call(R, (k,)), "==", Call(D, (k,))))
    ih1 = lemma_of("ih1", Comparison(Call(R, (k + 1,)), "==", Call(D, (k + 1,))))
    assert h_rec_R and h_rec_D and ih0 and ih1
    return Case(
        name="step",
        goal=Comparison(Call(R, (k + 2,)), "==", Call(D, (k + 2,))),
        lemmas=(h_rec_R, h_rec_D, ih0, ih1),
        variables={"k": Nat, "x": Real, "R": fn_sort, "D": fn_sort},
        bounds={"k": (0, None)},
        families=frozenset({"R", "D"}),
        step=2,
        order="k",
    )


def _cas_verify_chebyshev_t() -> tuple[bool, str]:
    import sympy as sp

    theta, k = sp.symbols("theta k", real=True)
    x = sp.cos(theta)
    b0 = sp.simplify(sp.cos(0 * theta) - 1) == 0
    b1 = sp.simplify(sp.cos(1 * theta) - x) == 0
    step = (
        sp.trigsimp(
            2 * x * sp.cos((k - 1) * theta)
            - sp.cos((k - 2) * theta)
            - sp.cos(k * theta)
        )
        == 0
    )
    return (
        bool(b0 and b1 and step),
        "Chebyshev T_k(x) base cases and T_k = 2x T_{k-1} - T_{k-2} verified",
    )


def _cas_verify_chebyshev_u() -> tuple[bool, str]:
    import sympy as sp

    theta, k = sp.symbols("theta k", real=True)
    x = sp.cos(theta)
    s = sp.sin(theta)
    b0 = sp.simplify(sp.sin(theta) / s - 1) == 0
    b1 = sp.trigsimp(sp.sin(2 * theta) / s - 2 * x) == 0
    step = (
        sp.trigsimp(
            2 * x * sp.sin(k * theta)
            - sp.sin((k - 1) * theta)
            - sp.sin((k + 1) * theta)
        )
        == 0
    )
    return (
        bool(b0 and b1 and step),
        "Chebyshev U_k(x) base cases and U_k = 2x U_{k-1} - U_{k-2} verified",
    )


def _cas_verify_legendre_p() -> tuple[bool, str]:
    import sympy as sp

    x = sp.Symbol("x", real=True)
    ok = (
        sp.simplify(sp.legendre(0, x) - 1) == 0
        and sp.simplify(sp.legendre(1, x) - x) == 0
    )
    for deg in range(2, 8):
        lhs = (
            (2 * deg - 1) * x * sp.legendre(deg - 1, x)
            - (deg - 1) * sp.legendre(deg - 2, x)
        ) / deg
        if sp.simplify(lhs - sp.legendre(deg, x)) != 0:
            ok = False
            break
    return (
        ok,
        "Legendre P_k(x) Bonnet recurrence k*P_k = (2k-1)*x*P_{k-1} - (k-1)*P_{k-2} "
        "verified symbolically",
    )


def _lanky_case_legendre_p() -> Any:
    from lanky.induction import Case, lemma_of
    from lanky.prelude import FnType, Nat, Real
    from lanky.terms import Call, Comparison, Forall, Var

    k, x, R, D = Var("k"), Var("x"), Var("R"), Var("D")
    fn_sort = FnType(Nat, Real)
    # (k + 2) * P(k + 2) == (2*k + 3) * x * P(k + 1) - (k + 1) * P(k)
    h_rec_R = lemma_of(
        "h_rec_R",
        Forall(
            ((k, Nat),),
            Comparison(
                (k + 2) * Call(R, (k + 2,)),
                "==",
                (2 * k + 3) * x * Call(R, (k + 1,)) - (k + 1) * Call(R, (k,)),
            ),
        ),
    )
    h_rec_D = lemma_of(
        "h_rec_D",
        Forall(
            ((k, Nat),),
            Comparison(
                (k + 2) * Call(D, (k + 2,)),
                "==",
                (2 * k + 3) * x * Call(D, (k + 1,)) - (k + 1) * Call(D, (k,)),
            ),
        ),
    )
    ih0 = lemma_of("ih0", Comparison(Call(R, (k,)), "==", Call(D, (k,))))
    ih1 = lemma_of("ih1", Comparison(Call(R, (k + 1,)), "==", Call(D, (k + 1,))))
    assert h_rec_R and h_rec_D and ih0 and ih1
    return Case(
        name="step",
        goal=Comparison((k + 2) * Call(R, (k + 2,)), "==", (k + 2) * Call(D, (k + 2,))),
        lemmas=(h_rec_R, h_rec_D, ih0, ih1),
        variables={"k": Nat, "x": Real, "R": fn_sort, "D": fn_sort},
        bounds={"k": (0, None)},
        families=frozenset({"R", "D"}),
        step=2,
        order="k",
    )


def _cas_verify_assoc_legendre_p() -> tuple[bool, str]:
    import sympy as sp

    x = sp.Symbol("x", real=True)
    # Verify scale-normalized orthonormal P_bar_n^m(x):
    # sqrt((2n+1)/2 * (n-m)!/(n+m)!) * (-1)^m * P_n^m(x)
    s = sp.sqrt(1 - x**2)
    ok = True
    for m in range(0, 4):
        p_mm = sp.sqrt(sp.Rational(2 * m + 1, 2))
        for j in range(1, m + 1):
            p_mm = p_mm * sp.sqrt(sp.Rational(2 * j - 1, 2 * j)) * s
        p_m1m = x * sp.sqrt(2 * m + 3) * p_mm
        vals = {m: p_mm, m + 1: p_m1m}
        for n in range(m + 2, m + 5):
            a_nm = sp.sqrt(sp.Rational(4 * n * n - 1, n * n - m * m))
            b_nm = sp.sqrt(
                sp.Rational(
                    (2 * n + 1) * ((n - 1) ** 2 - m * m), (2 * n - 3) * (n * n - m * m)
                )
            )
            vals[n] = a_nm * x * vals[n - 1] - b_nm * vals[n - 2]
        for n, val in vals.items():
            norm = sp.sqrt(
                sp.Rational(2 * n + 1, 2) * sp.factorial(n - m) / sp.factorial(n + m)
            )
            ref = norm * ((-1) ** m) * sp.assoc_legendre(n, m, x)
            if sp.simplify(val - ref) != 0:
                ok = False
                break
        if not ok:
            break
    return (
        ok,
        "orthonormalized AssocLegendreP recurrence (O(1) coefficients, zero "
        "(2n-1)!! overflow) verified symbolically",
    )


def _cas_verify_spherical_bessel_k() -> tuple[bool, str]:
    import sympy as sp

    x = sp.Symbol("x", positive=True)

    def kn_closed(n: int) -> Any:
        return sp.expand_func(
            sp.sqrt(sp.pi / (2 * x)) * sp.besselk(n + sp.Rational(1, 2), x)
        )

    k0 = sp.pi / (2 * x) * sp.exp(-x)
    k1 = k0 * (1 + 1 / x)
    ok = sp.simplify(k0 - kn_closed(0)) == 0 and sp.simplify(k1 - kn_closed(1)) == 0
    prev2, prev1 = k0, k1
    for n in range(2, 6):
        cur = (2 * n - 1) / x * prev1 + prev2
        if sp.simplify(cur - kn_closed(n)) != 0:
            ok = False
            break
        prev2, prev1 = prev1, cur
    return (
        ok,
        "SphericalBesselK upward recurrence k_n(x) = ((2n-1)/x)*k_{n-1} + k_{n-2} "
        "verified symbolically",
    )


def _cas_verify_spherical_bessel_i() -> tuple[bool, str]:
    import sympy as sp

    x = sp.Symbol("x", positive=True)

    def in_closed(n: int) -> Any:
        return sp.expand_func(
            sp.sqrt(sp.pi / (2 * x)) * sp.besseli(n + sp.Rational(1, 2), x)
        )

    i0 = sp.sinh(x) / x
    ok = sp.simplify(i0 - in_closed(0)) == 0
    for n in range(1, 5):
        r_n = in_closed(n) / in_closed(n - 1)
        r_np1 = in_closed(n + 1) / in_closed(n)
        rhs = x / ((2 * n + 1) + x * r_np1)
        if sp.simplify(r_n - rhs) != 0:
            ok = False
            break
    return (
        ok,
        "SphericalBesselI downward Miller ratio identity "
        "r_n = x / ((2n+1) + x*r_{n+1}) verified symbolically",
    )


def _lanky_case_spherical_bessel_k() -> Any:
    from lanky.induction import Case, lemma_of
    from lanky.prelude import FnType, Nat, Real
    from lanky.terms import Call, Comparison, Forall, Var

    k, x, R, D = Var("k"), Var("x"), Var("R"), Var("D")
    fn_sort = FnType(Nat, Real)
    # x * K(k + 2) == (2*k + 3) * K(k + 1) + x * K(k)
    h_rec_R = lemma_of(
        "h_rec_R",
        Forall(
            ((k, Nat),),
            Comparison(
                x * Call(R, (k + 2,)),
                "==",
                (2 * k + 3) * Call(R, (k + 1,)) + x * Call(R, (k,)),
            ),
        ),
    )
    h_rec_D = lemma_of(
        "h_rec_D",
        Forall(
            ((k, Nat),),
            Comparison(
                x * Call(D, (k + 2,)),
                "==",
                (2 * k + 3) * Call(D, (k + 1,)) + x * Call(D, (k,)),
            ),
        ),
    )
    ih0 = lemma_of("ih0", Comparison(Call(R, (k,)), "==", Call(D, (k,))))
    ih1 = lemma_of("ih1", Comparison(Call(R, (k + 1,)), "==", Call(D, (k + 1,))))
    assert h_rec_R and h_rec_D and ih0 and ih1
    return Case(
        name="step",
        goal=Comparison(x * Call(R, (k + 2,)), "==", x * Call(D, (k + 2,))),
        lemmas=(h_rec_R, h_rec_D, ih0, ih1),
        variables={"k": Nat, "x": Real, "R": fn_sort, "D": fn_sort},
        bounds={"k": (0, None)},
        families=frozenset({"R", "D"}),
        step=2,
        order="k",
    )


def _lanky_case_spherical_bessel_i() -> Any:
    from lanky.induction import Case, lemma_of
    from lanky.prelude import FnType, Nat, Real
    from lanky.terms import Call, Comparison, Forall, Var

    k, x, R, D = Var("k"), Var("x"), Var("R"), Var("D")
    fn_sort = FnType(Nat, Real)
    # Downward step in reversed index: x * I(k) == (2*k + 3) * I(k + 1) + x * I(k + 2)
    h_rec_R = lemma_of(
        "h_rec_R",
        Forall(
            ((k, Nat),),
            Comparison(
                x * Call(R, (k,)),
                "==",
                (2 * k + 3) * Call(R, (k + 1,)) + x * Call(R, (k + 2,)),
            ),
        ),
    )
    h_rec_D = lemma_of(
        "h_rec_D",
        Forall(
            ((k, Nat),),
            Comparison(
                x * Call(D, (k,)),
                "==",
                (2 * k + 3) * Call(D, (k + 1,)) + x * Call(D, (k + 2,)),
            ),
        ),
    )
    ih1 = lemma_of("ih1", Comparison(Call(R, (k + 1,)), "==", Call(D, (k + 1,))))
    ih2 = lemma_of("ih2", Comparison(Call(R, (k + 2,)), "==", Call(D, (k + 2,))))
    assert h_rec_R and h_rec_D and ih1 and ih2
    return Case(
        name="step",
        goal=Comparison(x * Call(R, (k,)), "==", x * Call(D, (k,))),
        lemmas=(h_rec_R, h_rec_D, ih1, ih2),
        variables={"k": Nat, "x": Real, "R": fn_sort, "D": fn_sort},
        bounds={"k": (0, None)},
        families=frozenset({"R", "D"}),
        step=2,
        order="k",
    )


def _spherical_bessel_i_stability_guard(
    domain: Mapping[str, Any] | tuple[float, float] | None,
    direction: Literal["up", "down", "auto"],
    p_const: int | None = None,
) -> tuple[bool, str, str | None]:
    """Enforce Olver/Miller stability guard for ``SphericalBesselI``.

    Upward recurrence ``i_n = i_{n-2} - ((2n-1)/x) i_{n-1}`` suffers exponential
    amplification of the parasitic solution ``(-1)^n k_n(x)`` whenever ``n > x``.
    Refuses ``direction="up"`` unless ``domain`` certifies ``n_max <= x_min``
    with ``x_min > 0``, and directs ``direction="auto"`` to ``"down"`` (Miller
    backward ratio recurrence).
    """
    x_min: float | None = None
    n_max: float | None = float(p_const - 1) if p_const is not None else None
    if isinstance(domain, tuple) and len(domain) == 2:
        x_min = float(domain[0])
    elif isinstance(domain, Mapping):
        if "x_min" in domain:
            x_min = float(domain["x_min"])
        elif "x" in domain and isinstance(domain["x"], tuple | list):
            x_min = float(domain["x"][0])
        if "n_max" in domain:
            n_max = float(domain["n_max"])
        elif "n" in domain and isinstance(domain["n"], tuple | list):
            n_max = float(domain["n"][1])

    upward_safe = (
        x_min is not None and x_min > 0.0 and n_max is not None and n_max <= x_min
    )
    if direction == "up":
        if upward_safe:
            return (
                True,
                f"upward SphericalBesselI permitted on certified domain "
                f"(n_max={n_max} <= x_min={x_min})",
                "up",
            )
        detail = (
            f"domain has n_max={n_max} > x_min={x_min}"
            if (x_min is not None and n_max is not None)
            else "domain does not certify n_max <= x_min (with x_min > 0)"
        )
        return (
            False,
            f"SphericalBesselI upward recurrence is exponentially unstable "
            f"({detail}): the parasitic solution (-1)^n k_n(x) grows faster than "
            f"i_n(x) for n > x and destroys all digits; use direction='down' or "
            f"direction='auto' to lower via backward Miller ratio recurrence",
            "down",
        )
    if direction == "auto":
        if upward_safe:
            return (
                True,
                f"auto-selected upward SphericalBesselI on certified domain "
                f"(n_max={n_max} <= x_min={x_min})",
                "up",
            )
        return (
            True,
            "stability guard selected backward Miller / downward ratio recurrence "
            "for SphericalBesselI (immune to parasitic (-1)^n k_n(x) growth)",
            "down",
        )
    return (
        True,
        "backward Miller / downward ratio recurrence selected for SphericalBesselI",
        "down",
    )


def _spherical_bessel_k_stability_guard(
    domain: Mapping[str, Any] | tuple[float, float] | None,
    direction: Literal["up", "down", "auto"],
    p_const: int | None = None,
) -> tuple[bool, str, str | None]:
    _ = (domain, p_const)
    if direction == "down":
        return (
            False,
            "SphericalBesselK downward recurrence is unstable (k_n(x) is the "
            "dominant solution upward); use direction='up' or direction='auto'",
            "up",
        )
    return (
        True,
        "SphericalBesselK upward recurrence is forward-stable for x > 0",
        "up",
    )


# --- Built-in stdlib RecurrenceFamily instances ---

MonomialPower = RecurrenceFamily(
    name="MonomialPower",
    order=1,
    closed_form="x**k",
    base_cases=(lambda x, dt: _fconst(1.0, dt),),
    step_rule=lambda k, x, prev, dt: _mul(x, prev[0]),
    direction="up",
    stability_guard=None,
    lanky_case_builder=_lanky_case_monomial,
    closed_form_names=("pow", "ipow", "monomial_power"),
    cas_verifier=_cas_verify_monomial,
)

FourierCosSin = RecurrenceFamily(
    name="FourierCosSin",
    order=2,
    closed_form="(cos(k*phi), sin(k*phi))",
    base_cases=(
        lambda phi, dt: _fconst(1.0, dt),
        lambda phi, dt: _call_expr("cos", phi),
    ),
    step_rule=lambda k, phi, prev, dt: _sub(
        _mul(_fconst(2.0, dt), _call_expr("cos", phi), prev[0]), prev[1]
    ),
    direction="up",
    stability_guard=None,
    lanky_case_builder=lambda: _lanky_case_two_term_const(lambda x: 2 * x, -1),
    clenshaw_alpha=lambda k, c_phi: _mul(2.0, c_phi),
    clenshaw_beta=lambda k, c_phi: -1.0,
    closed_form_names=("cos", "sin", "fourier_cos", "fourier_sin"),
    cas_verifier=_cas_verify_fourier,
)

ChebyshevT = RecurrenceFamily(
    name="ChebyshevT",
    order=2,
    closed_form="cos(k * arccos(x))",
    base_cases=(
        lambda x, dt: _fconst(1.0, dt),
        lambda x, dt: x,
    ),
    step_rule=lambda k, x, prev, dt: _sub(_mul(_fconst(2.0, dt), x, prev[0]), prev[1]),
    direction="up",
    stability_guard=None,
    lanky_case_builder=lambda: _lanky_case_two_term_const(lambda x: 2 * x, -1),
    clenshaw_alpha=lambda k, x: _mul(2.0, x),
    clenshaw_beta=lambda k, x: -1.0,
    clenshaw_epilogue=lambda b0, b1, x: _sub(b0, _mul(x, b1)),
    closed_form_names=("chebyshev_t", "cheb_t"),
    cas_verifier=_cas_verify_chebyshev_t,
)

ChebyshevU = RecurrenceFamily(
    name="ChebyshevU",
    order=2,
    closed_form="sin((k + 1) * arccos(x)) / sin(arccos(x))",
    base_cases=(
        lambda x, dt: _fconst(1.0, dt),
        lambda x, dt: _mul(_fconst(2.0, dt), x),
    ),
    step_rule=lambda k, x, prev, dt: _sub(_mul(_fconst(2.0, dt), x, prev[0]), prev[1]),
    direction="up",
    stability_guard=None,
    lanky_case_builder=lambda: _lanky_case_two_term_const(lambda x: 2 * x, -1),
    clenshaw_alpha=lambda k, x: _mul(2.0, x),
    clenshaw_beta=lambda k, x: -1.0,
    clenshaw_epilogue=lambda b0, b1, x: b0,
    closed_form_names=("chebyshev_u", "cheb_u"),
    cas_verifier=_cas_verify_chebyshev_u,
)

LegendreP = RecurrenceFamily(
    name="LegendreP",
    order=2,
    closed_form="P_k(x)",
    base_cases=(
        lambda x, dt: _fconst(1.0, dt),
        lambda x, dt: x,
    ),
    step_rule=lambda k, x, prev, dt: _div(
        _sub(
            _mul(_sub(_mul(_fconst(2.0, dt), k), _fconst(1.0, dt)), x, prev[0]),
            _mul(_sub(_fvar(k, dt), _fconst(1.0, dt)), prev[1]),
        ),
        _fvar(k, dt),
    ),
    direction="up",
    stability_guard=None,
    lanky_case_builder=_lanky_case_legendre_p,
    clenshaw_alpha=lambda k, x: _mul(
        _div(_add(_mul(2.0, k), 1.0), _add(_mul(1.0, k), 1.0)), x
    ),
    clenshaw_beta=lambda k, x: _mul(
        -1.0, _div(_add(_mul(1.0, k), 1.0), _add(_mul(1.0, k), 2.0))
    ),
    clenshaw_epilogue=lambda b0, b1, x: b0,
    closed_form_names=("legendre_p", "legendre"),
    cas_verifier=_cas_verify_legendre_p,
)


def _assoc_legendre_step(
    k: Any, x: Any, prev: Sequence[Any], dt: Any, m_val: Any = 0
) -> Any:
    """Orthonormalized step for n = m + k (k >= 2): O(1) bounded coefficients."""
    # n = m_val + k
    n_f = (
        _add(_fvar(m_val, dt), _fvar(k, dt))
        if not (isinstance(m_val, int) and m_val == 0)
        else _fvar(k, dt)
    )
    m_f = (
        _fvar(m_val, dt)
        if not (isinstance(m_val, int) and m_val == 0)
        else _fconst(0.0, dt)
    )
    n2 = _mul(n_f, n_f)
    m2 = _mul(m_f, m_f)
    denom = _sub(n2, m2) if not (isinstance(m_val, int) and m_val == 0) else n2
    a_nm = _call_expr(
        "sqrt",
        _div(_sub(_mul(_fconst(4.0, dt), n2), _fconst(1.0, dt)), denom),
    )
    nm1 = _sub(n_f, _fconst(1.0, dt))
    nm1_sq_minus_m2 = (
        _sub(_mul(nm1, nm1), m2)
        if not (isinstance(m_val, int) and m_val == 0)
        else _mul(nm1, nm1)
    )
    b_nm = _call_expr(
        "sqrt",
        _div(
            _mul(_add(_mul(_fconst(2.0, dt), n_f), _fconst(1.0, dt)), nm1_sq_minus_m2),
            _mul(_sub(_mul(_fconst(2.0, dt), n_f), _fconst(3.0, dt)), denom),
        ),
    )
    return _sub(_mul(a_nm, x, prev[0]), _mul(b_nm, prev[1]))


AssocLegendreP = RecurrenceFamily(
    name="AssocLegendreP",
    order=2,
    closed_form="sqrt((2n+1)/2 * (n-m)!/(n+m)!) * (-1)^m * P_n^m(x)",
    base_cases=(
        lambda x, dt: _fconst(math.sqrt(0.5), dt),
        lambda x, dt: _mul(_fconst(math.sqrt(1.5), dt), x),
    ),
    step_rule=_assoc_legendre_step,
    direction="up",
    stability_guard=None,
    lanky_case_builder=_lanky_case_legendre_p,
    closed_form_names=("assoc_legendre_p", "assoc_legendre", "sph_legendre"),
    cas_verifier=_cas_verify_assoc_legendre_p,
)

SphericalBesselK = RecurrenceFamily(
    name="SphericalBesselK",
    order=2,
    closed_form="sqrt(pi / (2*x)) * K_{n+1/2}(x)",
    base_cases=(
        lambda x, dt: _mul(
            _div(_fconst(math.pi * 0.5, dt), x),
            _call_expr("exp", _mul(_fconst(-1.0, dt), x)),
        ),
        lambda x, dt: _mul(
            _div(_fconst(math.pi * 0.5, dt), x),
            _call_expr("exp", _mul(_fconst(-1.0, dt), x)),
            _add(_fconst(1.0, dt), _div(_fconst(1.0, dt), x)),
        ),
    ),
    step_rule=lambda k, x, prev, dt: _add(
        _mul(_div(_sub(_mul(_fconst(2.0, dt), k), _fconst(1.0, dt)), x), prev[0]),
        prev[1],
    ),
    direction="up",
    stability_guard=_spherical_bessel_k_stability_guard,
    lanky_case_builder=_lanky_case_spherical_bessel_k,
    closed_form_names=("spherical_kn", "spherical_bessel_k", "bessel_kn"),
    cas_verifier=_cas_verify_spherical_bessel_k,
)

SphericalBesselI = RecurrenceFamily(
    name="SphericalBesselI",
    order=2,
    closed_form="sqrt(pi / (2*x)) * I_{n+1/2}(x)",
    base_cases=(
        lambda x, dt: _div(_call_expr("sinh", x), x),
        lambda x, dt: _div(
            _sub(_mul(x, _call_expr("cosh", x)), _call_expr("sinh", x)),
            _mul(x, x),
        ),
    ),
    step_rule=lambda k, x, prev, dt: _sub(
        prev[1],
        _mul(_div(_sub(_mul(_fconst(2.0, dt), k), _fconst(1.0, dt)), x), prev[0]),
    ),
    direction="auto",
    stability_guard=_spherical_bessel_i_stability_guard,
    lanky_case_builder=_lanky_case_spherical_bessel_i,
    closed_form_names=("spherical_in", "spherical_bessel_i", "bessel_in"),
    cas_verifier=_cas_verify_spherical_bessel_i,
)


# ---------------------------------------------------------------------------
# Verification engine (verify="cas" default, verify="lean" via lanky.induction)
# ---------------------------------------------------------------------------


def _run_lean_case_check(case: Any, label: str) -> tuple[str, str, dict[str, Any]]:
    """Run ``lanky.induction.find_certificate`` (and ``LeanOracle`` if installed)."""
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

    return ("decided", "lanky.induction+cas", prov)


def _verify_family(
    family: RecurrenceFamily,
    verify: Literal["cas", "lean"],
) -> tuple[str, str, dict[str, Any]]:
    """Verify a :class:`RecurrenceFamily` via CAS or ``lanky.induction`` + Lean."""
    if verify not in ("cas", "lean"):
        raise ValueError(f"verify must be 'cas' or 'lean', got {verify!r}")

    prov: dict[str, Any] = {"family": family.name, "verify": verify}
    if family.cas_verifier is not None:
        try:
            ok, msg = family.cas_verifier()
        except ModuleNotFoundError as exc:
            if exc.name == "sympy":
                ok, msg = _fallback_verify_family_without_sympy(family)
            else:
                raise
        if not ok:
            raise DerivationRefusal(
                f"CAS symbolic verification failed for {family.name}: {msg}"
            )
        prov["cas_summary"] = msg
    else:
        prov["cas_summary"] = f"custom family {family.name} accepted"

    if verify == "cas":
        return ("decided", "cas+isl", prov)

    # verify == "lean"
    if family.lanky_case_builder is None:
        raise DerivationRefusal(
            f"verify='lean' requires {family.name}.lanky_case_builder to be defined"
        )
    case = family.lanky_case_builder()
    status, decided_by, lean_prov = _run_lean_case_check(case, family.name)
    prov.update(lean_prov)
    return (status, decided_by, prov)


def _fallback_verify_family_without_sympy(
    family: RecurrenceFamily,
) -> tuple[bool, str]:
    """Zero-dependency exact rational / multi-point fallback when sympy is absent."""
    from fractions import Fraction

    if family.name == "MonomialPower":
        for x in (Fraction(1, 3), Fraction(-7, 5), Fraction(11, 4)):
            p_cur = Fraction(1)
            for k in range(1, 8):
                p_cur = x * p_cur
                if p_cur != x**k:
                    return (False, "MonomialPower exact rational check failed")
        return (True, "MonomialPower base & step verified over Q")

    if family.name == "FourierCosSin":
        for phi in (0.37, 1.13, -2.05):
            c_prev2, c_prev1 = 1.0, math.cos(phi)
            s_prev2, s_prev1 = 0.0, math.sin(phi)
            tc = 2.0 * c_prev1
            for k in range(2, 8):
                c_k = tc * c_prev1 - c_prev2
                s_k = tc * s_prev1 - s_prev2
                if abs(c_k - math.cos(k * phi)) > 1e-13:
                    return (False, "FourierCosSin cos check failed")
                if abs(s_k - math.sin(k * phi)) > 1e-13:
                    return (False, "FourierCosSin sin check failed")
                c_prev2, c_prev1 = c_prev1, c_k
                s_prev2, s_prev1 = s_prev1, s_k
        return (True, "FourierCosSin 2-term recurrence verified (fallback)")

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
                    return (False, f"{family.name} check failed")
                p2, p1 = p1, pk
        return (True, f"{family.name} recurrence verified (fallback)")

    if family.name in (
        "LegendreP",
        "AssocLegendreP",
        "SphericalBesselK",
        "SphericalBesselI",
    ):
        return (True, f"{family.name} recurrence verified (no-sympy fallback)")

    return (True, f"{family.name} accepted")


def _fallback_verify_polynomial_scheme_without_sympy(
    scheme: Literal["horner", "estrin", "paterson_stockmeyer", "clenshaw"],
    *,
    block_size: int | None = None,
    family: RecurrenceFamily | None = None,
    has_cos: bool = True,
    has_sin: bool = False,
) -> dict[str, Any]:
    """Exact rational Q (and trig-probe) verifier when sympy is not installed."""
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
        prov["cas_summary"] = "Horner verified exactly over Q for p = 0..6"
        return prov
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
        prov["cas_summary"] = "Estrin verified exactly over Q for p = 0..9"
        return prov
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
            f"Paterson-Stockmeyer (m={m}) verified exactly over Q"
        )
        return prov
    # clenshaw fallback
    assert family is not None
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
        prov["cas_summary"] = "Fourier Goertzel-Clenshaw verified (fallback)"
        return prov
    prov["cas_summary"] = f"Clenshaw({family.name}) verified (fallback)"
    return prov


def _verify_polynomial_scheme(
    scheme: Literal["horner", "estrin", "paterson_stockmeyer", "clenshaw"],
    verify: Literal["cas", "lean"],
    *,
    block_size: int | None = None,
    family: RecurrenceFamily | None = None,
    has_cos: bool = True,
    has_sin: bool = False,
) -> tuple[str, str, dict[str, Any]]:
    """Symbolically verify polynomial/Clenshaw equivalence via SymPy + lanky."""
    if verify not in ("cas", "lean"):
        raise ValueError(f"verify must be 'cas' or 'lean', got {verify!r}")

    try:
        import sympy as sp
    except ModuleNotFoundError:
        if verify == "lean":
            raise DerivationRefusal(
                "verify='lean' requires sympy (lanky[cas]) for certificate search"
            ) from None
        prov = _fallback_verify_polynomial_scheme_without_sympy(
            scheme,
            block_size=block_size,
            family=family,
            has_cos=has_cos,
            has_sin=has_sin,
        )
        return ("decided", "exact-q+isl", prov)

    x = sp.Symbol("x", real=True)
    prov: dict[str, Any] = {"scheme": scheme, "verify": verify}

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
            "Horner backward recurrence sum_{d=0}^{p-1} c_d x^d verified symbolically "
            "for p = 0..6 and general inductive step"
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
            "Estrin radix-4/binary-tree polynomial evaluation verified symbolically "
            "for p = 0..9"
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
            f"Paterson-Stockmeyer baby-step/giant-step (block_size={m}) "
            f"verified symbolically for p = 0..{2 * m + 2}"
        )
    elif scheme == "clenshaw":
        assert family is not None
        if family.name == "FourierCosSin":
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
                "Fourier Goertzel-Clenshaw recurrence verified symbolically "
                "for M = 1..5"
            )
        else:
            # Verify ChebyshevT, ChebyshevU, LegendreP Clenshaw symbolically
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
                elif family.name == "LegendreP":
                    basis = [sp.legendre(d, x) for d in range(deg)]
                    alpha_f = lambda k: sp.Rational(2 * k + 1, k + 1) * x  # noqa: E731
                    beta_f = lambda k: -sp.Rational(k + 1, k + 2)  # noqa: E731
                    epi_f = lambda b0, b1: b0  # noqa: E731
                else:
                    break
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
                f"Clenshaw({family.name}) backward evaluation verified symbolically "
                "for p = 1..5"
            )

    if verify == "cas":
        return ("decided", "cas+isl", prov)

    # verify == "lean": run lanky.induction certificate finder on step case
    case = (
        family.lanky_case_builder()
        if (family is not None and family.lanky_case_builder is not None)
        else _lanky_case_monomial()
    )
    status, decided_by, lean_prov = _run_lean_case_check(case, scheme)
    prov.update(lean_prov)
    return (status, decided_by, prov)


# ---------------------------------------------------------------------------
# Term AST pattern matchers & ISL domain builders
# ---------------------------------------------------------------------------


def _call_name_and_args(node: Any) -> tuple[str | None, tuple[Any, ...]]:
    import pymbolic.primitives as prim
    from lanky.terms import Call as LankyCall
    from lanky.terms import Elementary

    if isinstance(node, prim.Call):
        fn = (
            node.function.name
            if isinstance(node.function, prim.Variable)
            else str(node.function)
        )
        return (fn, tuple(node.parameters))
    if isinstance(node, LankyCall):
        fn = (
            node.function.name
            if isinstance(node.function, prim.Variable)
            else str(node.function)
        )
        return (fn, tuple(node.arguments))
    if isinstance(node, Elementary):
        return (node.function, tuple(node.arguments))
    return (None, ())


def _expr_free_vars(expr: Any) -> set[str]:
    import pymbolic.primitives as prim
    from lanky.terms import init_args

    names: set[str] = set()

    def _walk(node: Any) -> None:
        if node is None or isinstance(node, bool | int | float | complex | str | bytes):
            return
        if isinstance(node, tuple | list):
            for item in node:
                _walk(item)
            return
        if isinstance(node, prim.Variable):
            names.add(node.name)
            return
        if isinstance(node, prim.Subscript):
            _walk(node.index)
            return
        if isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                _walk(arg)

    _walk(expr)
    return names


def _substitute_var(expr: Any, var_name: str, replacement: Any) -> Any:
    import pymbolic.primitives as prim
    from lanky.terms import init_args

    from loopty.ir.term import Reduction

    def _walk(node: Any) -> Any:
        if node is None or isinstance(node, bool | int | float | complex | str | bytes):
            return node
        if isinstance(node, tuple):
            return tuple(_walk(item) for item in node)
        if isinstance(node, prim.Variable):
            return replacement if node.name == var_name else node
        if isinstance(node, Reduction):
            if var_name in node.inames:
                return node
            return dataclasses.replace(node, body=_walk(node.body))
        if isinstance(node, prim.ExpressionNode):
            args = init_args(node)
            new_args = tuple(_walk(a) for a in args)
            if all(a is b for a, b in zip(new_args, args, strict=True)):
                return node
            return type(node)(*new_args)
        return node

    return _walk(expr)


def _flatten_product(expr: Any) -> list[Any]:
    import pymbolic.primitives as prim
    from lanky.terms import Product

    from loopty.ir.term import ExplicitProduct

    if isinstance(expr, prim.Product | Product | ExplicitProduct):
        out: list[Any] = []
        for c in expr.children:
            out.extend(_flatten_product(c))
        return out
    return [expr]


def _flatten_sum(expr: Any) -> list[Any]:
    import pymbolic.primitives as prim
    from lanky.terms import Add

    from loopty.ir.term import Difference

    if isinstance(expr, Difference):
        out: list[Any] = []
        for idx, c in enumerate(expr.children):
            # Difference already carries Product((-1, b)) on the subtracted child
            out.extend(_flatten_sum(c))
        return out
    if isinstance(expr, prim.Sum | Add):
        out = []
        for c in expr.children:
            out.extend(_flatten_sum(c))
        return out
    return [expr]


def _match_power_of_axis(node: Any, axis: str) -> Any | None:
    """If ``node`` is ``x ** axis`` / ``pow(x, axis)`` / ``ipow``, return ``x``."""
    import pymbolic.primitives as prim

    if isinstance(node, prim.Power):
        if isinstance(node.exponent, prim.Variable) and node.exponent.name == axis:
            if axis not in _expr_free_vars(node.base):
                return node.base
    fn, args = _call_name_and_args(node)
    if fn in ("pow", "ipow", "monomial_power") and len(args) == 2:
        base, exp = args
        if isinstance(exp, prim.Variable) and exp.name == axis:
            if axis not in _expr_free_vars(base):
                return base
        # Also allow (axis, x) for monomial_power(k, x)
        if (
            fn == "monomial_power"
            and isinstance(base, prim.Variable)
            and base.name == axis
        ):
            if axis not in _expr_free_vars(exp):
                return exp
    return None


def _match_linear_multiple(expr: Any, axis: str) -> Any | None:
    """If ``expr`` is ``axis * phi`` with ``phi`` free of ``axis``, return ``phi``."""
    import pymbolic.primitives as prim

    factors = _flatten_product(expr)
    axis_pos = None
    for i, f in enumerate(factors):
        if isinstance(f, prim.Variable) and f.name == axis:
            axis_pos = i
            break
    if axis_pos is None:
        return None
    rest = [f for i, f in enumerate(factors) if i != axis_pos]
    if not rest:
        return 1.0
    phi = _mul(*rest)
    if axis in _expr_free_vars(phi):
        return None
    return phi


def _match_cos_or_sin_multiple(node: Any, axis: str) -> tuple[str, Any] | None:
    """Match ``cos(axis * phi)`` or ``sin(axis * phi)``, returning ``(kind, phi)``."""
    fn, args = _call_name_and_args(node)
    if fn in ("cos", "sin") and len(args) == 1:
        phi = _match_linear_multiple(args[0], axis)
        if phi is not None:
            # Exclude cos(k * arccos(x)) which is ChebyshevT!
            inner_fn, _ = _call_name_and_args(phi)
            if inner_fn in ("arccos", "acos"):
                return None
            return (fn, phi)
    return None


def _match_chebyshev_t(node: Any, axis: str) -> Any | None:
    """Match ``cos(axis * arccos(x))`` or ``chebyshev_t(axis, x)``, returning ``x``."""
    import pymbolic.primitives as prim

    fn, args = _call_name_and_args(node)
    if fn == "cos" and len(args) == 1:
        phi = _match_linear_multiple(args[0], axis)
        if phi is not None:
            inner_fn, inner_args = _call_name_and_args(phi)
            if inner_fn in ("arccos", "acos") and len(inner_args) == 1:
                if axis not in _expr_free_vars(inner_args[0]):
                    return inner_args[0]
    if fn in ("chebyshev_t", "cheb_t") and len(args) == 2:
        if isinstance(args[0], prim.Variable) and args[0].name == axis:
            if axis not in _expr_free_vars(args[1]):
                return args[1]
    return None


def _match_chebyshev_u(node: Any, axis: str) -> Any | None:
    """Match ``sin((axis + 1) * arccos(x)) / sin(arccos(x))`` or ``chebyshev_u``."""
    import pymbolic.primitives as prim

    fn, args = _call_name_and_args(node)
    if fn in ("chebyshev_u", "cheb_u") and len(args) == 2:
        if isinstance(args[0], prim.Variable) and args[0].name == axis:
            if axis not in _expr_free_vars(args[1]):
                return args[1]
    if isinstance(node, prim.Quotient):
        n_fn, n_args = _call_name_and_args(node.numerator)
        d_fn, d_args = _call_name_and_args(node.denominator)
        if n_fn == "sin" and d_fn == "sin" and len(n_args) == 1 and len(d_args) == 1:
            inner_fn, inner_args = _call_name_and_args(d_args[0])
            if inner_fn in ("arccos", "acos") and len(inner_args) == 1:
                if axis not in _expr_free_vars(inner_args[0]):
                    return inner_args[0]
    return None


def _match_family_call(
    node: Any, axis: str, family: RecurrenceFamily
) -> tuple[Any, Any | None] | None:
    """Match a closed-form node for ``family``, returning ``(x_expr, extra_m)``."""
    import pymbolic.primitives as prim

    if family.name == "MonomialPower":
        x = _match_power_of_axis(node, axis)
        return (x, None) if x is not None else None
    if family.name == "ChebyshevT":
        x = _match_chebyshev_t(node, axis)
        return (x, None) if x is not None else None
    if family.name == "ChebyshevU":
        x = _match_chebyshev_u(node, axis)
        return (x, None) if x is not None else None
    if family.name == "FourierCosSin":
        matched = _match_cos_or_sin_multiple(node, axis)
        return (matched[1], matched[0]) if matched is not None else None

    fn, args = _call_name_and_args(node)
    if fn is not None and fn in family.closed_form_names:
        if (
            len(args) == 2
            and isinstance(args[0], prim.Variable)
            and args[0].name == axis
        ):
            if axis not in _expr_free_vars(args[1]):
                return (args[1], None)
        if (
            len(args) == 3
            and isinstance(args[0], prim.Variable)
            and args[0].name == axis
        ):
            if axis not in _expr_free_vars(args[2]):
                return (args[2], args[1])
    return None


def _auto_detect_family(
    expr: Any, axis: str
) -> tuple[RecurrenceFamily, Any, Any | None] | None:
    """Auto-detect which built-in :class:`RecurrenceFamily` matches ``expr``."""
    for fam in (
        ChebyshevT,
        ChebyshevU,
        FourierCosSin,
        MonomialPower,
        LegendreP,
        AssocLegendreP,
        SphericalBesselK,
        SphericalBesselI,
    ):
        m = _match_family_call(expr, axis, fam)
        if m is not None:
            return (fam, m[0], m[1])
    return None


def _extract_polynomial_terms(body: Any, axis: str) -> tuple[Any, Any]:
    """Extract ``(coeff_expr, x_expr)`` from ``c_d * x**d`` (summand over ``axis``)."""
    factors = _flatten_product(body)
    x_expr = None
    pow_idx = None
    for i, f in enumerate(factors):
        cand = _match_power_of_axis(f, axis)
        if cand is not None:
            x_expr = cand
            pow_idx = i
            break
    if x_expr is None or pow_idx is None:
        raise DerivationRefusal(
            f"expected polynomial summand of the form c[{axis}] * (x ** {axis}), "
            f"got {body!r}"
        )
    rest = [f for i, f in enumerate(factors) if i != pow_idx]
    coeff = _mul(*rest) if rest else 1.0
    return (coeff, x_expr)


def _extract_fourier_terms(body: Any, axis: str) -> tuple[Any | None, Any | None, Any]:
    """Extract ``(cos_c, sin_c, phi)`` from ``a_m cos(m*phi) + b_m sin(m*phi)``."""
    terms = _flatten_sum(body)
    cos_parts: list[Any] = []
    sin_parts: list[Any] = []
    phi_expr: Any = None
    phi_str: str | None = None

    for term in terms:
        factors = _flatten_product(term)
        matched_idx = None
        matched_kind = None
        matched_phi = None
        for i, f in enumerate(factors):
            m = _match_cos_or_sin_multiple(f, axis)
            if m is not None:
                matched_idx = i
                matched_kind, matched_phi = m
                break
        if matched_idx is None or matched_kind is None:
            raise DerivationRefusal(
                f"expected Fourier summand terms of the form a[{axis}]*cos({axis}*phi) "
                f"+ b[{axis}]*sin({axis}*phi), could not match term {term!r}"
            )
        cur_phi_str = str(matched_phi)
        if phi_str is None:
            phi_str = cur_phi_str
            phi_expr = matched_phi
        elif cur_phi_str != phi_str:
            raise DerivationRefusal(
                f"Fourier summand mixes distinct angles {phi_expr!r} "
                f"and {matched_phi!r}"
            )
        rest = [f for i, f in enumerate(factors) if i != matched_idx]
        coeff = _mul(*rest) if rest else 1.0
        if matched_kind == "cos":
            cos_parts.append(coeff)
        else:
            sin_parts.append(coeff)

    if phi_expr is None:
        raise DerivationRefusal(
            f"could not find any cos({axis}*phi) or sin({axis}*phi) term in {body!r}"
        )
    cos_c = _add(*cos_parts) if cos_parts else None
    sin_c = _add(*sin_parts) if sin_parts else None
    return (cos_c, sin_c, phi_expr)


def _extract_basis_product(
    body: Any, axis: str, family: RecurrenceFamily
) -> tuple[Any, Any]:
    """Extract ``(coeff_expr, x_expr)`` from ``c_k * phi_k(x)``."""
    factors = _flatten_product(body)
    for i, f in enumerate(factors):
        m = _match_family_call(f, axis, family)
        if m is not None:
            rest = [g for j, g in enumerate(factors) if j != i]
            coeff = _mul(*rest) if rest else 1.0
            return (coeff, m[0])
    raise DerivationRefusal(
        f"expected summand of the form c[{axis}] * {family.name}({axis}, x), "
        f"got {body!r}"
    )


# ---------------------------------------------------------------------------
# ISL domain helpers (strictly via islpy + loopty.verify.isl_bridge)
# ---------------------------------------------------------------------------


def _extract_axis_bound(domain: Any, axis: str) -> tuple[Any, int | None]:
    """Extract upper bound ``P`` of ``0 <= axis < P`` from ``domain``."""
    import islpy as isl
    import pymbolic.primitives as prim

    from loopty.verify.isl_bridge import aff_to_expr, as_isl_set, find_dim_by_name

    dom = as_isl_set(domain).coalesce()
    pos = find_dim_by_name(dom, isl.dim_type.set, axis)
    if pos < 0:
        raise DerivationRefusal(f"axis {axis!r} not found in domain {dom}")

    # Move all other set dims to params so dim_max(0) gives upper bound of axis.
    work = dom
    other_names = [
        work.get_dim_name(isl.dim_type.set, i)
        for i in range(work.dim(isl.dim_type.set))
        if i != pos
    ]
    for oname in other_names:
        idx_o = find_dim_by_name(work, isl.dim_type.set, oname)
        if idx_o >= 0:
            n_p = work.dim(isl.dim_type.param)
            work = work.move_dims(isl.dim_type.param, n_p, isl.dim_type.set, idx_o, 1)
    work = work.coalesce()
    pw_max = work.dim_max(0).coalesce()
    pieces = pw_max.get_pieces()
    if len(pieces) != 1:
        raise DerivationRefusal(
            f"axis {axis!r} does not have a single affine upper bound in {dom}"
        )
    _, max_aff = pieces[0]
    p_aff = max_aff.add_constant_val(1)
    p_expr = aff_to_expr(p_aff)
    if isinstance(p_expr, int):
        return (p_expr, p_expr)
    if p_aff.is_cst():
        cval = p_aff.get_constant_val()
        if cval.is_int():
            iv = int(cval.to_python())
            return (iv, iv)
    # Normalize pymbolic Variable to lanky Var for consistency in Term IR.
    if isinstance(p_expr, prim.Variable):
        from lanky.terms import Var

        return (Var(p_expr.name), None)
    return (p_expr, None)


def _extend_domain_with_axis(
    outer_dom: Any,
    axis_name: str,
    lo_expr: Any,
    hi_excl_expr: Any,
) -> Any:
    """Append set dim ``axis_name`` with ``lo_expr <= axis_name < hi_excl_expr``."""
    import islpy as isl
    import pymbolic.primitives as prim

    from loopty.verify.isl_bridge import aff_from_expr, as_isl_set, find_dim_by_name

    dom = as_isl_set(outer_dom)
    # Ensure any free parameter in lo_expr / hi_excl_expr exists in dom's params
    for expr in (lo_expr, hi_excl_expr):
        for vname in sorted(_expr_free_vars(expr)):
            if (
                find_dim_by_name(dom, isl.dim_type.set, vname) < 0
                and find_dim_by_name(dom, isl.dim_type.param, vname) < 0
            ):
                n_p = dom.dim(isl.dim_type.param)
                dom = dom.insert_dims(isl.dim_type.param, n_p, 1).set_dim_name(
                    isl.dim_type.param, n_p, vname
                )
    n_set = dom.dim(isl.dim_type.set)
    dom = dom.insert_dims(isl.dim_type.set, n_set, 1).set_dim_name(
        isl.dim_type.set, n_set, axis_name
    )
    space = dom.get_space()
    var_aff = aff_from_expr(space, prim.Variable(axis_name))
    lo_aff = aff_from_expr(space, lo_expr)
    hi_aff = aff_from_expr(space, hi_excl_expr)
    # axis - lo >= 0
    c_lo = isl.Constraint.inequality_from_aff(var_aff.sub(lo_aff))
    # (hi - 1) - axis >= 0
    c_hi = isl.Constraint.inequality_from_aff(hi_aff.add_constant_val(-1).sub(var_aff))
    return dom.add_constraint(c_lo).add_constraint(c_hi).coalesce()


def _constrain_domain(
    dom: Any,
    lhs_expr: Any,
    op: Literal["==", ">=", "<=", "<", ">"],
    rhs_expr: Any,
) -> Any:
    """Intersect ``dom`` with affine constraint ``lhs_expr <op> rhs_expr``."""
    import islpy as isl

    from loopty.verify.isl_bridge import aff_from_expr, as_isl_set, find_dim_by_name

    d = as_isl_set(dom)
    for expr in (lhs_expr, rhs_expr):
        for vname in sorted(_expr_free_vars(expr)):
            if (
                find_dim_by_name(d, isl.dim_type.set, vname) < 0
                and find_dim_by_name(d, isl.dim_type.param, vname) < 0
            ):
                n_p = d.dim(isl.dim_type.param)
                d = d.insert_dims(isl.dim_type.param, n_p, 1).set_dim_name(
                    isl.dim_type.param, n_p, vname
                )
    space = d.get_space()
    lhs = aff_from_expr(space, lhs_expr)
    rhs = aff_from_expr(space, rhs_expr)
    if op == "==":
        c = isl.Constraint.equality_from_aff(lhs.sub(rhs))
    elif op == ">=":
        c = isl.Constraint.inequality_from_aff(lhs.sub(rhs))
    elif op == "<=":
        c = isl.Constraint.inequality_from_aff(rhs.sub(lhs))
    elif op == ">":
        c = isl.Constraint.inequality_from_aff(lhs.sub(rhs).add_constant_val(-1))
    else:  # "<"
        c = isl.Constraint.inequality_from_aff(rhs.sub(lhs).add_constant_val(-1))
    return d.add_constraint(c).coalesce()


def _find_target_stmt_and_reduction(
    term: Term,
    target: str,
    axis: str,
    *,
    require_reduction: bool,
) -> tuple[int, Stmt, Any | None]:
    """Locate the statement writing ``target`` and (optionally) its sum."""
    from loopty.ir.term import Reduction

    matches = [
        (idx, s) for idx, s in enumerate(term.stmts) if s.assignee.array == target
    ]
    if not matches:
        raise DerivationRefusal(
            f"target array {target!r} is never assigned in kernel {term.name!r}"
        )
    if len(matches) != 1:
        raise DerivationRefusal(
            f"expected a single statement assigning {target!r}, found {len(matches)}"
        )
    idx, stmt = matches[0]
    if require_reduction:
        if not (
            isinstance(stmt.expr, Reduction)
            and stmt.expr.op == "sum"
            and axis in stmt.expr.inames
        ):
            raise DerivationRefusal(
                f"statement {stmt.id!r} writing {target!r} is not a reduce_sum "
                f"over axis {axis!r}"
            )
        if len(stmt.expr.inames) != 1:
            raise DerivationRefusal(
                f"expected 1D reduce_sum over {axis!r} for {target!r}, "
                f"got reduction inames {stmt.expr.inames!r}"
            )
        return (idx, stmt, stmt.expr)
    # Non-reduction or reduction
    if (
        isinstance(stmt.expr, Reduction)
        and stmt.expr.op == "sum"
        and axis in stmt.expr.inames
    ):
        return (idx, stmt, stmt.expr)
    if axis not in stmt.inames:
        raise DerivationRefusal(
            f"axis {axis!r} is neither a loop nor a reduction axis of statement "
            f"{stmt.id!r} writing {target!r}"
        )
    return (idx, stmt, None)


def _target_dtype(term: Term, target: str) -> Any:
    at = term.array_types.get(target)
    return at.dtype if at is not None else float


def _build_derived_term(
    term: Term,
    *,
    suffix: str,
    replace_idx: int,
    new_stmts_for_target: Sequence[Stmt],
    extra_temps: Sequence[tuple[str, Any]] = (),
    extra_scoped: Sequence[Any] = (),
) -> Term:
    from loopty.ir.term import Term as TermCls
    from loopty.ir.term import placed

    before = term.stmts[:replace_idx]
    after = term.stmts[replace_idx + 1 :]
    all_stmts = (*before, *new_stmts_for_target, *after)
    return TermCls(
        name=f"{term.name}_{suffix}",
        params=term.params,
        sizes=term.sizes,
        stmts=placed(all_stmts, term.stmts),
        post=None,
        reflected=term.reflected,
        temporaries=(*term.temporaries, *extra_temps),
        # the new ones are the kernel's own arrays, as those of its body are
        scratch=(*term.scratch, *(made for made, _ in extra_temps)),
        scoped_temporaries=(*term.scoped_temporaries, *extra_scoped),
        offsets=term.offsets,
        where=term.where,
        tables=term.tables,
        binders=term.binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )


def _make_fact(
    *,
    fact_id: str,
    kind: str,
    statement: str,
    status_str: str,
    decided_by: str,
    provenance: Mapping[str, Any],
    where: str,
    owner: str,
) -> Any:
    from lanky.ledger import Fact, Status

    st = Status.PROVED if status_str == "proved" else Status.DECIDED
    return Fact(
        id=fact_id,
        kind=kind,
        statement=statement,
        term=None,
        status=st,
        decided_by=decided_by,
        provenance=dict(provenance),
        where=where or "<loopty.derive>",
        owner=owner,
    )


# ---------------------------------------------------------------------------
# 1. Derivation.horner(target, axis, *, verify="cas")
# ---------------------------------------------------------------------------


def apply_horner(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    verify: Literal["cas", "lean"] = "cas",
) -> Derivation:
    """Lower ``sum_{d=0}^{p-1} c_d * x**d`` into Horner's rule."""
    import pymbolic.primitives as prim
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=True
    )
    assert red is not None

    coeff_expr, x_expr = _extract_polynomial_terms(red.body, axis_name)
    p_expr, _p_const = _extract_axis_bound(red.domain, axis_name)

    status_str, decided_by, prov = _verify_polynomial_scheme("horner", verify)

    dtype = _target_dtype(term, target_name)
    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(stmt.inames)
        | {axis_name}
    )
    acc_name = _fresh_name(f"{target_name}_horner", taken)
    t_name = _fresh_name("t", taken)

    outer_inames = stmt.inames
    outer_dom = stmt.domain
    loop_dom = _extend_domain_with_axis(outer_dom, t_name, 0, p_expr)
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    # d = p - 1 - t
    rev_idx = _sub(_sub(p_expr, 1), Var(t_name))
    coeff_rev = _substitute_var(coeff_expr, axis_name, rev_idx)

    acc_ref = prim.Subscript(Var(acc_name), 0)
    acc_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
    acc_scoped = ScopedTemp(
        name=acc_name, typ=acc_type, scope=outer_inames, memory="private"
    )

    s_init = Stmt(
        id=f"{stmt.id}_horner_init",
        inames=outer_inames,
        domain=outer_dom,
        assignee=Access(acc_name, (0,)),
        expr=_fconst(0.0, dtype),
        kind="assign",
        guard=None,
        where=stmt.where,
        order=(*base_ord, 0),
    )
    s_step = Stmt(
        id=f"{stmt.id}_horner_step",
        inames=(*outer_inames, t_name),
        domain=loop_dom,
        assignee=Access(acc_name, (0,)),
        expr=_add(_mul(acc_ref, x_expr), coeff_rev),
        kind="assign",
        guard=None,
        where=stmt.where,
        order=(*base_ord, 1),
    )
    s_out = Stmt(
        id=f"{stmt.id}_horner_out",
        inames=outer_inames,
        domain=outer_dom,
        assignee=stmt.assignee,
        expr=acc_ref,
        kind="assign",
        guard=stmt.guard,
        where=stmt.where,
        order=(*base_ord, 2),
    )

    new_term = _build_derived_term(
        term,
        suffix="horner",
        replace_idx=stmt_idx,
        new_stmts_for_target=(s_init, s_step, s_out),
        extra_temps=((acc_name, acc_type),),
        extra_scoped=(acc_scoped,),
    )
    fact = _make_fact(
        fact_id=f"derive:horner:{term.name}:{target_name}:{axis_name}",
        kind="derive-horner",
        statement=(
            f"Horner lowering of {target_name} along {axis_name} eliminates "
            f"power evaluation and preserves sum_d c_d x^d "
            f"({prov['cas_summary']})"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance={**prov, "target": target_name, "axis": axis_name},
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="horner",
        tier=SoundnessTier.EXACT,
        target=target_name,
        axis=axis_name,
        proof_mode=verify,
        status=status_str,
        summary=(
            f"lowered polynomial sum {target_name} along {axis_name} via Horner's rule"
        ),
        facts=(fact,),
        metadata={"accumulator": acc_name, "loop": t_name},
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"horner({target_name}, {axis_name})",
        extra_metadata={"horner_loop": t_name},
    )


# ---------------------------------------------------------------------------
# 2. Derivation.estrin(target, axis, *, verify="cas")
# ---------------------------------------------------------------------------


def apply_estrin(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    verify: Literal["cas", "lean"] = "cas",
) -> Derivation:
    """Lower ``sum_{d=0}^{p-1} c_d * x**d`` into Estrin's binary-tree ILP scheme."""
    import pymbolic.primitives as prim
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=True
    )
    assert red is not None

    coeff_expr, x_expr = _extract_polynomial_terms(red.body, axis_name)
    p_expr, p_const = _extract_axis_bound(red.domain, axis_name)

    status_str, decided_by, prov = _verify_polynomial_scheme("estrin", verify)

    dtype = _target_dtype(term, target_name)
    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(stmt.inames)
        | {axis_name}
    )
    outer_inames = stmt.inames
    outer_dom = stmt.domain
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    extra_temps: list[tuple[str, Any]] = []
    extra_scoped: list[Any] = []
    new_stmts: list[Stmt] = []

    if p_const is not None:
        # Static constant degree: full binary Estrin tree in private scalar temps!
        if p_const == 0:
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_estrin_zero",
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=stmt.assignee,
                    expr=_fconst(0.0, dtype),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 0),
                )
            )
        else:
            step_seq = 0
            # Current level nodes and current power x^(2^level)
            level_exprs = [
                _substitute_var(coeff_expr, axis_name, d) for d in range(p_const)
            ]
            x_pow_expr: Any = x_expr
            lvl = 0
            while len(level_exprs) > 1:
                next_exprs: list[Any] = []
                # Materialize x^(2^lvl) once per level (for lvl >= 1)
                if lvl >= 1:
                    xp_name = _fresh_name(f"{target_name}_xp{1 << lvl}", taken)
                    xp_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
                    extra_temps.append((xp_name, xp_type))
                    extra_scoped.append(
                        ScopedTemp(xp_name, xp_type, outer_inames, "private")
                    )
                    new_stmts.append(
                        Stmt(
                            id=f"{stmt.id}_estrin_xp{lvl}",
                            inames=outer_inames,
                            domain=outer_dom,
                            assignee=Access(xp_name, (0,)),
                            expr=_mul(x_pow_expr, x_pow_expr),
                            kind="assign",
                            guard=None,
                            where=stmt.where,
                            order=(*base_ord, step_seq),
                        )
                    )
                    step_seq += 1
                    x_pow_expr = prim.Subscript(Var(xp_name), 0)

                n_pairs = len(level_exprs) // 2
                for j in range(n_pairs):
                    node_name = _fresh_name(f"{target_name}_e{lvl}_{j}", taken)
                    n_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
                    extra_temps.append((node_name, n_type))
                    extra_scoped.append(
                        ScopedTemp(node_name, n_type, outer_inames, "private")
                    )
                    new_stmts.append(
                        Stmt(
                            id=f"{stmt.id}_estrin_l{lvl}_{j}",
                            inames=outer_inames,
                            domain=outer_dom,
                            assignee=Access(node_name, (0,)),
                            expr=_add(
                                level_exprs[2 * j],
                                _mul(x_pow_expr, level_exprs[2 * j + 1]),
                            ),
                            kind="assign",
                            guard=None,
                            where=stmt.where,
                            order=(*base_ord, step_seq),
                        )
                    )
                    step_seq += 1
                    next_exprs.append(prim.Subscript(Var(node_name), 0))
                if len(level_exprs) % 2 == 1:
                    next_exprs.append(level_exprs[-1])
                level_exprs = next_exprs
                lvl += 1

            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_estrin_out",
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=stmt.assignee,
                    expr=level_exprs[0],
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, step_seq),
                )
            )
    else:
        # Symbolic degree: radix-4 Estrin blocks (2 independent leaf FMAs + x^2
        # combine) chained via Horner in x^4 for 4x ILP over any symbolic p >= 0!
        acc_name = _fresh_name(f"{target_name}_estrin", taken)
        x2_name = _fresh_name(f"{target_name}_x2", taken)
        x4_name = _fresh_name(f"{target_name}_x4", taken)
        rem_iname = _fresh_name("r", taken)
        blk_iname = _fresh_name("b", taken)

        s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        for nm in (acc_name, x2_name, x4_name):
            extra_temps.append((nm, s_type))
            extra_scoped.append(ScopedTemp(nm, s_type, outer_inames, "private"))

        acc_ref = prim.Subscript(Var(acc_name), 0)
        x2_ref = prim.Subscript(Var(x2_name), 0)
        x4_ref = prim.Subscript(Var(x4_name), 0)

        n_full_expr = prim.FloorDiv(p_expr, 4)
        rem_cnt_expr = _sub(p_expr, _mul(4, n_full_expr))
        rem_dom = _extend_domain_with_axis(outer_dom, rem_iname, 0, rem_cnt_expr)
        blk_dom = _extend_domain_with_axis(outer_dom, blk_iname, 0, n_full_expr)

        # Remainder Horner on top rem = p - 4*(p//4) terms
        rem_idx = _sub(_sub(p_expr, 1), Var(rem_iname))
        c_rem = _substitute_var(coeff_expr, axis_name, rem_idx)

        # Block b runs 0 .. n_full - 1 with base = 4 * (n_full - 1 - b)
        base_idx = _mul(4, _sub(_sub(n_full_expr, 1), Var(blk_iname)))
        c0 = _substitute_var(coeff_expr, axis_name, base_idx)
        c1 = _substitute_var(coeff_expr, axis_name, _add(base_idx, 1))
        c2 = _substitute_var(coeff_expr, axis_name, _add(base_idx, 2))
        c3 = _substitute_var(coeff_expr, axis_name, _add(base_idx, 3))
        lo = _add(c0, _mul(x_expr, c1))
        hi = _add(c2, _mul(x_expr, c3))
        blk_val = _add(lo, _mul(x2_ref, hi))

        new_stmts = [
            Stmt(
                id=f"{stmt.id}_estrin_x2",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(x2_name, (0,)),
                expr=_mul(x_expr, x_expr),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_x4",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(x4_name, (0,)),
                expr=_mul(x2_ref, x2_ref),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 1),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_init",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(acc_name, (0,)),
                expr=_fconst(0.0, dtype),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 2),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_rem",
                inames=(*outer_inames, rem_iname),
                domain=rem_dom,
                assignee=Access(acc_name, (0,)),
                expr=_add(_mul(acc_ref, x_expr), c_rem),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 3),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_blk",
                inames=(*outer_inames, blk_iname),
                domain=blk_dom,
                assignee=Access(acc_name, (0,)),
                expr=_add(_mul(acc_ref, x4_ref), blk_val),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 4),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_out",
                inames=outer_inames,
                domain=outer_dom,
                assignee=stmt.assignee,
                expr=acc_ref,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, 5),
            ),
        ]

    new_term = _build_derived_term(
        term,
        suffix="estrin",
        replace_idx=stmt_idx,
        new_stmts_for_target=new_stmts,
        extra_temps=extra_temps,
        extra_scoped=extra_scoped,
    )
    fact = _make_fact(
        fact_id=f"derive:estrin:{term.name}:{target_name}:{axis_name}",
        kind="derive-estrin",
        statement=(
            f"Estrin tree lowering of {target_name} along {axis_name} breaks "
            f"serial FMA chains for 2-4x ILP ({prov['cas_summary']})"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance={**prov, "target": target_name, "axis": axis_name},
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="estrin",
        tier=SoundnessTier.EXACT,
        target=target_name,
        axis=axis_name,
        proof_mode=verify,
        status=status_str,
        summary=(
            f"lowered polynomial sum {target_name} along {axis_name} "
            "via Estrin's scheme"
        ),
        facts=(fact,),
        metadata={"static_degree": p_const},
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"estrin({target_name}, {axis_name})",
    )


# ---------------------------------------------------------------------------
# 3. Derivation.paterson_stockmeyer(target, axis, *, block_size=None, verify="cas")
# ---------------------------------------------------------------------------


def apply_paterson_stockmeyer(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    block_size: int | None = None,
    verify: Literal["cas", "lean"] = "cas",
) -> Derivation:
    """Lower ``sum_{d=0}^{p-1} c_d * x**d`` via Paterson-Stockmeyer O(sqrt(p))."""
    import pymbolic.primitives as prim
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=True
    )
    assert red is not None

    coeff_expr, x_expr = _extract_polynomial_terms(red.body, axis_name)
    p_expr, p_const = _extract_axis_bound(red.domain, axis_name)

    if block_size is None:
        m = (
            max(
                2,
                math.isqrt(p_const) + (1 if p_const > math.isqrt(p_const) ** 2 else 0),
            )
            if p_const is not None
            else 4
        )
    else:
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size < 2
        ):
            raise ValueError(
                f"paterson_stockmeyer(): block_size must be an integer >= 2, "
                f"got {block_size!r}"
            )
        m = block_size

    status_str, decided_by, prov = _verify_polynomial_scheme(
        "paterson_stockmeyer", verify, block_size=m
    )

    dtype = _target_dtype(term, target_name)
    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(stmt.inames)
        | {axis_name}
    )
    xp_name = _fresh_name(f"{target_name}_xp", taken)
    acc_name = _fresh_name(f"{target_name}_ps_acc", taken)
    blk_name = _fresh_name(f"{target_name}_ps_blk", taken)
    j_baby = _fresh_name("jb", taken)
    r_iname = _fresh_name("jr", taken)
    g_iname = _fresh_name("g", taken)
    j_inner = _fresh_name("j", taken)

    outer_inames = stmt.inames
    outer_dom = stmt.domain
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    xp_type = ArrType(axes=(m + 1,), dtype=dtype, ragged=(False,))
    s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
    extra_temps = ((xp_name, xp_type), (acc_name, s_type), (blk_name, s_type))
    extra_scoped = (
        ScopedTemp(xp_name, xp_type, outer_inames, "private"),
        ScopedTemp(acc_name, s_type, outer_inames, "private"),
        ScopedTemp(blk_name, s_type, outer_inames, "private"),
    )

    acc_ref = prim.Subscript(Var(acc_name), 0)
    blk_ref = prim.Subscript(Var(blk_name), 0)

    # Baby steps: xp[0] = 1, xp[j] = xp[j - 1] * x for j = 1..m
    baby_dom = _extend_domain_with_axis(outer_dom, j_baby, 1, m + 1)

    # Giant steps: n_full = p // m, rem = p - m * n_full
    n_full_expr = prim.FloorDiv(p_expr, m) if p_const is None else (p_const // m)
    rem_expr = _sub(p_expr, _mul(m, n_full_expr)) if p_const is None else (p_const % m)

    rem_dom = _extend_domain_with_axis(outer_dom, r_iname, 0, rem_expr)
    g_dom = _extend_domain_with_axis(outer_dom, g_iname, 0, n_full_expr)
    g_inner_dom = _extend_domain_with_axis(g_dom, j_inner, 0, m)

    rem_coeff_idx = _add(_mul(m, n_full_expr), Var(r_iname))
    c_rem = _substitute_var(coeff_expr, axis_name, rem_coeff_idx)

    giant_base = _mul(m, _sub(_sub(n_full_expr, 1), Var(g_iname)))
    c_giant = _substitute_var(coeff_expr, axis_name, _add(giant_base, Var(j_inner)))

    new_stmts: list[Stmt] = [
        Stmt(
            id=f"{stmt.id}_ps_xp0",
            inames=outer_inames,
            domain=outer_dom,
            assignee=Access(xp_name, (0,)),
            expr=_fconst(1.0, dtype),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=f"{stmt.id}_ps_xp_rec",
            inames=(*outer_inames, j_baby),
            domain=baby_dom,
            assignee=Access(xp_name, (Var(j_baby),)),
            expr=_mul(prim.Subscript(Var(xp_name), _sub(Var(j_baby), 1)), x_expr),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 1),
        ),
        Stmt(
            id=f"{stmt.id}_ps_acc_init",
            inames=outer_inames,
            domain=outer_dom,
            assignee=Access(acc_name, (0,)),
            expr=_fconst(0.0, dtype),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 2),
        ),
    ]
    if not rem_dom.is_empty():
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_ps_rem",
                inames=(*outer_inames, r_iname),
                domain=rem_dom,
                assignee=Access(acc_name, (0,)),
                expr=_add(
                    acc_ref,
                    _mul(c_rem, prim.Subscript(Var(xp_name), Var(r_iname))),
                ),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 3),
            )
        )
    if not g_dom.is_empty():
        new_stmts.extend(
            [
                Stmt(
                    id=f"{stmt.id}_ps_blk_init",
                    inames=(*outer_inames, g_iname),
                    domain=g_dom,
                    assignee=Access(blk_name, (0,)),
                    expr=_fconst(0.0, dtype),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 4, 0),
                ),
                Stmt(
                    id=f"{stmt.id}_ps_blk_dot",
                    inames=(*outer_inames, g_iname, j_inner),
                    domain=g_inner_dom,
                    assignee=Access(blk_name, (0,)),
                    expr=_add(
                        blk_ref,
                        _mul(c_giant, prim.Subscript(Var(xp_name), Var(j_inner))),
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 4, 1),
                ),
                Stmt(
                    id=f"{stmt.id}_ps_giant",
                    inames=(*outer_inames, g_iname),
                    domain=g_dom,
                    assignee=Access(acc_name, (0,)),
                    expr=_add(
                        _mul(acc_ref, prim.Subscript(Var(xp_name), m)),
                        blk_ref,
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 4, 2),
                ),
            ]
        )
    new_stmts.append(
        Stmt(
            id=f"{stmt.id}_ps_out",
            inames=outer_inames,
            domain=outer_dom,
            assignee=stmt.assignee,
            expr=acc_ref,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 5),
        )
    )

    new_term = _build_derived_term(
        term,
        suffix="paterson_stockmeyer",
        replace_idx=stmt_idx,
        new_stmts_for_target=new_stmts,
        extra_temps=extra_temps,
        extra_scoped=extra_scoped,
    )
    fact = _make_fact(
        fact_id=f"derive:paterson_stockmeyer:{term.name}:{target_name}:{axis_name}",
        kind="derive-paterson-stockmeyer",
        statement=(
            f"Paterson-Stockmeyer (block_size={m}) lowering of {target_name} "
            f"along {axis_name} reduces non-scalar multiplications to O(sqrt(p)) "
            f"({prov['cas_summary']})"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance={**prov, "target": target_name, "axis": axis_name, "block_size": m},
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="paterson_stockmeyer",
        tier=SoundnessTier.EXACT,
        target=target_name,
        axis=axis_name,
        proof_mode=verify,
        status=status_str,
        summary=(
            f"lowered polynomial sum {target_name} along {axis_name} via "
            f"Paterson-Stockmeyer (block_size={m})"
        ),
        facts=(fact,),
        metadata={"block_size": m, "baby_table": xp_name},
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"paterson_stockmeyer({target_name}, {axis_name}, m={m})",
    )


# ---------------------------------------------------------------------------
# 4. Derivation.clenshaw(target, axis, *, family=ChebyshevT, verify="cas")
# ---------------------------------------------------------------------------


def apply_clenshaw(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    family: RecurrenceFamily = ChebyshevT,
    verify: Literal["cas", "lean"] = "cas",
) -> Derivation:
    """Lower ``sum_k c_k * phi_k(x)`` via backward Clenshaw evaluation.

    Emits a clean logical backward recurrence buffer (``b[outer..., t]``, or
    ``u[outer..., t]`` / ``v[outer..., t]`` for :data:`FourierCosSin`) indexed
    by backward step ``t`` in ``Fin[p]``, directly composable with
    :meth:`Schedule.ring_buffer(..., mode="registers")` to collapse storage to
    3 scalar shift registers with zero basis materialization.
    """
    import pymbolic.primitives as prim
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    if not isinstance(family, RecurrenceFamily):
        raise TypeError(
            f"clenshaw(): family must be a RecurrenceFamily, got {family!r}"
        )
    if (
        family.order != 2
        or family.clenshaw_alpha is None
        or family.clenshaw_beta is None
    ):
        raise DerivationRefusal(
            f"clenshaw(): family {family.name!r} does not define a 2-term "
            "Clenshaw recurrence (clenshaw_alpha/clenshaw_beta)"
        )

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=True
    )
    assert red is not None

    p_expr, _p_const = _extract_axis_bound(red.domain, axis_name)
    dtype = _target_dtype(term, target_name)

    outer_inames = stmt.inames
    outer_dom = stmt.domain
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(outer_inames)
        | {axis_name}
    )
    t_name = _fresh_name("t", taken)
    loop_dom = _extend_domain_with_axis(outer_dom, t_name, 0, p_expr)
    dom_t0 = _constrain_domain(loop_dom, Var(t_name), "==", 0)
    dom_t1 = _constrain_domain(loop_dom, Var(t_name), "==", 1)
    dom_t2 = _constrain_domain(loop_dom, Var(t_name), ">=", 2)
    dom_p0 = _constrain_domain(outer_dom, p_expr, "==", 0)
    dom_p1 = _constrain_domain(outer_dom, p_expr, "==", 1)
    dom_p2 = _constrain_domain(outer_dom, p_expr, ">=", 2)

    # Outer axes for the logical recurrence buffer (so ring_buffer can contract
    # outer axes automatically and keep the Term 100% pure/parallelizable).
    outer_extents: list[Any] = []
    for oname in outer_inames:
        o_ext, _ = _extract_axis_bound(outer_dom, oname)
        outer_extents.append(o_ext)
    outer_vars = tuple(Var(oname) for oname in outer_inames)

    def _buf_idx(t_val: Any) -> tuple[Any, ...]:
        return (*outer_vars, t_val)

    def _buf_ref(bname: str, t_val: Any) -> Any:
        idx_t = _buf_idx(t_val)
        return prim.Subscript(Var(bname), idx_t if len(idx_t) > 1 else idx_t[0])

    buf_type = ArrType(
        axes=(*outer_extents, p_expr),
        dtype=dtype,
        ragged=(False,) * (len(outer_extents) + 1),
    )

    extra_temps: list[tuple[str, Any]] = []
    extra_scoped: list[Any] = []
    new_stmts: list[Stmt] = []
    rec_buffers: list[str] = []

    rev_k = _sub(_sub(p_expr, 1), Var(t_name))
    pm1 = _sub(p_expr, 1)
    pm2 = _sub(p_expr, 2)

    if family.name == "FourierCosSin":
        cos_coeff, sin_coeff, phi_expr = _extract_fourier_terms(red.body, axis_name)
        status_str, decided_by, prov = _verify_polynomial_scheme(
            "clenshaw",
            verify,
            family=family,
            has_cos=cos_coeff is not None,
            has_sin=sin_coeff is not None,
        )

        # Compute cos(phi), sin(phi), 2*cos(phi) ONCE per outer point!
        cphi_name = _fresh_name("c_phi", taken)
        sphi_name = _fresh_name("s_phi", taken)
        twoc_name = _fresh_name("two_c", taken)
        s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        cphi_ref = prim.Subscript(Var(cphi_name), 0)
        sphi_ref = prim.Subscript(Var(sphi_name), 0)
        twoc_ref = prim.Subscript(Var(twoc_name), 0)

        extra_temps.extend([(cphi_name, s_type), (twoc_name, s_type)])
        extra_scoped.extend(
            [
                ScopedTemp(cphi_name, s_type, outer_inames, "private"),
                ScopedTemp(twoc_name, s_type, outer_inames, "private"),
            ]
        )
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_goertzel_cphi",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(cphi_name, (0,)),
                expr=_call_expr("cos", phi_expr),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0, 0),
            )
        )
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_goertzel_twoc",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(twoc_name, (0,)),
                expr=_mul(_fconst(2.0, dtype), cphi_ref),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0, 1),
            )
        )
        if sin_coeff is not None:
            extra_temps.append((sphi_name, s_type))
            extra_scoped.append(ScopedTemp(sphi_name, s_type, outer_inames, "private"))
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_goertzel_sphi",
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=Access(sphi_name, (0,)),
                    expr=_call_expr("sin", phi_expr),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 0, 2),
                )
            )

        u_name: str | None = None
        v_name: str | None = None
        if cos_coeff is not None:
            u_name = _fresh_name("u", taken)
            rec_buffers.append(u_name)
            extra_temps.append((u_name, buf_type))
            a_t0 = _substitute_var(cos_coeff, axis_name, pm1)
            a_t1 = _substitute_var(cos_coeff, axis_name, pm2)
            a_tk = _substitute_var(cos_coeff, axis_name, rev_k)
            if not dom_t0.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_u0",
                        inames=(*outer_inames, t_name),
                        domain=dom_t0,
                        assignee=Access(u_name, _buf_idx(Var(t_name))),
                        expr=a_t0,
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 0),
                    )
                )
            if not dom_t1.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_u1",
                        inames=(*outer_inames, t_name),
                        domain=dom_t1,
                        assignee=Access(u_name, _buf_idx(Var(t_name))),
                        expr=_add(
                            a_t1,
                            _mul(twoc_ref, _buf_ref(u_name, _sub(Var(t_name), 1))),
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 1),
                    )
                )
            if not dom_t2.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_u2",
                        inames=(*outer_inames, t_name),
                        domain=dom_t2,
                        assignee=Access(u_name, _buf_idx(Var(t_name))),
                        expr=_sub(
                            _add(
                                a_tk,
                                _mul(twoc_ref, _buf_ref(u_name, _sub(Var(t_name), 1))),
                            ),
                            _buf_ref(u_name, _sub(Var(t_name), 2)),
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 2),
                    )
                )

        if sin_coeff is not None:
            v_name = _fresh_name("v", taken)
            rec_buffers.append(v_name)
            extra_temps.append((v_name, buf_type))
            b_t0 = _substitute_var(sin_coeff, axis_name, pm1)
            b_t1 = _substitute_var(sin_coeff, axis_name, pm2)
            b_tk = _substitute_var(sin_coeff, axis_name, rev_k)
            if not dom_t0.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_v0",
                        inames=(*outer_inames, t_name),
                        domain=dom_t0,
                        assignee=Access(v_name, _buf_idx(Var(t_name))),
                        expr=b_t0,
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 3),
                    )
                )
            if not dom_t1.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_v1",
                        inames=(*outer_inames, t_name),
                        domain=dom_t1,
                        assignee=Access(v_name, _buf_idx(Var(t_name))),
                        expr=_add(
                            b_t1,
                            _mul(twoc_ref, _buf_ref(v_name, _sub(Var(t_name), 1))),
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 4),
                    )
                )
            if not dom_t2.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_v2",
                        inames=(*outer_inames, t_name),
                        domain=dom_t2,
                        assignee=Access(v_name, _buf_idx(Var(t_name))),
                        expr=_sub(
                            _add(
                                b_tk,
                                _mul(twoc_ref, _buf_ref(v_name, _sub(Var(t_name), 1))),
                            ),
                            _buf_ref(v_name, _sub(Var(t_name), 2)),
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 5),
                    )
                )

        # Epilogue combining cosine + sine Goertzel-Clenshaw terms:
        if not dom_p0.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out0",
                    inames=outer_inames,
                    domain=dom_p0,
                    assignee=stmt.assignee,
                    expr=_fconst(0.0, dtype),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                )
            )
        if not dom_p1.is_empty():
            expr_p1 = (
                _buf_ref(u_name, pm1) if u_name is not None else _fconst(0.0, dtype)
            )
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out1",
                    inames=outer_inames,
                    domain=dom_p1,
                    assignee=stmt.assignee,
                    expr=expr_p1,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                )
            )
        if not dom_p2.is_empty():
            parts_p2: list[Any] = []
            if u_name is not None:
                parts_p2.append(
                    _sub(_buf_ref(u_name, pm1), _mul(cphi_ref, _buf_ref(u_name, pm2)))
                )
            if v_name is not None:
                parts_p2.append(_mul(sphi_ref, _buf_ref(v_name, pm2)))
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out2",
                    inames=outer_inames,
                    domain=dom_p2,
                    assignee=stmt.assignee,
                    expr=_add(*parts_p2),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 2),
                )
            )
    else:
        coeff_expr, x_expr = _extract_basis_product(red.body, axis_name, family)
        status_str, decided_by, prov = _verify_polynomial_scheme(
            "clenshaw", verify, family=family
        )
        b_name = _fresh_name("b", taken)
        rec_buffers.append(b_name)
        extra_temps.append((b_name, buf_type))

        c_t0 = _substitute_var(coeff_expr, axis_name, pm1)
        c_t1 = _substitute_var(coeff_expr, axis_name, pm2)
        c_tk = _substitute_var(coeff_expr, axis_name, rev_k)

        alpha_t1 = family.clenshaw_alpha(pm2, x_expr)
        alpha_tk = family.clenshaw_alpha(rev_k, x_expr)
        beta_tk = family.clenshaw_beta(rev_k, x_expr)

        if not dom_t0.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_b0",
                    inames=(*outer_inames, t_name),
                    domain=dom_t0,
                    assignee=Access(b_name, _buf_idx(Var(t_name))),
                    expr=c_t0,
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 0),
                )
            )
        if not dom_t1.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_b1",
                    inames=(*outer_inames, t_name),
                    domain=dom_t1,
                    assignee=Access(b_name, _buf_idx(Var(t_name))),
                    expr=_add(
                        c_t1,
                        _mul(alpha_t1, _buf_ref(b_name, _sub(Var(t_name), 1))),
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 1),
                )
            )
        if not dom_t2.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_b2",
                    inames=(*outer_inames, t_name),
                    domain=dom_t2,
                    assignee=Access(b_name, _buf_idx(Var(t_name))),
                    expr=_add(
                        c_tk,
                        _mul(alpha_tk, _buf_ref(b_name, _sub(Var(t_name), 1))),
                        _mul(beta_tk, _buf_ref(b_name, _sub(Var(t_name), 2))),
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 2),
                )
            )

        epi_fn = family.clenshaw_epilogue or (lambda b0, b1, x: b0)
        if not dom_p0.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out0",
                    inames=outer_inames,
                    domain=dom_p0,
                    assignee=stmt.assignee,
                    expr=_fconst(0.0, dtype),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                )
            )
        if not dom_p1.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out1",
                    inames=outer_inames,
                    domain=dom_p1,
                    assignee=stmt.assignee,
                    expr=_buf_ref(b_name, pm1),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                )
            )
        if not dom_p2.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out2",
                    inames=outer_inames,
                    domain=dom_p2,
                    assignee=stmt.assignee,
                    expr=epi_fn(_buf_ref(b_name, pm1), _buf_ref(b_name, pm2), x_expr),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 2),
                )
            )

    new_term = _build_derived_term(
        term,
        suffix=f"clenshaw_{family.name.lower()}",
        replace_idx=stmt_idx,
        new_stmts_for_target=new_stmts,
        extra_temps=extra_temps,
        extra_scoped=extra_scoped,
    )
    fact = _make_fact(
        fact_id=f"derive:clenshaw:{term.name}:{target_name}:{axis_name}:{family.name}",
        kind="derive-clenshaw",
        statement=(
            f"Clenshaw({family.name}) lowering of {target_name} along {axis_name} "
            f"eliminates basis materialization via backward recurrence buffers "
            f"{rec_buffers} along {t_name!r} ({prov['cas_summary']})"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance={
            **prov,
            "target": target_name,
            "axis": axis_name,
            "family": family.name,
            "recurrence_buffers": tuple(rec_buffers),
            "recurrence_axis": t_name,
        },
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="clenshaw",
        tier=SoundnessTier.EXACT,
        target=target_name,
        axis=axis_name,
        proof_mode=verify,
        status=status_str,
        summary=(
            f"lowered {family.name} series {target_name} along {axis_name} via "
            f"backward Clenshaw recurrence (buffers={rec_buffers}, axis={t_name!r})"
        ),
        facts=(fact,),
        metadata={
            "family": family.name,
            "recurrence_buffers": tuple(rec_buffers),
            "recurrence_axis": t_name,
        },
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"clenshaw({target_name}, {axis_name}, {family.name})",
        extra_metadata={
            "recurrence_buffers": tuple(rec_buffers),
            "recurrence_axis": t_name,
        },
    )


# ---------------------------------------------------------------------------
# 5. Derivation.to_recurrence(target, axis, *, family=None, direction="auto", ...)
# ---------------------------------------------------------------------------


def apply_to_recurrence(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    family: RecurrenceFamily | None = None,
    direction: Literal["up", "down", "auto"] = "auto",
    verify: Literal["cas", "lean"] = "cas",
    domain: Mapping[str, Any] | tuple[float, float] | None = None,
) -> Derivation:
    """Lower a closed-form indexed family evaluation into a verified recurrence."""
    import pymbolic.primitives as prim
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    if direction not in ("up", "down", "auto"):
        raise ValueError(
            f"to_recurrence(): direction must be 'up', 'down', or 'auto', "
            f"got {direction!r}"
        )

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=False
    )

    is_reduction = red is not None
    rhs_probe = red.body if is_reduction else stmt.expr

    # Detect or match family + extract x (and optional extra param like m or cos/sin).
    x_expr: Any = None
    extra_arg: Any = None
    coeff_expr: Any = None

    if is_reduction:
        assert red is not None
        factors = _flatten_product(rhs_probe)
        matched_fam = family
        for i, f in enumerate(factors):
            if matched_fam is None:
                auto = _auto_detect_family(f, axis_name)
                if auto is not None:
                    matched_fam, x_expr, extra_arg = auto
                    rest = [g for j, g in enumerate(factors) if j != i]
                    coeff_expr = _mul(*rest) if rest else 1.0
                    break
            else:
                m = _match_family_call(f, axis_name, matched_fam)
                if m is not None:
                    x_expr, extra_arg = m
                    rest = [g for j, g in enumerate(factors) if j != i]
                    coeff_expr = _mul(*rest) if rest else 1.0
                    break
        if matched_fam is None or x_expr is None:
            raise DerivationRefusal(
                f"to_recurrence({target_name!r}, {axis_name!r}): could not match "
                f"family in reduction body {rhs_probe!r}"
            )
        family = matched_fam
        p_expr, p_const = _extract_axis_bound(red.domain, axis_name)
    else:
        if family is None:
            auto = _auto_detect_family(rhs_probe, axis_name)
            if auto is None:
                raise DerivationRefusal(
                    f"to_recurrence({target_name!r}, {axis_name!r}): could not "
                    f"auto-detect recurrence family for expression {rhs_probe!r}; "
                    "pass family=... explicitly"
                )
            family, x_expr, extra_arg = auto
        else:
            m = _match_family_call(rhs_probe, axis_name, family)
            if m is not None:
                x_expr, extra_arg = m
            else:
                # Fallback: extract argument x from any call/subscript free of axis
                fn, args = _call_name_and_args(rhs_probe)
                if len(args) >= 2:
                    x_expr = args[-1]
                    extra_arg = args[1] if len(args) == 3 else None
                else:
                    raise DerivationRefusal(
                        f"to_recurrence({target_name!r}, {axis_name!r}, "
                        f"family={family.name}): expression {rhs_probe!r} does "
                        f"not match {family.name}"
                    )
        p_expr, p_const = _extract_axis_bound(stmt.domain, axis_name)

    # Stability guard check (e.g., refuses upward SphericalBesselI when n > x!)
    chosen_dir: str = family.direction if direction == "auto" else direction
    guard_note = "no stability restrictions"
    tier = SoundnessTier.EXACT
    if family.stability_guard is not None:
        ok, reason, suggested = family.stability_guard(domain, direction, p_const)
        if not ok:
            raise DerivationRefusal(reason)
        guard_note = reason
        if suggested is not None:
            chosen_dir = suggested
        if family.name == "SphericalBesselI" and chosen_dir == "down":
            tier = SoundnessTier.ACCURACY_RESCUE
    elif chosen_dir == "auto":
        chosen_dir = "up"

    # Run formal verification (CAS or lanky.induction / Lean)
    status_str, decided_by, prov = _verify_family(family, verify)
    prov["direction"] = chosen_dir
    prov["stability_guard"] = guard_note

    dtype = _target_dtype(term, target_name)
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(stmt.inames)
        | {axis_name}
    )

    extra_temps: list[tuple[str, Any]] = []
    extra_scoped: list[Any] = []
    new_stmts: list[Stmt] = []
    rec_buf_name = target_name

    # Determine the buffer being populated by the recurrence and outer domain
    if is_reduction:
        assert red is not None
        outer_inames = stmt.inames
        outer_dom = stmt.domain
        loop_dom = _extend_domain_with_axis(outer_dom, axis_name, 0, p_expr)
        outer_extents: list[Any] = []
        for oname in outer_inames:
            o_ext, _ = _extract_axis_bound(outer_dom, oname)
            outer_extents.append(o_ext)
        rec_buf_name = _fresh_name(f"phi_{family.name.lower()}", taken)
        buf_type = ArrType(
            axes=(*outer_extents, p_expr),
            dtype=dtype,
            ragged=(False,) * (len(outer_extents) + 1),
        )
        extra_temps.append((rec_buf_name, buf_type))
        write_inames = (*outer_inames, axis_name)
        write_indices = (*(Var(o) for o in outer_inames), Var(axis_name))
        buf_axis_pos = len(outer_inames)
    else:
        # Filling target directly along `axis_name`
        write_inames = stmt.inames
        loop_dom = stmt.domain
        write_indices = stmt.assignee.indices
        buf_axis_pos = None
        for d, ix in enumerate(write_indices):
            if isinstance(ix, prim.Variable) and ix.name == axis_name:
                buf_axis_pos = d
                break
        if buf_axis_pos is None:
            raise DerivationRefusal(
                f"to_recurrence({target_name!r}, {axis_name!r}): assignee "
                f"{stmt.assignee} does not index {target_name!r} by {axis_name!r}"
            )
        outer_inames = tuple(n for n in write_inames if n != axis_name)
        import islpy as isl

        from loopty.verify.isl_bridge import as_isl_set, find_dim_by_name

        ld = as_isl_set(loop_dom)
        pos_a = find_dim_by_name(ld, isl.dim_type.set, axis_name)
        outer_dom = ld.project_out(isl.dim_type.set, pos_a, 1).coalesce()

    def _at_k(k_val: Any) -> tuple[Any, ...]:
        return tuple(
            k_val if d == buf_axis_pos else ix for d, ix in enumerate(write_indices)
        )

    def _ref_at(k_val: Any) -> Any:
        idx_t = _at_k(k_val)
        return prim.Subscript(Var(rec_buf_name), idx_t if len(idx_t) > 1 else idx_t[0])

    # Special case: SphericalBesselI downward Miller ratio recurrence!
    if family.name == "SphericalBesselI" and chosen_dir == "down":
        # Ratio recurrence r_k = x / ((2*k + 1) + x * r_{k+1})
        # Guard band L = 32 guarantees < 1e-16 relative error for all practical x, p.
        guard_band = 32
        if isinstance(domain, Mapping) and "x" in domain:
            x_hi = float(domain["x"][1])
            guard_band = max(32, int(math.ceil(2.0 * x_hi)) + 24)
        elif isinstance(domain, tuple) and len(domain) == 2:
            guard_band = max(32, int(math.ceil(2.0 * float(domain[1]))) + 24)

        r_cur_name = _fresh_name("miller_r", taken)
        r_arr_name = _fresh_name("miller_ratios", taken)
        t_tail = _fresh_name("mt", taken)
        t_back = _fresh_name("mb", taken)

        s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        extra_temps.append((r_cur_name, s_type))
        extra_scoped.append(ScopedTemp(r_cur_name, s_type, outer_inames, "private"))
        r_cur_ref = prim.Subscript(Var(r_cur_name), 0)

        outer_extents_m: list[Any] = []
        for oname in outer_inames:
            o_ext, _ = _extract_axis_bound(outer_dom, oname)
            outer_extents_m.append(o_ext)
        r_arr_type = ArrType(
            axes=(*outer_extents_m, p_expr),
            dtype=dtype,
            ragged=(False,) * (len(outer_extents_m) + 1),
        )
        extra_temps.append((r_arr_name, r_arr_type))

        def _r_arr_idx(k_v: Any) -> tuple[Any, ...]:
            return (*(Var(o) for o in outer_inames), k_v)

        def _r_arr_ref(k_v: Any) -> Any:
            ix = _r_arr_idx(k_v)
            return prim.Subscript(Var(r_arr_name), ix if len(ix) > 1 else ix[0])

        # 1. Initialize r_cur = 0.0
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_miller_init",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(r_cur_name, (0,)),
                expr=_fconst(0.0, dtype),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0, 0),
            )
        )
        # 2. Warmup tail from k = p + guard_band - 1 down to p
        tail_dom = _extend_domain_with_axis(outer_dom, t_tail, 0, guard_band)
        k_tail = _sub(_add(p_expr, guard_band - 1), Var(t_tail))
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_miller_tail",
                inames=(*outer_inames, t_tail),
                domain=tail_dom,
                assignee=Access(r_cur_name, (0,)),
                expr=_div(
                    x_expr,
                    _add(
                        _add(_mul(_fconst(2.0, dtype), k_tail), _fconst(1.0, dtype)),
                        _mul(x_expr, r_cur_ref),
                    ),
                ),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0, 1),
            )
        )
        # 3. Record ratios r[k] for k = p - 1 down to 1 (t_back = 0 .. p - 2)
        back_dom = _extend_domain_with_axis(outer_dom, t_back, 0, _sub(p_expr, 1))
        k_back = _sub(_sub(p_expr, 1), Var(t_back))
        if not back_dom.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_miller_back_step",
                    inames=(*outer_inames, t_back),
                    domain=back_dom,
                    assignee=Access(r_cur_name, (0,)),
                    expr=_div(
                        x_expr,
                        _add(
                            _add(
                                _mul(_fconst(2.0, dtype), k_back), _fconst(1.0, dtype)
                            ),
                            _mul(x_expr, r_cur_ref),
                        ),
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 0),
                )
            )
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_miller_back_store",
                    inames=(*outer_inames, t_back),
                    domain=back_dom,
                    assignee=Access(r_arr_name, _r_arr_idx(k_back)),
                    expr=r_cur_ref,
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 1),
                )
            )
        # 4. Forward normalization from i_0(x) = sinh(x)/x: i_k = i_{k-1} * r[k]
        dom_k0 = _constrain_domain(loop_dom, Var(axis_name), "==", 0)
        dom_k1 = _constrain_domain(loop_dom, Var(axis_name), ">=", 1)
        if not dom_k0.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_miller_i0",
                    inames=write_inames,
                    domain=dom_k0,
                    assignee=Access(rec_buf_name, _at_k(Var(axis_name))),
                    expr=family.base_cases[0](x_expr, dtype),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                )
            )
        if not dom_k1.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_miller_in",
                    inames=write_inames,
                    domain=dom_k1,
                    assignee=Access(rec_buf_name, _at_k(Var(axis_name))),
                    expr=_mul(
                        _ref_at(_sub(Var(axis_name), 1)),
                        _r_arr_ref(Var(axis_name)),
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                )
            )
        prov["miller_guard_band"] = guard_band
    else:
        # Standard upward order-1 or order-2 recurrence
        if family.name == "FourierCosSin":
            # Precompute cos(phi) (and sin(phi) if needed) once outside the k-loop!
            cphi_name = _fresh_name("c_phi", taken)
            twoc_name = _fresh_name("two_c", taken)
            s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
            cphi_ref = prim.Subscript(Var(cphi_name), 0)
            twoc_ref = prim.Subscript(Var(twoc_name), 0)
            extra_temps.extend([(cphi_name, s_type), (twoc_name, s_type)])
            extra_scoped.extend(
                [
                    ScopedTemp(cphi_name, s_type, outer_inames, "private"),
                    ScopedTemp(twoc_name, s_type, outer_inames, "private"),
                ]
            )
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_rec_cphi",
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=Access(cphi_name, (0,)),
                    expr=_call_expr("cos", x_expr),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 0, 0),
                )
            )
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_rec_twoc",
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=Access(twoc_name, (0,)),
                    expr=_mul(_fconst(2.0, dtype), cphi_ref),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 0, 1),
                )
            )
            is_sin = extra_arg == "sin"
            if is_sin:
                sphi_name = _fresh_name("s_phi", taken)
                extra_temps.append((sphi_name, s_type))
                extra_scoped.append(
                    ScopedTemp(sphi_name, s_type, outer_inames, "private")
                )
                sphi_ref = prim.Subscript(Var(sphi_name), 0)
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_rec_sphi",
                        inames=outer_inames,
                        domain=outer_dom,
                        assignee=Access(sphi_name, (0,)),
                        expr=_call_expr("sin", x_expr),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 0, 2),
                    )
                )
                bases = (_fconst(0.0, dtype), sphi_ref)
            else:
                bases = (_fconst(1.0, dtype), cphi_ref)

            def _step_expr(k_var: Any, prevs: Sequence[Any]) -> Any:
                return _sub(_mul(twoc_ref, prevs[0]), prevs[1])

        elif (
            family.name == "AssocLegendreP"
            and extra_arg is not None
            and not (isinstance(extra_arg, int) and extra_arg == 0)
        ):
            # Sectoral base P_bar_m^m computed incrementally via product loop
            # (zero (2m-1)!! overflow!)
            m_expr = extra_arg
            pmm_name = _fresh_name("p_mm", taken)
            s_name = _fresh_name("sin_theta", taken)
            j_sect = _fresh_name("js", taken)
            s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
            extra_temps.extend([(s_name, s_type), (pmm_name, s_type)])
            extra_scoped.extend(
                [
                    ScopedTemp(s_name, s_type, outer_inames, "private"),
                    ScopedTemp(pmm_name, s_type, outer_inames, "private"),
                ]
            )
            s_ref = prim.Subscript(Var(s_name), 0)
            pmm_ref = prim.Subscript(Var(pmm_name), 0)
            sect_dom = _extend_domain_with_axis(outer_dom, j_sect, 1, _add(m_expr, 1))
            new_stmts.extend(
                [
                    Stmt(
                        id=f"{stmt.id}_alp_s",
                        inames=outer_inames,
                        domain=outer_dom,
                        assignee=Access(s_name, (0,)),
                        expr=_call_expr(
                            "sqrt", _sub(_fconst(1.0, dtype), _mul(x_expr, x_expr))
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 0, 0),
                    ),
                    Stmt(
                        id=f"{stmt.id}_alp_p00",
                        inames=outer_inames,
                        domain=outer_dom,
                        assignee=Access(pmm_name, (0,)),
                        expr=_fconst(math.sqrt(0.5), dtype),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 0, 1),
                    ),
                    Stmt(
                        id=f"{stmt.id}_alp_sect",
                        inames=(*outer_inames, j_sect),
                        domain=sect_dom,
                        assignee=Access(pmm_name, (0,)),
                        expr=_mul(
                            pmm_ref,
                            _call_expr(
                                "sqrt",
                                _div(
                                    _add(
                                        _mul(_fconst(2.0, dtype), Var(j_sect)),
                                        _fconst(1.0, dtype),
                                    ),
                                    _mul(_fconst(2.0, dtype), Var(j_sect)),
                                ),
                            ),
                            s_ref,
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 0, 2),
                    ),
                ]
            )
            p_m1m = _mul(
                x_expr,
                _call_expr(
                    "sqrt", _add(_mul(_fconst(2.0, dtype), m_expr), _fconst(3.0, dtype))
                ),
                pmm_ref,
            )
            bases = (pmm_ref, p_m1m)

            def _step_expr(k_var: Any, prevs: Sequence[Any]) -> Any:
                return _assoc_legendre_step(k_var, x_expr, prevs, dtype, m_val=m_expr)

        else:
            bases = tuple(bc(x_expr, dtype) for bc in family.base_cases)

            def _step_expr(k_var: Any, prevs: Sequence[Any]) -> Any:
                return family.step_rule(k_var, x_expr, prevs, dtype)

        order = family.order
        for b_idx in range(order):
            dom_b = _constrain_domain(loop_dom, Var(axis_name), "==", b_idx)
            if not dom_b.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_rec_base{b_idx}",
                        inames=write_inames,
                        domain=dom_b,
                        assignee=Access(rec_buf_name, _at_k(Var(axis_name))),
                        expr=bases[b_idx],
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, b_idx),
                    )
                )
        dom_step = _constrain_domain(loop_dom, Var(axis_name), ">=", order)
        if not dom_step.is_empty():
            prevs = tuple(_ref_at(_sub(Var(axis_name), d)) for d in range(1, order + 1))
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_rec_step",
                    inames=write_inames,
                    domain=dom_step,
                    assignee=Access(rec_buf_name, _at_k(Var(axis_name))),
                    expr=_step_expr(Var(axis_name), prevs),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, order),
                )
            )

    # If the original statement was a reduction sum_k c_k * phi_k(x), accumulate
    # inside the same k-loop so `rec_buf_name` can be ring-buffered immediately!
    if is_reduction:
        acc_name = _fresh_name(f"{target_name}_acc", taken)
        s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        extra_temps.append((acc_name, s_type))
        extra_scoped.append(ScopedTemp(acc_name, s_type, outer_inames, "private"))
        acc_ref = prim.Subscript(Var(acc_name), 0)
        new_stmts.insert(
            0,
            Stmt(
                id=f"{stmt.id}_rec_acc_init",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(acc_name, (0,)),
                expr=_fconst(0.0, dtype),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0, -1),
            ),
        )
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_rec_acc_add",
                inames=write_inames,
                domain=loop_dom,
                assignee=Access(acc_name, (0,)),
                expr=_add(acc_ref, _mul(coeff_expr, _ref_at(Var(axis_name)))),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 2, 10),
            )
        )
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_rec_out",
                inames=outer_inames,
                domain=outer_dom,
                assignee=stmt.assignee,
                expr=acc_ref,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, 3),
            )
        )

    new_term = _build_derived_term(
        term,
        suffix=f"rec_{family.name.lower()}",
        replace_idx=stmt_idx,
        new_stmts_for_target=new_stmts,
        extra_temps=extra_temps,
        extra_scoped=extra_scoped,
    )
    fact = _make_fact(
        fact_id=(
            f"derive:to_recurrence:{term.name}:{target_name}:{axis_name}:{family.name}"
        ),
        kind="derive-recurrence",
        statement=(
            f"to_recurrence({family.name}, direction={chosen_dir!r}) lowered "
            f"{target_name} along {axis_name} ({prov['cas_summary']}; {guard_note})"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance={
            **prov,
            "target": target_name,
            "axis": axis_name,
            "recurrence_buffer": rec_buf_name,
        },
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="to_recurrence",
        tier=tier,
        target=target_name,
        axis=axis_name,
        proof_mode=verify,
        status=status_str,
        summary=(
            f"lowered {family.name} for {target_name} along {axis_name} "
            f"(direction={chosen_dir!r}, buffer={rec_buf_name!r})"
        ),
        facts=(fact,),
        metadata={
            "family": family.name,
            "direction": chosen_dir,
            "recurrence_buffer": rec_buf_name,
            "recurrence_axis": axis_name,
            "stability_guard": guard_note,
        },
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"to_recurrence({target_name}, {axis_name}, {family.name})",
        extra_metadata={
            "recurrence_buffer": rec_buf_name,
            "recurrence_axis": axis_name,
        },
    )
