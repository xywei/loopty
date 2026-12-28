"""Built-in recurrence families, expression builders, and CAS/Lean verifiers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .point_eval import PointDirectionReport, PointRecurrenceResult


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
    #: Returns whether the family's recurrence holds, and what was checked in words.
    #: loopty knows what its own verifiers do, by SymPy, for the built-in families. The
    #: word of another one is written down, and the fact stays ``assumed``. A changed
    #: copy of a built-in family is ``assumed`` too, since its verifier reads no field.
    cas_verifier: Callable[[], tuple[bool, str]] | None = None

    def direction_at(
        self,
        n: int,
        at: Any,
        *,
        tol: float = 1e-15,
    ) -> PointDirectionReport | tuple[PointDirectionReport, ...]:
        """Choose recurrence direction, start depth, and lost digits per point."""
        from .point_eval import analyze_point_direction

        return analyze_point_direction(self, n, at, tol=tol)

    def recurrence(
        self,
        n: int,
        *,
        at: Any,
        tol: float = 1e-15,
        direction: Literal["up", "down", "auto"] = "auto",
    ) -> PointRecurrenceResult:
        """Evaluate ``0 .. n`` using per-point direction/depth selection.

        Automatically chooses upward vs backward Miller/Olver direction and
        per-point starting depth ``M(x, n, tol)`` at each point in ``at``, and
        returns a :class:`PointRecurrenceResult` carrying the evaluated values
        together with per-point direction, start depth, amplification, and
        estimated lost digits.
        """
        from .point_eval import _eval_family_recurrence

        return _eval_family_recurrence(self, n, at=at, tol=tol, direction=direction)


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
        "x^0 = 1 and x * x^(k-1) = x^k for a symbolic k and x > 0",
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
        "the two-term recurrences of cos(k*phi) and sin(k*phi) for a symbolic k",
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
        "T_0, T_1 and T_k = 2x T_{k-1} - T_{k-2} for a symbolic k and |x| <= 1",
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
        "U_0, U_1 and U_k = 2x U_{k-1} - U_{k-2} for a symbolic k and |x| <= 1",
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
        "the Bonnet recurrence k*P_k = (2k-1)*x*P_{k-1} - (k-1)*P_{k-2} of the "
        "Legendre P_k(x), for k = 2..7 only",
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
        "the recurrence of the orthonormal associated Legendre functions, for "
        "m = 0..3 and n = m..m+4 only",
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
        "the recurrence k_n(x) = ((2n-1)/x)*k_{n-1} + k_{n-2} of the spherical "
        "Bessel K, for n = 2..5 only",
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
        "the ratio r_n = x / ((2n+1) + x*r_{n+1}) of the spherical Bessel I, for "
        "n = 1..4 only",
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

def _cas_verify_legendre_q() -> tuple[bool, str]:
    import sympy as sp

    x = sp.Symbol("x", positive=True)
    q0 = sp.Rational(1, 2) * sp.log((x + 1) / (x - 1))
    q1 = x * q0 - 1
    qs = [q0, q1]
    for deg in range(2, 6):
        qs.append(((2 * deg - 1) * x * qs[-1] - (deg - 1) * qs[-2]) / deg)
    # Verify backward ratio identity r_k = k / ((2k + 1)*x - (k + 1)*r_{k+1})
    ok = True
    for k in range(1, 4):
        r_k = qs[k] / qs[k - 1]
        r_kp1 = qs[k + 1] / qs[k]
        rhs = k / ((2 * k + 1) * x - (k + 1) * r_kp1)
        if sp.simplify(r_k - rhs) != 0:
            ok = False
            break
    return (
        ok,
        "the backward ratio r_k = k / ((2k+1)*x - (k+1)*r_{k+1}) of the sequence "
        "that the Bonnet recurrence makes from Q_0 and Q_1, for k = 1..3 only",
    )


def _lanky_case_legendre_q() -> Any:
    from lanky.induction import Case, lemma_of
    from lanky.prelude import FnType, Nat, Real
    from lanky.terms import Call, Comparison, Forall, Var

    k, x, R, D = Var("k"), Var("x"), Var("R"), Var("D")
    fn_sort = FnType(Nat, Real)
    # Downward step: (k + 1) * Q(k) == (2*k + 3) * x * Q(k + 1) - (k + 2) * Q(k + 2)
    h_rec_R = lemma_of(
        "h_rec_R",
        Forall(
            ((k, Nat),),
            Comparison(
                (k + 1) * Call(R, (k,)),
                "==",
                (2 * k + 3) * x * Call(R, (k + 1,)) - (k + 2) * Call(R, (k + 2,)),
            ),
        ),
    )
    h_rec_D = lemma_of(
        "h_rec_D",
        Forall(
            ((k, Nat),),
            Comparison(
                (k + 1) * Call(D, (k,)),
                "==",
                (2 * k + 3) * x * Call(D, (k + 1,)) - (k + 2) * Call(D, (k + 2,)),
            ),
        ),
    )
    ih1 = lemma_of("ih1", Comparison(Call(R, (k + 1,)), "==", Call(D, (k + 1,))))
    ih2 = lemma_of("ih2", Comparison(Call(R, (k + 2,)), "==", Call(D, (k + 2,))))
    assert h_rec_R and h_rec_D and ih1 and ih2
    return Case(
        name="step",
        goal=Comparison((k + 1) * Call(R, (k,)), "==", (k + 1) * Call(D, (k,))),
        lemmas=(h_rec_R, h_rec_D, ih1, ih2),
        variables={"k": Nat, "x": Real, "R": fn_sort, "D": fn_sort},
        bounds={"k": (0, None)},
        families=frozenset({"R", "D"}),
        step=2,
        order="k",
    )


def _legendre_q_stability_guard(
    domain: Mapping[str, Any] | tuple[float, float] | None,
    direction: Literal["up", "down", "auto"],
    p_const: int | None = None,
) -> tuple[bool, str, str | None]:
    """Enforce Miller/Olver stability guard for ``LegendreQ``.

    For ``|x| > 1``, ``P_n(x) ~ (|x| + sqrt(x^2 - 1))^n`` dominates ``Q_n(x) ~
    (|x| + sqrt(x^2 - 1))^{-n}``, so upward recurrence amplifies rounding errors
    by ``(|x| + sqrt(x^2 - 1))^{2n}``. Refuses ``direction="up"`` unless the
    domain certifies ``|x| < 1`` (where both solutions are oscillatory) or
    ``n_max <= 1``; ``direction="auto"`` selects backward Miller ratio recurrence.
    """
    x_lo: float | None = None
    x_hi: float | None = None
    n_max: float | None = float(p_const - 1) if p_const is not None else None
    if isinstance(domain, tuple) and len(domain) == 2:
        x_lo, x_hi = float(domain[0]), float(domain[1])
    elif isinstance(domain, Mapping):
        if "x" in domain and isinstance(domain["x"], tuple | list):
            x_lo, x_hi = float(domain["x"][0]), float(domain["x"][1])
        else:
            if "x_min" in domain:
                x_lo = float(domain["x_min"])
            if "x_max" in domain:
                x_hi = float(domain["x_max"])
        if "n_max" in domain:
            n_max = float(domain["n_max"])
        elif "n" in domain and isinstance(domain["n"], tuple | list):
            n_max = float(domain["n"][1])

    inside_unit = (
        x_lo is not None and x_hi is not None and x_lo > -1.0 and x_hi < 1.0
    )
    trivial_order = n_max is not None and n_max <= 1.0
    upward_safe = inside_unit or trivial_order

    if direction == "up":
        if upward_safe:
            return (
                True,
                "upward LegendreQ permitted on certified |x| < 1 (or n_max <= 1) "
                "domain",
                "up",
            )
        return (
            False,
            "LegendreQ upward recurrence is exponentially unstable for |x| > 1: "
            "the dominant solution P_n(x) grows as (|x| + sqrt(x^2 - 1))^n while "
            "Q_n(x) decays as (|x| + sqrt(x^2 - 1))^{-n}, amplifying rounding "
            "errors by (|x| + sqrt(x^2 - 1))^{2n}; use direction='down' or "
            "direction='auto' to lower via backward Miller ratio recurrence",
            "down",
        )
    if direction == "auto":
        if inside_unit:
            return (
                True,
                "auto-selected upward LegendreQ on certified oscillatory domain "
                "|x| < 1",
                "up",
            )
        return (
            True,
            "stability guard selected backward Miller / downward ratio recurrence "
            "for LegendreQ on |x| > 1 (immune to dominant P_n(x) growth)",
            "down",
        )
    return (
        True,
        "backward Miller / downward ratio recurrence selected for LegendreQ",
        "down",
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

LegendreQ = RecurrenceFamily(
    name="LegendreQ",
    order=2,
    closed_form="Q_k(x)",
    base_cases=(
        lambda x, dt: _mul(
            _fconst(0.5, dt),
            _call_expr(
                "log",
                _div(_add(x, _fconst(1.0, dt)), _sub(x, _fconst(1.0, dt))),
            ),
        ),
        lambda x, dt: _sub(
            _mul(
                x,
                _fconst(0.5, dt),
                _call_expr(
                    "log",
                    _div(_add(x, _fconst(1.0, dt)), _sub(x, _fconst(1.0, dt))),
                ),
            ),
            _fconst(1.0, dt),
        ),
    ),
    step_rule=lambda k, x, prev, dt: _div(
        _sub(
            _mul(_sub(_mul(_fconst(2.0, dt), k), _fconst(1.0, dt)), x, prev[0]),
            _mul(_sub(_fvar(k, dt), _fconst(1.0, dt)), prev[1]),
        ),
        _fvar(k, dt),
    ),
    direction="auto",
    stability_guard=_legendre_q_stability_guard,
    lanky_case_builder=_lanky_case_legendre_q,
    closed_form_names=("legendre_q", "legendre_qn", "lqn"),
    cas_verifier=_cas_verify_legendre_q,
)
