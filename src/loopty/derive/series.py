"""Classical evaluation, continued-fraction, acceleration, and DLMF/NR transforms.

Distilled from **NIST DLMF (Ch. 2, 3, 19)** and **Numerical Recipes (Ch. 4, 5, 6, 12)**,
this module provides standalone functional derivation transforms that lower classical
special-function and series algorithms into ``Real``-polymorphic Loopty ``@kernel``s
with structured evidence metadata (``tier``, ``verified``, ``max_error_bound``,
``ledger_facts``) and zero ``REFUTED`` ISL obligations. isl checks the indexing. The
mathematics is taken from those books, and a fact says ``assumed`` where nothing here
checks it.

Exports both standalone functions and :data:`DERIVE_METHODS` for clean wiring into
``loopty.derive.Derivation``.

Heavy dependencies (``numpy``, ``loopy``, ``islpy``, ``lanky``, ``sympy``, ``scipy``)
remain strictly lazy so importing this module preserves Loopty's fast startup boundary.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

__all__ = [
    "CFRecipe",
    "DERIVE_METHODS",
    "IntervalGuard",
    "RegimeSpec",
    "SeriesDerivationResult",
    "SeriesRefusal",
    "accelerate",
    "agm_reduce",
    "bessel_j_olver",
    "bessel_ratio_cf",
    "carlson_rf",
    "continued_fraction",
    "de_quadrature",
    "derive_erfc_stitched",
    "derive_exp1_stitched",
    "economize",
    "erfc_cf",
    "exp1_cf",
    "horner_with_derivs",
    "incomplete_beta_cf",
    "incomplete_gamma_cf",
    "olver_recurrence",
    "real_fft_pack",
    "spherical_bessel_i_olver",
    "stitch_regimes",
    "two_real_fft",
]

# {{{ Constants & core result / refusal types

_EULER_GAMMA = 0.577215664901532860606512090082402431
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_DEFAULT_TINY = 1e-30

SoundnessTierName = Literal["EXACT", "ACCURACY_RESCUE", "BOUNDED_APPROX"]


class SeriesRefusal(ValueError):
    """Raised when a mathematical derivation transform is unsound or unverified."""


@dataclass(frozen=True)
class SeriesDerivationResult:
    """Structured result and verification evidence from a ``series`` transform.

    Attributes:
        kernel: Derived Loopty ``@kernel`` (or primary kernel).
        tier: Soundness classification (``"EXACT"``, ``"ACCURACY_RESCUE"``, or
            ``"BOUNDED_APPROX"``).
        verified: ``True`` iff no check that ran failed and ISL reported 0 refuted
            obligations. :attr:`ledger_facts` say what was checked, and how.
        max_error_bound: The approximation error the transform claims (``0.0`` for exact
            algebraic identities and accuracy rescues). It is a bound, or an estimate
            from samples, as the facts say.
        ledger_facts: Tuple of ``lanky.ledger.Fact`` obligations (ISL + derivation).
        expr: Optional inline scalar expression builder usable inside ``@kernel`` bodies
            or directly on Python/NumPy scalars.
        metadata: Transform-specific structured details (steps, degrees, guards, etc.).
    """

    kernel: Any
    tier: SoundnessTierName
    verified: bool
    max_error_bound: float
    ledger_facts: tuple[Any, ...]
    expr: Callable[..., Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def refuted_count(self) -> int:
        """Number of ``REFUTED`` facts in :attr:`ledger_facts`."""
        count = 0
        for fact in self.ledger_facts:
            status = getattr(fact, "status", None)
            val = getattr(status, "value", status)
            if val == "refuted":
                count += 1
        return count

    def schedule(self, target: str = "c") -> Any:
        """Create a :class:`loopty.Schedule` for :attr:`kernel`."""
        from loopty import Schedule

        return Schedule(self.kernel, target=target)

    def run(self, **kwargs: Any) -> dict[str, Any]:
        """Compile and run :attr:`kernel` via Loopty's native C executor."""
        from loopty.backends.executor import LoopyExecutor

        return LoopyExecutor().run(self.kernel, **kwargs)


def _verify_kernel_isl(
    knl: Any,
    *,
    extra_facts: Sequence[Any] = (),
) -> tuple[bool, tuple[Any, ...]]:
    """The decided facts of ``knl`` with ``extra_facts``, and whether none is refuted.

    A kernel with a refuted fact is refused.
    """
    from lanky.ledger import Status

    from loopty.verify.typing import decided_facts, refuted_text

    isl_facts = decided_facts(knl.term)
    details = refuted_text(isl_facts)
    if details:
        raise SeriesRefusal(
            f"the derived kernel {knl.term.name!r} failed ISL verification: {details}"
        )
    all_facts = (*isl_facts, *extra_facts)
    refuted = sum(1 for f in all_facts if getattr(f, "status", None) is Status.REFUTED)
    return (refuted == 0, all_facts)


def _make_fact(
    fact_id: str,
    kind: str,
    statement: str,
    *,
    status_name: str = "assumed",
    decided_by: str | None = None,
    reason: str = "from the literature, and nothing here checks it",
    provenance: Mapping[str, Any] | None = None,
    owner: str = "loopty.derive.series",
) -> Any:
    """Create a ``lanky.ledger.Fact`` lazily.

    Without a ``status_name`` nothing checked the statement: the fact is ``assumed``,
    for the ``reason``. A stronger one names what ``decided_by`` it.
    """
    from lanky.ledger import Fact, Status

    status = Status(status_name)
    if status is Status.ASSUMED:
        statement = f"{statement}: assumed, {reason}"
        provenance = {**(provenance or {}), "reason": reason}
    return Fact(
        id=fact_id,
        kind=kind,
        statement=statement,
        status=status,
        decided_by=decided_by,
        provenance=dict(provenance or {}),
        owner=owner,
    )


def _kernel_fact(owner: str, statement: str) -> Any:
    """That a kernel does what a check of its formulas was about: nobody compared it."""
    return _make_fact(
        f"derive:series:{owner}",
        "derive-transform",
        statement,
        reason="the kernel itself was not run and compared",
        owner=owner,
    )


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SeriesRefusal(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_tol(tol: float) -> float:
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not math.isfinite(tol)
        or tol <= 0.0
    ):
        raise SeriesRefusal(f"tol must be a finite positive float, got {tol!r}")
    return float(tol)


# }}}


# {{{ 1. Modified Lentz Continued Fractions (DLMF §3.10 / NR §5.2)


@dataclass(frozen=True)
class CFRecipe:
    """Specification of a generalized continued fraction ``b0 + K(a_j / b_j)``.

    Optional ``post_fn(f, x)`` maps the evaluated continued fraction ``f`` and input
    ``x`` to the final special-function value (e.g. ``exp(-x) / f`` for ``E_1(x)``).
    """

    name: str
    b0_fn: Callable[[Any], Any]
    a_fn: Callable[[Any, Any], Any]
    b_fn: Callable[[Any, Any], Any]
    post_fn: Callable[[Any, Any], Any] | None = None
    default_steps: int = 64
    domain: tuple[float, float] = (1.0, 50.0)
    reference: Callable[[float], float] | None = None


def exp1_cf() -> CFRecipe:
    """DLMF §6.9.1 continued fraction for ``E_1(x)``, ``x >= 1``."""
    from loopty.math import exp

    return CFRecipe(
        name="exp1_cf",
        b0_fn=lambda x: x + 1.0,
        a_fn=lambda j, x: -j * j,
        b_fn=lambda j, x: x + 2.0 * j + 1.0,
        post_fn=lambda f, x: exp(-x) / f,
        default_steps=96,
        domain=(1.0, 100.0),
    )


def erfc_cf() -> CFRecipe:
    """DLMF §7.9.1 Laplace continued fraction for ``erfc(x)``, ``x >= 1``."""
    from loopty.math import exp

    return CFRecipe(
        name="erfc_cf",
        b0_fn=lambda x: x,
        a_fn=lambda j, x: 0.5 * j,
        b_fn=lambda j, x: x,
        post_fn=lambda f, x: (_INV_SQRT_PI * exp(-x * x)) / f,
        default_steps=96,
        domain=(1.5, 25.0),
    )


def incomplete_gamma_cf(a: float) -> CFRecipe:
    """NR §6.2 / DLMF §8.9.2 continued fraction for upper regularized ``Q(a, x)``."""
    if not math.isfinite(a) or a <= 0.0:
        raise SeriesRefusal(f"incomplete_gamma_cf requires a > 0, got {a!r}")
    from loopty.math import exp, log

    lgamma_a = math.lgamma(a)
    a_val = float(a)

    return CFRecipe(
        name=f"incomplete_gamma_cf_{a_val:g}",
        b0_fn=lambda x: x + 1.0 - a_val,
        a_fn=lambda j, x: -j * (j - a_val),
        b_fn=lambda j, x: x + 2.0 * j + 1.0 - a_val,
        post_fn=lambda f, x: exp(-x + a_val * log(x) - lgamma_a) / f,
        default_steps=80,
        domain=(max(a_val + 1.0, 1.5), a_val + 50.0),
    )


def incomplete_beta_cf(a: float, b: float) -> CFRecipe:
    """NR §6.4 / DLMF §8.17.22 continued fraction for regularized ``I_x(a, b)``.

    Uses the natural 2-step pair formulation so each index ``j >= 1`` emits two
    alternating Lentz coefficients (or pairs cleanly with even/odd contraction) for
    ``0 < x < (a + 1) / (a + b + 2)``.
    """
    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0):
        raise SeriesRefusal(f"incomplete_beta_cf requires a, b > 0, got ({a!r}, {b!r})")
    from loopty.math import exp, log, where

    a_val, b_val = float(a), float(b)
    lbeta = math.lgamma(a_val) + math.lgamma(b_val) - math.lgamma(a_val + b_val)

    def _a_fn(j: Any, x: Any) -> Any:
        # j = 1, 2, 3, ... maps to d_1, d_2, d_3, ...
        # Odd j=2m+1 -> m=(j-1)/2: -(a+m)(a+b+m) x / ((a+2m)(a+2m+1))
        # Even j = 2m    -> m = j / 2:       m(b - m) x / ((a + 2m - 1)(a + 2m))
        # Use floor(j * 0.5) via (j - 2 * floor(j * 0.5)) to remain pure floating expr.
        from loopty.math import floor

        m_even = floor(0.5 * j + 0.25)
        is_even = (j - 2.0 * m_even) < 0.5
        m_odd = 0.5 * (j - 1.0)
        d_even = (
            m_even
            * (b_val - m_even)
            * x
            / ((a_val + 2.0 * m_even - 1.0) * (a_val + 2.0 * m_even))
        )
        d_odd = (
            -(a_val + m_odd)
            * (a_val + b_val + m_odd)
            * x
            / ((a_val + 2.0 * m_odd) * (a_val + 2.0 * m_odd + 1.0))
        )
        return where(is_even, d_even, d_odd)

    return CFRecipe(
        name=f"incomplete_beta_cf_{a_val:g}_{b_val:g}",
        b0_fn=lambda x: 1.0 + 0.0 * x,
        a_fn=_a_fn,
        b_fn=lambda j, x: 1.0 + 0.0 * x,
        post_fn=lambda f, x: (
            exp(a_val * log(x) + b_val * log(1.0 - x) - lbeta) / (a_val * f)
        ),
        default_steps=80,
        domain=(1e-3, (a_val + 1.0) / (a_val + b_val + 2.0)),
    )


def bessel_ratio_cf(nu: float) -> CFRecipe:
    """DLMF §10.10.1 / NR §6.7 CF1 for Bessel ratio ``J_nu(x) / J_{nu-1}(x)``."""
    if not math.isfinite(nu):
        raise SeriesRefusal(f"bessel_ratio_cf requires finite nu, got {nu!r}")
    nu_val = float(nu)

    return CFRecipe(
        name=f"bessel_ratio_cf_{nu_val:g}",
        b0_fn=lambda x: 2.0 * nu_val / x,
        a_fn=lambda j, x: -1.0 + 0.0 * x,
        b_fn=lambda j, x: 2.0 * (nu_val + j) / x,
        post_fn=lambda f, x: 1.0 / f,
        default_steps=64,
        domain=(0.1, 20.0),
    )


def _contract_cf_fns(
    b0_fn: Callable[[Any], Any],
    a_fn: Callable[[Any, Any], Any],
    b_fn: Callable[[Any, Any], Any],
    contraction: Literal["none", "even", "odd"],
) -> tuple[
    Callable[[Any], Any],
    Callable[[Any, Any], Any],
    Callable[[Any, Any], Any],
    Callable[[Any], tuple[Any, Any]] | None,
]:
    """Return contracted ``(b0_fn, a_fn, b_fn, first_step_fn)`` for a generalized CF.

    For ``contraction="even"``, step ``k=1`` uses ``a1' = a1*b2, b1' = b1*b2 + a2``, and
    steps ``k >= 2`` use:
        ``ak' = -a_{2k-2} a_{2k-1} b_{2k} / b_{2k-2}``
        ``bk' = b_{2k} b_{2k-1} + a_{2k} + b_{2k} a_{2k-1} / b_{2k-2}``
    producing convergents ``f_0, f_2, f_4, ...`` in half as many iterations!

    For ``contraction="odd"``, ``b0' = b0 + a1/b1``, step ``k=1`` uses
    ``a1' = -a1*a2*b3 / b1^2, b1' = b2*b3 + a3 + a2*b3/b1``, and steps ``k >= 2`` use:
        ``ak' = -a_{2k-1} a_{2k} b_{2k+1} / b_{2k-1}``
        ``bk' = b_{2k+1} b_{2k} + a_{2k+1} + b_{2k+1} a_{2k} / b_{2k-1}``
    producing convergents ``f_1, f_3, f_5, ...`` in half as many iterations!
    """
    if contraction == "none":
        return b0_fn, a_fn, b_fn, None
    if contraction == "even":

        def _first_even(x: Any) -> tuple[Any, Any]:
            a1 = a_fn(1.0, x)
            a2 = a_fn(2.0, x)
            b1 = b_fn(1.0, x)
            b2 = b_fn(2.0, x)
            return a1 * b2, b1 * b2 + a2

        def _a_even(k: Any, x: Any) -> Any:
            two_k = 2.0 * k
            return (
                -a_fn(two_k - 2.0, x)
                * a_fn(two_k - 1.0, x)
                * b_fn(two_k, x)
                / b_fn(two_k - 2.0, x)
            )

        def _b_even(k: Any, x: Any) -> Any:
            two_k = 2.0 * k
            b_2k = b_fn(two_k, x)
            return (
                b_2k * b_fn(two_k - 1.0, x)
                + a_fn(two_k, x)
                + b_2k * a_fn(two_k - 1.0, x) / b_fn(two_k - 2.0, x)
            )

        return b0_fn, _a_even, _b_even, _first_even

    if contraction == "odd":

        def _b0_odd(x: Any) -> Any:
            return b0_fn(x) + a_fn(1.0, x) / b_fn(1.0, x)

        def _first_odd(x: Any) -> tuple[Any, Any]:
            a1 = a_fn(1.0, x)
            a2 = a_fn(2.0, x)
            a3 = a_fn(3.0, x)
            b1 = b_fn(1.0, x)
            b2 = b_fn(2.0, x)
            b3 = b_fn(3.0, x)
            return (-a1 * a2 * b3 / (b1 * b1), b2 * b3 + a3 + a2 * b3 / b1)

        def _a_odd(k: Any, x: Any) -> Any:
            two_k = 2.0 * k
            return (
                -a_fn(two_k - 1.0, x)
                * a_fn(two_k, x)
                * b_fn(two_k + 1.0, x)
                / b_fn(two_k - 1.0, x)
            )

        def _b_odd(k: Any, x: Any) -> Any:
            two_k = 2.0 * k
            b_2kp1 = b_fn(two_k + 1.0, x)
            return (
                b_2kp1 * b_fn(two_k, x)
                + a_fn(two_k + 1.0, x)
                + b_2kp1 * a_fn(two_k, x) / b_fn(two_k - 1.0, x)
            )

        return _b0_odd, _a_odd, _b_odd, _first_odd

    raise SeriesRefusal(
        f"contraction must be 'none', 'even', or 'odd', got {contraction!r}"
    )


def continued_fraction(
    a_fn: Callable[[Any, Any], Any] | CFRecipe,
    b_fn: Callable[[Any, Any], Any] | None = None,
    *,
    b0_fn: Callable[[Any], Any] | None = None,
    post_fn: Callable[[Any, Any], Any] | None = None,
    steps: int | None = None,
    tiny: float = _DEFAULT_TINY,
    contraction: Literal["none", "even", "odd"] = "none",
    name: str | None = None,
) -> SeriesDerivationResult:
    """Lower a generalized continued fraction into a Modified Lentz Loopty ``@kernel``.

    Implements Thompson & Barnett's Modified Lentz algorithm (DLMF §3.10 / NR §5.2)
    with ``tiny`` floor guards preventing overflow/underflow in intermediate ratios
    ``C_j, D_j``. Supports even and odd contraction to halve loop iterations.

    Args:
        a_fn: Either a :class:`CFRecipe` (e.g. :func:`exp1_cf`, :func:`erfc_cf`) or a
            callable ``a_fn(j, x)`` giving partial numerators for ``j >= 1``.
        b_fn: Callable ``b_fn(j, x)`` giving partial denominators for ``j >= 1``
            (required when ``a_fn`` is not a :class:`CFRecipe`).
        b0_fn: Leading term ``b_0(x)`` (defaults to ``0.0`` when not using a recipe).
        post_fn: Optional post-map ``post_fn(f, x)`` applied after Lentz evaluation.
        steps: Number of Lentz iterations (post-contraction if contracted).
        tiny: Floor guard magnitude (default ``1e-30``).
        contraction: ``"none"``, ``"even"`` (2× fewer steps), or ``"odd"`` (2× fewer).
        name: Optional kernel name.
    """
    if isinstance(a_fn, CFRecipe):
        recipe = a_fn
        raw_b0 = b0_fn if b0_fn is not None else recipe.b0_fn
        raw_a = recipe.a_fn
        raw_b = recipe.b_fn
        raw_post = post_fn if post_fn is not None else recipe.post_fn
        default_steps = recipe.default_steps
        cf_name = name or recipe.name
    else:
        if b_fn is None:
            raise SeriesRefusal(
                "continued_fraction requires b_fn when a_fn is not a CFRecipe"
            )
        raw_b0 = b0_fn if b0_fn is not None else (lambda x: 0.0 * x)
        raw_a = a_fn
        raw_b = b_fn
        raw_post = post_fn
        default_steps = 64
        cf_name = name or "continued_fraction"

    if steps is None:
        n_steps = (
            max(1, (default_steps + 1) // 2) if contraction != "none" else default_steps
        )
    else:
        n_steps = _validate_positive_int(steps, "steps")

    if not math.isfinite(tiny) or tiny <= 0.0:
        raise SeriesRefusal(f"tiny must be finite and positive, got {tiny!r}")
    tiny_val = float(tiny)

    cb0, ca, cb, first_step = _contract_cf_fns(raw_b0, raw_a, raw_b, contraction)

    from loopty import Arr, Const, DType, Fin, Real, dims, kernel, let, scratch
    from loopty.math import abs as l_abs
    from loopty.math import where

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    # Inline scalar expression builder:
    # - When called natively on Python/NumPy scalars: plain Modified Lentz loop.
    # - When traced inside a Loopty @kernel (e.g. stitch_regimes): emits a real
    #   fixed-register C `for` loop via scratch((1,), dtype=T), avoiding AST blowup.
    loop_steps = n_steps - 1 if first_step is not None else n_steps

    def cf_expr(xv: Any) -> Any:
        from loopty.ir.trace import current_tracer

        if current_tracer() is not None:
            f_s = scratch((1,), dtype=T)
            c_s = scratch((1,), dtype=T)
            d_s = scratch((1,), dtype=T)
            b0 = let(cb0(xv))
            f_s[0] = where(l_abs(b0) < tiny_val, tiny_val, b0)
            c_s[0] = f_s[0]
            d_s[0] = 0.0
            if first_step is not None:
                a1, b1 = first_step(xv)
                d1_raw = let(b1 + a1 * d_s[0])
                d_s[0] = 1.0 / where(l_abs(d1_raw) < tiny_val, tiny_val, d1_raw)
                c1_raw = let(b1 + a1 / c_s[0])
                c_s[0] = where(l_abs(c1_raw) < tiny_val, tiny_val, c1_raw)
                f_s[0] = f_s[0] * (c_s[0] * d_s[0])
            if loop_steps > 0:
                dom_s = scratch((loop_steps,), dtype=T)
                offset = 2.0 if first_step is not None else 1.0
                for j in dom_s.dom:
                    kf = j + offset
                    ak = ca(kf, xv)
                    bk = cb(kf, xv)
                    d_raw = let(bk + ak * d_s[0])
                    d_s[0] = 1.0 / where(l_abs(d_raw) < tiny_val, tiny_val, d_raw)
                    c_raw = let(bk + ak / c_s[0])
                    c_s[0] = where(l_abs(c_raw) < tiny_val, tiny_val, c_raw)
                    f_s[0] = f_s[0] * (c_s[0] * d_s[0])
            return raw_post(f_s[0], xv) if raw_post is not None else f_s[0]

        # Native scalar evaluation
        b0 = cb0(xv)
        f = tiny_val if abs(b0) < tiny_val else b0
        c_val = f
        d_val: Any = 0.0
        if first_step is not None:
            a1, b1 = first_step(xv)
            d_raw = b1 + a1 * d_val
            d_val = 1.0 / (tiny_val if abs(d_raw) < tiny_val else d_raw)
            c_raw = b1 + a1 / c_val
            c_val = tiny_val if abs(c_raw) < tiny_val else c_raw
            f = f * (c_val * d_val)
            start_k = 2
        else:
            start_k = 1
        for k in range(start_k, n_steps + 1):
            kf = float(k)
            ak = ca(kf, xv)
            bk = cb(kf, xv)
            d_raw = bk + ak * d_val
            d_val = 1.0 / (tiny_val if abs(d_raw) < tiny_val else d_raw)
            c_raw = bk + ak / c_val
            c_val = tiny_val if abs(c_raw) < tiny_val else c_raw
            f = f * (c_val * d_val)
        return raw_post(f, xv) if raw_post is not None else f

    if first_step is None:

        @kernel
        def cf_kernel(
            x: Arr[Fin[n], T],
            out: Arr[Fin[n], T],
            n_iter: Const[int] = loop_steps,
        ) -> None:
            step_dom: Arr[Fin[n_iter], T]
            for i in out.dom:
                f_s = scratch((1,), dtype=T)
                c_s = scratch((1,), dtype=T)
                d_s = scratch((1,), dtype=T)
                xv = x[i]
                b0 = let(cb0(xv))
                f_s[0] = where(l_abs(b0) < tiny_val, tiny_val, b0)
                c_s[0] = f_s[0]
                d_s[0] = 0.0
                for j in step_dom.dom:  # noqa: F821
                    jf = j + 1.0
                    aj = ca(jf, xv)
                    bj = cb(jf, xv)
                    d_raw = let(bj + aj * d_s[0])
                    d_s[0] = 1.0 / where(l_abs(d_raw) < tiny_val, tiny_val, d_raw)
                    c_raw = let(bj + aj / c_s[0])
                    c_s[0] = where(l_abs(c_raw) < tiny_val, tiny_val, c_raw)
                    f_s[0] = f_s[0] * (c_s[0] * d_s[0])
                out[i] = raw_post(f_s[0], xv) if raw_post is not None else f_s[0]
    elif loop_steps == 0:

        @kernel
        def cf_kernel(
            x: Arr[Fin[n], T],
            out: Arr[Fin[n], T],
        ) -> None:
            for i in out.dom:
                xv = x[i]
                b0 = let(cb0(xv))
                f0 = let(where(l_abs(b0) < tiny_val, tiny_val, b0))
                a1, b1 = first_step(xv)
                d_raw = let(b1)
                d1 = let(1.0 / where(l_abs(d_raw) < tiny_val, tiny_val, d_raw))
                c_raw = let(b1 + a1 / f0)
                c1 = let(where(l_abs(c_raw) < tiny_val, tiny_val, c_raw))
                fv = let(f0 * (c1 * d1))
                out[i] = raw_post(fv, xv) if raw_post is not None else fv
    else:

        @kernel
        def cf_kernel(
            x: Arr[Fin[n], T],
            out: Arr[Fin[n], T],
            n_iter: Const[int] = loop_steps,
        ) -> None:
            step_dom: Arr[Fin[n_iter], T]
            for i in out.dom:
                f_s = scratch((1,), dtype=T)
                c_s = scratch((1,), dtype=T)
                d_s = scratch((1,), dtype=T)
                xv = x[i]
                b0 = let(cb0(xv))
                f_s[0] = where(l_abs(b0) < tiny_val, tiny_val, b0)
                c_s[0] = f_s[0]
                d_s[0] = 0.0
                a1, b1 = first_step(xv)
                d1_raw = let(b1 + a1 * d_s[0])
                d_s[0] = 1.0 / where(l_abs(d1_raw) < tiny_val, tiny_val, d1_raw)
                c1_raw = let(b1 + a1 / c_s[0])
                c_s[0] = where(l_abs(c1_raw) < tiny_val, tiny_val, c1_raw)
                f_s[0] = f_s[0] * (c_s[0] * d_s[0])
                for j in step_dom.dom:  # noqa: F821
                    kf = j + 2.0
                    ak = ca(kf, xv)
                    bk = cb(kf, xv)
                    d_raw = let(bk + ak * d_s[0])
                    d_s[0] = 1.0 / where(l_abs(d_raw) < tiny_val, tiny_val, d_raw)
                    c_raw = let(bk + ak / c_s[0])
                    c_s[0] = where(l_abs(c_raw) < tiny_val, tiny_val, c_raw)
                    f_s[0] = f_s[0] * (c_s[0] * d_s[0])
                out[i] = raw_post(f_s[0], xv) if raw_post is not None else f_s[0]

    cf_kernel.__name__ = cf_name

    # Estimate tail delta on a probe value if possible for informative evidence
    fact = _make_fact(
        f"series:cf:{cf_name}:{contraction}:{n_steps}",
        "continued-fraction-lentz",
        (
            f"{n_steps} steps of the modified Lentz method give the continued fraction "
            f"{cf_name} (contraction={contraction}, tiny={tiny_val:.1e}), and "
            f"{n_steps} steps are enough"
        ),
        provenance={
            "algorithm": "modified_lentz",
            "contraction": contraction,
            "steps": n_steps,
            "tiny": tiny_val,
        },
    )
    ok, all_facts = _verify_kernel_isl(cf_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=cf_kernel,
        tier="ACCURACY_RESCUE",
        verified=ok,
        max_error_bound=0.0,
        ledger_facts=all_facts,
        expr=cf_expr,
        metadata={
            "name": cf_name,
            "steps": n_steps,
            "contraction": contraction,
            "tiny": tiny_val,
            "effective_convergent_order": (
                2 * n_steps
                if contraction == "even"
                else (2 * n_steps + 1 if contraction == "odd" else n_steps)
            ),
        },
    )


# }}}


# {{{ 2. Chebyshev Economization (NR §5.11 / DLMF §3.11)


def _exact_shift_scale_monomials(
    coeffs: Sequence[float],
    a: float,
    b: float,
) -> list[Fraction]:
    """Convert ``sum c_k x^k`` on ``[a, b]`` to ``sum c~_k u^k`` on ``[-1, 1]``."""
    m = Fraction(a + b) / 2
    h = Fraction(b - a) / 2
    n = len(coeffs) - 1
    out = [Fraction(0)] * (n + 1)
    # Build powers (m + h u)^k iteratively
    cur_poly = [Fraction(1)]
    for k in range(n + 1):
        ck = Fraction(float(coeffs[k]))
        for j, p in enumerate(cur_poly):
            out[j] += ck * p
        if k < n:
            nxt = [Fraction(0)] * (len(cur_poly) + 1)
            for j, p in enumerate(cur_poly):
                nxt[j] += p * m
                nxt[j + 1] += p * h
            cur_poly = nxt
    return out


def _monomial_to_chebyshev_exact(mono: Sequence[Fraction]) -> list[Fraction]:
    """Convert ``sum mono_k u^k`` to ``sum d_k T_k(u)`` exactly."""
    n = len(mono) - 1
    cheb = [Fraction(0)] * (n + 1)
    # Represent u^k in Chebyshev basis iteratively
    basis = [Fraction(1)]  # u^0 = T_0
    half = Fraction(1, 2)
    for k in range(n + 1):
        ck = mono[k]
        for j, bj in enumerate(basis):
            cheb[j] += ck * bj
        if k < n:
            nxt = [Fraction(0)] * (len(basis) + 1)
            for j, bj in enumerate(basis):
                if j == 0:
                    nxt[1] += bj
                else:
                    nxt[j - 1] += half * bj
                    nxt[j + 1] += half * bj
            basis = nxt
    return cheb


def _chebyshev_to_monomial_exact(cheb: Sequence[Fraction]) -> list[Fraction]:
    """Exactly convert ``sum d_k T_k(u)`` back to ``sum q_k u^k``."""
    m = len(cheb) - 1
    if m < 0:
        return [Fraction(0)]
    t_prev2 = [Fraction(1)]
    t_prev1 = [Fraction(0), Fraction(1)]
    out = [Fraction(0)] * (m + 1)
    out[0] += cheb[0]
    if m >= 1:
        out[1] += cheb[1]
    for k in range(2, m + 1):
        tk = [Fraction(0)] * (k + 1)
        for j, c in enumerate(t_prev1):
            tk[j + 1] += 2 * c
        for j, c in enumerate(t_prev2):
            tk[j] -= c
        dk = cheb[k]
        for j, c in enumerate(tk):
            out[j] += dk * c
        t_prev2, t_prev1 = t_prev1, tk
    return out


def economize(
    coeffs: Sequence[float],
    domain: tuple[float, float] = (-1.0, 1.0),
    *,
    tol: float = 1e-12,
    eval_mode: Literal["clenshaw", "horner"] = "clenshaw",
    name: str = "economized_poly",
) -> SeriesDerivationResult:
    """Chebyshev economization with an exact ``l_inf`` bound (NR §5.11).

    Converts a polynomial ``p(x) = sum_{k=0}^N c_k x^k`` on ``[a, b]`` exactly into the
    Chebyshev basis ``sum_{k=0}^N d_k T_k(u)`` (``u = (2x - a - b)/(b - a)``), truncates
    to minimal degree ``M <= N`` satisfying the exact bound:

    .. math::

        \\sup_{[a, b]} |p - p_M| \\le \\sum_{k=M+1}^{N} |d_k| \\le \\text{tol}

    and lowers directly to Clenshaw or Horner evaluation in a ``Real``-polymorphic
    Loopty ``@kernel``.
    """
    if len(coeffs) == 0:
        raise SeriesRefusal("economize requires at least one coefficient")
    tol_val = _validate_tol(tol)
    a, b = float(domain[0]), float(domain[1])
    if not (math.isfinite(a) and math.isfinite(b) and a < b):
        raise SeriesRefusal(f"economize requires finite domain a < b, got {domain!r}")
    if eval_mode not in ("clenshaw", "horner"):
        raise SeriesRefusal(
            f"eval_mode must be 'clenshaw' or 'horner', got {eval_mode!r}"
        )

    deg_before = len(coeffs) - 1
    mono_u = _exact_shift_scale_monomials(coeffs, a, b)
    cheb_exact = _monomial_to_chebyshev_exact(mono_u)

    # Find minimal M such that sum_{k=M+1}^N |d_k| <= tol
    tail_sum = Fraction(0)
    deg_after = deg_before
    tol_frac = Fraction(tol_val)
    for k in range(deg_before, 0, -1):
        cand = tail_sum + abs(cheb_exact[k])
        if cand <= tol_frac:
            tail_sum = cand
            deg_after = k - 1
        else:
            break

    certified_bound = float(tail_sum)
    cheb_trunc = [float(d) for d in cheb_exact[: deg_after + 1]]
    mono_trunc = [
        float(c) for c in _chebyshev_to_monomial_exact(cheb_exact[: deg_after + 1])
    ]

    inv_h = 2.0 / (b - a)
    mid = 0.5 * (a + b)

    from loopty import Arr, DType, Fin, Real, dims, kernel, let

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    if eval_mode == "clenshaw":
        # Standard Clenshaw for sum_{k=0}^M d_k T_k(u):
        # b_{M+1} = b_{M+2} = 0
        # b_k = 2 u b_{k+1} - b_{k+2} + d_k  (k = M, ..., 1)
        # p(u) = u b_1 - b_2 + d_0
        d_tuple = tuple(cheb_trunc)

        def eval_expr(xv: Any) -> Any:
            if deg_after == 0:
                return d_tuple[0] + 0.0 * xv
            u = let((xv - mid) * inv_h)
            two_u = let(2.0 * u)
            b_next1: Any = 0.0
            b_next2: Any = 0.0
            for k in range(deg_after, 0, -1):
                bk = let(two_u * b_next1 - b_next2 + d_tuple[k])
                b_next2 = b_next1
                b_next1 = bk
            return u * b_next1 - b_next2 + d_tuple[0]
    else:
        q_tuple = tuple(mono_trunc)

        def eval_expr(xv: Any) -> Any:
            if deg_after == 0:
                return q_tuple[0] + 0.0 * xv
            u = let((xv - mid) * inv_h)
            acc: Any = q_tuple[-1]
            for c in reversed(q_tuple[:-1]):
                acc = let(acc * u + c)
            return acc

    @kernel
    def econ_kernel(x: Arr[Fin[n], T], out: Arr[Fin[n], T]) -> None:
        for i in out.dom:
            out[i] = eval_expr(x[i])

    econ_kernel.__name__ = name

    tier: SoundnessTierName = (
        "EXACT"
        if (deg_after == deg_before and certified_bound == 0.0)
        else "BOUNDED_APPROX"
    )
    fact = _make_fact(
        f"series:economize:{name}:{deg_before}->{deg_after}",
        "chebyshev-economization-bound",
        (
            f"the polynomial cut from degree {deg_before} to {deg_after} is within "
            f"{certified_bound:.3e} <= {tol_val:.3e} of the first on [{a}, {b}], in "
            "exact arithmetic: the absolute Chebyshev coefficients left out add up to "
            "that, and rounding in the kernel is not counted"
        ),
        status_name="decided",
        decided_by="exact rational arithmetic",
        provenance={
            "domain": (a, b),
            "degree_before": deg_before,
            "degree_after": deg_after,
            "exact_linf_bound": certified_bound,
            "tol": tol_val,
            "eval_mode": eval_mode,
        },
    )
    ok, all_facts = _verify_kernel_isl(
        econ_kernel,
        extra_facts=(
            fact,
            _kernel_fact(name, f"{name} evaluates the shortened polynomial"),
        ),
    )
    return SeriesDerivationResult(
        kernel=econ_kernel,
        tier=tier,
        verified=ok and certified_bound <= tol_val,
        max_error_bound=certified_bound,
        ledger_facts=all_facts,
        expr=eval_expr,
        metadata={
            "degree_before": deg_before,
            "degree_after": deg_after,
            "chebyshev_coeffs": tuple(float(d) for d in cheb_exact),
            "truncated_chebyshev_coeffs": tuple(cheb_trunc),
            "truncated_monomial_u_coeffs": tuple(mono_trunc),
            "domain": (a, b),
            "eval_mode": eval_mode,
        },
    )


# }}}


# {{{ 3. Horner with Simultaneous Derivatives (NR §5.3)


def horner_with_derivs(
    coeffs: Sequence[float],
    order: int = 1,
    *,
    name: str = "horner_with_derivs",
) -> SeriesDerivationResult:
    """Evaluate ``p(x), ..., p^(order)(x)`` in a single fused synthetic-division pass.

    Implements NR §5.3 ``ddpoly``: exact over ``Real`` with zero redundant passes.
    Output array has shape ``(n, order + 1)`` where column ``k`` holds ``p^(k)(x[i])``.
    """
    if len(coeffs) == 0:
        raise SeriesRefusal("horner_with_derivs requires at least one coefficient")
    if isinstance(order, bool) or not isinstance(order, int) or order < 0:
        raise SeriesRefusal(f"order must be a non-negative integer, got {order!r}")

    c_tuple = tuple(float(c) for c in coeffs)
    deg = len(c_tuple) - 1
    n_out = order + 1
    factorials = tuple(float(math.factorial(k)) for k in range(n_out))

    from loopty import Arr, DType, Fin, Real, dims, kernel, let

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")
    # Named here: in the annotation, a bare n_out would be a size of the kernel.
    columns = Fin[n_out]

    def eval_tuple(xv: Any) -> tuple[Any, ...]:
        pd: list[Any] = [c_tuple[deg] + 0.0 * xv] + [0.0 * xv for _ in range(order)]
        for i in range(deg - 1, -1, -1):
            nnd = min(order, deg - i)
            for j in range(nnd, 0, -1):
                pd[j] = let(pd[j] * xv + pd[j - 1])
            pd[0] = let(pd[0] * xv + c_tuple[i])
        return tuple(
            pd[j] if j < 2 else let(pd[j] * factorials[j]) for j in range(n_out)
        )

    @kernel
    def horner_derivs_kernel(
        x: Arr[Fin[n], T],
        out: Arr[Fin[n], columns, T],
    ) -> None:
        for i in x.dom:
            vals = eval_tuple(x[i])
            for k in range(n_out):
                out[i, k] = vals[k]

    horner_derivs_kernel.__name__ = name

    # Algebraic verification over R using exact rational synthetic division
    exact_c = [Fraction(c) for c in c_tuple]
    # Exact symbolic derivative polynomials
    exact_deriv_polys: list[list[Fraction]] = [exact_c]
    for _ in range(order):
        prev = exact_deriv_polys[-1]
        if len(prev) <= 1:
            exact_deriv_polys.append([Fraction(0)])
        else:
            exact_deriv_polys.append([prev[m] * m for m in range(1, len(prev))])
    # Verify identity at deg + 2 distinct rational points (uniquely determines p)
    algebraically_exact = True
    for pt in range(deg + 2):
        xv = Fraction(pt)
        pd_q = [exact_c[deg]] + [Fraction(0)] * order
        for i in range(deg - 1, -1, -1):
            nnd = min(order, deg - i)
            for j in range(nnd, 0, -1):
                pd_q[j] = pd_q[j] * xv + pd_q[j - 1]
            pd_q[0] = pd_q[0] * xv + exact_c[i]
        for j in range(n_out):
            got_q = pd_q[j] * math.factorial(j)
            want_q = sum(
                exact_deriv_polys[j][m] * (xv**m)
                for m in range(len(exact_deriv_polys[j]))
            )
            if got_q != want_q:
                algebraically_exact = False
                break

    fact = _make_fact(
        f"series:horner_derivs:{name}:deg{deg}:k{order}",
        "horner-synthetic-division",
        (
            f"in exact arithmetic one pass of synthetic division gives this "
            f"polynomial of degree {deg} and its derivatives up to {order}: they agree "
            f"at {deg + 2} rational points, more than the degree"
        ),
        status_name="decided" if algebraically_exact else "refuted",
        decided_by="exact rational arithmetic",
        provenance={"degree": deg, "order": order, "points_verified": deg + 2},
    )
    ok, all_facts = _verify_kernel_isl(
        horner_derivs_kernel,
        extra_facts=(
            fact,
            _kernel_fact(name, f"{name} runs that pass of synthetic division"),
        ),
    )
    return SeriesDerivationResult(
        kernel=horner_derivs_kernel,
        tier="EXACT",
        verified=ok and algebraically_exact,
        max_error_bound=0.0,
        ledger_facts=all_facts,
        expr=eval_tuple,
        metadata={"degree": deg, "order": order, "num_outputs": n_out},
    )


# }}}


# {{{ 4. Sequence & Series Convergence Acceleration (DLMF §3.9 / NR §5.1, §5.3)


def accelerate(
    method: Literal["euler", "aitken", "wynn", "levin_u", "richardson"],
    *,
    n_terms: int = 16,
    term_fn: Callable[[Any, Any], Any] | None = None,
    input_kind: Literal["terms", "partial_sums"] | None = None,
    start_index: int | None = None,
    aitken_order: int = 1,
    beta: float = 1.0,
    ratio: float = 2.0,
    power: int = 2,
    tiny: float = _DEFAULT_TINY,
    name: str | None = None,
) -> SeriesDerivationResult:
    """Compile a sequence/series convergence accelerator into a Loopty ``@kernel``.

    Supported methods (DLMF §3.9 / NR §5.1, §5.3):
    - ``"euler"``: Euler / van Wijngaarden transform for alternating series.
    - ``"aitken"``: Aitken :math:`\\Delta^2` (and iterated Aitken) acceleration.
    - ``"wynn"``: Wynn :math:`\\varepsilon`-algorithm / Shanks Padé-diagonal table.
    - ``"levin_u"``: Levin ``u``-transform for power-law / logarithmic tails.
    - ``"richardson"``: Richardson / Romberg elimination of :math:`O(h^{pk})`.

    Operates in two modes:
    - Array mode (``term_fn=None``): ``(seq: Arr[Fin[n], Fin[m], T], out)``.
    - Generator mode (``term_fn(k, x)``): ``(x: Arr[Fin[n], T], out)``.
    """
    valid_methods = ("euler", "aitken", "wynn", "levin_u", "richardson")
    if method not in valid_methods:
        raise SeriesRefusal(
            f"accelerate method must be one of {valid_methods}, got {method!r}"
        )
    m = _validate_positive_int(n_terms, "n_terms")
    if method in ("aitken", "wynn") and m < 3:
        raise SeriesRefusal(f"{method} requires n_terms >= 3, got {m}")
    if method == "levin_u" and m < 2:
        raise SeriesRefusal(f"levin_u requires n_terms >= 2, got {m}")
    if method == "richardson" and m < 2:
        raise SeriesRefusal(f"richardson requires n_terms >= 2, got {m}")
    if not math.isfinite(tiny) or tiny <= 0.0:
        raise SeriesRefusal(f"tiny must be finite and positive, got {tiny!r}")

    if input_kind is None:
        resolved_kind: Literal["terms", "partial_sums"] = (
            "partial_sums" if method in ("aitken", "richardson") else "terms"
        )
    else:
        resolved_kind = input_kind

    from loopty import Arr, Const, DType, Fin, Real, dims, kernel, let, scratch
    from loopty.math import abs as l_abs
    from loopty.math import pow as l_pow
    from loopty.math import where

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")
    tiny_val = float(tiny)
    kern_name = name or f"accelerate_{method}"

    if method == "richardson":
        r_pow = float(ratio) ** float(power)
        if r_pow <= 1.0:
            raise SeriesRefusal(
                f"richardson requires ratio**power > 1, "
                f"got ratio={ratio}, power={power}"
            )
    else:
        r_pow = 4.0

    raw_shift = (m // 3) if start_index is None else int(start_index)
    p_shift = max(0, min(raw_shift, m - 1))
    aitken_passes = min(max(1, int(aitken_order)), max(1, (m - 1) // 2))
    b_val = float(beta)

    def _emit_accel_from_buf(buf: Any) -> Any:
        """Apply the chosen accelerator in-place on ``buf`` using small scratch."""
        if method == "euler":
            work = scratch((m,), dtype=T)
            acc_s = scratch((1,), dtype=T)
            scale_s = scratch((1,), dtype=T)
            if resolved_kind == "partial_sums":
                work[0] = buf[0]
                for k in work.dom:
                    if k > 0:
                        work[k] = buf[k] - buf[k - 1]
            else:
                for k in work.dom:
                    work[k] = buf[k]
            acc_s[0] = 0.0
            for k in work.dom:
                if k < p_shift:
                    acc_s[0] = acc_s[0] + work[k]
            wlen = m - p_shift
            # Shift active tail into diff[0..wlen-1]
            diff = scratch((wlen,), dtype=T)
            for k in diff.dom:
                diff[k] = work[k + p_shift]
            scale_s[0] = 0.5
            for j in diff.dom:
                acc_s[0] = acc_s[0] + scale_s[0] * diff[0]
                scale_s[0] = scale_s[0] * 0.5
                for r in diff.dom:
                    if r + 1 < wlen - j:
                        diff[r] = diff[r] + diff[r + 1]
            return acc_s[0]

        if method == "aitken":
            cur = scratch((m,), dtype=T)
            nxt = scratch((m,), dtype=T)
            if resolved_kind == "terms":
                cur[0] = buf[0]
                for k in cur.dom:
                    if k > 0:
                        cur[k] = cur[k - 1] + buf[k]
            else:
                for k in cur.dom:
                    cur[k] = buf[k]
            pass_dom = scratch((aitken_passes,), dtype=T)
            for p_idx in pass_dom.dom:
                for k in cur.dom:
                    if k + 2 < m - 2 * p_idx:
                        d1 = let(cur[k + 1] - cur[k])
                        d2 = let(cur[k + 2] - 2.0 * cur[k + 1] + cur[k])
                        safe_d2 = where(l_abs(d2) < tiny_val, 1.0, d2)
                        nxt[k] = where(
                            l_abs(d2) < tiny_val,
                            cur[k + 2],
                            cur[k] - (d1 * d1) / safe_d2,
                        )
                for k in cur.dom:
                    if k + 2 < m - 2 * p_idx:
                        cur[k] = nxt[k]
            return cur[m - 1 - 2 * aitken_passes]

        if method == "wynn":
            e_prev = scratch((m,), dtype=T)
            e_curr = scratch((m,), dtype=T)
            e_next = scratch((m,), dtype=T)
            best_s = scratch((1,), dtype=T)
            if resolved_kind == "terms":
                e_curr[0] = buf[0]
                for k in e_curr.dom:
                    if k > 0:
                        e_curr[k] = e_curr[k - 1] + buf[k]
            else:
                for k in e_curr.dom:
                    e_curr[k] = buf[k]
            for k in e_prev.dom:
                e_prev[k] = 0.0
            best_s[0] = e_curr[m - 1]
            r_dom = scratch((m - 1,), dtype=T)
            for r_idx in r_dom.dom:
                r = r_idx + 1
                for k in e_curr.dom:
                    if k < m - r:
                        diff = let(e_curr[k + 1] - e_curr[k])
                        safe_diff = where(l_abs(diff) < tiny_val, 1.0, diff)
                        e_next[k] = where(
                            l_abs(diff) < tiny_val,
                            e_curr[k + 1],
                            e_prev[k + 1] + 1.0 / safe_diff,
                        )
                for k in e_curr.dom:
                    if k < m - r:
                        e_prev[k] = e_curr[k]
                        e_curr[k] = e_next[k]
                is_even = (r - 2 * (r // 2)) == 0
                best_s[0] = where(is_even, e_curr[m - 1 - r], best_s[0])
            return best_s[0]

        if method == "levin_u":
            u_arr = scratch((m,), dtype=T)
            s_arr = scratch((m,), dtype=T)
            p_num = scratch((m,), dtype=T)
            p_den = scratch((m,), dtype=T)
            if resolved_kind == "partial_sums":
                for k in s_arr.dom:
                    s_arr[k] = buf[k]
                u_arr[0] = buf[0]
                for k in u_arr.dom:
                    if k > 0:
                        u_arr[k] = buf[k] - buf[k - 1]
            else:
                for k in u_arr.dom:
                    u_arr[k] = buf[k]
                s_arr[0] = buf[0]
                for k in s_arr.dom:
                    if k > 0:
                        s_arr[k] = s_arr[k - 1] + buf[k]
            for idx in p_num.dom:
                w = let((idx + b_val) * u_arr[idx])
                safe_w = where(l_abs(w) < tiny_val, tiny_val, w)
                inv_w = let(1.0 / safe_w)
                p_num[idx] = s_arr[idx] * inv_w
                p_den[idx] = inv_w
            k_dom = scratch((m - 1,), dtype=T)
            for k_idx in k_dom.dom:
                k_step = k_idx + 1
                kf = k_step * 1.0
                for idx in p_num.dom:
                    if idx < m - k_step:
                        denom_f = let(idx + kf + b_val)
                        fac = where(
                            k_step == 1,
                            1.0,
                            ((idx + b_val) / denom_f)
                            * l_pow((denom_f - 1.0) / denom_f, kf - 2.0),
                        )
                        p_num[idx] = p_num[idx + 1] - fac * p_num[idx]
                        p_den[idx] = p_den[idx + 1] - fac * p_den[idx]
            safe_den = where(l_abs(p_den[0]) < tiny_val, 1.0, p_den[0])
            return where(l_abs(p_den[0]) < tiny_val, s_arr[m - 1], p_num[0] / safe_den)

        # method == "richardson"
        r_col = scratch((m,), dtype=T)
        scale_s = scratch((1,), dtype=T)
        if resolved_kind == "terms":
            r_col[0] = buf[0]
            for k in r_col.dom:
                if k > 0:
                    r_col[k] = r_col[k - 1] + buf[k]
        else:
            for k in r_col.dom:
                r_col[k] = buf[k]
        scale_s[0] = r_pow
        j_dom = scratch((m - 1,), dtype=T)
        for j_idx in j_dom.dom:
            inv_denom = let(1.0 / (scale_s[0] - 1.0))
            for k in r_col.dom:
                if k < m - 1 - j_idx:
                    r_col[k] = r_col[k + 1] + (r_col[k + 1] - r_col[k]) * inv_denom
            scale_s[0] = scale_s[0] * r_pow
        return r_col[0]

    if term_fn is not None:

        @kernel
        def accel_kernel(
            x: Arr[Fin[n], T],
            out: Arr[Fin[n], T],
            m_const: Const[int] = m,
        ) -> None:
            for i in out.dom:
                buf = scratch((m_const,), dtype=T)
                xv = x[i]
                for k in range(m_const):
                    buf[k] = term_fn(float(k), xv)
                out[i] = _emit_accel_from_buf(buf)

        accel_expr = None
    else:
        accel_expr = None

        @kernel
        def accel_kernel(
            seq: Arr[Fin[n], Fin[m_const], T],  # noqa: F821
            out: Arr[Fin[n], T],
            m_const: Const[int] = m,
        ) -> None:
            for i in out.dom:
                buf = scratch((m_const,), dtype=T)
                for k in buf.dom:
                    buf[k] = seq[i, k]
                out[i] = _emit_accel_from_buf(buf)

    accel_kernel.__name__ = kern_name
    fact = _make_fact(
        f"series:accelerate:{method}:m{m}",
        "sequence-acceleration",
        f"the {method} transform of {m} {resolved_kind} has the limit of the sequence "
        "it is given, and is nearer to it",
        provenance={
            "method": method,
            "n_terms": m,
            "input_kind": resolved_kind,
        },
    )
    ok, all_facts = _verify_kernel_isl(accel_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=accel_kernel,
        tier="ACCURACY_RESCUE",
        verified=ok,
        max_error_bound=0.0,
        ledger_facts=all_facts,
        expr=accel_expr,
        metadata={
            "method": method,
            "n_terms": m,
            "input_kind": resolved_kind,
        },
    )


# }}}


# {{{ 5. Piecewise Regime Stitching (DLMF Ch. 2-3 / NR Ch. 6 / Herbie)


@dataclass(frozen=True)
class RegimeSpec:
    """One mathematical regime on ``[lo, hi]`` with expression builder ``builder``."""

    lo: float
    hi: float
    builder: Callable[[Any], Any]
    name: str = ""

    def __post_init__(self) -> None:
        if math.isnan(self.lo) or math.isnan(self.hi) or not (self.lo < self.hi):
            raise SeriesRefusal(
                f"RegimeSpec requires lo < hi, got ({self.lo!r}, {self.hi!r})"
            )


def _make_interval_guard_class() -> type:
    """Lazily construct ``IntervalGuard`` compatible with ``Schedule.fast_path``."""
    from loopty.schedule.guards import Aligned

    @dataclass(frozen=True, init=False)
    class _IntervalGuard(Aligned):
        """Runtime ``Guard`` verifying every entry lies in ``[lo, hi]``."""

        array_name: str
        lo: float
        hi: float

        def __init__(self, array_name: str, lo: float, hi: float) -> None:
            if not array_name or not array_name.isidentifier():
                raise ValueError(f"invalid array_name {array_name!r}")
            lo_f, hi_f = float(lo), float(hi)
            if not (lo_f <= hi_f):
                raise ValueError(
                    f"IntervalGuard requires lo <= hi, got ({lo_f}, {hi_f})"
                )
            object.__setattr__(self, "array_name", array_name)
            object.__setattr__(self, "lo", lo_f)
            object.__setattr__(self, "hi", hi_f)
            object.__setattr__(self, "alignment_bytes", 1)

        @property
        def is_presburger(self) -> bool:
            return False

        def referenced_params(self) -> frozenset[str]:
            return frozenset()

        def eval_runtime(self, bindings: Mapping[str, Any]) -> bool:
            if self.array_name not in bindings:
                return False
            import numpy as np

            raw = bindings[self.array_name]
            arr = raw.numpy() if hasattr(raw, "numpy") and callable(raw.numpy) else raw
            np_arr = np.asarray(arr)
            if np_arr.size == 0:
                return True
            if np.issubdtype(np_arr.dtype, np.floating) and np.isnan(np_arr).any():
                return False
            return bool(np.all((np_arr >= self.lo) & (np_arr <= self.hi)))

        def to_c_expr(self) -> None:
            return None

        def to_isl_constraints(self, params: Any = None) -> None:
            return None

        def __str__(self) -> str:
            return f"interval({self.array_name}, [{self.lo}, {self.hi}])"

    _IntervalGuard.__name__ = "IntervalGuard"
    _IntervalGuard.__qualname__ = "IntervalGuard"
    return _IntervalGuard


def IntervalGuard(array_name: str, lo: float, hi: float) -> Any:
    """Create a ``loopty.schedule.guards.Guard`` checking ``lo <= arr <= hi`` at
    runtime."""
    cls = _make_interval_guard_class()
    return cls(array_name=array_name, lo=float(lo), hi=float(hi))


def _sample_interval(lo: float, hi: float, count: int) -> list[float]:
    """Dense linear + log samples including endpoints and near-boundary points."""
    import numpy as np

    pts: list[float] = [lo, hi]
    eps = max(1e-14 * max(abs(lo), abs(hi), 1.0), 1e-300)
    if lo + eps < hi:
        pts.append(lo + eps)
    if hi - eps > lo:
        pts.append(hi - eps)
    pts.extend(np.linspace(lo, hi, max(8, count)).tolist())
    if lo > 0.0 and hi / lo > 2.0:
        pts.extend(np.geomspace(lo, hi, max(8, count)).tolist())
    return sorted(set(pts))


def _point_error(
    got: float,
    want: float,
    error_mode: Literal["rel", "abs", "mixed"],
    abs_floor: float,
) -> float:
    if not (math.isfinite(got) and math.isfinite(want)):
        return math.inf
    diff = abs(got - want)
    if error_mode == "abs":
        return diff
    if error_mode == "rel":
        denom = abs(want)
        return diff / denom if denom > 0.0 else diff
    # mixed
    return diff / max(abs(want), abs_floor)


def stitch_regimes(
    regimes: Sequence[RegimeSpec | tuple[tuple[float, float], Callable[[Any], Any]]],
    *,
    domain: tuple[float, float],
    tol: float,
    reference: Callable[[float], float],
    mode: Literal["branchless", "fast_path"] = "branchless",
    error_mode: Literal["rel", "abs", "mixed"] = "rel",
    abs_floor: float = 1e-30,
    samples_per_regime: int = 128,
    name: str = "stitched_regimes",
) -> SeriesDerivationResult:
    """Verify and stitch piecewise mathematical regimes into a Loopty ``@kernel``.

    Checks:
    1. **Complete domain coverage** — refuses cleanly via :class:`SeriesRefusal` if any
       gap exists inside ``domain = (a, b)``.
    2. **Uniform worst-case error ``<= tol``** — densely verifies every regime interior,
       endpoints, and crossover boundaries against ``reference``, refusing cleanly if
       any point exceeds ``tol``.

    Lowering modes:
    - ``mode="branchless"``: nested ``loopty.math.where`` with safe interval clamping
      (``fmin``/``fmax``) so inactive branches never hit out-of-domain singularities
      (100% SIMD/GPU friendly).
    - ``mode="fast_path"``: additionally constructs per-regime specialized ``@kernel``s
      and ``IntervalGuard``s compatible with ``Schedule.fast_path``.
    """
    if not regimes:
        raise SeriesRefusal("stitch_regimes requires at least one regime")
    tol_val = _validate_tol(tol)
    dom_lo, dom_hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(dom_lo) and math.isfinite(dom_hi) and dom_lo < dom_hi):
        raise SeriesRefusal(
            f"stitch_regimes requires finite domain lo < hi, got {domain!r}"
        )
    if mode not in ("branchless", "fast_path"):
        raise SeriesRefusal(f"mode must be 'branchless' or 'fast_path', got {mode!r}")

    normalized: list[RegimeSpec] = []
    for idx, r in enumerate(regimes):
        if isinstance(r, RegimeSpec):
            spec = RegimeSpec(
                lo=float(r.lo),
                hi=float(r.hi),
                builder=r.builder,
                name=r.name or f"regime_{idx}",
            )
        else:
            (rlo, rhi), bld = r
            spec = RegimeSpec(
                lo=float(rlo), hi=float(rhi), builder=bld, name=f"regime_{idx}"
            )
        normalized.append(spec)

    # Sort by lo, keep only regimes intersecting [dom_lo, dom_hi]
    ordered = sorted(normalized, key=lambda r: (r.lo, -r.hi))
    active = [r for r in ordered if r.hi >= dom_lo and r.lo <= dom_hi]
    if not active:
        raise SeriesRefusal(f"no regimes intersect target domain [{dom_lo}, {dom_hi}]")

    # Verify full coverage with zero gaps and build partition breakpoints
    if active[0].lo > dom_lo:
        raise SeriesRefusal(
            f"domain coverage gap at lower bound: domain starts at {dom_lo}, "
            f"earliest regime {active[0].name!r} starts at {active[0].lo}"
        )

    # Greedily select covering sequence and verify contiguous coverage
    selected: list[tuple[float, float, RegimeSpec]] = []
    cursor = dom_lo
    idx = 0
    while cursor < dom_hi and idx < len(active):
        # Among regimes starting <= cursor, pick the earliest ending one first
        best: RegimeSpec | None = None
        for cand in active:
            if cand.lo <= cursor and cand.hi > cursor:
                if best is None or cand.hi < best.hi:
                    # Keep tighter/earlier regime first so 3-regime splits stay intact
                    best = cand
        if best is None:
            # Find next regime start to report exact gap
            future = [r.lo for r in active if r.lo > cursor]
            nxt = min(future) if future else dom_hi
            raise SeriesRefusal(
                f"domain coverage gap on ({cursor}, {nxt}) inside [{dom_lo}, {dom_hi}]"
            )
        sub_hi = min(best.hi, dom_hi)
        selected.append((cursor, sub_hi, best))
        cursor = sub_hi
        idx += 1

    if cursor < dom_hi:
        raise SeriesRefusal(
            f"domain coverage gap at upper bound: covered up to {cursor}, "
            f"target domain ends at {dom_hi}"
        )

    # Build branchless clamped scalar expression
    from loopty import Arr, DType, Fin, Real, dims, kernel
    from loopty.math import fmax, fmin, where

    def _clamped_eval(
        xv: Any, sub_lo: float, sub_hi: float, bld: Callable[[Any], Any]
    ) -> Any:
        # Clamp inactive-branch argument into [sub_lo, sub_hi] to prevent NaN/Inf
        safe_x = fmin(fmax(xv, sub_lo), sub_hi)
        return bld(safe_x)

    def stitched_expr(xv: Any) -> Any:
        sub_lo_last, sub_hi_last, reg_last = selected[-1]
        expr = _clamped_eval(xv, sub_lo_last, sub_hi_last, reg_last.builder)
        for sub_lo, sub_hi, reg in reversed(selected[:-1]):
            expr = where(
                xv <= sub_hi,
                _clamped_eval(xv, sub_lo, sub_hi, reg.builder),
                expr,
            )
        return expr

    # Verify uniform worst-case error across every regime + crossover points
    worst_err = 0.0
    worst_x = dom_lo
    worst_regime = selected[0][2].name
    per_regime_errors: dict[str, float] = {}

    for sub_lo, sub_hi, reg in selected:
        reg_worst = 0.0
        pts = _sample_interval(sub_lo, sub_hi, samples_per_regime)
        for pt in pts:
            want = float(reference(pt))
            got_reg = float(reg.builder(pt))
            got_stitched = float(stitched_expr(pt))
            err = max(
                _point_error(got_reg, want, error_mode, abs_floor),
                _point_error(got_stitched, want, error_mode, abs_floor),
            )
            if err > reg_worst:
                reg_worst = err
            if err > worst_err:
                worst_err = err
                worst_x = pt
                worst_regime = reg.name
            if err > tol_val:
                raise SeriesRefusal(
                    f"regime {reg.name!r} on [{sub_lo}, {sub_hi}] "
                    f"exceeds tol={tol_val:.3e}: "
                    f"error={err:.3e} at x={pt!r} (got={got_stitched!r}, want={want!r})"
                )
        per_regime_errors[reg.name] = reg_worst

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def stitched_kernel(x: Arr[Fin[n], T], out: Arr[Fin[n], T]) -> None:
        for i in out.dom:
            out[i] = stitched_expr(x[i])

    stitched_kernel.__name__ = name

    # Optional fast_path lowering: per-regime specialized kernels + IntervalGuards
    fast_path_meta: dict[str, Any] = {}
    if mode == "fast_path":
        from loopty import Schedule
        from loopty.schedule.guards import DispatchBranch, DispatchSchedule

        guards: list[Any] = []
        regime_kernels: dict[str, Any] = {}
        branches: list[Any] = []
        for sub_lo, sub_hi, reg in selected:
            g = IntervalGuard("x", sub_lo, sub_hi)
            guards.append(g)

            def _make_reg_kernel(lo_v: float, hi_v: float, r_spec: RegimeSpec) -> Any:
                from loopty import Arr, DType, Fin, Real, dims, kernel

                (n_loc,) = dims("n")
                T_loc = DType("T", default=Real, kind="floating")

                @kernel
                def reg_k(
                    x: Arr[Fin[n_loc], T_loc], out: Arr[Fin[n_loc], T_loc]
                ) -> None:
                    for i in out.dom:
                        out[i] = _clamped_eval(x[i], lo_v, hi_v, r_spec.builder)

                reg_k.__name__ = f"{name}_{r_spec.name}"
                return reg_k

            rk = _make_reg_kernel(sub_lo, sub_hi, reg)
            regime_kernels[reg.name] = rk
            branches.append(
                DispatchBranch(
                    guard=g,
                    schedule=Schedule(rk),
                    label=reg.name,
                )
            )
        dispatch = DispatchSchedule(
            branches=tuple(branches),
            fallback=Schedule(stitched_kernel),
            name=f"{name}_dispatch",
            base_schedule=Schedule(stitched_kernel),
            verify_equivalence=False,
            require_disjoint=False,
        )
        fast_path_meta = {
            "guards": tuple(guards),
            "regime_kernels": regime_kernels,
            "dispatch": dispatch,
        }

    fact_cov = _make_fact(
        f"series:stitch:{name}:coverage",
        "regime-coverage",
        f"Regimes {[r.name for _, _, r in selected]} cover "
        f"[{dom_lo}, {dom_hi}] with zero gaps",
        status_name="decided",
        decided_by="comparison of the end points",
        provenance={
            "domain": (dom_lo, dom_hi),
            "intervals": [(lo, hi, r.name) for lo, hi, r in selected],
        },
    )
    fact_err = _make_fact(
        f"series:stitch:{name}:accuracy",
        "regime-uniform-error",
        (
            f"the largest {error_mode} error of {name} at sample points of "
            f"[{dom_lo}, {dom_hi}] is {worst_err:.3e} <= {tol_val:.3e}: an estimate "
            "of the error, and no bound"
        ),
        status_name="tested",
        decided_by="sample points",
        provenance={
            "worst_error": worst_err,
            "worst_x": worst_x,
            "worst_regime": worst_regime,
            "tol": tol_val,
            "per_regime_errors": per_regime_errors,
            "mode": mode,
        },
    )
    ok, all_facts = _verify_kernel_isl(
        stitched_kernel, extra_facts=(fact_cov, fact_err)
    )
    return SeriesDerivationResult(
        kernel=stitched_kernel,
        tier="BOUNDED_APPROX",
        verified=ok and worst_err <= tol_val,
        max_error_bound=worst_err,
        ledger_facts=all_facts,
        expr=stitched_expr,
        metadata={
            "mode": mode,
            "domain": (dom_lo, dom_hi),
            "tol": tol_val,
            "worst_x": worst_x,
            "worst_regime": worst_regime,
            "per_regime_errors": per_regime_errors,
            "regimes": tuple((lo, hi, r.name) for lo, hi, r in selected),
            **fast_path_meta,
        },
    )


def derive_exp1_stitched(
    *,
    domain: tuple[float, float] = (1e-6, 100.0),
    tol: float = 1e-13,
    mode: Literal["branchless", "fast_path"] = "branchless",
    name: str = "derived_exp1",
) -> SeriesDerivationResult:
    """Declaratively derive ``E_1(x)`` from 3 textbook regimes on ``[1e-6, 100]``.

    1. **Power series** near 0 (``[1e-6, 1.0]``):
       ``-gamma - log(x) + sum_{k=1}^{18} (-1)^{k+1} x^k / (k * k!)`` via Horner.
    2. **Modified Lentz CF** mid-range (``[1.0, 38.0]``):
       Even-contracted DLMF §6.9.1 continued fraction (45 contracted steps).
    3. **Optimally truncated asymptotic expansion** for large ``x`` (``[38.0, 100.0]``):
       ``(exp(-x) / x) * sum_{k=0}^{34} (-1)^k k! / x^k``.
    """
    from loopty.math import exp, let, log

    # Regime 1: Power series on [1e-6, 1.0]
    series_coeffs = tuple(
        ((-1.0) ** (k + 1)) / (k * math.factorial(k)) for k in range(1, 19)
    )

    def _series_e1(xv: Any) -> Any:
        acc: Any = series_coeffs[-1]
        for c in reversed(series_coeffs[:-1]):
            acc = let(acc * xv + c)
        return -_EULER_GAMMA - log(xv) + xv * acc

    # Regime 2: Even-contracted Modified Lentz CF on [1.0, 38.0]
    cf_res = continued_fraction(exp1_cf(), steps=48, contraction="even")
    assert cf_res.expr is not None
    _cf_e1 = cf_res.expr

    # Regime 3: Optimally truncated asymptotic expansion on [38.0, 100.0]
    # Sum_{k=0}^{34} (-1)^k k! / x^k evaluated in Horner form in inv_x = 1/x
    asymp_coeffs = tuple(((-1.0) ** k) * float(math.factorial(k)) for k in range(35))

    def _asymp_e1(xv: Any) -> Any:
        inv_x = let(1.0 / xv)
        acc: Any = asymp_coeffs[-1]
        for c in reversed(asymp_coeffs[:-1]):
            acc = let(acc * inv_x + c)
        return exp(-xv) * inv_x * acc

    from loopty.math import exp1_native

    regimes = (
        RegimeSpec(min(domain[0], 1e-6), 1.0, _series_e1, name="power_series"),
        RegimeSpec(1.0, 38.0, _cf_e1, name="modified_lentz_cf"),
        RegimeSpec(38.0, max(domain[1], 100.0), _asymp_e1, name="asymptotic_expansion"),
    )
    return stitch_regimes(
        regimes,
        domain=domain,
        tol=tol,
        reference=lambda v: float(exp1_native(v)),
        mode=mode,
        error_mode="rel",
        name=name,
    )


def derive_erfc_stitched(
    *,
    domain: tuple[float, float] = (0.0, 20.0),
    tol: float = 1e-13,
    mode: Literal["branchless", "fast_path"] = "branchless",
    name: str = "derived_erfc",
) -> SeriesDerivationResult:
    """Declaratively derive ``erfc(x)`` from 3 textbook regimes on ``[0, 20]``."""
    from loopty.math import exp, let

    # Regime 1: Power series for erf on [0, 1.5] -> erfc(x) = 1 - erf(x)
    # erf(x) = (2/sqrt(pi)) * x * sum_{k=0}^{24} (-1)^k x^{2k} / (k! (2k + 1))
    erf_coeffs = tuple(
        ((-1.0) ** k) / (math.factorial(k) * (2 * k + 1)) for k in range(25)
    )
    two_over_sqrt_pi = 2.0 * _INV_SQRT_PI

    def _series_erfc(xv: Any) -> Any:
        x2 = let(xv * xv)
        acc: Any = erf_coeffs[-1]
        for c in reversed(erf_coeffs[:-1]):
            acc = let(acc * x2 + c)
        return 1.0 - two_over_sqrt_pi * xv * acc

    # Regime 2: Even-contracted Laplace CF on [1.5, 6.5]
    cf_res = continued_fraction(erfc_cf(), steps=44, contraction="even")
    assert cf_res.expr is not None
    _cf_erfc = cf_res.expr

    # Regime 3: Optimally truncated asymptotic expansion on [6.5, 20.0]
    # erfc(x) ~ (exp(-x^2)/(sqrt(pi) x)) * sum_{k=0}^{22} (-1)^k (2k-1)!! / (2 x^2)^k
    asymp = [1.0]
    for k in range(1, 23):
        asymp.append(asymp[-1] * (-(2 * k - 1) / 2.0))
    asymp_tuple = tuple(asymp)

    def _asymp_erfc(xv: Any) -> Any:
        inv_x2 = let(1.0 / (xv * xv))
        acc: Any = asymp_tuple[-1]
        for c in reversed(asymp_tuple[:-1]):
            acc = let(acc * inv_x2 + c)
        return (_INV_SQRT_PI * exp(-xv * xv) / xv) * acc

    regimes = (
        RegimeSpec(min(domain[0], 0.0), 1.5, _series_erfc, name="power_series"),
        RegimeSpec(1.5, 6.5, _cf_erfc, name="laplace_lentz_cf"),
        RegimeSpec(6.5, max(domain[1], 20.0), _asymp_erfc, name="asymptotic_expansion"),
    )
    return stitch_regimes(
        regimes,
        domain=domain,
        tol=tol,
        reference=math.erfc,
        mode=mode,
        error_mode="rel",
        name=name,
    )


# }}}


# {{{ 6. Miller-Olver Recurrence Solver (DLMF §3.6(v))


def _olver_find_truncation(
    a_fn: Callable[[int, float], float],
    b_fn: Callable[[int, float], float],
    max_order: int,
    x_samples: Sequence[float],
    y0_fn: Callable[[float], float] | None,
    tol: float,
    max_N: int,
) -> tuple[int, float]:
    """Find minimal Olver truncation index ``N > max_order`` with bound <= tol."""
    worst_N = max_order + 1
    worst_err = 0.0
    for xv in x_samples:
        y0_val = float(y0_fn(xv)) if y0_fn is not None else 1.0
        scale = max(abs(y0_val), 1.0)
        r = [0.0]
        s = [scale]
        found_N: int | None = None
        found_err = math.inf
        for k in range(1, max_N + 1):
            ak = float(a_fn(k, xv))
            bk = float(b_fn(k, xv))
            denom = ak + bk * r[k - 1]
            if abs(denom) < 1e-300:
                denom = 1e-300 if denom >= 0.0 else -1e-300
            rk = -1.0 / denom
            sk = bk * rk * s[k - 1]
            r.append(rk)
            s.append(sk)
            if k > max_order:
                # Exact Olver increment |y_n^(k+1) - y_n^(k)| = |prod r_j * s_k|
                prod = 1.0
                err_k = 0.0
                for j in range(k - 1, 0, -1):
                    prod *= abs(r[j])
                    if j <= max_order:
                        err_k = max(err_k, prod * abs(s[k]))
                    if prod == 0.0:
                        break
                if err_k <= tol:
                    found_N = k
                    found_err = err_k
                    break
        if found_N is None:
            raise SeriesRefusal(
                f"Olver truncation failed to reach tol={tol:.3e} within max_N={max_N} "
                f"at x={xv!r}"
            )
        if found_N > worst_N:
            worst_N = found_N
        if found_err > worst_err:
            worst_err = found_err
    return worst_N, worst_err


def olver_recurrence(
    a_fn: Callable[[Any, Any], Any],
    b_fn: Callable[[Any, Any], Any],
    *,
    max_order: int,
    domain: tuple[float, float],
    y0_fn: Callable[[Any], Any] | None = None,
    normalization: Literal["y0", "neumann"] = "y0",
    tol: float = 1e-13,
    max_N: int = 256,
    tiny: float = _DEFAULT_TINY,
    name: str = "olver_recurrence",
) -> SeriesDerivationResult:
    """Miller-Olver BVP solver for 3-term recurrences (DLMF §3.6(v)).

    Solves the minimal solution of ``y_{n+1} + a_n(x) y_n + b_n(x) y_{n-1} = 0`` for
    ``n = 0, ..., max_order`` without upward-recurrence blowup:

    1. Automatically determines minimal truncation index ``N > max_order`` meeting
       Olver's truncation error estimate ``<= tol`` at sample points of ``domain``.
    2. Lowers the overflow-free forward-elimination + backward-substitution sweep into a
       ``Real``-polymorphic Loopty ``@kernel`` writing ``out[i, 0..max_order]``.

    Normalization modes:
    - ``"y0"``: exact boundary ``y_0(x) = y0_fn(x)`` via scaled Thomas-Olver sweep
      (``r_k = -1/(a_k + b_k r_{k-1})``, ``s_k = b_k r_k s_{k-1}``, backward
      ``y_k = r_k y_{k+1} + s_k``).
    - ``"neumann"``: backward sweep normalized by Bessel's exact Neumann identity
      ``J_0(x) + 2 sum_{k>=1} J_{2k}(x) = 1`` (immune even at zeros of ``J_0(x)``!).
    """
    m = _validate_positive_int(max_order, "max_order")
    tol_val = _validate_tol(tol)
    dom_lo, dom_hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(dom_lo) and math.isfinite(dom_hi) and dom_lo <= dom_hi):
        raise SeriesRefusal(f"domain must be finite with lo <= hi, got {domain!r}")
    if normalization == "y0" and y0_fn is None:
        raise SeriesRefusal("normalization='y0' requires y0_fn")
    if normalization not in ("y0", "neumann"):
        raise SeriesRefusal(
            f"normalization must be 'y0' or 'neumann', got {normalization!r}"
        )

    samples = [dom_lo] if dom_lo == dom_hi else _sample_interval(dom_lo, dom_hi, 32)
    olver_N, estimated_err = _olver_find_truncation(
        a_fn, b_fn, m, samples, y0_fn if normalization == "y0" else None, tol_val, max_N
    )
    # Add 2 extra guard steps for Neumann ratio stability when close to roots
    n_trunc = olver_N + (4 if normalization == "neumann" else 1)

    from loopty import Arr, Const, DType, Fin, Real, dims, kernel, let, scratch
    from loopty.math import abs as l_abs
    from loopty.math import where

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")
    n_out = m + 1
    tiny_val = float(tiny)

    if normalization == "y0":
        assert y0_fn is not None

        @kernel
        def olver_kernel(
            x: Arr[Fin[n], T],
            out: Arr[Fin[n], Fin[m_out], T],  # noqa: F821
            m_out: Const[int] = n_out,
            n_steps: Const[int] = n_trunc,
        ) -> None:
            step_dom: Arr[Fin[n_steps], T]
            for i in x.dom:
                xv = x[i]
                r_arr = scratch((n_steps + 1,), dtype=T)
                s_arr = scratch((n_steps + 1,), dtype=T)
                y_arr = scratch((n_steps + 1,), dtype=T)
                r_arr[0] = 0.0
                s_arr[0] = y0_fn(xv)
                for k_idx in step_dom.dom:  # noqa: F821
                    k = k_idx + 1
                    kf = k_idx + 1.0
                    ak = a_fn(kf, xv)
                    bk = b_fn(kf, xv)
                    den = let(ak + bk * r_arr[k_idx])
                    safe_den = where(l_abs(den) < tiny_val, tiny_val, den)
                    rk = let(-1.0 / safe_den)
                    r_arr[k] = rk
                    s_arr[k] = bk * rk * s_arr[k_idx]
                y_arr[n_steps] = 0.0
                for j_idx in step_dom.dom:  # noqa: F821
                    k = n_steps - 1 - j_idx
                    y_arr[k] = r_arr[k] * y_arr[k + 1] + s_arr[k]
                y_arr[0] = s_arr[0]
                for out_k in out.dom[i]:
                    out[i, out_k] = y_arr[out_k]
    else:

        @kernel
        def olver_kernel(
            x: Arr[Fin[n], T],
            out: Arr[Fin[n], Fin[m_out], T],  # noqa: F821
            m_out: Const[int] = n_out,
            n_steps: Const[int] = n_trunc,
        ) -> None:
            step_dom: Arr[Fin[n_steps], T]
            for i in x.dom:
                xv = x[i]
                y_arr = scratch((n_steps + 1,), dtype=T)
                norm_s = scratch((1,), dtype=T)
                y_arr[n_steps] = 0.0
                y_arr[n_steps - 1] = 1e-30
                norm_s[0] = 0.0
                # Step backwards from k = n_steps - 1 down to 1 -> computes y[k - 1]
                for j_idx in step_dom.dom:  # noqa: F821
                    k = n_steps - 1 - j_idx
                    if k > 0:
                        kf = k * 1.0
                        ak = a_fn(kf, xv)
                        bk = b_fn(kf, xv)
                        y_arr[k - 1] = -(y_arr[k + 1] + ak * y_arr[k]) / bk
                # Accumulate Neumann normalization: y[0] + 2 * sum_{even k >= 2} y[k]
                norm_s[0] = y_arr[0]
                for k_idx in step_dom.dom:  # noqa: F821
                    k = k_idx + 1
                    is_even = (k - 2 * (k // 2)) == 0
                    norm_s[0] = norm_s[0] + where(is_even, 2.0 * y_arr[k], 0.0)
                inv_norm = let(1.0 / norm_s[0])
                for out_k in out.dom[i]:
                    out[i, out_k] = y_arr[out_k] * inv_norm

    olver_kernel.__name__ = name
    fact = _make_fact(
        f"series:olver:{name}:M{m}:N{n_trunc}",
        "olver-truncation-bound",
        (
            f"Olver's formula puts the truncation error at N={olver_N} at "
            f"{estimated_err:.3e} <= {tol_val:.3e}, at {len(samples)} points of "
            f"[{dom_lo}, {dom_hi}] in floating point: an estimate over the interval, "
            f"and no bound (the kernel uses N={n_trunc})"
        ),
        status_name="tested",
        decided_by="sample points",
        provenance={
            "max_order": m,
            "olver_N": olver_N,
            "kernel_N": n_trunc,
            "estimated_error": estimated_err,
            "tol": tol_val,
            "normalization": normalization,
        },
    )
    computes = _kernel_fact(
        name,
        f"{name} computes the minimal solution of the recurrence for the orders "
        f"0..{m}, by Olver's method",
    )
    ok, all_facts = _verify_kernel_isl(olver_kernel, extra_facts=(fact, computes))
    return SeriesDerivationResult(
        kernel=olver_kernel,
        tier="ACCURACY_RESCUE",
        verified=ok and estimated_err <= tol_val,
        max_error_bound=estimated_err,
        ledger_facts=all_facts,
        metadata={
            "max_order": m,
            "olver_N": olver_N,
            "kernel_N": n_trunc,
            "normalization": normalization,
            "domain": (dom_lo, dom_hi),
        },
    )


def bessel_j_olver(
    max_order: int = 20,
    domain: tuple[float, float] = (0.5, 10.0),
    *,
    tol: float = 1e-13,
    name: str = "bessel_j_olver",
) -> SeriesDerivationResult:
    """Miller-Olver solver for cylindrical Bessel functions ``J_0(x), ..., J_M(x)``.

    Recurrence: ``J_{n+1}(x) - (2n/x) J_n(x) + J_{n-1}(x) = 0`` with exact Neumann
    normalization ``J_0(x) + 2 sum_{k>=1} J_{2k}(x) = 1``.
    """
    return olver_recurrence(
        a_fn=lambda k, x: -2.0 * k / x,
        b_fn=lambda k, x: 1.0 + 0.0 * x,
        max_order=max_order,
        domain=domain,
        normalization="neumann",
        tol=tol,
        name=name,
    )


def spherical_bessel_i_olver(
    max_order: int = 15,
    domain: tuple[float, float] = (0.25, 8.0),
    *,
    tol: float = 1e-13,
    name: str = "spherical_bessel_i_olver",
) -> SeriesDerivationResult:
    """Miller-Olver solver for modified spherical Bessel ``i_0(x), ..., i_M(x)``.

    Recurrence: ``i_{n+1}(x) + ((2n+1)/x) i_n(x) - i_{n-1}(x) = 0`` with exact
    boundary value ``i_0(x) = sinh(x) / x``.
    """
    from loopty.math import sinh

    return olver_recurrence(
        a_fn=lambda k, x: (2.0 * k + 1.0) / x,
        b_fn=lambda k, x: -1.0 + 0.0 * x,
        max_order=max_order,
        domain=domain,
        y0_fn=lambda x: sinh(x) / x,
        normalization="y0",
        tol=tol,
        name=name,
    )


# }}}


# {{{ 7. Quadratically Convergent AGM & Carlson Duplication (DLMF §19.8, §19.15)


def agm_reduce(
    *,
    steps: int = 6,
    ellipk: bool = False,
    max_ratio: float = 1e4,
    name: str | None = None,
) -> SeriesDerivationResult:
    """Lower Gauss Arithmetic-Geometric Mean (DLMF §19.8) into a Loopty ``@kernel``.

    Iterates ``a, g = 0.5*(a + g), sqrt(a * g)`` in fixed registers, doubling accurate
    digits every step (full FP64 in 5-6 steps). When ``ellipk=True``, computes the
    complete elliptic integral ``K(m) = pi / (2 * AGM(1, sqrt(1 - m)))``.
    """
    n_steps = _validate_positive_int(steps, "steps")
    if not math.isfinite(max_ratio) or max_ratio < 1.0:
        raise SeriesRefusal(f"max_ratio must be >= 1, got {max_ratio!r}")

    # Rigorous worst-case truncation bound at ratio (1, max_ratio):
    # g_k <= AGM(1, r) <= a_k => |a_k - AGM| / AGM <= (a_k - g_k) / g_k
    a_w, g_w = float(max_ratio), 1.0
    for _ in range(n_steps):
        a_w, g_w = 0.5 * (a_w + g_w), math.sqrt(a_w * g_w)
    rel_bound = (a_w - g_w) / g_w

    from loopty import Arr, Const, DType, Fin, Real, dims, kernel, let, scratch
    from loopty.math import sqrt

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")
    half_pi = 0.5 * math.pi

    if ellipk:
        kern_name = name or "agm_ellipk"

        def expr_fn(mv: Any) -> Any:
            a_v: Any = 1.0 + 0.0 * mv
            g_v = let(sqrt(1.0 - mv))
            for _ in range(n_steps):
                a_n = let(0.5 * (a_v + g_v))
                g_v = let(sqrt(a_v * g_v))
                a_v = a_n
            return half_pi / a_v

        @kernel
        def agm_kernel(
            m: Arr[Fin[n], T],
            out: Arr[Fin[n], T],
            n_iter: Const[int] = n_steps,
        ) -> None:
            step_dom: Arr[Fin[n_iter], T]
            for i in out.dom:
                a_s = scratch((1,), dtype=T)
                g_s = scratch((1,), dtype=T)
                tmp = scratch((1,), dtype=T)
                a_s[0] = 1.0
                g_s[0] = sqrt(1.0 - m[i])
                for _k in step_dom.dom:  # noqa: F821
                    tmp[0] = 0.5 * (a_s[0] + g_s[0])
                    g_s[0] = sqrt(a_s[0] * g_s[0])
                    a_s[0] = tmp[0]
                out[i] = half_pi / a_s[0]
    else:
        kern_name = name or "agm_reduce"

        def expr_fn(a0v: Any, b0v: Any) -> Any:
            a_v: Any = a0v
            g_v: Any = b0v
            for _ in range(n_steps):
                a_n = let(0.5 * (a_v + g_v))
                g_v = let(sqrt(a_v * g_v))
                a_v = a_n
            return a_v

        @kernel
        def agm_kernel(
            a0: Arr[Fin[n], T],
            b0: Arr[Fin[n], T],
            out: Arr[Fin[n], T],
            n_iter: Const[int] = n_steps,
        ) -> None:
            step_dom: Arr[Fin[n_iter], T]
            for i in out.dom:
                a_s = scratch((1,), dtype=T)
                g_s = scratch((1,), dtype=T)
                tmp = scratch((1,), dtype=T)
                a_s[0] = a0[i]
                g_s[0] = b0[i]
                for _k in step_dom.dom:  # noqa: F821
                    tmp[0] = 0.5 * (a_s[0] + g_s[0])
                    g_s[0] = sqrt(a_s[0] * g_s[0])
                    a_s[0] = tmp[0]
                out[i] = a_s[0]

    agm_kernel.__name__ = kern_name
    fact = _make_fact(
        f"series:agm:{kern_name}:s{n_steps}",
        "agm-quadratic-convergence",
        (
            f"{n_steps} steps of the arithmetic-geometric mean leave a relative "
            f"truncation error of at most {rel_bound:.3e} for a first ratio of at most "
            f"{max_ratio:g}"
        ),
        reason="by the inequality between the means, computed in floating point",
        provenance={"steps": n_steps, "max_ratio": max_ratio, "rel_bound": rel_bound},
    )
    ok, all_facts = _verify_kernel_isl(agm_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=agm_kernel,
        tier="BOUNDED_APPROX",
        verified=ok,
        max_error_bound=rel_bound,
        ledger_facts=all_facts,
        expr=expr_fn,
        metadata={"steps": n_steps, "ellipk": ellipk, "max_ratio": max_ratio},
    )


def carlson_rf(
    *,
    steps: int = 5,
    max_ratio: float = 1e4,
    name: str = "carlson_rf",
) -> SeriesDerivationResult:
    """Lower Carlson's elliptic integral ``R_F(x, y, z)`` duplication (DLMF §19.16).

    Pure FMAs + ``sqrt`` doubling accurate digits every iteration, followed by Carlson's
    7th-order Taylor tail around ``A = (x + y + z) / 3``. Hits full FP64 in 5 steps!
    """
    n_steps = _validate_positive_int(steps, "steps")
    if not math.isfinite(max_ratio) or max_ratio < 1.0:
        raise SeriesRefusal(f"max_ratio must be >= 1, got {max_ratio!r}")

    # Compute worst-case remainder bound at degenerate boundary (0, 1, max_ratio)
    xw, yw, zw = 0.0, 1.0, float(max_ratio)
    for _ in range(n_steps):
        sx, sy, sz = math.sqrt(xw), math.sqrt(yw), math.sqrt(zw)
        lam = sx * (sy + sz) + sy * sz
        xw, yw, zw = 0.25 * (xw + lam), 0.25 * (yw + lam), 0.25 * (zw + lam)
    aw = (xw + yw + zw) / 3.0
    max_dev = max(abs(aw - xw), abs(aw - yw), abs(aw - zw)) / aw
    # Carlson 1995 Eq. (17): rel error <= 3 * max_dev^6 / (1 - max_dev)
    rel_bound = (
        (3.0 * (max_dev**6)) / max(1.0 - max_dev, 1e-12) if max_dev < 1.0 else math.inf
    )

    from loopty import Arr, Const, DType, Fin, Real, dims, kernel, let, scratch
    from loopty.math import sqrt

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    c1 = 1.0 / 10.0
    c2 = 1.0 / 14.0
    c3 = 1.0 / 24.0
    c4 = 3.0 / 44.0
    inv3 = 1.0 / 3.0

    def rf_expr(xv: Any, yv: Any, zv: Any) -> Any:
        cx, cy, cz = xv, yv, zv
        for _ in range(n_steps):
            sx = let(sqrt(cx))
            sy = let(sqrt(cy))
            sz = let(sqrt(cz))
            lam = let(sx * (sy + sz) + sy * sz)
            cx = let(0.25 * (cx + lam))
            cy = let(0.25 * (cy + lam))
            cz = let(0.25 * (cz + lam))
        ave = let((cx + cy + cz) * inv3)
        inv_ave = let(1.0 / ave)
        dx = let((ave - cx) * inv_ave)
        dy = let((ave - cy) * inv_ave)
        dz = let(-dx - dy)
        e2 = let(dx * dy - dz * dz)
        e3 = let(dx * dy * dz)
        return (1.0 - c1 * e2 + c2 * e3 + c3 * e2 * e2 - c4 * e2 * e3) / sqrt(ave)

    @kernel
    def rf_kernel(
        x: Arr[Fin[n], T],
        y: Arr[Fin[n], T],
        z: Arr[Fin[n], T],
        out: Arr[Fin[n], T],
        n_iter: Const[int] = n_steps,
    ) -> None:
        step_dom: Arr[Fin[n_iter], T]
        for i in out.dom:
            xs = scratch((1,), dtype=T)
            ys = scratch((1,), dtype=T)
            zs = scratch((1,), dtype=T)
            lam_s = scratch((1,), dtype=T)
            xs[0] = x[i]
            ys[0] = y[i]
            zs[0] = z[i]
            for _k in step_dom.dom:  # noqa: F821
                sx = let(sqrt(xs[0]))
                sy = let(sqrt(ys[0]))
                sz = let(sqrt(zs[0]))
                lam_s[0] = sx * (sy + sz) + sy * sz
                xs[0] = 0.25 * (xs[0] + lam_s[0])
                ys[0] = 0.25 * (ys[0] + lam_s[0])
                zs[0] = 0.25 * (zs[0] + lam_s[0])
            ave = let((xs[0] + ys[0] + zs[0]) * inv3)
            inv_ave = let(1.0 / ave)
            dx = let((ave - xs[0]) * inv_ave)
            dy = let((ave - ys[0]) * inv_ave)
            dz = let(-dx - dy)
            e2 = let(dx * dy - dz * dz)
            e3 = let(dx * dy * dz)
            out[i] = (1.0 - c1 * e2 + c2 * e3 + c3 * e2 * e2 - c4 * e2 * e3) / sqrt(ave)

    rf_kernel.__name__ = name
    fact = _make_fact(
        f"series:carlson_rf:{name}:s{n_steps}",
        "carlson-duplication-bound",
        (
            f"{n_steps} steps of Carlson's duplication and the series give R_F "
            f"within a relative {rel_bound:.3e} for an aspect ratio of at most "
            f"{max_ratio:g}"
        ),
        provenance={"steps": n_steps, "max_ratio": max_ratio, "rel_bound": rel_bound},
    )
    ok, all_facts = _verify_kernel_isl(rf_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=rf_kernel,
        tier="BOUNDED_APPROX",
        verified=ok,
        max_error_bound=rel_bound,
        ledger_facts=all_facts,
        expr=rf_expr,
        metadata={"steps": n_steps, "max_ratio": max_ratio},
    )


# }}}


# {{{ 8. Real-FFT Packing (NR §12.3) & Double-Exponential Quadrature (NR §4.5)


def real_fft_pack(
    *,
    name: str = "real_fft_pack",
) -> SeriesDerivationResult:
    """Exact pack/unpack Loopty kernels: ``N``-pt real DFT <-> ``N/2``-pt complex DFT.

    Returns a :class:`SeriesDerivationResult` whose:
    - ``kernel`` is the exact unpack kernel mapping an ``M = N/2``-point split complex
      DFT ``(H_re, H_im)`` to the ``M + 1`` non-redundant Hermitian real-DFT bins
      ``(F_re, F_im)`` via ``F[k] = H_1[k] + W_N^k H_2[k]``.
    - ``metadata["pack_kernel"]`` packs ``f[0..2M-1]`` into ``(h_re, h_im)``.
    - ``metadata["unpack_kernel"]`` is ``kernel``.
    """
    from loopty import Arr, DType, Fin, Real, dims, kernel, let
    from loopty.math import cos, sin

    (m,) = dims("m")
    T = DType("T", default=Real, kind="floating")
    two_pi = 2.0 * math.pi

    @kernel
    def pack_kernel(
        f: Arr[Fin[2 * m], T],
        h_re: Arr[Fin[m], T],
        h_im: Arr[Fin[m], T],
    ) -> None:
        for k in h_re.dom:
            h_re[k] = f[2 * k]
            h_im[k] = f[2 * k + 1]

    @kernel
    def unpack_kernel(
        H_re: Arr[Fin[m], T],
        H_im: Arr[Fin[m], T],
        F_re: Arr[Fin[m + 1], T],
        F_im: Arr[Fin[m + 1], T],
    ) -> None:
        for k in H_re.dom:
            if k == 0:
                F_re[0] = H_re[0] + H_im[0]
                F_im[0] = 0.0
                F_re[m] = H_re[0] - H_im[0]
                F_im[m] = 0.0
            else:
                km = m - k
                h1_re = let(0.5 * (H_re[k] + H_re[km]))
                h1_im = let(0.5 * (H_im[k] - H_im[km]))
                h2_re = let(0.5 * (H_im[k] + H_im[km]))
                h2_im = let(-0.5 * (H_re[k] - H_re[km]))
                theta = let((two_pi * k) / (2.0 * m))
                ck = let(cos(theta))
                sk = let(sin(theta))
                F_re[k] = h1_re + ck * h2_re + sk * h2_im
                F_im[k] = h1_im + ck * h2_im - sk * h2_re

    pack_kernel.__name__ = f"{name}_pack"
    unpack_kernel.__name__ = f"{name}_unpack"

    fact = _make_fact(
        f"series:real_fft_pack:{name}",
        "hermitian-symmetry-dft",
        "the two kernels give the DFT of N real numbers from one of N/2 complex "
        "numbers, by its Hermitian symmetry (NR §12.3.2)",
        provenance={"theorem": "hermitian_symmetry_half_size_real_dft"},
    )
    ok_p, facts_p = _verify_kernel_isl(pack_kernel)
    ok_u, facts_u = _verify_kernel_isl(unpack_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=unpack_kernel,
        tier="EXACT",
        verified=ok_p and ok_u,
        max_error_bound=0.0,
        ledger_facts=(*facts_p, *facts_u),
        metadata={
            "pack_kernel": pack_kernel,
            "unpack_kernel": unpack_kernel,
        },
    )


def two_real_fft(
    *,
    name: str = "two_real_fft",
) -> SeriesDerivationResult:
    """Exact pack/unpack Loopty kernels for 2 real DFTs via 1 complex DFT (NR §12.3.1).

    - ``metadata["pack_kernel"]``: ``h_re[k] = f[k], h_im[k] = g[k]``.
    - ``kernel`` / ``metadata["unpack_kernel"]``: recovers exact ``N``-point spectra
      ``(F_re, F_im)`` and ``(G_re, G_im)`` from ``(H_re, H_im)``.
    """
    from loopty import Arr, DType, Fin, Real, dims, kernel

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def pack_kernel(
        f: Arr[Fin[n], T],
        g: Arr[Fin[n], T],
        h_re: Arr[Fin[n], T],
        h_im: Arr[Fin[n], T],
    ) -> None:
        for k in h_re.dom:
            h_re[k] = f[k]
            h_im[k] = g[k]

    @kernel
    def unpack_kernel(
        H_re: Arr[Fin[n], T],
        H_im: Arr[Fin[n], T],
        F_re: Arr[Fin[n], T],
        F_im: Arr[Fin[n], T],
        G_re: Arr[Fin[n], T],
        G_im: Arr[Fin[n], T],
    ) -> None:
        for k in H_re.dom:
            if k == 0:
                F_re[0] = H_re[0]
                F_im[0] = 0.0
                G_re[0] = H_im[0]
                G_im[0] = 0.0
            else:
                kn = n - k
                F_re[k] = 0.5 * (H_re[k] + H_re[kn])
                F_im[k] = 0.5 * (H_im[k] - H_im[kn])
                G_re[k] = 0.5 * (H_im[k] + H_im[kn])
                G_im[k] = -0.5 * (H_re[k] - H_re[kn])

    pack_kernel.__name__ = f"{name}_pack"
    unpack_kernel.__name__ = f"{name}_unpack"

    fact = _make_fact(
        f"series:two_real_fft:{name}",
        "hermitian-symmetry-two-real-dft",
        "the two kernels give the DFTs of two real sequences from one of a complex "
        "sequence, by its Hermitian symmetry (NR §12.3.1)",
        provenance={"theorem": "hermitian_symmetry_two_real_dft"},
    )
    ok_p, facts_p = _verify_kernel_isl(pack_kernel)
    ok_u, facts_u = _verify_kernel_isl(unpack_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=unpack_kernel,
        tier="EXACT",
        verified=ok_p and ok_u,
        max_error_bound=0.0,
        ledger_facts=(*facts_p, *facts_u),
        metadata={
            "pack_kernel": pack_kernel,
            "unpack_kernel": unpack_kernel,
        },
    )


def _compute_de_nodes_weights(
    n_nodes: int,
    a: float,
    b: float,
    t_max: float,
) -> tuple[Any, Any, Any, Any]:
    """Compute cancellation-free Tanh-Sinh nodes, weights, and endpoint distances."""
    import numpy as np

    t = np.linspace(-t_max, t_max, n_nodes, dtype=np.float64)
    h = (2.0 * t_max) / float(n_nodes - 1) if n_nodes > 1 else 1.0
    q = 0.5 * math.pi * np.sinh(t)
    aq = np.abs(q)
    e_m = np.exp(-aq)
    e_2m = e_m * e_m
    sech_q = 2.0 * e_m / (1.0 + e_2m)
    w_unit = h * (0.5 * math.pi * np.cosh(t)) * (sech_q * sech_q)

    rad = 0.5 * (b - a)
    one_minus_u = np.where(q >= 0.0, 2.0 * e_2m / (1.0 + e_2m), 2.0 / (1.0 + e_2m))
    one_plus_u = np.where(q >= 0.0, 2.0 / (1.0 + e_2m), 2.0 * e_2m / (1.0 + e_2m))
    d_lo = rad * one_plus_u
    d_hi = rad * one_minus_u
    x = np.where(q < 0.0, a + d_lo, b - d_hi)
    w = rad * w_unit
    return x, w, d_lo, d_hi


def de_quadrature(
    integrand: Callable[..., Any],
    domain: tuple[float, float] = (-1.0, 1.0),
    *,
    n_nodes: int = 45,
    t_max: float = 3.7,
    pass_distances: bool = False,
    batched: bool = False,
    name: str = "de_quadrature",
) -> SeriesDerivationResult:
    """Double-Exponential Tanh-Sinh quadrature lowering (Takahasi-Mori / NR §4.5).

    Applies ``x = tanh((pi/2) sinh t)`` (rescaled to ``[a, b]`` with cancellation-free
    endpoint distances ``d_lo = x - a``, ``d_hi = b - x``) and lowers into a fast
    branchless Loopty ``reduce_sum`` ``@kernel``!

    Args:
        integrand: Callable ``f(x)`` (or ``f(x, d_lo, d_hi)`` if ``pass_distances``;
            if ``batched=True``, takes an additional trailing parameter ``p`` so
            ``f(x, p)`` or ``f(x, d_lo, d_hi, p)`` integrates a batch of parameterized
            integrands in parallel).
        domain: Integration interval ``(a, b)`` with ``a < b``.
        n_nodes: Number of Tanh-Sinh nodes (default ``45``, achieves ``< 1e-13`` on
            singular integrands like ``(1-x^2)^(-1/2)`` and ``log(x)/sqrt(x)``).
        t_max: Half-width in transformed variable ``t`` (default ``3.7``).
        pass_distances: Pass exact ``(x, x - a, b - x)`` to ``integrand``.
        batched: If ``True``, integrate a batch of ``params: Arr[Fin[n], T]``.
            If ``False``, integrate a single scalar into ``out: Arr[Fin[1], T]``.
        name: Kernel name.
    """
    m = _validate_positive_int(n_nodes, "n_nodes")
    if m < 3:
        raise SeriesRefusal(f"de_quadrature requires n_nodes >= 3, got {m}")
    a, b = float(domain[0]), float(domain[1])
    if not (math.isfinite(a) and math.isfinite(b) and a < b):
        raise SeriesRefusal(
            f"de_quadrature requires finite domain a < b, got {domain!r}"
        )
    if not math.isfinite(t_max) or t_max <= 0.0:
        raise SeriesRefusal(f"t_max must be finite and positive, got {t_max!r}")

    nodes, weights, d_lo, d_hi = _compute_de_nodes_weights(m, a, b, float(t_max))
    # Tail truncation indicator from the boundary quadrature weight
    tail_weight = float(max(weights[0], weights[-1]))

    from loopty import Arr, DType, Fin, Real, dims, kernel, reduce_sum
    from loopty.math import where

    (n, k_dim) = dims("n k_dim")
    T = DType("T", default=Real, kind="floating")

    if batched:
        if pass_distances:

            @kernel
            def de_kernel(
                params: Arr[Fin[n], T],
                w_nodes: Arr[Fin[k_dim], T],
                dl_nodes: Arr[Fin[k_dim], T],
                dh_nodes: Arr[Fin[k_dim], T],
                out: Arr[Fin[n], T],
            ) -> None:
                for i in out.dom:
                    out[i] = reduce_sum(
                        w_nodes[j]
                        * integrand(
                            where(
                                dl_nodes[j] <= dh_nodes[j],
                                a + dl_nodes[j],
                                b - dh_nodes[j],
                            ),
                            dl_nodes[j],
                            dh_nodes[j],
                            params[i],
                        )
                        for j in w_nodes.dom
                    )
        else:

            @kernel
            def de_kernel(
                params: Arr[Fin[n], T],
                x_nodes: Arr[Fin[k_dim], T],
                w_nodes: Arr[Fin[k_dim], T],
                out: Arr[Fin[n], T],
            ) -> None:
                for i in out.dom:
                    out[i] = reduce_sum(
                        w_nodes[j] * integrand(x_nodes[j], params[i])
                        for j in x_nodes.dom
                    )
    else:
        if pass_distances:

            @kernel
            def de_kernel(
                w_nodes: Arr[Fin[k_dim], T],
                dl_nodes: Arr[Fin[k_dim], T],
                dh_nodes: Arr[Fin[k_dim], T],
                out: Arr[Fin[1], T],
            ) -> None:
                out[0] = reduce_sum(
                    w_nodes[j]
                    * integrand(
                        where(
                            dl_nodes[j] <= dh_nodes[j],
                            a + dl_nodes[j],
                            b - dh_nodes[j],
                        ),
                        dl_nodes[j],
                        dh_nodes[j],
                    )
                    for j in w_nodes.dom
                )
        else:

            @kernel
            def de_kernel(
                x_nodes: Arr[Fin[k_dim], T],
                w_nodes: Arr[Fin[k_dim], T],
                out: Arr[Fin[1], T],
            ) -> None:
                out[0] = reduce_sum(
                    w_nodes[j] * integrand(x_nodes[j]) for j in x_nodes.dom
                )

    de_kernel.__name__ = name

    def _run_helper(params: Any = None) -> Any:
        import numpy as np

        from loopty.backends.executor import LoopyExecutor

        if pass_distances:
            kwargs: dict[str, Any] = {
                "w_nodes": weights,
                "dl_nodes": d_lo,
                "dh_nodes": d_hi,
            }
        else:
            kwargs = {"x_nodes": nodes, "w_nodes": weights}
        if batched:
            if params is None:
                raise SeriesRefusal("batched de_quadrature requires params array")
            p_arr = np.asarray(params, dtype=np.float64)
            kwargs["params"] = p_arr
            kwargs["out"] = np.zeros(len(p_arr), dtype=np.float64)
            return LoopyExecutor().run(de_kernel, **kwargs)["out"]
        kwargs["out"] = np.zeros(1, dtype=np.float64)
        return float(LoopyExecutor().run(de_kernel, **kwargs)["out"][0])

    fact = _make_fact(
        f"series:de_quad:{name}:n{m}",
        "de-tanh-sinh-quadrature",
        (
            f"the tanh-sinh rule with {m} nodes on [{a}, {b}] (t_max={t_max}) gives "
            f"the integral to about its last weight, {tail_weight:.3e}"
        ),
        reason="the error depends on the integrand, which nothing here looks at",
        provenance={
            "domain": (a, b),
            "n_nodes": m,
            "t_max": float(t_max),
            "tail_weight": tail_weight,
            "pass_distances": pass_distances,
            "batched": batched,
        },
    )
    ok, all_facts = _verify_kernel_isl(de_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=de_kernel,
        tier="BOUNDED_APPROX",
        verified=ok,
        max_error_bound=tail_weight,
        ledger_facts=all_facts,
        expr=_run_helper,
        metadata={
            "nodes": nodes,
            "weights": weights,
            "d_lo": d_lo,
            "d_hi": d_hi,
            "domain": (a, b),
            "n_nodes": m,
            "t_max": float(t_max),
            "pass_distances": pass_distances,
            "batched": batched,
            "evaluate": _run_helper,
        },
    )


# }}}


# {{{ Derivation extension registry (DERIVE_METHODS)


def _derive_method_wrapper(
    fn: Callable[..., SeriesDerivationResult],
) -> Callable[..., SeriesDerivationResult]:
    """Adapt a standalone series transform for ``loopty.derive.Derivation``."""

    def _method(
        self_or_first: Any, *args: Any, **kwargs: Any
    ) -> SeriesDerivationResult:
        # When called as ``derivation.method(...)``, ignore leading Derivation self if
        # the underlying standalone function does not take a Derivation.
        if type(self_or_first).__name__ == "Derivation" and type(
            self_or_first
        ).__module__.startswith("loopty.derive"):
            return fn(*args, **kwargs)
        return fn(self_or_first, *args, **kwargs)

    _method.__name__ = fn.__name__
    _method.__doc__ = fn.__doc__
    return _method


DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "continued_fraction": _derive_method_wrapper(continued_fraction),
    "economize": _derive_method_wrapper(economize),
    "horner_with_derivs": _derive_method_wrapper(horner_with_derivs),
    "accelerate": _derive_method_wrapper(accelerate),
    "stitch_regimes": _derive_method_wrapper(stitch_regimes),
    "olver_recurrence": _derive_method_wrapper(olver_recurrence),
    "agm_reduce": _derive_method_wrapper(agm_reduce),
    "carlson_rf": _derive_method_wrapper(carlson_rf),
    "real_fft_pack": _derive_method_wrapper(real_fft_pack),
    "two_real_fft": _derive_method_wrapper(two_real_fft),
    "de_quadrature": _derive_method_wrapper(de_quadrature),
}

# }}}
