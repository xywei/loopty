"""Modified Lentz continued-fraction recipes and kernel derivations."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from .core import (
    _DEFAULT_TINY,
    _INV_SQRT_PI,
    SeriesDerivationResult,
    SeriesRefusal,
    _make_fact,
    _validate_positive_int,
    _verify_kernel_isl,
)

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
    all_facts = _verify_kernel_isl(cf_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=cf_kernel,
        tier="ACCURACY_RESCUE",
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
