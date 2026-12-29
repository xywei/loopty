"""Chebyshev economization, Horner derivatives, and series acceleration."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, Literal

from .core import (
    _DEFAULT_TINY,
    SeriesDerivationResult,
    SeriesRefusal,
    SoundnessTierName,
    _kernel_fact,
    _make_fact,
    _validate_positive_int,
    _validate_tol,
    _verify_kernel_isl,
)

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
    all_facts = _verify_kernel_isl(
        econ_kernel,
        extra_facts=(
            fact,
            _kernel_fact(name, f"{name} evaluates the shortened polynomial"),
        ),
    )
    return SeriesDerivationResult(
        kernel=econ_kernel,
        tier=tier,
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
    all_facts = _verify_kernel_isl(
        horner_derivs_kernel,
        extra_facts=(
            fact,
            _kernel_fact(name, f"{name} runs that pass of synthetic division"),
        ),
    )
    return SeriesDerivationResult(
        kernel=horner_derivs_kernel,
        tier="EXACT",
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
    all_facts = _verify_kernel_isl(accel_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=accel_kernel,
        tier="ACCURACY_RESCUE",
        max_error_bound=0.0,
        ledger_facts=all_facts,
        expr=accel_expr,
        metadata={
            "method": method,
            "n_terms": m,
            "input_kind": resolved_kind,
        },
    )
