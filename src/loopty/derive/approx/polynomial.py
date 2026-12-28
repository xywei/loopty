"""Minimax Chebyshev/Remez polynomial and Padé rational approximation derivations."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from loopty.derive.accuracy import (
    DerivationError,
    DerivedResult,
    _all_term_names,
    _dtype_info,
    _fresh_name,
    _is_call,
    _is_const_number,
    _make_call,
    _make_mul,
    _make_sub,
    _make_sub_expr,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_lanky_known_refs,
    _resolve_target_name,
    _resolve_term,
    _typed_const,
    _verify_and_wrap,
    _walk_bottom_up,
)

from .certification import (
    _BOUND_FROM,
    _SAMPLES,
    _bound_from,
    _build_poly_expr_horner,
    _builtin_dual,
    _certify_max_error_exact,
    _chebyshev_poly_fit,
    _drawn_inside,
    _error_fact,
    _eval_poly_dual,
    certify_polynomial_rounding,
)
from .intervals import (
    ApproximationCertificationError,
    DualInterval,
    Interval,
    _frac_to_float_down,
    _frac_to_float_up,
    _to_fraction,
)

# ---------------------------------------------------------------------------
# 3. minimax_approx: Chebyshev/Remez Polynomial Synthesis
# ---------------------------------------------------------------------------


def _extract_func_arg(expr: Any, func_name: str | None) -> Any | None:
    """Extract input argument ``x`` from a matching function call in ``expr``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
    )

    if func_name is None:
        return None
    if _is_call(expr, func_name) and len(expr.parameters) == 1:
        return expr.parameters[0]
    if func_name == "sigmoid":
        # Match 1 / (1 + exp(-x))
        if isinstance(expr, QUOTIENT_TYPES) and _is_const_number(expr.numerator, 1.0):
            den = expr.denominator
            if isinstance(den, ADD_TYPES) and len(den.children) == 2:
                for i, c in enumerate(den.children):
                    other = den.children[1 - i]
                    if _is_const_number(c, 1.0) and _is_call(other, "exp"):
                        arg = other.parameters[0]
                        if isinstance(arg, PRODUCT_TYPES) and len(arg.children) == 2:
                            if _is_const_number(arg.children[0], -1.0):
                                return arg.children[1]
    if func_name == "gelu":
        # Match 0.5 * x * (1 + erf(x / sqrt(2))) or 0.5 * x * (1 + erf(x * 0.7071...))
        if isinstance(expr, PRODUCT_TYPES):
            # Look for erf(...) inside any factor
            found_x = None

            def _find_erf(n: Any) -> Any:
                nonlocal found_x
                if _is_call(n, "erf") and len(n.parameters) == 1:
                    inner = n.parameters[0]
                    if isinstance(inner, QUOTIENT_TYPES):
                        found_x = inner.numerator
                    elif isinstance(inner, PRODUCT_TYPES) and len(inner.children) == 2:
                        found_x = (
                            inner.children[1]
                            if isinstance(inner.children[0], int | float | np.floating)
                            else inner.children[0]
                        )
                    else:
                        found_x = inner
                return n

            _walk_bottom_up(expr, _find_erf)
            if found_x is not None:
                return found_x
    if func_name == "erfcx":
        # Match exp(x*x) * erfc(x)
        if isinstance(expr, PRODUCT_TYPES) and len(expr.children) == 2:
            c0, c1 = expr.children
            if _is_call(c0, "exp") and _is_call(c1, "erfc"):
                return c1.parameters[0]
            if _is_call(c1, "exp") and _is_call(c0, "erfc"):
                return c0.parameters[0]
    return None


def _resolve_approx_func(
    func: str | Callable[[float], float],
    interval_func: Callable[[Interval], DualInterval] | None = None,
) -> tuple[str, Callable[[float], float], Callable[[Interval], DualInterval] | None]:
    """Resolve ``func`` into ``(label, scalar_fn, optional_dual_interval_fn)``."""
    if isinstance(func, str):
        s_fn, d_fn = _builtin_dual(func)
        return func, s_fn, d_fn
    if callable(func):
        label = getattr(func, "__name__", "custom")
        return label, func, interval_func
    raise DerivationError(f"func must be a function name or callable, got {func!r}")


def _refuse_a_call_inside(term: Any, stmt: Any, func: Any, method: str) -> None:
    """Refuse to replace a whole statement that calls ``func`` somewhere inside.

    The polynomial would be put in place of the statement, and be wrong everywhere.
    """
    if not isinstance(func, str):
        return
    found: list[Any] = []

    def look(node: Any) -> Any:
        if _is_call(node, func):
            found.append(node)
        return node

    _walk_bottom_up(stmt.expr, look)
    if found:
        from loopty.derive.approx_calls import CALLS

        instead = (
            f'derive({term.name}).approximate("{func}", tol, domain=(low, high))'
            if func in CALLS
            else f"a statement of its own for {func}(...)"
        )
        raise DerivationError(
            f"{method}: {stmt.assignee.array} is a formula with {func}(...) inside, "
            f"and this step replaces whole statements. Use {instead}"
        )




def _estimate_custom_callable(
    scalar_fn: Callable[[float], float],
    approx_fn: Callable[[float], float],
    domain: tuple[float, float],
    *,
    samples: int = _SAMPLES,
) -> tuple[float, tuple[float, float]]:
    """An estimate of the error for a callable that nothing encloses, from samples.

    The slope is the largest between neighbouring samples, so a peak between two of
    them is missed. This is no bound.
    """
    lo, hi = float(domain[0]), float(domain[1])
    xs = np.linspace(lo, hi, samples)
    h = (hi - lo) / (samples - 1)
    errs = np.array([abs(scalar_fn(float(x)) - approx_fn(float(x))) for x in xs])
    diffs = np.abs(np.diff(errs)) / h
    max_slope = float(np.max(diffs)) if len(diffs) else 0.0
    worst_i = int(np.argmax(errs))
    # twice the slope seen, over half the spacing
    bound = float(errs[worst_i]) + max_slope * h
    wa = float(xs[max(0, worst_i - 1)])
    wb = float(xs[min(samples - 1, worst_i + 1)])
    return bound, (wa, wb)


def minimax_approx(
    kernel: Any,
    target: Any = None,
    *,
    func: str | Callable[[float], float],
    domain: tuple[float, float],
    tol: float = 1e-6,
    max_degree: int = 12,
    eval_scheme: Literal["horner", "estrin"] = "horner",
    interval_func: Callable[[Interval], DualInterval] | None = None,
) -> DerivedResult:
    """Synthesize a Chebyshev/Remez minimax polynomial approximation.

    Searches for the minimal polynomial degree ``d <= max_degree`` whose
    ``L_inf`` error on ``domain`` is ``<= tol``. Refuses cleanly with
    :class:`ApproximationCertificationError` if ``max_degree`` does not reach ``tol``.

    Intervals enclose the error of a built-in ``func``. For a callable that comes with
    an ``interval_func`` the bound is assumed, since nothing checks that enclosure. The
    error of any other callable is estimated from samples, and is no bound.
    """
    if eval_scheme not in ("horner", "estrin"):
        raise DerivationError(
            f"eval_scheme must be 'horner' or 'estrin', got {eval_scheme!r}"
        )
    if tol <= 0.0 or not math.isfinite(tol):
        raise DerivationError(f"tol must be finite and > 0, got {tol!r}")
    if max_degree < 1 or max_degree > 24:
        raise DerivationError(f"max_degree must be in [1, 24], got {max_degree}")

    lo, hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ApproximationCertificationError(
            f"domain must satisfy lo < hi, got {domain!r}"
        )

    label, scalar_fn, dual_fn = _resolve_approx_func(func, interval_func)
    source = _bound_from(func, dual_fn)

    chosen_deg: int | None = None
    chosen_coeffs: np.ndarray | None = None
    chosen_shift: float = 0.0
    chosen_bound: float = math.inf
    chosen_bound_exact: Fraction | None = None
    chosen_worst: tuple[float, float] = (lo, hi)

    probe_xs = np.linspace(lo, hi, 257)
    probe_ys = np.array([scalar_fn(float(x)) for x in probe_xs], dtype=np.float64)

    for deg in range(1, max_degree + 1):
        coeffs, shift = _chebyshev_poly_fit(scalar_fn, (lo, hi), deg)
        # Fast sound lower-bound pre-screen: skip certification if grid error > tol
        grid_err = float(
            np.max(np.abs(probe_ys - np.polyval(coeffs[::-1], probe_xs - shift)))
        )
        if grid_err > tol and deg < max_degree:
            chosen_bound = grid_err
            continue
        bound_exact: Fraction | None = None
        if dual_fn is not None:
            bound_exact, (wa_q, wb_q) = _certify_max_error_exact(
                dual_fn,
                lambda x, c=coeffs, s=shift: _eval_poly_dual(c, x, shift=s),
                (lo, hi),
                tol=tol,
            )
            bound = _frac_to_float_up(bound_exact)
            worst = (_frac_to_float_down(wa_q), _frac_to_float_up(wb_q))
        else:
            bound, worst = _estimate_custom_callable(
                scalar_fn,
                lambda x, c=coeffs, s=shift: float(np.polyval(c[::-1], x - s)),
                (lo, hi),
            )
        chosen_bound, chosen_bound_exact, chosen_worst = bound, bound_exact, worst
        if bound <= tol:
            chosen_deg = deg
            chosen_coeffs = coeffs
            chosen_shift = shift
            break

    if chosen_deg is None or chosen_coeffs is None:
        raise ApproximationCertificationError(
            f"minimax_approx(func={label!r}, max_degree={max_degree}) on [{lo}, {hi}] "
            f"could not reach an L_inf error <= {tol:.3e} "
            f"(best at degree {max_degree}: {chosen_bound:.3e} "
            f"on {chosen_worst}); increase max_degree or narrow domain"
        )

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    arg_expr: Any = None
    called = False
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        extracted = _extract_func_arg(
            stmt.expr, label if isinstance(func, str) else None
        )
        if extracted is not None:
            match_idx = idx
            arg_expr = extracted
            called = isinstance(func, str)
            break
        if target_name is not None:
            # Explicit target statement with custom function: use expr directly
            match_idx = idx
            arg_expr = stmt.expr
            break

    if match_idx is None:
        # Fallback: first statement if single-statement kernel
        if len(term.stmts) == 1:
            match_idx = 0
            arg_expr = term.stmts[0].expr
        else:
            raise DerivationError(
                f"minimax_approx({label!r}): no matching call or "
                f"target={target!r} found"
            )

    stmt = term.stmts[match_idx]
    if arg_expr is stmt.expr:
        for held in term.stmts:
            _refuse_a_call_inside(term, held, func, "minimax_approx")
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)

    extra_temps: list[tuple[str, Any]] = []
    sub_stmts: list[Stmt] = []
    step_ord = 0

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_arr_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, t_ref, t_acc = _alloc("_poly_t")
    shifted_arg = (
        _make_sub_expr(arg_expr, _typed_const(chosen_shift, dtype))
        if chosen_shift != 0.0
        else arg_expr
    )
    sub_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_poly_t"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=t_acc,
            expr=shifted_arg,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, step_ord),
        )
    )
    step_ord += 1

    if eval_scheme == "horner":
        poly_expr = _build_poly_expr_horner(chosen_coeffs, t_ref, dtype)
    else:
        # Materialize Estrin power chain t^2, t^4, ... into temporaries
        level: list[Any] = [_typed_const(float(c), dtype) for c in chosen_coeffs]
        cur_p = t_ref
        p_idx = 0
        while len(level) > 1:
            nxt: list[Any] = []
            for i in range(0, len(level), 2):
                if i + 1 < len(level):
                    nxt.append(_make_call("fma", cur_p, level[i + 1], level[i]))
                else:
                    nxt.append(level[i])
            level = nxt
            if len(level) > 1:
                _, p_ref, p_acc = _alloc(f"_estrin_p{1 << (p_idx + 1)}")
                sub_stmts.append(
                    Stmt(
                        id=_sid(f"{stmt.id}_estrin_p{p_idx}"),
                        inames=stmt.inames,
                        domain=stmt.domain,
                        assignee=p_acc,
                        expr=_make_mul(cur_p, cur_p),
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, step_ord),
                    )
                )
                step_ord += 1
                cur_p = p_ref
            p_idx += 1
        poly_expr = level[0]

    sub_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_poly_out"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=stmt.assignee,
            expr=poly_expr,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, step_ord),
        )
    )

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_minimax_{label}_d{chosen_deg}",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    from lanky.ledger import Fact, Status

    shift_q = Fraction(chosen_shift)
    shifted_domain_q = (Fraction(lo) - shift_q, Fraction(hi) - shift_q)
    u_exact = Fraction(u)
    approx_q = (
        chosen_bound_exact
        if chosen_bound_exact is not None
        else Fraction(chosen_bound)
    )
    rounding_cert, total_err_exact, rounding_backend = certify_polynomial_rounding(
        [Fraction(float(c)) for c in chosen_coeffs],
        shifted_domain_q,
        approx_q,
        scheme=eval_scheme,
        u=u_exact,
        fma=True,
        pieces=16,
    )
    rounding_bound_f = _frac_to_float_up(rounding_cert.bound)
    total_err_f = _frac_to_float_up(total_err_exact)
    known_ref_name = (
        "horner_rounding_bound"
        if eval_scheme == "horner"
        else "estrin_rounding_bound"
    )
    known_refs, known_fact_ids = _resolve_lanky_known_refs(known_ref_name)
    rounding_prov: dict[str, Any] = {
        "rounding": rounding_bound_f,
        "rounding_bound_exact": rounding_cert.bound,
        "total_error_bound": total_err_f,
        "total_error_bound_exact": total_err_exact,
        "scheme": eval_scheme,
        "fma": True,
        "ulp": u_exact,
        "domain": (lo, hi),
        "shifted_domain": shifted_domain_q,
        "certification_backend": rounding_backend,
        "lanky_known_refs": known_refs,
    }
    if known_fact_ids:
        rounding_prov["lanky_known_fact_ids"] = known_fact_ids
    rounding_fact = Fact(
        id=f"rounding-bound:minimax_approx({label},deg={chosen_deg},{eval_scheme}):{new_term.name}",
        kind="rounding-bound",
        statement=(
            f"evaluating the degree-{chosen_deg} {eval_scheme} polynomial for {label} "
            f"in {dtype_label} rounds by at most {rounding_bound_f:.3e} on "
            f"[{lo}, {hi}], certified by {rounding_backend} ({known_refs[0]})"
        ),
        status=Status.DECIDED,
        decided_by=rounding_backend,
        provenance=rounding_prov,
        where=new_term.where or "<derive>",
        owner=new_term.name,
    )
    higham: dict[str, Any] = {
        "func": label,
        "degree": chosen_deg,
        "eval_scheme": eval_scheme,
        "domain": (lo, hi),
        "shift": chosen_shift,
        "coefficients": tuple(float(c) for c in chosen_coeffs),
        _BOUND_FROM[source][0]: chosen_bound,
        "requested_tol": tol,
        "worst_subinterval": chosen_worst,
        "certification_method": _BOUND_FROM[source][1],
        "rounding_certificate": rounding_cert,
        "rounding_bound": rounding_bound_f,
        "rounding_bound_exact": rounding_cert.bound,
        "rounding_certification_backend": rounding_backend,
        "total_error_bound": total_err_f,
        "total_error_bound_exact": total_err_exact,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    if source == "enclosed" and chosen_bound_exact is not None:
        higham["exact_bound_fraction"] = chosen_bound_exact
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"minimax_approx({label},deg={chosen_deg},{eval_scheme})",
        tier="bounded_approx",
        max_error_bound=chosen_bound,
        higham_report=higham,
        statement=(
            f"{new_term.name} computes {label} by a polynomial of degree {chosen_deg}, "
            f"on [{lo}, {hi}]"
        ),
        claims=(
            _error_fact(
                f"minimax_approx({label},deg={chosen_deg},{eval_scheme})",
                new_term,
                f"the polynomial of degree {chosen_deg} for {label}",
                chosen_bound,
                (lo, hi),
                source=source,
                exact_bound=chosen_bound_exact if source == "enclosed" else None,
            ),
            rounding_fact,
        ),
        adjust=_drawn_inside(arg_expr, (lo, hi)),
        slack=chosen_bound,
        not_compared="" if called else f"{term.name} does not call {label}",
        provenance={
            "func": label,
            "degree": chosen_deg,
            "eval_scheme": eval_scheme,
        },
        domain=(lo, hi),
        lanky_known_refs=(known_ref_name,),
    )


# ---------------------------------------------------------------------------
# 4. pade_approx: Pole-Free Rational P_m(x) / Q_n(x) Approximant
# ---------------------------------------------------------------------------


def _fit_rational_sk(
    scalar_fn: Callable[[float], float],
    domain: tuple[float, float],
    num_deg: int,
    den_deg: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit ``P_m(t) / Q_n(t)`` (``q_0 = 1``, ``t = x - mid``) via Sanathanan-Koerner."""
    lo, hi = float(domain[0]), float(domain[1])
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)

    n_pts = max(64, 8 * (num_deg + den_deg + 2))
    k = np.arange(n_pts, dtype=np.float64)
    u = np.cos((2.0 * k + 1.0) * math.pi / (2.0 * n_pts))
    xs = mid + half * u
    ys = np.array([scalar_fn(float(x)) for x in xs], dtype=np.float64)

    # Basis in normalized u in [-1, 1]: P(u) - y * (Q(u) - 1) = y
    weights = np.ones(n_pts, dtype=np.float64)
    p_u = np.zeros(num_deg + 1, dtype=np.float64)
    q_u = np.zeros(den_deg + 1, dtype=np.float64)
    q_u[0] = 1.0

    for _ in range(8):
        cols: list[np.ndarray] = [u**j for j in range(num_deg + 1)]
        for j in range(1, den_deg + 1):
            cols.append(-ys * (u**j))
        mat = np.column_stack(cols) * weights[:, None]
        rhs = ys * weights
        sol, *_ = np.linalg.lstsq(mat, rhs, rcond=None)
        cand_p = sol[: num_deg + 1]
        cand_q = np.concatenate(([1.0], sol[num_deg + 1 :]))
        q_vals = np.polyval(cand_q[::-1], u)
        if np.min(np.abs(q_vals)) < 1e-6:
            break
        p_u, q_u = cand_p, cand_q
        weights = 1.0 / np.abs(q_vals)

    inv_half = 1.0 / half
    p_t = np.array(
        [float(p_u[j] * (inv_half**j)) for j in range(num_deg + 1)],
        dtype=np.float64,
    )
    q_t = np.array(
        [float(q_u[j] * (inv_half**j)) for j in range(den_deg + 1)],
        dtype=np.float64,
    )
    return p_t, q_t, mid


def _certify_denominator_nonzero(
    q_coeffs: Sequence[float],
    shift: float,
    domain: tuple[float, float],
    *,
    subdivisions: int = 256,
) -> float:
    """Certify ``min_{x in [lo, hi]} |Q(x)| >= delta > 0`` via exact intervals."""
    lo_q, hi_q = _to_fraction(domain[0]), _to_fraction(domain[1])
    span = hi_q - lo_q
    min_abs: Fraction | None = None
    for i in range(subdivisions):
        a = lo_q + span * i / subdivisions
        b = hi_q if i == subdivisions - 1 else lo_q + span * (i + 1) / subdivisions
        iv = Interval(a, b)
        q_iv = _eval_poly_dual(q_coeffs, DualInterval.var(iv), shift=shift).val
        cell_min = q_iv.min_abs_exact
        if cell_min <= 0:
            raise ApproximationCertificationError(
                f"pade_approx denominator Q(x) cannot be certified nonzero on "
                f"[{iv.lo}, {iv.hi}] (enclosure {q_iv})"
            )
        if min_abs is None or cell_min < min_abs:
            min_abs = cell_min
    assert min_abs is not None
    return _frac_to_float_down(min_abs)


def pade_approx(
    kernel: Any,
    target: Any = None,
    *,
    func: str | Callable[[float], float],
    domain: tuple[float, float],
    num_deg: int = 3,
    den_deg: int = 3,
    tol: float = 1e-5,
    interval_func: Callable[[Interval], DualInterval] | None = None,
) -> DerivedResult:
    """Synthesize a pole-free rational ``P_m(x) / Q_n(x)`` approximant.

    Outward-rounded interval arithmetic shows that the denominator does not vanish
    (``|Q_n(x)| >= delta > 0``), and that ``||f - P_m/Q_n||_inf <= tol`` for a built-in
    ``func``. For a callable that comes with an ``interval_func`` the bound is assumed,
    since nothing checks that enclosure. The error of any other callable is estimated
    from samples, and is no bound.
    """
    if num_deg < 0 or den_deg < 1 or num_deg > 16 or den_deg > 16:
        raise DerivationError(
            f"pade_approx requires 0 <= num_deg <= 16 and 1 <= den_deg <= 16, "
            f"got ({num_deg}, {den_deg})"
        )
    if tol <= 0.0 or not math.isfinite(tol):
        raise DerivationError(f"tol must be finite and > 0, got {tol!r}")

    lo, hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ApproximationCertificationError(
            f"domain must satisfy lo < hi, got {domain!r}"
        )

    label, scalar_fn, dual_fn = _resolve_approx_func(func, interval_func)
    source = _bound_from(func, dual_fn)
    p_coeffs, q_coeffs, shift = _fit_rational_sk(scalar_fn, (lo, hi), num_deg, den_deg)

    # 1. Certify |Q(x)| >= delta > 0 across entire domain
    min_den = _certify_denominator_nonzero(q_coeffs, shift, (lo, hi))

    # 2. Certify ||f - P/Q||_inf <= tol
    def _rat_dual(x: DualInterval) -> DualInterval:
        return _eval_poly_dual(p_coeffs, x, shift=shift) / _eval_poly_dual(
            q_coeffs, x, shift=shift
        )

    cert_bound_exact: Fraction | None = None
    if dual_fn is not None:
        cert_bound_exact, (wa_q, wb_q) = _certify_max_error_exact(
            dual_fn, _rat_dual, (lo, hi), tol=tol
        )
        cert_bound = _frac_to_float_up(cert_bound_exact)
        worst_iv = (_frac_to_float_down(wa_q), _frac_to_float_up(wb_q))
    else:
        cert_bound, worst_iv = _estimate_custom_callable(
            scalar_fn,
            lambda x: float(
                np.polyval(p_coeffs[::-1], x - shift)
                / np.polyval(q_coeffs[::-1], x - shift)
            ),
            (lo, hi),
        )

    if cert_bound > tol:
        raise ApproximationCertificationError(
            f"pade_approx({label!r}, {num_deg}/{den_deg}) on [{lo}, {hi}] achieved "
            f"an L_inf error of {cert_bound:.3e} > tol={tol:.3e} "
            f"(worst subinterval {worst_iv}); increase num_deg/den_deg or narrow domain"
        )

    from lanky.terms import Quotient

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    arg_expr: Any = None
    called = False
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        extracted = _extract_func_arg(
            stmt.expr, label if isinstance(func, str) else None
        )
        if extracted is not None:
            match_idx = idx
            arg_expr = extracted
            called = isinstance(func, str)
            break
        if target_name is not None:
            match_idx = idx
            arg_expr = stmt.expr
            break

    if match_idx is None:
        if len(term.stmts) == 1:
            match_idx = 0
            arg_expr = term.stmts[0].expr
        else:
            raise DerivationError(
                f"pade_approx({label!r}): no matching call or target={target!r} found"
            )

    stmt = term.stmts[match_idx]
    if arg_expr is stmt.expr:
        for held in term.stmts:
            _refuse_a_call_inside(term, held, func, "pade_approx")
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)

    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_arr_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, t_ref, t_acc = _alloc("_pade_t")
    shifted = (
        _make_sub_expr(arg_expr, _typed_const(shift, dtype))
        if shift != 0.0
        else arg_expr
    )
    p_expr = _build_poly_expr_horner(p_coeffs, t_ref, dtype)
    q_expr = _build_poly_expr_horner(q_coeffs, t_ref, dtype)
    sub_stmts = [
        Stmt(
            id=_sid(f"{stmt.id}_pade_t"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=t_acc,
            expr=shifted,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_pade_out"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=stmt.assignee,
            expr=Quotient(p_expr, q_expr),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 1),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_pade_{label}_{num_deg}_{den_deg}",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    higham: dict[str, Any] = {
        "func": label,
        "num_deg": num_deg,
        "den_deg": den_deg,
        "domain": (lo, hi),
        "shift": shift,
        "num_coeffs": tuple(float(c) for c in p_coeffs),
        "den_coeffs": tuple(float(c) for c in q_coeffs),
        "certified_min_abs_denominator": min_den,
        _BOUND_FROM[source][0]: cert_bound,
        "requested_tol": tol,
        "worst_subinterval": worst_iv,
        "certification_method": _BOUND_FROM[source][1],
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    if source == "enclosed" and cert_bound_exact is not None:
        higham["exact_bound_fraction"] = cert_bound_exact
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"pade_approx({label},{num_deg}/{den_deg})",
        tier="bounded_approx",
        max_error_bound=cert_bound,
        higham_report=higham,
        statement=(
            f"{new_term.name} computes {label} by a quotient of polynomials of degrees "
            f"{num_deg} and {den_deg}, on [{lo}, {hi}]"
        ),
        claims=(
            _error_fact(
                f"pade_approx({label},{num_deg}/{den_deg})",
                new_term,
                f"the quotient of polynomials for {label}, whose denominator is at "
                f"least {min_den:.3e} in size,",
                cert_bound,
                (lo, hi),
                source=source,
                exact_bound=cert_bound_exact if source == "enclosed" else None,
            ),
        ),
        adjust=_drawn_inside(arg_expr, (lo, hi)),
        slack=cert_bound,
        not_compared="" if called else f"{term.name} does not call {label}",
        provenance={
            "func": label,
            "num_deg": num_deg,
            "den_deg": den_deg,
            "min_abs_den": min_den,
        },
        domain=(lo, hi),
        lanky_known_refs=("horner_rounding_bound", "quotient_perturbation_bound"),
    )
