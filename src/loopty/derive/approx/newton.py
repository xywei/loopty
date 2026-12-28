"""Newton-Raphson and Halley refinements for ``rcp``, ``rsqrt``, and ``cbrt``."""

from __future__ import annotations

from typing import Any, Literal

from loopty.derive.accuracy import (
    DerivationError,
    DerivedResult,
    _all_term_names,
    _dtype_info,
    _fresh_name,
    _is_call,
    _is_const_number,
    _make_add,
    _make_call,
    _make_mul,
    _make_neg,
    _make_sub,
    _make_sub_expr,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _typed_const,
    _verify_and_wrap,
)

from .certification import (
    _build_poly_expr_horner,
    _builtin_dual,
    _certify_max_error_exact,
    _chebyshev_poly_fit,
    _drawn_inside,
    _error_fact,
    _eval_poly_dual,
)
from .intervals import (
    ApproximationCertificationError,
    DualInterval,
    _frac_to_float_down,
    _frac_to_float_up,
)

# ---------------------------------------------------------------------------
# 2. newton_refine: Fast Seed + k NR / Halley FMA Steps (Interval-Enclosed)
# ---------------------------------------------------------------------------


def _match_newton_op_arg(expr: Any, op: str) -> Any | None:
    """Match ``1/x``, ``1/sqrt(x)``, or ``x**(1/3)`` and return argument ``x``."""
    from loopty.ir.expr import (
        POWER_TYPES,
        QUOTIENT_TYPES,
    )

    if op == "rcp":
        if isinstance(expr, QUOTIENT_TYPES) and _is_const_number(expr.numerator, 1.0):
            return expr.denominator
        if isinstance(expr, POWER_TYPES) and _is_const_number(expr.exponent, -1.0):
            return expr.base
    elif op == "rsqrt":
        if isinstance(expr, QUOTIENT_TYPES) and _is_const_number(expr.numerator, 1.0):
            if _is_call(expr.denominator, "sqrt"):
                return expr.denominator.parameters[0]
        if isinstance(expr, POWER_TYPES) and _is_const_number(
            expr.exponent, -0.5, tol=1e-12
        ):
            return expr.base
        if _is_call(expr, "pow") and len(expr.parameters) == 2:
            if _is_const_number(expr.parameters[1], -0.5, tol=1e-12):
                return expr.parameters[0]
    elif op == "cbrt":
        if _is_call(expr, "cbrt") and len(expr.parameters) == 1:
            return expr.parameters[0]
        if isinstance(expr, POWER_TYPES) and _is_const_number(
            expr.exponent, 1.0 / 3.0, tol=1e-6
        ):
            return expr.base
        if _is_call(expr, "pow") and len(expr.parameters) == 2:
            if _is_const_number(expr.parameters[1], 1.0 / 3.0, tol=1e-6):
                return expr.parameters[0]
    return None


def newton_refine(
    kernel: Any,
    target: Any = None,
    *,
    op: Literal["rcp", "rsqrt", "cbrt"] = "rsqrt",
    steps: int = 1,
    method: Literal["newton", "halley"] = "newton",
    domain: tuple[float, float] = (0.25, 4.0),
    tol: float | None = None,
    seed_degree: int = 2,
) -> DerivedResult:
    """Replace ``rcp``/``rsqrt``/``cbrt`` with seed + ``steps`` NR/Halley FMA steps.

    Encloses the worst ``L_inf`` error on ``domain`` in exact arithmetic by
    outward-rounded Mean-Value Dual-Interval arithmetic. Refuses cleanly via
    :class:`ApproximationCertificationError` if ``tol`` is provided and is
    not reached after ``steps`` iterations.
    """
    if op not in ("rcp", "rsqrt", "cbrt"):
        raise DerivationError(f"op must be 'rcp', 'rsqrt', or 'cbrt'; got {op!r}")
    if method not in ("newton", "halley"):
        raise DerivationError(f"method must be 'newton' or 'halley'; got {method!r}")
    if steps < 0 or steps > 6:
        raise DerivationError(f"steps must be in [0, 6], got {steps}")

    lo, hi = float(domain[0]), float(domain[1])
    if lo <= 0.0 or lo >= hi:
        raise ApproximationCertificationError(
            f"newton_refine({op}) requires positive domain (lo, hi) with "
            f"0 < lo < hi, got {domain!r}"
        )

    from lanky.terms import Quotient

    from loopty.ir.term import Access, Stmt

    scalar_fn, exact_dual = _builtin_dual(op)
    seed_coeffs, shift = _chebyshev_poly_fit(scalar_fn, (lo, hi), seed_degree)

    def _approx_dual(x: DualInterval) -> DualInterval:
        y = _eval_poly_dual(seed_coeffs, x, shift=shift)
        for _ in range(steps):
            if op == "rcp":
                r = DualInterval.const(1.0) - x * y
                if method == "newton":
                    y = y + y * r
                else:
                    y = y + y * (r + r * r)
            elif op == "rsqrt":
                r = DualInterval.const(1.0) - x * (y * y)
                if method == "newton":
                    y = y + y * (r * 0.5)
                else:
                    y = y + y * (r * 0.5 + (r * r) * 0.375)
            else:  # cbrt
                y3 = y * y * y
                if method == "newton":
                    y = (y * 2.0 + x / (y * y)) * (1.0 / 3.0)
                else:
                    y = y * ((y3 + x * 2.0) / (y3 * 2.0 + x))
        return y

    cert_bound_exact, (wa_q, wb_q) = _certify_max_error_exact(
        exact_dual, _approx_dual, (lo, hi), tol=tol
    )
    cert_bound = _frac_to_float_up(cert_bound_exact)
    worst_iv = (_frac_to_float_down(wa_q), _frac_to_float_up(wb_q))
    if tol is not None and cert_bound > tol:
        raise ApproximationCertificationError(
            f"newton_refine(op={op!r}, method={method!r}, steps={steps}) on "
            f"[{lo}, {hi}] has an L_inf error of up to {cert_bound:.3e} > "
            f"tol={tol:.3e} "
            f"(worst subinterval {worst_iv}); increase steps or seed_degree"
        )

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    arg_expr: Any = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        arg = _match_newton_op_arg(stmt.expr, op)
        if arg is not None:
            match_idx = idx
            arg_expr = arg
            break
    if match_idx is None:
        raise DerivationError(
            f"newton_refine(op={op!r}): no matching {op} expression found on "
            f"target={target!r}"
        )

    stmt = term.stmts[match_idx]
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

    def _emit(acc: Access, expr: Any, stem: str) -> None:
        nonlocal step_ord
        sub_stmts.append(
            Stmt(
                id=_sid(f"{stmt.id}_{stem}"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=acc,
                expr=expr,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, step_ord),
            )
        )
        step_ord += 1

    _, x_ref, x_acc = _alloc("_nr_x")
    _, y_ref, y_acc = _alloc("_nr_y")
    _emit(x_acc, arg_expr, "nr_x")

    t_expr = (
        _make_sub_expr(x_ref, _typed_const(shift, dtype)) if shift != 0.0 else x_ref
    )
    _emit(y_acc, _build_poly_expr_horner(seed_coeffs, t_expr, dtype), "nr_seed")

    if steps > 0:
        _, r_ref, r_acc = _alloc("_nr_r")
    else:
        r_ref = r_acc = None

    for k in range(steps):
        if op == "rcp":
            assert r_acc is not None
            _emit(
                r_acc,
                _make_call("fma", _make_neg(x_ref), y_ref, _typed_const(1.0, dtype)),
                f"nr_r{k}",
            )
            if method == "newton":
                _emit(y_acc, _make_call("fma", y_ref, r_ref, y_ref), f"nr_y{k}")
            else:
                poly_r = _make_call("fma", r_ref, r_ref, r_ref)
                _emit(y_acc, _make_call("fma", y_ref, poly_r, y_ref), f"nr_y{k}")
        elif op == "rsqrt":
            assert r_acc is not None
            _emit(
                r_acc,
                _make_call(
                    "fma",
                    _make_neg(x_ref),
                    _make_mul(y_ref, y_ref),
                    _typed_const(1.0, dtype),
                ),
                f"nr_r{k}",
            )
            if method == "newton":
                corr = _make_mul(_typed_const(0.5, dtype), r_ref)
            else:
                corr = _make_mul(
                    r_ref,
                    _make_call(
                        "fma",
                        _typed_const(0.375, dtype),
                        r_ref,
                        _typed_const(0.5, dtype),
                    ),
                )
            _emit(y_acc, _make_call("fma", y_ref, corr, y_ref), f"nr_y{k}")
        else:  # cbrt
            assert r_acc is not None
            if method == "newton":
                _emit(
                    y_acc,
                    _make_mul(
                        _typed_const(1.0 / 3.0, dtype),
                        _make_add(
                            _make_mul(_typed_const(2.0, dtype), y_ref),
                            Quotient(x_ref, _make_mul(y_ref, y_ref)),
                        ),
                    ),
                    f"nr_y{k}",
                )
            else:
                _emit(r_acc, _make_mul(_make_mul(y_ref, y_ref), y_ref), f"nr_y3_{k}")
                num = _make_add(r_ref, _make_mul(_typed_const(2.0, dtype), x_ref))
                den = _make_add(_make_mul(_typed_const(2.0, dtype), r_ref), x_ref)
                _emit(y_acc, _make_mul(y_ref, Quotient(num, den)), f"nr_y{k}")

    _emit(stmt.assignee, y_ref, "nr_out")

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_{method}_{op}_s{steps}",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "op": op,
        "method": method,
        "steps": steps,
        "seed_degree": seed_degree,
        "domain": (lo, hi),
        "certified_max_error": cert_bound,
        "exact_bound_fraction": cert_bound_exact,
        "requested_tol": tol,
        "worst_subinterval": worst_iv,
        "certification_method": "lanky.intervals",
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"newton_refine({op},{method},steps={steps})",
        tier="bounded_approx",
        max_error_bound=cert_bound,
        higham_report=higham,
        statement=(
            f"{new_term.name} computes {op} by {steps} {method} steps from a seed, on "
            f"[{lo}, {hi}]"
        ),
        claims=(
            _error_fact(
                f"newton_refine({op},{method},steps={steps})",
                new_term,
                f"{op} by {steps} {method} steps from a seed",
                cert_bound,
                (lo, hi),
                source="enclosed",
                exact_bound=cert_bound_exact,
            ),
        ),
        adjust=_drawn_inside(arg_expr, (lo, hi)),
        slack=cert_bound,
        provenance={
            "op": op,
            "method": method,
            "steps": steps,
        },
        domain=(lo, hi),
        lanky_known_refs=("horner_rounding_bound",),
    )
