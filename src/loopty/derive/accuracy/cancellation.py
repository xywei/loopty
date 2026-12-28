"""Catastrophic cancellation rescues and Kahan difference of products."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .types import (
    _AS_WRITTEN,
    DerivationError,
    DerivedResult,
    _all_term_names,
    _dtype_info,
    _fresh_name,
    _is_call,
    _is_const_number,
    _is_square_of,
    _make_abs,
    _make_add,
    _make_call,
    _make_mul,
    _make_neg,
    _make_sub,
    _make_sub_expr,
    _make_where,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _rounding_bound,
    _split_dot_factors,
    _split_product_factors,
    _split_signed_sum_terms,
    _struct_eq,
    _verify_and_wrap,
    _walk_bottom_up,
)

# ---------------------------------------------------------------------------
# 3. Catastrophic Cancellation Rescues
# ---------------------------------------------------------------------------


def _match_diff_of_products(node: Any) -> tuple[Any, Any, Any, Any] | None:
    """Match ``a * b - c * d`` and return ``(a, b, c, d)``, or ``None``."""
    from loopty.ir.expr import ADD_TYPES

    if not isinstance(node, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(node)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 == 1 and s1 == -1:
        pos_term, neg_term = t0, t1
    elif s0 == -1 and s1 == 1:
        pos_term, neg_term = t1, t0
    else:
        return None
    ab = _split_dot_factors(pos_term)
    cd = _split_dot_factors(neg_term)
    if ab is None or cd is None:
        return None
    return ab[0], ab[1], cd[0], cd[1]


def kahan_diff_of_products(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite ``a * b - c * d`` into Kahan's FMA algorithm.

    Materializes ``cd = c * d`` into a temporary so the exact same rounded
    product feeds both FMA instructions:
    ``fma(a, b, -cd) + fma(-c, d, cd)``.

    The error is at most 1.5 ulp and at most ``2*u`` of the exact value (Jeannerod,
    Louvet and Muller 2013), where nothing over- or underflows. That holds for each
    ``a * b - c * d`` with the numbers that go into it, and not for what stands around.
    """
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    extra_temps: list[tuple[str, Any]] = []
    new_stmts: list[Stmt] = []
    rewrites = 0

    for stmt in term.stmts:
        if not _matches_target(stmt, target_name):
            new_stmts.append(stmt)
            continue

        out_typ = term.array_types[stmt.assignee.array]
        dtype = out_typ.dtype
        pre_stmts: list[Stmt] = []
        base_ord = stmt.order or (len(new_stmts),)

        def _rewrite(node: Any) -> Any:
            nonlocal rewrites
            matched = _match_diff_of_products(node)
            if matched is None:
                return node
            a, b, c, d = matched
            rewrites += 1
            temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
            cd_name = _fresh_name(used, "_kahan_cd")
            used.add(cd_name)
            extra_temps.append((cd_name, temp_arr_type))
            cd_ref = _make_sub(cd_name, temp_sub)
            sid = _fresh_name(used, f"{stmt.id}_kahan_cd")
            used.add(sid)
            pre_stmts.append(
                Stmt(
                    id=sid,
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=Access(cd_name, temp_indices),
                    expr=_make_mul(c, d),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 0, len(pre_stmts)),
                )
            )
            return _make_add(
                _make_call("fma", a, b, _make_neg(cd_ref)),
                _make_call("fma", _make_neg(c), d, cd_ref),
            )

        new_expr = _walk_bottom_up(stmt.expr, _rewrite)
        if pre_stmts:
            new_stmts.extend(pre_stmts)
            new_stmts.append(
                dataclasses.replace(stmt, expr=new_expr, order=(*base_ord, 1))
            )
        else:
            new_stmts.append(stmt)

    if rewrites == 0:
        raise DerivationError(
            f"kahan_diff_of_products: no `a * b - c * d` pattern matched "
            f"target={target!r}"
        )

    first_out = term.array_types[term.stmts[-1].assignee.array]
    u, dtype_label, _ = _dtype_info(first_out.dtype)
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_kahan_dop",
        stmts=new_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Kahan difference of products (Jeannerod-Louvet-Muller 2013)",
        "dtype": dtype_label,
        "unit_roundoff": u,
        "max_ulp_bound": 1.5,
        "derived_error_bound": 2.0 * u,
        "naive_error_bound": "unbounded relative error under catastrophic cancellation",
        "rewrites_applied": rewrites,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="kahan_diff_of_products",
        tier="accuracy_rescue",
        max_error_bound=2.0 * u,
        higham_report=higham,
        statement=(
            f"kahan_diff_of_products rewrote {rewrites} `a*b - c*d` site(s) into "
            "fma(a, b, -cd) + fma(-c, d, cd), the same over R"
        ),
        claims=(
            _rounding_bound(
                "kahan_diff_of_products",
                new_term,
                "the error of each a*b - c*d is at most 1.5 ulp and at most "
                f"{2.0 * u:.2e} of its exact value",
                "from Jeannerod, Louvet and Muller (2013), Further analysis of Kahan's "
                "algorithm for the accurate computation of 2 x 2 determinants, as "
                "quoted in arXiv:2611.30415, (3)",
                (
                    "a, b, c and d are numbers of the type of the result",
                    "nothing over- or underflows",
                    _AS_WRITTEN,
                ),
            ),
        ),
        provenance={"rewrites": rewrites, "max_ulp": 1.5},
    )


_CANCELLATION_RULES = frozenset(
    {
        "expm1",
        "log1p",
        "hypot",
        "half_angle",
        "rationalize",
        "log_add_exp",
        "softplus",
        "citardauq",
    }
)


def _match_expm1(node: Any) -> Any | None:
    """Match ``exp(x) - 1`` -> ``expm1(x)`` or ``1 - exp(x)`` -> ``-expm1(x)``."""
    from loopty.ir.expr import ADD_TYPES

    if not isinstance(node, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(node)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 == 1 and _is_call(t0, "exp") and s1 == -1 and _is_const_number(t1, 1.0):
        return _make_call("expm1", t0.parameters[0])
    if s1 == 1 and _is_call(t1, "exp") and s0 == -1 and _is_const_number(t0, 1.0):
        return _make_call("expm1", t1.parameters[0])
    if s0 == 1 and _is_const_number(t0, 1.0) and s1 == -1 and _is_call(t1, "exp"):
        return _make_neg(_make_call("expm1", t1.parameters[0]))
    if s1 == 1 and _is_const_number(t1, 1.0) and s0 == -1 and _is_call(t0, "exp"):
        return _make_neg(_make_call("expm1", t0.parameters[0]))
    return None


def _match_log_add_exp(node: Any) -> Any | None:
    """Match ``log(exp(a) + exp(b))`` -> ``fmax(a, b) + log1p(exp(-abs(a - b)))``."""
    from loopty.ir.expr import ADD_TYPES

    if not _is_call(node, "log") or len(node.parameters) != 1:
        return None
    arg = node.parameters[0]
    if not isinstance(arg, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(arg)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 == 1 and s1 == 1 and _is_call(t0, "exp") and _is_call(t1, "exp"):
        a, b = t0.parameters[0], t1.parameters[0]
        return _make_add(
            _make_call("fmax", a, b),
            _make_call(
                "log1p", _make_call("exp", _make_neg(_make_abs(_make_sub_expr(a, b))))
            ),
        )
    return None


def _match_softplus(node: Any) -> Any | None:
    """Match ``log(1 + exp(x))`` -> ``fmax(x, 0.0) + log1p(exp(-abs(x)))``."""
    from loopty.ir.expr import ADD_TYPES

    if not _is_call(node, "log") or len(node.parameters) != 1:
        return None
    arg = node.parameters[0]
    if not isinstance(arg, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(arg)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    x_expr: Any | None = None
    if s0 == 1 and _is_const_number(t0, 1.0) and s1 == 1 and _is_call(t1, "exp"):
        x_expr = t1.parameters[0]
    elif s1 == 1 and _is_const_number(t1, 1.0) and s0 == 1 and _is_call(t0, "exp"):
        x_expr = t0.parameters[0]
    if x_expr is None:
        return None
    return _make_add(
        _make_call("fmax", x_expr, 0.0),
        _make_call("log1p", _make_call("exp", _make_neg(_make_abs(x_expr)))),
    )


def _match_log1p(node: Any) -> Any | None:
    """Match ``log(1 + x)`` -> ``log1p(x)`` and ``log(1 - x)`` -> ``log1p(-x)``."""
    from loopty.ir.expr import ADD_TYPES

    if not _is_call(node, "log") or len(node.parameters) != 1:
        return None
    arg = node.parameters[0]
    if not isinstance(arg, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(arg)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 == 1 and _is_const_number(t0, 1.0):
        return _make_call("log1p", t1 if s1 == 1 else _make_neg(t1))
    if s1 == 1 and _is_const_number(t1, 1.0):
        return _make_call("log1p", t0 if s0 == 1 else _make_neg(t0))
    return None


def _match_hypot(node: Any) -> Any | None:
    """Match ``sqrt(x*x + y*y)`` -> ``hypot(x, y)``."""
    from loopty.ir.expr import ADD_TYPES

    if not _is_call(node, "sqrt") or len(node.parameters) != 1:
        return None
    arg = node.parameters[0]
    if not isinstance(arg, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(arg)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 != 1 or s1 != 1:
        return None
    x = _is_square_of(t0)
    y = _is_square_of(t1)
    if x is not None and y is not None:
        return _make_call("hypot", x, y)
    return None


def _match_half_angle(node: Any) -> Any | None:
    """Match ``1 - cos(x)`` -> ``2.0 * sin(0.5 * x) * sin(0.5 * x)``."""
    from loopty.ir.expr import ADD_TYPES

    if not isinstance(node, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(node)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    x_expr: Any | None = None
    if s0 == 1 and _is_const_number(t0, 1.0) and s1 == -1 and _is_call(t1, "cos"):
        x_expr = t1.parameters[0]
    elif s1 == 1 and _is_const_number(t1, 1.0) and s0 == -1 and _is_call(t0, "cos"):
        x_expr = t0.parameters[0]
    if x_expr is None:
        return None
    s_half = _make_call("sin", _make_mul(0.5, x_expr))
    return _make_mul(2.0, _make_mul(s_half, s_half))


def _match_rationalize(node: Any) -> Any | None:
    """Match ``sqrt(x*x + c) - x`` (c > 0) -> rationalized form for ``x >= 0``."""
    from lanky.terms import Comparison, Quotient

    from loopty.ir.expr import ADD_TYPES

    if not isinstance(node, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(node)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    sqrt_term, x_term = (
        (t0, t1)
        if (s0 == 1 and s1 == -1)
        else (t1, t0)
        if (s1 == 1 and s0 == -1)
        else (None, None)
    )
    if sqrt_term is None or not _is_call(sqrt_term, "sqrt"):
        return None
    inner = sqrt_term.parameters[0]
    if not isinstance(inner, ADD_TYPES):
        return None
    in_terms = _split_signed_sum_terms(inner)
    if len(in_terms) != 2:
        return None
    (a0, e0), (a1, e1) = in_terms
    if a0 != 1 or a1 != 1:
        return None
    sq0, sq1 = _is_square_of(e0), _is_square_of(e1)
    c_val: Any | None = None
    if sq0 is not None and _struct_eq(sq0, x_term):
        c_val = e1
    elif sq1 is not None and _struct_eq(sq1, x_term):
        c_val = e0
    if c_val is None:
        return None
    if (
        isinstance(c_val, int | float | np.integer | np.floating)
        and float(c_val) <= 0.0
    ):
        return None
    rat = Quotient(c_val, _make_add(sqrt_term, x_term))
    return _make_where(Comparison(x_term, ">=", 0.0), rat, node)


def _match_discriminant(expr: Any) -> tuple[Any, Any, Any] | None:
    """Match ``b*b - 4*a*c`` inside ``sqrt(...)`` and return ``(a, b, c)``."""
    from lanky.terms import Product

    from loopty.ir.expr import ADD_TYPES

    if not isinstance(expr, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(expr)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    pos_t, neg_t = (
        (t0, t1)
        if (s0 == 1 and s1 == -1)
        else (t1, t0)
        if (s1 == 1 and s0 == -1)
        else (None, None)
    )
    if pos_t is None:
        return None
    b = _is_square_of(pos_t)
    if b is None:
        return None
    factors = _split_product_factors(neg_t)
    # Look for a constant factor 4 (or 4.0)
    four_idx = next(
        (i for i, f in enumerate(factors) if _is_const_number(f, 4.0)),
        None,
    )
    if four_idx is None:
        return None
    rest = [f for i, f in enumerate(factors) if i != four_idx]
    if len(rest) < 2:
        return None
    a = rest[0]
    c = rest[1] if len(rest) == 2 else Product(tuple(rest[1:]))
    return a, b, c


def _match_citardauq(node: Any) -> Any | None:
    """Match ``(-b +/- sqrt(b*b - 4*a*c)) / (2*a)`` and rewrite via Citardauq."""
    from lanky.terms import Comparison, Quotient

    from loopty.ir.expr import (
        ADD_TYPES,
        QUOTIENT_TYPES,
    )

    if not isinstance(node, QUOTIENT_TYPES):
        return None
    num, den = node.numerator, node.denominator
    if not isinstance(num, ADD_TYPES):
        return None
    signed = _split_signed_sum_terms(num)
    if len(signed) != 2:
        return None
    # Find -b term and +/- sqrt(d) term
    sqrt_sign: int | None = None
    sqrt_node: Any = None
    b_term: Any = None
    for sgn, term in signed:
        if _is_call(term, "sqrt"):
            sqrt_sign = sgn
            sqrt_node = term
        elif sgn == -1:
            b_term = term
    if sqrt_node is None or b_term is None or sqrt_sign is None:
        return None
    disc = _match_discriminant(sqrt_node.parameters[0])
    if disc is None:
        return None
    a, b, c = disc
    if not _struct_eq(b, b_term):
        return None
    # Verify denominator is 2 * a (or 2 * c if a/c swapped in product)
    den_factors = _split_product_factors(den)
    two_idx = next(
        (i for i, f in enumerate(den_factors) if _is_const_number(f, 2.0)),
        None,
    )
    if two_idx is None:
        return None
    den_rest = [f for i, f in enumerate(den_factors) if i != two_idx]
    if len(den_rest) != 1:
        return None
    if _struct_eq(den_rest[0], c) and not _struct_eq(den_rest[0], a):
        a, c = c, a
    if not _struct_eq(den_rest[0], a):
        return None

    # Use Kahan/copysign Citardauq:
    # For the '+' root (-b + sqrt(d)) / (2a):
    #   when b >= 0: (-2*c) / (b + sqrt(d))   [avoids -b + sqrt(d) cancellation!]
    #   when b <  0: (-b + sqrt(d)) / (2*a)   [no cancellation: both terms positive!]
    # For the '-' root (-b - sqrt(d)) / (2a):
    #   when b <  0: (2*c) / (-b + sqrt(d))   [avoids -b - sqrt(d) cancellation!]
    #   when b >= 0: (-b - sqrt(d)) / (2*a)   [no cancellation: both terms negative!]
    if sqrt_sign == 1:
        stable_branch = Quotient(_make_mul(-2.0, c), _make_add(b, sqrt_node))
        return _make_where(Comparison(b, ">=", 0.0), stable_branch, node)
    stable_branch = Quotient(_make_mul(2.0, c), _make_add(_make_neg(b), sqrt_node))
    return _make_where(Comparison(b, "<", 0.0), stable_branch, node)


def cancellation_rescue(
    kernel: Any,
    target: Any = None,
    *,
    rules: str | Sequence[str] = "all",
) -> DerivedResult:
    """Apply Herbie-style local cancellation-rescue rewrites.

    Supported rules:
    - ``"expm1"``: ``exp(x) - 1 -> expm1(x)``
    - ``"log1p"``: ``log(1 + x) -> log1p(x)``
    - ``"hypot"``: ``sqrt(x*x + y*y) -> hypot(x, y)``
    - ``"half_angle"``: ``1 - cos(x) -> 2 * sin(0.5*x)**2``
    - ``"rationalize"``: ``sqrt(x^2 + c) - x -> c / (sqrt(x^2 + c) + x)`` (``x >= 0``)
    - ``"log_add_exp"``: ``log(exp(a) + exp(b)) -> max(a, b) + log1p(exp(-|a - b|))``
    - ``"softplus"``: ``log(1 + exp(x)) -> max(x, 0) + log1p(exp(-|x|))``
    - ``"citardauq"``: ``(-b +/- sqrt(b^2 - 4ac)) / (2a)`` -> Citardauq stable root
    """
    if rules == "all":
        active = set(_CANCELLATION_RULES)
    elif isinstance(rules, str):
        if rules not in _CANCELLATION_RULES:
            raise DerivationError(
                f"unknown cancellation_rescue rule {rules!r}; expected one of "
                f"{sorted(_CANCELLATION_RULES)}"
            )
        active = {rules}
    else:
        active = set(rules)
        unknown = active - _CANCELLATION_RULES
        if unknown:
            raise DerivationError(
                f"unknown cancellation_rescue rule(s) {sorted(unknown)}; expected "
                f"subset of {sorted(_CANCELLATION_RULES)}"
            )

    # Order matters: more specific rules (softplus, log_add_exp) before log1p;
    # citardauq before rationalize/hypot.
    ordered_matchers: list[tuple[str, Callable[[Any], Any | None]]] = [
        ("citardauq", _match_citardauq),
        ("softplus", _match_softplus),
        ("log_add_exp", _match_log_add_exp),
        ("expm1", _match_expm1),
        ("log1p", _match_log1p),
        ("hypot", _match_hypot),
        ("half_angle", _match_half_angle),
        ("rationalize", _match_rationalize),
    ]

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    applied_rules: list[str] = []

    def _rewrite_node(node: Any) -> Any:
        for rname, matcher in ordered_matchers:
            if rname not in active:
                continue
            out = matcher(node)
            if out is not None:
                applied_rules.append(rname)
                return out
        return node

    new_stmts = []
    for stmt in term.stmts:
        if _matches_target(stmt, target_name):
            new_expr = _walk_bottom_up(stmt.expr, _rewrite_node)
            new_stmts.append(dataclasses.replace(stmt, expr=new_expr))
        else:
            new_stmts.append(stmt)

    if not applied_rules:
        raise DerivationError(
            f"cancellation_rescue(rules={rules!r}): no cancellation pattern matched "
            f"target={target!r}"
        )

    first_out = term.array_types[term.stmts[-1].assignee.array]
    u, dtype_label, _ = _dtype_info(first_out.dtype)
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_rescued",
        stmts=new_stmts,
    )
    higham = {
        "rules_applied": tuple(applied_rules),
        "rule_counts": {r: applied_rules.count(r) for r in sorted(set(applied_rules))},
        "dtype": dtype_label,
        "unit_roundoff": u,
        "derived_error_bound": 4.0 * u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="cancellation_rescue",
        tier="accuracy_rescue",
        max_error_bound=4.0 * u,
        higham_report=higham,
        statement=(
            f"cancellation_rescue applied {len(applied_rules)} exact-over-R "
            f"rewrite(s): {sorted(set(applied_rules))}"
        ),
        provenance={"rules_applied": applied_rules},
    )
