"""Error-Free Transformations (EFTs) and compensated reductions."""

from __future__ import annotations

from typing import Any, Literal

from .types import (
    _AS_WRITTEN,
    DerivationError,
    DerivedResult,
    _all_term_names,
    _dtype_info,
    _find_reduction_in_expr,
    _fresh_name,
    _higham_gamma,
    _is_symbolic,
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
    _terms_of,
    _verify_and_wrap,
    fma,
)

# ---------------------------------------------------------------------------
# 1. Error-Free Transformation (EFT) Building Blocks
# ---------------------------------------------------------------------------


def two_sum(a: Any, b: Any) -> tuple[Any, Any]:
    """Knuth's 6-flop Error-Free Transformation ``a + b = s + e`` (unconditional).

    Works both natively on Python/NumPy floating-point values and symbolically
    inside ``@kernel`` bodies or Loopty Term IR expressions.
    """
    if _is_symbolic(a) or _is_symbolic(b):
        s = _make_add(a, b)
        v = _make_sub_expr(s, a)
        e = _make_add(_make_sub_expr(a, _make_sub_expr(s, v)), _make_sub_expr(b, v))
        return s, e
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def fast_two_sum(
    a: Any,
    b: Any,
    *,
    check_precondition: bool = True,
) -> tuple[Any, Any]:
    """Dekker's 3-flop Error-Free Transformation ``a + b = s + e`` for ``|a| >= |b|``.

    When called on concrete scalars with ``check_precondition=True``, verifies
    the precondition ``|a| >= |b|`` (raising :class:`DerivationError` if
    violated). When called symbolically, emits the exact 3-flop expression pair.
    """
    if _is_symbolic(a) or _is_symbolic(b):
        s = _make_add(a, b)
        e = _make_sub_expr(b, _make_sub_expr(s, a))
        return s, e
    if check_precondition and abs(float(a)) < abs(float(b)):
        raise DerivationError(
            f"fast_two_sum precondition |a| >= |b| violated: |{a}| < |{b}|; "
            "sort operands or use two_sum(a, b)"
        )
    s = a + b
    e = b - (s - a)
    return s, e


def two_prod(a: Any, b: Any) -> tuple[Any, Any]:
    """FMA-based 2-flop Error-Free Transformation ``a * b = p + e``.

    Uses hardware IEEE-754 ``fma(a, b, -p)`` so ``p + e == a * b`` identically
    over the reals (in the absence of overflow/underflow).
    """
    if _is_symbolic(a) or _is_symbolic(b):
        p = _make_mul(a, b)
        e = _make_call("fma", a, b, _make_neg(p))
        return p, e
    p = a * b
    e = fma(a, b, -p)
    return p, e


def dd_add(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """Double-double addition ``(a_hi, a_lo) + (b_hi, b_lo) -> (hi, lo)``."""
    a_hi, a_lo = a
    b_hi, b_lo = b
    s_hi, s_lo = two_sum(a_hi, b_hi)
    t_hi, t_lo = two_sum(a_lo, b_lo)
    c = (
        _make_add(s_lo, t_hi)
        if (_is_symbolic(s_lo) or _is_symbolic(t_hi))
        else s_lo + t_hi
    )
    v_hi, v_lo = fast_two_sum(s_hi, c, check_precondition=False)
    w = (
        _make_add(t_lo, v_lo)
        if (_is_symbolic(t_lo) or _is_symbolic(v_lo))
        else t_lo + v_lo
    )
    return fast_two_sum(v_hi, w, check_precondition=False)


def dd_mul(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """Double-double multiplication ``(a_hi, a_lo) * (b_hi, b_lo) -> (hi, lo)``."""
    a_hi, a_lo = a
    b_hi, b_lo = b
    p_hi, p_lo = two_prod(a_hi, b_hi)
    if _is_symbolic(a_hi) or _is_symbolic(b_hi):
        cross = _make_add(_make_mul(a_hi, b_lo), _make_mul(a_lo, b_hi))
        return fast_two_sum(p_hi, _make_add(p_lo, cross), check_precondition=False)
    cross = a_hi * b_lo + a_lo * b_hi
    return fast_two_sum(p_hi, p_lo + cross, check_precondition=False)


# ---------------------------------------------------------------------------
# 2. Compensated Reductions: compensated_sum & compensated_dot
# ---------------------------------------------------------------------------


def compensated_sum(
    kernel: Any,
    target: Any = None,
    *,
    method: Literal["kahan", "neumaier", "klein"] = "neumaier",
    n_est: int = 1024,
) -> DerivedResult:
    """Transform ``reduce_sum`` into Kahan, Neumaier, or Klein compensated summation.

    The result is the same over the reals. With ``u`` the unit roundoff, ``n`` terms,
    ``g = (n-1)*u / (1 - (n-1)*u)`` and ``S = sum(|x|)``, the error is at most

    - ``u * |sum(x)| + g**2 * S`` for ``neumaier`` (Ogita, Rump and Oishi 2005,
      proposition 4.5),
    - about ``2*u * |sum(x)| + g**3 * S`` for ``klein``, worked out by hand,
    - ``(2*u + O(n * u**2)) * S`` for ``kahan`` (Higham 1993, equation 3.11). The source
      gives no constant for the second term, so ``max_error_bound`` is None.

    ``max_error_bound`` is relative to ``S``, and not to the result. It counts the terms
    of a sum of a fixed length, and ``n_est`` terms of another. The bounds ask that the
    compiler keeps each operation as written, and nothing checks that.
    """
    if method not in ("kahan", "neumaier", "klein"):
        raise DerivationError(
            f"method must be 'kahan', 'neumaier', or 'klein'; got {method!r}"
        )

    from lanky.terms import Comparison

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        if _find_reduction_in_expr(stmt.expr, op="sum") is not None:
            match_idx = idx
            break

    if match_idx is None:
        raise DerivationError(
            f"compensated_sum({method!r}): no reduce_sum statement matched "
            f"target={target!r}"
        )

    stmt = term.stmts[match_idx]
    red = stmt.expr
    out_typ = term.array_types[stmt.assignee.array]
    dtype = red.dtype if red.dtype is not None else out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    n_terms, asks = _terms_of(red, n_est)
    g = _higham_gamma(n_terms - 1, u)
    derived_bound: float | None

    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    loop_inames = (*stmt.inames, *red.inames)
    loop_dom = red.domain
    base_ord = stmt.order or (match_idx,)

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    extra_temps: list[tuple[str, Any]] = []
    new_stmts: list[Stmt] = []

    s_name, s_ref, s_acc = _alloc(f"_{method}_s")
    extra_temps.append((s_name, temp_arr_type))
    new_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_{method}_init_s"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=s_acc,
            expr=zero,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 0),
        )
    )

    if method == "kahan":
        c_name, c_ref, c_acc = _alloc("_kahan_c")
        y_name, y_ref, y_acc = _alloc("_kahan_y")
        t_name, t_ref, t_acc = _alloc("_kahan_t")
        extra_temps.extend(
            [(c_name, temp_arr_type), (y_name, temp_arr_type), (t_name, temp_arr_type)]
        )
        new_stmts.extend(
            [
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_init_c"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=c_acc,
                    expr=zero,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_y"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=y_acc,
                    expr=_make_sub_expr(red.body, c_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_t"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=t_acc,
                    expr=_make_add(s_ref, y_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_c"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=c_acc,
                    expr=_make_sub_expr(_make_sub_expr(t_ref, s_ref), y_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_s"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=s_acc,
                    expr=t_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 3),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=s_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3),
                ),
            ]
        )
        derived_bound = None
        bound = "the error is at most (2*u + O(n * u**2)) * sum(|x|)"
        source = "from Higham (1993), The accuracy of floating point summation, (3.11)"
        asks = (*asks, "n * u is at most 1")
    elif method == "neumaier":
        c_name, c_ref, c_acc = _alloc("_neumaier_c")
        t_name, t_ref, t_acc = _alloc("_neumaier_t")
        x_name, x_ref, x_acc = _alloc("_neumaier_x")
        extra_temps.extend(
            [(c_name, temp_arr_type), (t_name, temp_arr_type), (x_name, temp_arr_type)]
        )
        cond = Comparison(_make_abs(s_ref), ">=", _make_abs(x_ref))
        comp_term = _make_where(
            cond,
            _make_add(_make_sub_expr(s_ref, t_ref), x_ref),
            _make_add(_make_sub_expr(x_ref, t_ref), s_ref),
        )
        new_stmts.extend(
            [
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_init_c"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=c_acc,
                    expr=zero,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_x"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=x_acc,
                    expr=red.body,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_t"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=t_acc,
                    expr=_make_add(s_ref, x_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_c"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=c_acc,
                    expr=_make_add(c_ref, comp_term),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_s"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=s_acc,
                    expr=t_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 3),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=_make_add(s_ref, c_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3),
                ),
            ]
        )
        # Neumaier's step has the error of TwoSum, by a comparison and FastTwoSum
        derived_bound = u + g * g
        bound = (
            f"the error is at most u * |sum(x)| + g**2 * sum(|x|), which is within "
            f"{derived_bound:.2e} * sum(|x|)"
        )
        source = (
            "from Ogita, Rump and Oishi (2005), Accurate sum and dot product, "
            "proposition 4.5"
        )
    else:  # klein (2nd-order Kahan-Babuska-Klein)
        cs_name, cs_ref, cs_acc = _alloc("_klein_cs")
        ccs_name, ccs_ref, ccs_acc = _alloc("_klein_ccs")
        x_name, x_ref, x_acc = _alloc("_klein_x")
        t_name, t_ref, t_acc = _alloc("_klein_t")
        c_name, c_ref, c_acc = _alloc("_klein_c")
        t2_name, t2_ref, t2_acc = _alloc("_klein_t2")
        cc_name, cc_ref, cc_acc = _alloc("_klein_cc")
        extra_temps.extend(
            [
                (cs_name, temp_arr_type),
                (ccs_name, temp_arr_type),
                (x_name, temp_arr_type),
                (t_name, temp_arr_type),
                (c_name, temp_arr_type),
                (t2_name, temp_arr_type),
                (cc_name, temp_arr_type),
            ]
        )
        cond1 = Comparison(_make_abs(s_ref), ">=", _make_abs(x_ref))
        c_expr = _make_where(
            cond1,
            _make_add(_make_sub_expr(s_ref, t_ref), x_ref),
            _make_add(_make_sub_expr(x_ref, t_ref), s_ref),
        )
        cond2 = Comparison(_make_abs(cs_ref), ">=", _make_abs(c_ref))
        cc_expr = _make_where(
            cond2,
            _make_add(_make_sub_expr(cs_ref, t2_ref), c_ref),
            _make_add(_make_sub_expr(c_ref, t2_ref), cs_ref),
        )
        new_stmts.extend(
            [
                Stmt(
                    id=_sid(f"{stmt.id}_klein_init_cs"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=cs_acc,
                    expr=zero,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_init_ccs"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=ccs_acc,
                    expr=zero,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_x"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=x_acc,
                    expr=red.body,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 0),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_t"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=t_acc,
                    expr=_make_add(s_ref, x_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_c"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=c_acc,
                    expr=c_expr,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_s"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=s_acc,
                    expr=t_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 3),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_t2"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=t2_acc,
                    expr=_make_add(cs_ref, c_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 4),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_cc"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=cc_acc,
                    expr=cc_expr,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 5),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_cs"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=cs_acc,
                    expr=t2_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 6),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_ccs"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=ccs_acc,
                    expr=_make_add(ccs_ref, cc_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 7),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=_make_add(_make_add(s_ref, cs_ref), ccs_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 4),
                ),
            ]
        )
        # Two exact passes leave s + cs + (the errors of the second pass), and those
        # add up to at most g**2 * S. Their plain sum is off by g**3 * S, and the two
        # additions of the output by (2u + u**2) |s + cs| and u g**2 S.
        derived_bound = (
            2.0 * u + u * u + g * g * (3.0 * u + u * u) + (1.0 + u) * g**3
        )
        bound = f"the error is at most {derived_bound:.2e} * sum(|x|)"
        source = "worked out by hand, and not the bound of Klein (2006)"

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(new_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_{method}_sum",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    naive_bound = _higham_gamma(n_terms, u)
    higham = {
        "method": method,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "n_est": n_terms,
        "bound_per": "sum(|x|)",
        "naive_error_bound": naive_bound,
        "derived_error_bound": derived_bound,
        "improvement_factor": naive_bound / derived_bound if derived_bound else None,
        "exact_over_reals": True,
        "target_stmt": stmt.id,
        "target_array": stmt.assignee.array,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"compensated_sum({method})",
        tier="accuracy_rescue",
        max_error_bound=derived_bound,
        higham_report=higham,
        statement=(
            f"compensated_sum({method}) replaces reduce_sum in {stmt.id} "
            f"({stmt.assignee.array}) with {method} compensation, the same sum over R"
        ),
        claims=(
            _rounding_bound(
                f"compensated_sum({method})",
                new_term,
                bound,
                source,
                (*asks, "nothing overflows", _AS_WRITTEN),
            ),
        ),
        provenance={"method": method, "target_stmt": stmt.id},
    )


def compensated_dot(
    kernel: Any,
    target: Any = None,
    *,
    n_est: int = 1024,
) -> DerivedResult:
    """Ogita-Rump-Oishi ``Dot2`` compensated dot product using ``TwoProd`` + ``TwoSum``.

    The error is at most ``u |x^T y| + gamma_n^2 (|x|^T |y|)`` for ``n`` terms (Ogita,
    Rump and Oishi 2005, proposition 5.5), as if the sum ran in twice the precision and
    was rounded once. The bound asks that nothing over- or underflows and that the
    compiler keeps each operation as written, and nothing checks that.
    ``max_error_bound`` is relative to ``|x|^T |y|``. It counts the terms of a sum of a
    fixed length, and ``n_est`` terms of another.
    """
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    factors: tuple[Any, Any] | None = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        red = _find_reduction_in_expr(stmt.expr, op="sum")
        if red is not None:
            pair = _split_dot_factors(red.body)
            if pair is not None:
                match_idx = idx
                factors = pair
                break

    if match_idx is None or factors is None:
        raise DerivationError(
            f"compensated_dot: no dot-product reduce_sum(a * b) matched "
            f"target={target!r}"
        )

    stmt = term.stmts[match_idx]
    red = stmt.expr
    a_expr, b_expr = factors
    out_typ = term.array_types[stmt.assignee.array]
    dtype = red.dtype if red.dtype is not None else out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    n_terms, asks = _terms_of(red, n_est)

    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    loop_inames = (*stmt.inames, *red.inames)
    loop_dom = red.domain
    base_ord = stmt.order or (match_idx,)

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    # State: p (running sum), s (running error compensation)
    # Loop temps: a, b, h, r (TwoProd), pnew, v, q (TwoSum)
    p_nm, p_ref, p_acc = _alloc("_dot2_p")
    s_nm, s_ref, s_acc = _alloc("_dot2_s")
    a_nm, a_ref, a_acc = _alloc("_dot2_a")
    b_nm, b_ref, b_acc = _alloc("_dot2_b")
    h_nm, h_ref, h_acc = _alloc("_dot2_h")
    r_nm, r_ref, r_acc = _alloc("_dot2_r")
    pn_nm, pn_ref, pn_acc = _alloc("_dot2_pnew")
    v_nm, v_ref, v_acc = _alloc("_dot2_v")
    q_nm, q_ref, q_acc = _alloc("_dot2_q")

    extra_temps = [
        (nm, temp_arr_type)
        for nm in (p_nm, s_nm, a_nm, b_nm, h_nm, r_nm, pn_nm, v_nm, q_nm)
    ]
    new_stmts = [
        Stmt(
            id=_sid(f"{stmt.id}_dot2_init_p"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=p_acc,
            expr=zero,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_init_s"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=s_acc,
            expr=zero,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 1),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_a"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=a_acc,
            expr=a_expr,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 0),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_b"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=b_acc,
            expr=b_expr,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 1),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_h"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=h_acc,
            expr=_make_mul(a_ref, b_ref),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 2),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_r"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=r_acc,
            expr=_make_call("fma", a_ref, b_ref, _make_neg(h_ref)),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 3),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_pnew"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=pn_acc,
            expr=_make_add(p_ref, h_ref),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 4),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_v"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=v_acc,
            expr=_make_sub_expr(pn_ref, p_ref),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 5),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_q"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=q_acc,
            expr=_make_add(
                _make_sub_expr(p_ref, _make_sub_expr(pn_ref, v_ref)),
                _make_sub_expr(h_ref, v_ref),
            ),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 6),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_s"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=s_acc,
            expr=_make_add(s_ref, _make_add(q_ref, r_ref)),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 7),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_p"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=p_acc,
            expr=pn_ref,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 8),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_out"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=stmt.assignee,
            expr=_make_add(p_ref, s_ref),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 3),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(new_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_dot2",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    gamma_n = _higham_gamma(n_terms, u)
    dot2_cond_coeff = gamma_n * gamma_n
    derived_bound = u + dot2_cond_coeff
    higham = {
        "algorithm": "Ogita-Rump-Oishi Dot2",
        "dtype": dtype_label,
        "unit_roundoff": u,
        "n_est": n_terms,
        "bound_per": "sum(|x * y|)",
        "naive_error_bound": gamma_n,
        "derived_error_bound": derived_bound,
        "condition_number_coeff_naive": gamma_n,
        "condition_number_coeff_dot2": dot2_cond_coeff,
        "effective_precision_bits": 106 if dtype_label == "fp64" else 48,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="compensated_dot",
        tier="accuracy_rescue",
        max_error_bound=derived_bound,
        higham_report=higham,
        statement=(
            f"compensated_dot applies Ogita-Rump-Oishi Dot2 to {stmt.id} "
            f"({stmt.assignee.array}), the same sum over R"
        ),
        claims=(
            _rounding_bound(
                "compensated_dot",
                new_term,
                f"the error is at most u * |sum(x*y)| + {dot2_cond_coeff:.2e} * "
                "sum(|x*y|)",
                "from Ogita, Rump and Oishi (2005), Accurate sum and dot product, "
                "proposition 5.5",
                (*asks, "nothing over- or underflows", _AS_WRITTEN),
            ),
        ),
        provenance={"algorithm": "Dot2", "target_stmt": stmt.id},
    )
