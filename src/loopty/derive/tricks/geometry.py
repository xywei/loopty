"""Computational geometry & linear algebra: Kahan angle/Heron and stable Givens."""

from __future__ import annotations

from typing import Any

from loopty.derive.accuracy import (
    DerivationError,
    DerivedResult,
    _all_term_names,
    _dtype_info,
    _fresh_name,
    _make_abs,
    _make_add,
    _make_call,
    _make_mul,
    _make_sub,
    _make_sub_expr,
    _make_where,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _typed_const,
    _verify_and_wrap,
)

# ---------------------------------------------------------------------------
# 3. Geometry, Graphics, Robotics & Finance Gems
# ---------------------------------------------------------------------------


def kahan_vector_angle(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite ``arccos(dot(u, v) / (||u|| ||v||))`` into Kahan's stable angle formula.

    Computes ``2 * atan2(|| ||v|| u - ||u|| v ||_2, || ||v|| u + ||u|| v ||_2)``,
    accurate to machine epsilon even at ``theta = 1e-8`` rad or ``pi - 1e-8`` rad
    where ``arccos`` loses half of all significant digits.
    """
    from lanky.terms import Var

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"kahan_vector_angle: no output statement matched target={target!r}"
        )

    out_arr = out_stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    two = _typed_const(2.0, dtype)

    # Locate the two input vector arrays (u, v)
    vec_params = [
        (nm, typ) for nm, typ in term.params if nm != out_arr and hasattr(typ, "axes")
    ]
    if len(vec_params) < 2:
        raise DerivationError(
            "kahan_vector_angle: expected two input vector arrays u, v"
        )
    u_nm, u_typ = vec_params[0]
    v_nm, _ = vec_params[1]

    # Support 1D single pair (u[d], v[d]) and 2D batched pairs (u[m, d], v[m, d])
    import islpy as isl

    ndim = len(u_typ.axes)
    if ndim not in (1, 2):
        raise DerivationError(
            f"kahan_vector_angle supports 1D or 2D vector arrays, got {ndim}D"
        )

    d_axis = u_typ.axes[-1]
    d1_iname = _fresh_name(used, "d_k1")
    used.add(d1_iname)
    d2_iname = _fresh_name(used, "d_k2")
    used.add(d2_iname)
    d1_var, d2_var = Var(d1_iname), Var(d2_iname)

    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, out_stmt, dtype)
    d_sym = d_axis.name if hasattr(d_axis, "name") else str(d_axis)
    outer_inames = out_stmt.inames
    if outer_inames:
        m_axis = u_typ.axes[0]
        m_sym = m_axis.name if hasattr(m_axis, "name") else str(m_axis)
        p_names = []
        if hasattr(m_axis, "name"):
            p_names.append(m_sym)
        if hasattr(d_axis, "name"):
            p_names.append(d_sym)
        p_hdr = f"[{', '.join(p_names)}] -> " if p_names else ""
        o_name = outer_inames[0]
        loop1_dom = isl.Set(
            f"{p_hdr}{{ [{o_name}, {d1_iname}] : {m_sym} >= 0 and {d_sym} >= 0 "
            f"and 0 <= {o_name} < {m_sym} and 0 <= {d1_iname} < {d_sym} }}"
        )
        loop2_dom = isl.Set(
            f"{p_hdr}{{ [{o_name}, {d2_iname}] : {m_sym} >= 0 and {d_sym} >= 0 "
            f"and 0 <= {o_name} < {m_sym} and 0 <= {d2_iname} < {d_sym} }}"
        )
        u1_ref = _make_sub(u_nm, (Var(o_name), d1_var))
        v1_ref = _make_sub(v_nm, (Var(o_name), d1_var))
        u2_ref = _make_sub(u_nm, (Var(o_name), d2_var))
        v2_ref = _make_sub(v_nm, (Var(o_name), d2_var))
    else:
        p_hdr = f"[{d_sym}] -> " if hasattr(d_axis, "name") else ""
        loop1_dom = isl.Set(
            f"{p_hdr}{{ [{d1_iname}] : {d_sym} >= 0 and 0 <= {d1_iname} < {d_sym} }}"
        )
        loop2_dom = isl.Set(
            f"{p_hdr}{{ [{d2_iname}] : {d_sym} >= 0 and 0 <= {d2_iname} < {d_sym} }}"
        )
        u1_ref, v1_ref = _make_sub(u_nm, d1_var), _make_sub(v_nm, d1_var)
        u2_ref, v2_ref = _make_sub(u_nm, d2_var), _make_sub(v_nm, d2_var)

    loop1_inames = (*outer_inames, d1_iname)
    loop2_inames = (*outer_inames, d2_iname)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, nu2_ref, nu2_acc = _alloc("_ka_nu2")
    _, nv2_ref, nv2_acc = _alloc("_ka_nv2")
    _, nu_ref, nu_acc = _alloc("_ka_nu")
    _, nv_ref, nv_acc = _alloc("_ka_nv")
    _, dm2_ref, dm2_acc = _alloc("_ka_dm2")
    _, dp2_ref, dp2_acc = _alloc("_ka_dp2")
    _, diff_ref, diff_acc = _alloc("_ka_diff")
    _, plus_ref, plus_acc = _alloc("_ka_plus")

    stmts = [
        Stmt(
            _sid("ka_init_nu2"),
            outer_inames,
            out_stmt.domain,
            nu2_acc,
            zero,
            "assign",
            None,
            out_stmt.where,
            (0,),
        ),
        Stmt(
            _sid("ka_init_nv2"),
            outer_inames,
            out_stmt.domain,
            nv2_acc,
            zero,
            "assign",
            None,
            out_stmt.where,
            (1,),
        ),
        Stmt(
            _sid("ka_acc_nu2"),
            loop1_inames,
            loop1_dom,
            nu2_acc,
            _make_add(nu2_ref, _make_mul(u1_ref, u1_ref)),
            "assign",
            None,
            out_stmt.where,
            (2, 0),
        ),
        Stmt(
            _sid("ka_acc_nv2"),
            loop1_inames,
            loop1_dom,
            nv2_acc,
            _make_add(nv2_ref, _make_mul(v1_ref, v1_ref)),
            "assign",
            None,
            out_stmt.where,
            (2, 1),
        ),
        Stmt(
            _sid("ka_nu"),
            outer_inames,
            out_stmt.domain,
            nu_acc,
            _make_call("sqrt", nu2_ref),
            "assign",
            None,
            out_stmt.where,
            (3,),
        ),
        Stmt(
            _sid("ka_nv"),
            outer_inames,
            out_stmt.domain,
            nv_acc,
            _make_call("sqrt", nv2_ref),
            "assign",
            None,
            out_stmt.where,
            (4,),
        ),
        Stmt(
            _sid("ka_init_dm2"),
            outer_inames,
            out_stmt.domain,
            dm2_acc,
            zero,
            "assign",
            None,
            out_stmt.where,
            (5,),
        ),
        Stmt(
            _sid("ka_init_dp2"),
            outer_inames,
            out_stmt.domain,
            dp2_acc,
            zero,
            "assign",
            None,
            out_stmt.where,
            (6,),
        ),
        Stmt(
            _sid("ka_diff"),
            loop2_inames,
            loop2_dom,
            diff_acc,
            _make_sub_expr(_make_mul(nv_ref, u2_ref), _make_mul(nu_ref, v2_ref)),
            "assign",
            None,
            out_stmt.where,
            (7, 0),
        ),
        Stmt(
            _sid("ka_plus"),
            loop2_inames,
            loop2_dom,
            plus_acc,
            _make_add(_make_mul(nv_ref, u2_ref), _make_mul(nu_ref, v2_ref)),
            "assign",
            None,
            out_stmt.where,
            (7, 1),
        ),
        Stmt(
            _sid("ka_acc_dm2"),
            loop2_inames,
            loop2_dom,
            dm2_acc,
            _make_add(dm2_ref, _make_mul(diff_ref, diff_ref)),
            "assign",
            None,
            out_stmt.where,
            (7, 2),
        ),
        Stmt(
            _sid("ka_acc_dp2"),
            loop2_inames,
            loop2_dom,
            dp2_acc,
            _make_add(dp2_ref, _make_mul(plus_ref, plus_ref)),
            "assign",
            None,
            out_stmt.where,
            (7, 3),
        ),
        Stmt(
            _sid("ka_out"),
            outer_inames,
            out_stmt.domain,
            out_stmt.assignee,
            _make_mul(
                two,
                _make_call(
                    "atan2", _make_call("sqrt", dm2_ref), _make_call("sqrt", dp2_ref)
                ),
            ),
            "assign",
            None,
            out_stmt.where,
            (8,),
        ),
    ]

    from loopty.ir.term import Binder

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_kahan_angle",
        stmts=stmts,
        extra_temporaries=extra_temps,
        extra_binders=(
            Binder(name=d1_iname, binder=d1_iname, where=out_stmt.where),
            Binder(name=d2_iname, binder=d2_iname, where=out_stmt.where),
        ),
    )
    higham = {
        "algorithm": "Kahan stable angle between vectors",
        "naive_error_at_1e_8": "~1e-8 (total precision loss in arccos(1 - theta^2/2))",
        "kahan_error_at_1e_8": f"~{4 * u:.2e} (full machine precision)",
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="kahan_vector_angle",
        tier="accuracy_rescue",
        max_error_bound=4.0 * u,
        higham_report=higham,
        statement=(
            "kahan_vector_angle replaced arccos(dot/(||u||||v||)) with "
            "2*atan2(|| ||v||u - ||u||v ||, || ||v||u + ||u||v ||)"
        ),
    )


def kahan_heron_area(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite Heron triangle area into Kahan's sorted-side cancellation-free formula.

    Branchlessly sorts side lengths ``a, b, c`` into ``x >= y >= z`` and evaluates:
    ``0.25 * sqrt(max(0, (x+(y+z)) * (z-(x-y)) * (z+(x-y)) * (x+(y-z))))``
    with strict parenthesization materialized via temporaries.
    """
    from lanky.terms import Var

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"kahan_heron_area: no output statement matched target={target!r}"
        )

    out_arr = out_stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    quarter = _typed_const(0.25, dtype)

    side_params = [
        nm for nm, typ in term.params if nm != out_arr and hasattr(typ, "axes")
    ]
    if len(side_params) < 3:
        raise DerivationError(
            "kahan_heron_area: expected 3 side-length arrays (a, b, c), "
            f"found {side_params}"
        )
    a_nm, b_nm, c_nm = side_params[:3]
    idx_sub: Any = (
        tuple(Var(v) for v in out_stmt.inames)
        if len(out_stmt.inames) > 1
        else (Var(out_stmt.inames[0]) if out_stmt.inames else 0)
    )
    a_ref, b_ref, c_ref = (
        _make_sub(a_nm, idx_sub),
        _make_sub(b_nm, idx_sub),
        _make_sub(c_nm, idx_sub),
    )

    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, out_stmt, dtype)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, hi1_ref, hi1_acc = _alloc("_kh_hi1")
    _, lo1_ref, lo1_acc = _alloc("_kh_lo1")
    _, mid0_ref, mid0_acc = _alloc("_kh_mid0")
    _, x_ref, x_acc = _alloc("_kh_x")
    _, y_ref, y_acc = _alloc("_kh_y")
    _, z_ref, z_acc = _alloc("_kh_z")
    _, xmy_ref, xmy_acc = _alloc("_kh_xmy")
    _, ypz_ref, ypz_acc = _alloc("_kh_ypz")
    _, ymz_ref, ymz_acc = _alloc("_kh_ymz")
    _, f1_ref, f1_acc = _alloc("_kh_f1")
    _, f2_ref, f2_acc = _alloc("_kh_f2")
    _, f3_ref, f3_acc = _alloc("_kh_f3")
    _, f4_ref, f4_acc = _alloc("_kh_f4")

    stmts = [
        # Branchless 3-element sorting network: x >= y >= z
        Stmt(
            _sid("kh_hi1"),
            out_stmt.inames,
            out_stmt.domain,
            hi1_acc,
            _make_call("fmax", a_ref, b_ref),
            "assign",
            None,
            out_stmt.where,
            (0,),
        ),
        Stmt(
            _sid("kh_lo1"),
            out_stmt.inames,
            out_stmt.domain,
            lo1_acc,
            _make_call("fmin", a_ref, b_ref),
            "assign",
            None,
            out_stmt.where,
            (1,),
        ),
        Stmt(
            _sid("kh_x"),
            out_stmt.inames,
            out_stmt.domain,
            x_acc,
            _make_call("fmax", hi1_ref, c_ref),
            "assign",
            None,
            out_stmt.where,
            (2,),
        ),
        Stmt(
            _sid("kh_mid0"),
            out_stmt.inames,
            out_stmt.domain,
            mid0_acc,
            _make_call("fmin", hi1_ref, c_ref),
            "assign",
            None,
            out_stmt.where,
            (3,),
        ),
        Stmt(
            _sid("kh_y"),
            out_stmt.inames,
            out_stmt.domain,
            y_acc,
            _make_call("fmax", mid0_ref, lo1_ref),
            "assign",
            None,
            out_stmt.where,
            (4,),
        ),
        Stmt(
            _sid("kh_z"),
            out_stmt.inames,
            out_stmt.domain,
            z_acc,
            _make_call("fmin", mid0_ref, lo1_ref),
            "assign",
            None,
            out_stmt.where,
            (5,),
        ),
        # Strict Kahan parenthesization
        Stmt(
            _sid("kh_xmy"),
            out_stmt.inames,
            out_stmt.domain,
            xmy_acc,
            _make_sub_expr(x_ref, y_ref),
            "assign",
            None,
            out_stmt.where,
            (6,),
        ),
        Stmt(
            _sid("kh_ypz"),
            out_stmt.inames,
            out_stmt.domain,
            ypz_acc,
            _make_add(y_ref, z_ref),
            "assign",
            None,
            out_stmt.where,
            (7,),
        ),
        Stmt(
            _sid("kh_ymz"),
            out_stmt.inames,
            out_stmt.domain,
            ymz_acc,
            _make_sub_expr(y_ref, z_ref),
            "assign",
            None,
            out_stmt.where,
            (8,),
        ),
        Stmt(
            _sid("kh_f1"),
            out_stmt.inames,
            out_stmt.domain,
            f1_acc,
            _make_add(x_ref, ypz_ref),
            "assign",
            None,
            out_stmt.where,
            (9,),
        ),
        Stmt(
            _sid("kh_f2"),
            out_stmt.inames,
            out_stmt.domain,
            f2_acc,
            _make_sub_expr(z_ref, xmy_ref),
            "assign",
            None,
            out_stmt.where,
            (10,),
        ),
        Stmt(
            _sid("kh_f3"),
            out_stmt.inames,
            out_stmt.domain,
            f3_acc,
            _make_add(z_ref, xmy_ref),
            "assign",
            None,
            out_stmt.where,
            (11,),
        ),
        Stmt(
            _sid("kh_f4"),
            out_stmt.inames,
            out_stmt.domain,
            f4_acc,
            _make_add(x_ref, ymz_ref),
            "assign",
            None,
            out_stmt.where,
            (12,),
        ),
        Stmt(
            _sid("kh_out"),
            out_stmt.inames,
            out_stmt.domain,
            out_stmt.assignee,
            _make_mul(
                quarter,
                _make_call(
                    "sqrt",
                    _make_call(
                        "fmax",
                        zero,
                        _make_mul(_make_mul(f1_ref, f2_ref), _make_mul(f3_ref, f4_ref)),
                    ),
                ),
            ),
            "assign",
            None,
            out_stmt.where,
            (13,),
        ),
    ]

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_kahan_heron",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Kahan sorted-side Heron triangle area (2000)",
        "max_ulp_bound": 11.0,
        "needle_triangle_safe": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="kahan_heron_area",
        tier="accuracy_rescue",
        max_error_bound=11.0 * u,
        higham_report=higham,
        statement=(
            "kahan_heron_area replaced naive Heron with branchless side-sorting "
            "and strict Kahan parenthesization (<= 11 ulp on needle triangles)"
        ),
    )


def stable_givens(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite naive Givens rotation into overflow/underflow-safe ``(c, s, r)``.

    Uses scaled ratios ``|tau| <= 1`` so intermediate squares never overflow
    at ``1e200`` or underflow at ``1e-200`` while guaranteeing
    ``c*a + s*b = r``, ``-s*a + c*b = 0``, and ``c^2 + s^2 = 1``.
    """
    from lanky.terms import Comparison, LogicalAnd, Quotient, Var

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    used = _all_term_names(term)

    # Identify written output arrays (c, s, r) and input arrays (a, b)
    written = list(dict.fromkeys(stmt.assignee.array for stmt in term.stmts))
    if len(written) < 3:
        raise DerivationError(
            f"stable_givens: expected 3 output arrays (c, s, r), found {written}"
        )
    c_arr, s_arr, r_arr = written[:3]
    ref_stmt = term.stmts[0]
    inputs = [
        nm for nm, typ in term.params if nm not in written and hasattr(typ, "axes")
    ]
    if len(inputs) < 2:
        raise DerivationError(
            f"stable_givens: expected 2 input arrays (a, b), found {inputs}"
        )
    a_nm, b_nm = inputs[:2]

    dtype = term.array_types[c_arr].dtype
    u, dtype_label, zero = _dtype_info(dtype)
    one = _typed_const(1.0, dtype)

    idx_sub: Any = (
        tuple(Var(v) for v in ref_stmt.inames)
        if len(ref_stmt.inames) > 1
        else (Var(ref_stmt.inames[0]) if ref_stmt.inames else 0)
    )
    out_indices = tuple(Var(v) for v in ref_stmt.inames) if ref_stmt.inames else (0,)
    a_ref, b_ref = _make_sub(a_nm, idx_sub), _make_sub(b_nm, idx_sub)

    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, ref_stmt, dtype)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, tau_ref, tau_acc = _alloc("_giv_tau")
    _, u_ref, u_acc = _alloc("_giv_u")

    both_zero = LogicalAnd(
        (Comparison(a_ref, "==", zero), Comparison(b_ref, "==", zero))
    )
    b_gt_a = Comparison(_make_abs(b_ref), ">", _make_abs(a_ref))

    tau_expr = _make_where(
        both_zero,
        zero,
        _make_where(b_gt_a, Quotient(a_ref, b_ref), Quotient(b_ref, a_ref)),
    )
    u_expr = _make_where(
        both_zero,
        one,
        _make_call(
            "copysign",
            _make_call("sqrt", _make_add(one, _make_mul(tau_ref, tau_ref))),
            _make_where(b_gt_a, b_ref, a_ref),
        ),
    )
    c_expr = _make_where(
        both_zero,
        one,
        _make_where(b_gt_a, Quotient(tau_ref, u_ref), Quotient(one, u_ref)),
    )
    s_expr = _make_where(
        both_zero,
        zero,
        _make_where(b_gt_a, Quotient(one, u_ref), Quotient(tau_ref, u_ref)),
    )
    r_expr = _make_where(
        both_zero,
        zero,
        _make_where(b_gt_a, _make_mul(b_ref, u_ref), _make_mul(a_ref, u_ref)),
    )

    stmts = [
        Stmt(
            _sid("giv_tau"),
            ref_stmt.inames,
            ref_stmt.domain,
            tau_acc,
            tau_expr,
            "assign",
            None,
            ref_stmt.where,
            (0,),
        ),
        Stmt(
            _sid("giv_u"),
            ref_stmt.inames,
            ref_stmt.domain,
            u_acc,
            u_expr,
            "assign",
            None,
            ref_stmt.where,
            (1,),
        ),
        Stmt(
            _sid("giv_c"),
            ref_stmt.inames,
            ref_stmt.domain,
            Access(c_arr, out_indices),
            c_expr,
            "assign",
            None,
            ref_stmt.where,
            (2,),
        ),
        Stmt(
            _sid("giv_s"),
            ref_stmt.inames,
            ref_stmt.domain,
            Access(s_arr, out_indices),
            s_expr,
            "assign",
            None,
            ref_stmt.where,
            (3,),
        ),
        Stmt(
            _sid("giv_r"),
            ref_stmt.inames,
            ref_stmt.domain,
            Access(r_arr, out_indices),
            r_expr,
            "assign",
            None,
            ref_stmt.where,
            (4,),
        ),
    ]

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_stable_givens",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Overflow/underflow-safe Givens rotation (LAPACK dlartg style)",
        "safe_dynamic_range": "[1e-300, 1e+300] in fp64",
        "max_ratio_squared": 1.0,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="stable_givens",
        tier="accuracy_rescue",
        max_error_bound=4.0 * u,
        higham_report=higham,
        statement=(
            "stable_givens replaced direct a^2+b^2 Givens rotation with scaled "
            "|tau| <= 1 formulation safe across [1e-300, 1e300]"
        ),
        lanky_known_refs=(
            "orthogonal_preserves_condition",
            "orthogonal_preserves_norm",
        ),
    )
