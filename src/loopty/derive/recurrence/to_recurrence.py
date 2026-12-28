"""Lowering closed-form indexed families into forward/backward recurrences."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from loopty.derive._core import (
    Derivation,
    DerivationRefusal,
    DerivationStep,
    SoundnessTier,
)

from .families import (
    RecurrenceFamily,
    _add,
    _assoc_legendre_step,
    _call_expr,
    _div,
    _fconst,
    _fvar,
    _mul,
    _sub,
)
from .matching import (
    _auto_detect_family,
    _build_derived_term,
    _call_name_and_args,
    _constrain_domain,
    _extend_domain_with_axis,
    _extract_axis_bound,
    _find_target_stmt_and_reduction,
    _flatten_product,
    _fresh_name,
    _make_fact,
    _match_family_call,
    _resolve_name,
    _target_dtype,
)
from .verify import _verify_family

if TYPE_CHECKING:
    from loopty.ir.term import Stmt


def _lanky_Subscript(aggregate: Any, index: Any) -> Any:
    from lanky.ir import Subscript

    return Subscript(aggregate, index)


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
    """Lower a closed-form indexed family evaluation into a recurrence."""
    from lanky.terms import Var

    from loopty.ir.expr import VAR_TYPES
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
        if family.name in ("SphericalBesselI", "LegendreQ") and chosen_dir == "down":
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
            if isinstance(ix, VAR_TYPES) and ix.name == axis_name:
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
        return _lanky_Subscript(
            Var(rec_buf_name), idx_t if len(idx_t) > 1 else idx_t[0]
        )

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
        r_cur_ref = _lanky_Subscript(Var(r_cur_name), 0)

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
            return _lanky_Subscript(Var(r_arr_name), ix if len(ix) > 1 else ix[0])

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
    elif family.name == "LegendreQ" and chosen_dir == "down":
        # Backward Miller ratio recurrence for Legendre Q_k(x), |x| > 1:
        #   r_k = k / ((2*k + 1) * x - (k + 1) * r_{k+1})
        #   Q_0(x) = 0.5 * log((x + 1) / (x - 1)),  Q_k(x) = Q_{k-1}(x) * r_k
        # Guard band L chosen from closest |x| to 1 in domain so
        # (|x| + sqrt(x^2 - 1))^{-2*L} <= 1e-16.
        guard_band = 64
        x_near: float | None = None
        if isinstance(domain, Mapping):
            if "x" in domain and isinstance(domain["x"], tuple | list):
                lo_d, hi_d = float(domain["x"][0]), float(domain["x"][1])
                if lo_d > 1.0:
                    x_near = lo_d
                elif hi_d < -1.0:
                    x_near = abs(hi_d)
            elif "x_min" in domain and float(domain["x_min"]) > 1.0:
                x_near = float(domain["x_min"])
        elif isinstance(domain, tuple) and len(domain) == 2:
            lo_d, hi_d = float(domain[0]), float(domain[1])
            if lo_d > 1.0:
                x_near = lo_d
            elif hi_d < -1.0:
                x_near = abs(hi_d)
        if x_near is not None and x_near > 1.0:
            eta = math.acosh(x_near)
            guard_band = max(16, int(math.ceil(-math.log(1e-16) / (2.0 * eta))) + 8)

        r_cur_name = _fresh_name("miller_r", taken)
        r_arr_name = _fresh_name("miller_ratios", taken)
        t_tail = _fresh_name("mt", taken)
        t_back = _fresh_name("mb", taken)

        s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        extra_temps.append((r_cur_name, s_type))
        extra_scoped.append(ScopedTemp(r_cur_name, s_type, outer_inames, "private"))
        r_cur_ref = _lanky_Subscript(Var(r_cur_name), 0)

        outer_extents_q: list[Any] = []
        for oname in outer_inames:
            o_ext, _ = _extract_axis_bound(outer_dom, oname)
            outer_extents_q.append(o_ext)
        r_arr_type = ArrType(
            axes=(*outer_extents_q, p_expr),
            dtype=dtype,
            ragged=(False,) * (len(outer_extents_q) + 1),
        )
        extra_temps.append((r_arr_name, r_arr_type))

        def _q_r_arr_idx(k_v: Any) -> tuple[Any, ...]:
            return (*(Var(o) for o in outer_inames), k_v)

        def _q_r_arr_ref(k_v: Any) -> Any:
            ix = _q_r_arr_idx(k_v)
            return _lanky_Subscript(Var(r_arr_name), ix if len(ix) > 1 else ix[0])

        # 1. Asymptotic ratio seed: r_{M+1} = sign(x) / (|x| + sqrt(x^2 - 1))
        ax_expr = _call_expr("fabs", x_expr)
        xi_expr = _add(
            ax_expr,
            _call_expr("sqrt", _sub(_mul(x_expr, x_expr), _fconst(1.0, dtype))),
        )
        seed_expr = _div(_div(x_expr, ax_expr), xi_expr)
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_miller_init",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(r_cur_name, (0,)),
                expr=seed_expr,
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0, 0),
            )
        )
        # 2. Warmup tail from k = p + guard_band - 1 down to p
        tail_dom = _extend_domain_with_axis(outer_dom, t_tail, 0, guard_band)
        k_tail = _sub(_add(p_expr, guard_band - 1), Var(t_tail))
        kf_tail = _fvar(k_tail, dtype)
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_miller_tail",
                inames=(*outer_inames, t_tail),
                domain=tail_dom,
                assignee=Access(r_cur_name, (0,)),
                expr=_div(
                    kf_tail,
                    _sub(
                        _mul(
                            _add(
                                _mul(_fconst(2.0, dtype), kf_tail),
                                _fconst(1.0, dtype),
                            ),
                            x_expr,
                        ),
                        _mul(_add(kf_tail, _fconst(1.0, dtype)), r_cur_ref),
                    ),
                ),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0, 1),
            )
        )
        # 3. Record ratios r[k] for k = p - 1 down to 1
        back_dom = _extend_domain_with_axis(outer_dom, t_back, 0, _sub(p_expr, 1))
        k_back = _sub(_sub(p_expr, 1), Var(t_back))
        kf_back = _fvar(k_back, dtype)
        if not back_dom.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_miller_back_step",
                    inames=(*outer_inames, t_back),
                    domain=back_dom,
                    assignee=Access(r_cur_name, (0,)),
                    expr=_div(
                        kf_back,
                        _sub(
                            _mul(
                                _add(
                                    _mul(_fconst(2.0, dtype), kf_back),
                                    _fconst(1.0, dtype),
                                ),
                                x_expr,
                            ),
                            _mul(_add(kf_back, _fconst(1.0, dtype)), r_cur_ref),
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
                    assignee=Access(r_arr_name, _q_r_arr_idx(k_back)),
                    expr=r_cur_ref,
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 1),
                )
            )
        # 4. Forward normalization from Q_0(x) = 0.5 * log((x + 1)/(x - 1))
        dom_k0 = _constrain_domain(loop_dom, Var(axis_name), "==", 0)
        dom_k1 = _constrain_domain(loop_dom, Var(axis_name), ">=", 1)
        if not dom_k0.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_miller_q0",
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
                    id=f"{stmt.id}_miller_qn",
                    inames=write_inames,
                    domain=dom_k1,
                    assignee=Access(rec_buf_name, _at_k(Var(axis_name))),
                    expr=_mul(
                        _ref_at(_sub(Var(axis_name), 1)),
                        _q_r_arr_ref(Var(axis_name)),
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
            cphi_ref = _lanky_Subscript(Var(cphi_name), 0)
            twoc_ref = _lanky_Subscript(Var(twoc_name), 0)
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
                sphi_ref = _lanky_Subscript(Var(sphi_name), 0)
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
            s_ref = _lanky_Subscript(Var(s_name), 0)
            pmm_ref = _lanky_Subscript(Var(pmm_name), 0)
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
        acc_ref = _lanky_Subscript(Var(acc_name), 0)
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
    from loopty.derive.accuracy import _resolve_lanky_known_refs

    rec_ref_names: tuple[str, ...] = (
        (
            "downward_recurrence_rounding_all",
            "downward_recurrence_start",
            "downward_recurrence_divisor",
            "downward_recurrence_rounding",
            "quotient_perturbation_bound",
        )
        if chosen_dir == "down"
        else ()
    )
    rec_refs, rec_fact_ids = (
        _resolve_lanky_known_refs(*rec_ref_names) if rec_ref_names else ((), {})
    )
    rec_prov: dict[str, Any] = {
        **prov,
        "target": target_name,
        "axis": axis_name,
        "recurrence_buffer": rec_buf_name,
        "stability_guard": guard_note,
    }
    if rec_refs:
        rec_prov["lanky_known_refs"] = rec_refs
        if rec_fact_ids:
            rec_prov["lanky_known_fact_ids"] = rec_fact_ids
    fact = _make_fact(
        fact_id=(
            f"derive:to_recurrence:{term.name}:{target_name}:{axis_name}:{family.name}"
        ),
        kind="derive-recurrence",
        statement=(
            f"the recurrence of {family.name} gives {target_name} along {axis_name}, "
            f"direction {chosen_dir!r}: {prov['cas_summary']}"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance=rec_prov,
        where=stmt.where,
        owner=new_term.name,
    )
    step_meta: dict[str, Any] = {
        "family": family.name,
        "direction": chosen_dir,
        "recurrence_buffer": rec_buf_name,
        "recurrence_axis": axis_name,
        "stability_guard": guard_note,
    }
    if rec_refs:
        step_meta["lanky_known_refs"] = rec_refs
        if rec_fact_ids:
            step_meta["lanky_known_fact_ids"] = rec_fact_ids
    step = DerivationStep(
        name="to_recurrence",
        tier=tier,
        target=target_name,
        axis=axis_name,
        proof_mode="cas" if decided_by == "sympy" else "algebraic",
        status=status_str,
        summary=(
            f"lowered {family.name} for {target_name} along {axis_name} "
            f"(direction={chosen_dir!r}, buffer={rec_buf_name!r})"
        ),
        facts=(fact,),
        metadata=step_meta,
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
