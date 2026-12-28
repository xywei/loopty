"""Polynomial and orthogonal-basis evaluation schemes.

Provides Horner, Estrin, Paterson-Stockmeyer, and Clenshaw derivation transforms.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

from loopty.derive._core import (
    Derivation,
    DerivationRefusal,
    DerivationStep,
    SoundnessTier,
)

from .families import (
    ChebyshevT,
    RecurrenceFamily,
    _add,
    _call_expr,
    _fconst,
    _mul,
    _sub,
)
from .matching import (
    _build_derived_term,
    _constrain_domain,
    _extend_domain_with_axis,
    _extract_axis_bound,
    _extract_basis_product,
    _extract_fourier_terms,
    _extract_polynomial_terms,
    _find_target_stmt_and_reduction,
    _fresh_name,
    _make_fact,
    _resolve_name,
    _substitute_var,
    _target_dtype,
)
from .verify import _verify_polynomial_scheme

if TYPE_CHECKING:
    from loopty.ir.term import Stmt


def _lanky_Subscript(aggregate: Any, index: Any) -> Any:
    from lanky.ir import Subscript

    return Subscript(aggregate, index)


def _lanky_FloorDiv(numerator: Any, denominator: Any) -> Any:
    from lanky.ir import FloorDiv

    return FloorDiv(numerator, denominator)


# ---------------------------------------------------------------------------
# 1. Derivation.horner(target, axis, *, verify="cas")
# ---------------------------------------------------------------------------


def apply_horner(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    verify: Literal["cas", "lean"] = "cas",
) -> Derivation:
    """Lower ``sum_{d=0}^{p-1} c_d * x**d`` into Horner's rule."""
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=True
    )
    assert red is not None

    coeff_expr, x_expr = _extract_polynomial_terms(red.body, axis_name)
    p_expr, _p_const = _extract_axis_bound(red.domain, axis_name)

    status_str, decided_by, prov = _verify_polynomial_scheme("horner", verify)

    dtype = _target_dtype(term, target_name)
    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(stmt.inames)
        | {axis_name}
    )
    acc_name = _fresh_name(f"{target_name}_horner", taken)
    t_name = _fresh_name("t", taken)

    outer_inames = stmt.inames
    outer_dom = stmt.domain
    loop_dom = _extend_domain_with_axis(outer_dom, t_name, 0, p_expr)
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    # d = p - 1 - t
    rev_idx = _sub(_sub(p_expr, 1), Var(t_name))
    coeff_rev = _substitute_var(coeff_expr, axis_name, rev_idx)

    acc_ref = _lanky_Subscript(Var(acc_name), 0)
    acc_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
    acc_scoped = ScopedTemp(
        name=acc_name, typ=acc_type, scope=outer_inames, memory="private"
    )

    s_init = Stmt(
        id=f"{stmt.id}_horner_init",
        inames=outer_inames,
        domain=outer_dom,
        assignee=Access(acc_name, (0,)),
        expr=_fconst(0.0, dtype),
        kind="assign",
        guard=None,
        where=stmt.where,
        order=(*base_ord, 0),
    )
    s_step = Stmt(
        id=f"{stmt.id}_horner_step",
        inames=(*outer_inames, t_name),
        domain=loop_dom,
        assignee=Access(acc_name, (0,)),
        expr=_add(_mul(acc_ref, x_expr), coeff_rev),
        kind="assign",
        guard=None,
        where=stmt.where,
        order=(*base_ord, 1),
    )
    s_out = Stmt(
        id=f"{stmt.id}_horner_out",
        inames=outer_inames,
        domain=outer_dom,
        assignee=stmt.assignee,
        expr=acc_ref,
        kind="assign",
        guard=stmt.guard,
        where=stmt.where,
        order=(*base_ord, 2),
    )

    new_term = _build_derived_term(
        term,
        suffix="horner",
        replace_idx=stmt_idx,
        new_stmts_for_target=(s_init, s_step, s_out),
        extra_temps=((acc_name, acc_type),),
        extra_scoped=(acc_scoped,),
    )
    from loopty.derive.accuracy import _resolve_lanky_known_refs

    horner_refs, horner_fact_ids = _resolve_lanky_known_refs("horner_rounding_bound")
    horner_prov: dict[str, Any] = {
        **prov,
        "target": target_name,
        "axis": axis_name,
        "lanky_known_refs": horner_refs,
    }
    if horner_fact_ids:
        horner_prov["lanky_known_fact_ids"] = horner_fact_ids
    fact = _make_fact(
        fact_id=f"derive:horner:{term.name}:{target_name}:{axis_name}",
        kind="derive-horner",
        statement=(
            f"Horner's rule gives the sum_d c_d x^d of {target_name} along "
            f"{axis_name}: {prov['cas_summary']}"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance=horner_prov,
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="horner",
        tier=SoundnessTier.EXACT,
        target=target_name,
        axis=axis_name,
        proof_mode="cas" if decided_by == "sympy" else "algebraic",
        status=status_str,
        summary=(
            f"lowered polynomial sum {target_name} along {axis_name} via Horner's rule"
        ),
        facts=(fact,),
        metadata={
            "accumulator": acc_name,
            "loop": t_name,
            "lanky_known_refs": horner_refs,
            **(
                {"lanky_known_fact_ids": horner_fact_ids}
                if horner_fact_ids
                else {}
            ),
        },
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"horner({target_name}, {axis_name})",
        extra_metadata={"horner_loop": t_name, "lanky_known_refs": horner_refs},
    )


# ---------------------------------------------------------------------------
# 2. Derivation.estrin(target, axis, *, verify="cas")
# ---------------------------------------------------------------------------


def apply_estrin(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    verify: Literal["cas", "lean"] = "cas",
) -> Derivation:
    """Lower ``sum_{d=0}^{p-1} c_d * x**d`` into Estrin's binary-tree ILP scheme."""
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=True
    )
    assert red is not None

    coeff_expr, x_expr = _extract_polynomial_terms(red.body, axis_name)
    p_expr, p_const = _extract_axis_bound(red.domain, axis_name)

    status_str, decided_by, prov = _verify_polynomial_scheme("estrin", verify)

    dtype = _target_dtype(term, target_name)
    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(stmt.inames)
        | {axis_name}
    )
    outer_inames = stmt.inames
    outer_dom = stmt.domain
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    extra_temps: list[tuple[str, Any]] = []
    extra_scoped: list[Any] = []
    new_stmts: list[Stmt] = []

    if p_const is not None:
        # Static constant degree: full binary Estrin tree in private scalar temps!
        if p_const == 0:
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_estrin_zero",
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=stmt.assignee,
                    expr=_fconst(0.0, dtype),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 0),
                )
            )
        else:
            step_seq = 0
            # Current level nodes and current power x^(2^level)
            level_exprs = [
                _substitute_var(coeff_expr, axis_name, d) for d in range(p_const)
            ]
            x_pow_expr: Any = x_expr
            lvl = 0
            while len(level_exprs) > 1:
                next_exprs: list[Any] = []
                # Materialize x^(2^lvl) once per level (for lvl >= 1)
                if lvl >= 1:
                    xp_name = _fresh_name(f"{target_name}_xp{1 << lvl}", taken)
                    xp_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
                    extra_temps.append((xp_name, xp_type))
                    extra_scoped.append(
                        ScopedTemp(xp_name, xp_type, outer_inames, "private")
                    )
                    new_stmts.append(
                        Stmt(
                            id=f"{stmt.id}_estrin_xp{lvl}",
                            inames=outer_inames,
                            domain=outer_dom,
                            assignee=Access(xp_name, (0,)),
                            expr=_mul(x_pow_expr, x_pow_expr),
                            kind="assign",
                            guard=None,
                            where=stmt.where,
                            order=(*base_ord, step_seq),
                        )
                    )
                    step_seq += 1
                    x_pow_expr = _lanky_Subscript(Var(xp_name), 0)

                n_pairs = len(level_exprs) // 2
                for j in range(n_pairs):
                    node_name = _fresh_name(f"{target_name}_e{lvl}_{j}", taken)
                    n_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
                    extra_temps.append((node_name, n_type))
                    extra_scoped.append(
                        ScopedTemp(node_name, n_type, outer_inames, "private")
                    )
                    new_stmts.append(
                        Stmt(
                            id=f"{stmt.id}_estrin_l{lvl}_{j}",
                            inames=outer_inames,
                            domain=outer_dom,
                            assignee=Access(node_name, (0,)),
                            expr=_add(
                                level_exprs[2 * j],
                                _mul(x_pow_expr, level_exprs[2 * j + 1]),
                            ),
                            kind="assign",
                            guard=None,
                            where=stmt.where,
                            order=(*base_ord, step_seq),
                        )
                    )
                    step_seq += 1
                    next_exprs.append(_lanky_Subscript(Var(node_name), 0))
                if len(level_exprs) % 2 == 1:
                    next_exprs.append(level_exprs[-1])
                level_exprs = next_exprs
                lvl += 1

            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_estrin_out",
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=stmt.assignee,
                    expr=level_exprs[0],
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, step_seq),
                )
            )
    else:
        # Symbolic degree: radix-4 Estrin blocks (2 independent leaf FMAs + x^2
        # combine) chained via Horner in x^4 for 4x ILP over any symbolic p >= 0!
        acc_name = _fresh_name(f"{target_name}_estrin", taken)
        x2_name = _fresh_name(f"{target_name}_x2", taken)
        x4_name = _fresh_name(f"{target_name}_x4", taken)
        rem_iname = _fresh_name("r", taken)
        blk_iname = _fresh_name("b", taken)

        s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        for nm in (acc_name, x2_name, x4_name):
            extra_temps.append((nm, s_type))
            extra_scoped.append(ScopedTemp(nm, s_type, outer_inames, "private"))

        acc_ref = _lanky_Subscript(Var(acc_name), 0)
        x2_ref = _lanky_Subscript(Var(x2_name), 0)
        x4_ref = _lanky_Subscript(Var(x4_name), 0)

        n_full_expr = _lanky_FloorDiv(p_expr, 4)
        rem_cnt_expr = _sub(p_expr, _mul(4, n_full_expr))
        rem_dom = _extend_domain_with_axis(outer_dom, rem_iname, 0, rem_cnt_expr)
        blk_dom = _extend_domain_with_axis(outer_dom, blk_iname, 0, n_full_expr)

        # Remainder Horner on top rem = p - 4*(p//4) terms
        rem_idx = _sub(_sub(p_expr, 1), Var(rem_iname))
        c_rem = _substitute_var(coeff_expr, axis_name, rem_idx)

        # Block b runs 0 .. n_full - 1 with base = 4 * (n_full - 1 - b)
        base_idx = _mul(4, _sub(_sub(n_full_expr, 1), Var(blk_iname)))
        c0 = _substitute_var(coeff_expr, axis_name, base_idx)
        c1 = _substitute_var(coeff_expr, axis_name, _add(base_idx, 1))
        c2 = _substitute_var(coeff_expr, axis_name, _add(base_idx, 2))
        c3 = _substitute_var(coeff_expr, axis_name, _add(base_idx, 3))
        lo = _add(c0, _mul(x_expr, c1))
        hi = _add(c2, _mul(x_expr, c3))
        blk_val = _add(lo, _mul(x2_ref, hi))

        new_stmts = [
            Stmt(
                id=f"{stmt.id}_estrin_x2",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(x2_name, (0,)),
                expr=_mul(x_expr, x_expr),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_x4",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(x4_name, (0,)),
                expr=_mul(x2_ref, x2_ref),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 1),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_init",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(acc_name, (0,)),
                expr=_fconst(0.0, dtype),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 2),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_rem",
                inames=(*outer_inames, rem_iname),
                domain=rem_dom,
                assignee=Access(acc_name, (0,)),
                expr=_add(_mul(acc_ref, x_expr), c_rem),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 3),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_blk",
                inames=(*outer_inames, blk_iname),
                domain=blk_dom,
                assignee=Access(acc_name, (0,)),
                expr=_add(_mul(acc_ref, x4_ref), blk_val),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 4),
            ),
            Stmt(
                id=f"{stmt.id}_estrin_out",
                inames=outer_inames,
                domain=outer_dom,
                assignee=stmt.assignee,
                expr=acc_ref,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, 5),
            ),
        ]

    new_term = _build_derived_term(
        term,
        suffix="estrin",
        replace_idx=stmt_idx,
        new_stmts_for_target=new_stmts,
        extra_temps=extra_temps,
        extra_scoped=extra_scoped,
    )
    from loopty.derive.accuracy import _resolve_lanky_known_refs

    estrin_refs, estrin_fact_ids = _resolve_lanky_known_refs("estrin_rounding_bound")
    estrin_prov: dict[str, Any] = {
        **prov,
        "target": target_name,
        "axis": axis_name,
        "lanky_known_refs": estrin_refs,
    }
    if estrin_fact_ids:
        estrin_prov["lanky_known_fact_ids"] = estrin_fact_ids
    fact = _make_fact(
        fact_id=f"derive:estrin:{term.name}:{target_name}:{axis_name}",
        kind="derive-estrin",
        statement=(
            f"Estrin's tree gives the sum_d c_d x^d of {target_name} along "
            f"{axis_name}: {prov['cas_summary']}"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance=estrin_prov,
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="estrin",
        tier=SoundnessTier.EXACT,
        target=target_name,
        axis=axis_name,
        proof_mode="cas" if decided_by == "sympy" else "algebraic",
        status=status_str,
        summary=(
            f"lowered polynomial sum {target_name} along {axis_name} "
            "via Estrin's scheme"
        ),
        facts=(fact,),
        metadata={
            "static_degree": p_const,
            "lanky_known_refs": estrin_refs,
            **(
                {"lanky_known_fact_ids": estrin_fact_ids}
                if estrin_fact_ids
                else {}
            ),
        },
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"estrin({target_name}, {axis_name})",
        extra_metadata={"lanky_known_refs": estrin_refs},
    )


# ---------------------------------------------------------------------------
# 3. Derivation.paterson_stockmeyer(target, axis, *, block_size=None, verify="cas")
# ---------------------------------------------------------------------------


def apply_paterson_stockmeyer(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    block_size: int | None = None,
    verify: Literal["cas", "lean"] = "cas",
) -> Derivation:
    """Lower ``sum_{d=0}^{p-1} c_d * x**d`` via Paterson-Stockmeyer O(sqrt(p))."""
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=True
    )
    assert red is not None

    coeff_expr, x_expr = _extract_polynomial_terms(red.body, axis_name)
    p_expr, p_const = _extract_axis_bound(red.domain, axis_name)

    if block_size is None:
        m = (
            max(
                2,
                math.isqrt(p_const) + (1 if p_const > math.isqrt(p_const) ** 2 else 0),
            )
            if p_const is not None
            else 4
        )
    else:
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size < 2
        ):
            raise ValueError(
                f"paterson_stockmeyer(): block_size must be an integer >= 2, "
                f"got {block_size!r}"
            )
        m = block_size

    status_str, decided_by, prov = _verify_polynomial_scheme(
        "paterson_stockmeyer", verify, block_size=m
    )

    dtype = _target_dtype(term, target_name)
    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(stmt.inames)
        | {axis_name}
    )
    xp_name = _fresh_name(f"{target_name}_xp", taken)
    acc_name = _fresh_name(f"{target_name}_ps_acc", taken)
    blk_name = _fresh_name(f"{target_name}_ps_blk", taken)
    j_baby = _fresh_name("jb", taken)
    r_iname = _fresh_name("jr", taken)
    g_iname = _fresh_name("g", taken)
    j_inner = _fresh_name("j", taken)

    outer_inames = stmt.inames
    outer_dom = stmt.domain
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    xp_type = ArrType(axes=(m + 1,), dtype=dtype, ragged=(False,))
    s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
    extra_temps = ((xp_name, xp_type), (acc_name, s_type), (blk_name, s_type))
    extra_scoped = (
        ScopedTemp(xp_name, xp_type, outer_inames, "private"),
        ScopedTemp(acc_name, s_type, outer_inames, "private"),
        ScopedTemp(blk_name, s_type, outer_inames, "private"),
    )

    acc_ref = _lanky_Subscript(Var(acc_name), 0)
    blk_ref = _lanky_Subscript(Var(blk_name), 0)

    # Baby steps: xp[0] = 1, xp[j] = xp[j - 1] * x for j = 1..m
    baby_dom = _extend_domain_with_axis(outer_dom, j_baby, 1, m + 1)

    # Giant steps: n_full = p // m, rem = p - m * n_full
    n_full_expr = _lanky_FloorDiv(p_expr, m) if p_const is None else (p_const // m)
    rem_expr = _sub(p_expr, _mul(m, n_full_expr)) if p_const is None else (p_const % m)

    rem_dom = _extend_domain_with_axis(outer_dom, r_iname, 0, rem_expr)
    g_dom = _extend_domain_with_axis(outer_dom, g_iname, 0, n_full_expr)
    g_inner_dom = _extend_domain_with_axis(g_dom, j_inner, 0, m)

    rem_coeff_idx = _add(_mul(m, n_full_expr), Var(r_iname))
    c_rem = _substitute_var(coeff_expr, axis_name, rem_coeff_idx)

    giant_base = _mul(m, _sub(_sub(n_full_expr, 1), Var(g_iname)))
    c_giant = _substitute_var(coeff_expr, axis_name, _add(giant_base, Var(j_inner)))

    new_stmts: list[Stmt] = [
        Stmt(
            id=f"{stmt.id}_ps_xp0",
            inames=outer_inames,
            domain=outer_dom,
            assignee=Access(xp_name, (0,)),
            expr=_fconst(1.0, dtype),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=f"{stmt.id}_ps_xp_rec",
            inames=(*outer_inames, j_baby),
            domain=baby_dom,
            assignee=Access(xp_name, (Var(j_baby),)),
            expr=_mul(_lanky_Subscript(Var(xp_name), _sub(Var(j_baby), 1)), x_expr),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 1),
        ),
        Stmt(
            id=f"{stmt.id}_ps_acc_init",
            inames=outer_inames,
            domain=outer_dom,
            assignee=Access(acc_name, (0,)),
            expr=_fconst(0.0, dtype),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 2),
        ),
    ]
    if not rem_dom.is_empty():
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_ps_rem",
                inames=(*outer_inames, r_iname),
                domain=rem_dom,
                assignee=Access(acc_name, (0,)),
                expr=_add(
                    acc_ref,
                    _mul(c_rem, _lanky_Subscript(Var(xp_name), Var(r_iname))),
                ),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 3),
            )
        )
    if not g_dom.is_empty():
        new_stmts.extend(
            [
                Stmt(
                    id=f"{stmt.id}_ps_blk_init",
                    inames=(*outer_inames, g_iname),
                    domain=g_dom,
                    assignee=Access(blk_name, (0,)),
                    expr=_fconst(0.0, dtype),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 4, 0),
                ),
                Stmt(
                    id=f"{stmt.id}_ps_blk_dot",
                    inames=(*outer_inames, g_iname, j_inner),
                    domain=g_inner_dom,
                    assignee=Access(blk_name, (0,)),
                    expr=_add(
                        blk_ref,
                        _mul(c_giant, _lanky_Subscript(Var(xp_name), Var(j_inner))),
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 4, 1),
                ),
                Stmt(
                    id=f"{stmt.id}_ps_giant",
                    inames=(*outer_inames, g_iname),
                    domain=g_dom,
                    assignee=Access(acc_name, (0,)),
                    expr=_add(
                        _mul(acc_ref, _lanky_Subscript(Var(xp_name), m)),
                        blk_ref,
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 4, 2),
                ),
            ]
        )
    new_stmts.append(
        Stmt(
            id=f"{stmt.id}_ps_out",
            inames=outer_inames,
            domain=outer_dom,
            assignee=stmt.assignee,
            expr=acc_ref,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 5),
        )
    )

    new_term = _build_derived_term(
        term,
        suffix="paterson_stockmeyer",
        replace_idx=stmt_idx,
        new_stmts_for_target=new_stmts,
        extra_temps=extra_temps,
        extra_scoped=extra_scoped,
    )
    fact = _make_fact(
        fact_id=f"derive:paterson_stockmeyer:{term.name}:{target_name}:{axis_name}",
        kind="derive-paterson-stockmeyer",
        statement=(
            f"the Paterson-Stockmeyer scheme (block_size={m}) gives the sum_d c_d x^d "
            f"of {target_name} along {axis_name}: {prov['cas_summary']}"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance={**prov, "target": target_name, "axis": axis_name, "block_size": m},
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="paterson_stockmeyer",
        tier=SoundnessTier.EXACT,
        target=target_name,
        axis=axis_name,
        proof_mode="cas" if decided_by == "sympy" else "algebraic",
        status=status_str,
        summary=(
            f"lowered polynomial sum {target_name} along {axis_name} via "
            f"Paterson-Stockmeyer (block_size={m})"
        ),
        facts=(fact,),
        metadata={"block_size": m, "baby_table": xp_name},
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"paterson_stockmeyer({target_name}, {axis_name}, m={m})",
    )


# ---------------------------------------------------------------------------
# 4. Derivation.clenshaw(target, axis, *, family=ChebyshevT, verify="cas")
# ---------------------------------------------------------------------------


def apply_clenshaw(
    deriv: Derivation,
    target: str | Any,
    axis: str | Any,
    *,
    family: RecurrenceFamily = ChebyshevT,
    verify: Literal["cas", "lean"] = "cas",
) -> Derivation:
    """Lower ``sum_k c_k * phi_k(x)`` via backward Clenshaw evaluation.

    Emits a clean logical backward recurrence buffer (``b[outer..., t]``, or
    ``u[outer..., t]`` / ``v[outer..., t]`` for :data:`FourierCosSin`) indexed
    by backward step ``t`` in ``Fin[p]``, directly composable with
    :meth:`Schedule.ring_buffer(..., mode="registers")` to collapse storage to
    3 scalar shift registers with zero basis materialization.
    """
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt

    if not isinstance(family, RecurrenceFamily):
        raise TypeError(
            f"clenshaw(): family must be a RecurrenceFamily, got {family!r}"
        )
    if (
        family.order != 2
        or family.clenshaw_alpha is None
        or family.clenshaw_beta is None
    ):
        raise DerivationRefusal(
            f"clenshaw(): family {family.name!r} does not define a 2-term "
            "Clenshaw recurrence (clenshaw_alpha/clenshaw_beta)"
        )

    target_name = _resolve_name(target)
    axis_name = _resolve_name(axis)
    term = deriv.term
    stmt_idx, stmt, red = _find_target_stmt_and_reduction(
        term, target_name, axis_name, require_reduction=True
    )
    assert red is not None

    p_expr, _p_const = _extract_axis_bound(red.domain, axis_name)
    dtype = _target_dtype(term, target_name)

    outer_inames = stmt.inames
    outer_dom = stmt.domain
    base_ord = stmt.order if stmt.order else (stmt_idx,)

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
        | set(outer_inames)
        | {axis_name}
    )
    t_name = _fresh_name("t", taken)
    loop_dom = _extend_domain_with_axis(outer_dom, t_name, 0, p_expr)
    dom_t0 = _constrain_domain(loop_dom, Var(t_name), "==", 0)
    dom_t1 = _constrain_domain(loop_dom, Var(t_name), "==", 1)
    dom_t2 = _constrain_domain(loop_dom, Var(t_name), ">=", 2)
    dom_p0 = _constrain_domain(outer_dom, p_expr, "==", 0)
    dom_p1 = _constrain_domain(outer_dom, p_expr, "==", 1)
    dom_p2 = _constrain_domain(outer_dom, p_expr, ">=", 2)

    # Outer axes for the logical recurrence buffer (so ring_buffer can contract
    # outer axes automatically and keep the Term 100% pure/parallelizable).
    outer_extents: list[Any] = []
    for oname in outer_inames:
        o_ext, _ = _extract_axis_bound(outer_dom, oname)
        outer_extents.append(o_ext)
    outer_vars = tuple(Var(oname) for oname in outer_inames)

    def _buf_idx(t_val: Any) -> tuple[Any, ...]:
        return (*outer_vars, t_val)

    def _buf_ref(bname: str, t_val: Any) -> Any:
        idx_t = _buf_idx(t_val)
        return _lanky_Subscript(Var(bname), idx_t if len(idx_t) > 1 else idx_t[0])

    buf_type = ArrType(
        axes=(*outer_extents, p_expr),
        dtype=dtype,
        ragged=(False,) * (len(outer_extents) + 1),
    )

    extra_temps: list[tuple[str, Any]] = []
    extra_scoped: list[Any] = []
    new_stmts: list[Stmt] = []
    rec_buffers: list[str] = []

    rev_k = _sub(_sub(p_expr, 1), Var(t_name))
    pm1 = _sub(p_expr, 1)
    pm2 = _sub(p_expr, 2)

    if family.name == "FourierCosSin":
        cos_coeff, sin_coeff, phi_expr = _extract_fourier_terms(red.body, axis_name)
        status_str, decided_by, prov = _verify_polynomial_scheme(
            "clenshaw",
            verify,
            family=family,
            has_cos=cos_coeff is not None,
            has_sin=sin_coeff is not None,
        )

        # Compute cos(phi), sin(phi), 2*cos(phi) ONCE per outer point!
        cphi_name = _fresh_name("c_phi", taken)
        sphi_name = _fresh_name("s_phi", taken)
        twoc_name = _fresh_name("two_c", taken)
        s_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        cphi_ref = _lanky_Subscript(Var(cphi_name), 0)
        sphi_ref = _lanky_Subscript(Var(sphi_name), 0)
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
                id=f"{stmt.id}_goertzel_cphi",
                inames=outer_inames,
                domain=outer_dom,
                assignee=Access(cphi_name, (0,)),
                expr=_call_expr("cos", phi_expr),
                kind="assign",
                guard=None,
                where=stmt.where,
                order=(*base_ord, 0, 0),
            )
        )
        new_stmts.append(
            Stmt(
                id=f"{stmt.id}_goertzel_twoc",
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
        if sin_coeff is not None:
            extra_temps.append((sphi_name, s_type))
            extra_scoped.append(ScopedTemp(sphi_name, s_type, outer_inames, "private"))
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_goertzel_sphi",
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=Access(sphi_name, (0,)),
                    expr=_call_expr("sin", phi_expr),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 0, 2),
                )
            )

        u_name: str | None = None
        v_name: str | None = None
        if cos_coeff is not None:
            u_name = _fresh_name("u", taken)
            rec_buffers.append(u_name)
            extra_temps.append((u_name, buf_type))
            a_t0 = _substitute_var(cos_coeff, axis_name, pm1)
            a_t1 = _substitute_var(cos_coeff, axis_name, pm2)
            a_tk = _substitute_var(cos_coeff, axis_name, rev_k)
            if not dom_t0.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_u0",
                        inames=(*outer_inames, t_name),
                        domain=dom_t0,
                        assignee=Access(u_name, _buf_idx(Var(t_name))),
                        expr=a_t0,
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 0),
                    )
                )
            if not dom_t1.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_u1",
                        inames=(*outer_inames, t_name),
                        domain=dom_t1,
                        assignee=Access(u_name, _buf_idx(Var(t_name))),
                        expr=_add(
                            a_t1,
                            _mul(twoc_ref, _buf_ref(u_name, _sub(Var(t_name), 1))),
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 1),
                    )
                )
            if not dom_t2.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_u2",
                        inames=(*outer_inames, t_name),
                        domain=dom_t2,
                        assignee=Access(u_name, _buf_idx(Var(t_name))),
                        expr=_sub(
                            _add(
                                a_tk,
                                _mul(twoc_ref, _buf_ref(u_name, _sub(Var(t_name), 1))),
                            ),
                            _buf_ref(u_name, _sub(Var(t_name), 2)),
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 2),
                    )
                )

        if sin_coeff is not None:
            v_name = _fresh_name("v", taken)
            rec_buffers.append(v_name)
            extra_temps.append((v_name, buf_type))
            b_t0 = _substitute_var(sin_coeff, axis_name, pm1)
            b_t1 = _substitute_var(sin_coeff, axis_name, pm2)
            b_tk = _substitute_var(sin_coeff, axis_name, rev_k)
            if not dom_t0.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_v0",
                        inames=(*outer_inames, t_name),
                        domain=dom_t0,
                        assignee=Access(v_name, _buf_idx(Var(t_name))),
                        expr=b_t0,
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 3),
                    )
                )
            if not dom_t1.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_v1",
                        inames=(*outer_inames, t_name),
                        domain=dom_t1,
                        assignee=Access(v_name, _buf_idx(Var(t_name))),
                        expr=_add(
                            b_t1,
                            _mul(twoc_ref, _buf_ref(v_name, _sub(Var(t_name), 1))),
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 4),
                    )
                )
            if not dom_t2.is_empty():
                new_stmts.append(
                    Stmt(
                        id=f"{stmt.id}_clenshaw_v2",
                        inames=(*outer_inames, t_name),
                        domain=dom_t2,
                        assignee=Access(v_name, _buf_idx(Var(t_name))),
                        expr=_sub(
                            _add(
                                b_tk,
                                _mul(twoc_ref, _buf_ref(v_name, _sub(Var(t_name), 1))),
                            ),
                            _buf_ref(v_name, _sub(Var(t_name), 2)),
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(*base_ord, 1, 5),
                    )
                )

        # Epilogue combining cosine + sine Goertzel-Clenshaw terms:
        if not dom_p0.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out0",
                    inames=outer_inames,
                    domain=dom_p0,
                    assignee=stmt.assignee,
                    expr=_fconst(0.0, dtype),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                )
            )
        if not dom_p1.is_empty():
            expr_p1 = (
                _buf_ref(u_name, pm1) if u_name is not None else _fconst(0.0, dtype)
            )
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out1",
                    inames=outer_inames,
                    domain=dom_p1,
                    assignee=stmt.assignee,
                    expr=expr_p1,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                )
            )
        if not dom_p2.is_empty():
            parts_p2: list[Any] = []
            if u_name is not None:
                parts_p2.append(
                    _sub(_buf_ref(u_name, pm1), _mul(cphi_ref, _buf_ref(u_name, pm2)))
                )
            if v_name is not None:
                parts_p2.append(_mul(sphi_ref, _buf_ref(v_name, pm2)))
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out2",
                    inames=outer_inames,
                    domain=dom_p2,
                    assignee=stmt.assignee,
                    expr=_add(*parts_p2),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 2),
                )
            )
    else:
        coeff_expr, x_expr = _extract_basis_product(red.body, axis_name, family)
        status_str, decided_by, prov = _verify_polynomial_scheme(
            "clenshaw", verify, family=family
        )
        b_name = _fresh_name("b", taken)
        rec_buffers.append(b_name)
        extra_temps.append((b_name, buf_type))

        c_t0 = _substitute_var(coeff_expr, axis_name, pm1)
        c_t1 = _substitute_var(coeff_expr, axis_name, pm2)
        c_tk = _substitute_var(coeff_expr, axis_name, rev_k)

        alpha_t1 = family.clenshaw_alpha(pm2, x_expr)
        alpha_tk = family.clenshaw_alpha(rev_k, x_expr)
        beta_tk = family.clenshaw_beta(rev_k, x_expr)

        if not dom_t0.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_b0",
                    inames=(*outer_inames, t_name),
                    domain=dom_t0,
                    assignee=Access(b_name, _buf_idx(Var(t_name))),
                    expr=c_t0,
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 0),
                )
            )
        if not dom_t1.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_b1",
                    inames=(*outer_inames, t_name),
                    domain=dom_t1,
                    assignee=Access(b_name, _buf_idx(Var(t_name))),
                    expr=_add(
                        c_t1,
                        _mul(alpha_t1, _buf_ref(b_name, _sub(Var(t_name), 1))),
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 1),
                )
            )
        if not dom_t2.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_b2",
                    inames=(*outer_inames, t_name),
                    domain=dom_t2,
                    assignee=Access(b_name, _buf_idx(Var(t_name))),
                    expr=_add(
                        c_tk,
                        _mul(alpha_tk, _buf_ref(b_name, _sub(Var(t_name), 1))),
                        _mul(beta_tk, _buf_ref(b_name, _sub(Var(t_name), 2))),
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=(*base_ord, 1, 2),
                )
            )

        epi_fn = family.clenshaw_epilogue or (lambda b0, b1, x: b0)
        if not dom_p0.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out0",
                    inames=outer_inames,
                    domain=dom_p0,
                    assignee=stmt.assignee,
                    expr=_fconst(0.0, dtype),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                )
            )
        if not dom_p1.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out1",
                    inames=outer_inames,
                    domain=dom_p1,
                    assignee=stmt.assignee,
                    expr=_buf_ref(b_name, pm1),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                )
            )
        if not dom_p2.is_empty():
            new_stmts.append(
                Stmt(
                    id=f"{stmt.id}_clenshaw_out2",
                    inames=outer_inames,
                    domain=dom_p2,
                    assignee=stmt.assignee,
                    expr=epi_fn(_buf_ref(b_name, pm1), _buf_ref(b_name, pm2), x_expr),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 2),
                )
            )

    new_term = _build_derived_term(
        term,
        suffix=f"clenshaw_{family.name.lower()}",
        replace_idx=stmt_idx,
        new_stmts_for_target=new_stmts,
        extra_temps=extra_temps,
        extra_scoped=extra_scoped,
    )
    from loopty.derive.accuracy import _resolve_lanky_known_refs

    clenshaw_refs, clenshaw_fact_ids = _resolve_lanky_known_refs(
        "downward_recurrence_rounding_all",
        "downward_recurrence_rounding",
    )
    clenshaw_prov: dict[str, Any] = {
        **prov,
        "target": target_name,
        "axis": axis_name,
        "family": family.name,
        "recurrence_buffers": tuple(rec_buffers),
        "recurrence_axis": t_name,
        "lanky_known_refs": clenshaw_refs,
    }
    if clenshaw_fact_ids:
        clenshaw_prov["lanky_known_fact_ids"] = clenshaw_fact_ids
    fact = _make_fact(
        fact_id=f"derive:clenshaw:{term.name}:{target_name}:{axis_name}:{family.name}",
        kind="derive-clenshaw",
        statement=(
            f"Clenshaw's backward recurrence gives the {family.name} series of "
            f"{target_name} along {axis_name}: {prov['cas_summary']}"
        ),
        status_str=status_str,
        decided_by=decided_by,
        provenance=clenshaw_prov,
        where=stmt.where,
        owner=new_term.name,
    )
    step = DerivationStep(
        name="clenshaw",
        tier=SoundnessTier.EXACT,
        target=target_name,
        axis=axis_name,
        proof_mode="cas" if decided_by == "sympy" else "algebraic",
        status=status_str,
        summary=(
            f"lowered {family.name} series {target_name} along {axis_name} via "
            f"backward Clenshaw recurrence (buffers={rec_buffers}, axis={t_name!r})"
        ),
        facts=(fact,),
        metadata={
            "family": family.name,
            "recurrence_buffers": tuple(rec_buffers),
            "recurrence_axis": t_name,
            "lanky_known_refs": clenshaw_refs,
            **(
                {"lanky_known_fact_ids": clenshaw_fact_ids}
                if clenshaw_fact_ids
                else {}
            ),
        },
    )
    return deriv._with_step(
        new_term,
        step,
        same_loops=True,
        qualname_suffix=f"clenshaw({target_name}, {axis_name}, {family.name})",
        extra_metadata={
            "recurrence_buffers": tuple(rec_buffers),
            "recurrence_axis": t_name,
            "lanky_known_refs": clenshaw_refs,
        },
    )
