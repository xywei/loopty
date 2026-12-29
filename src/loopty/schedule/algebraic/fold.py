"""Symmetric contraction term folding and ``fold_symmetric_schedule`` entry point."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .guards import (
    _CENTRO_PARITIES,
    _VALID_PARITIES,
    SymmetricFoldMeta,
    SymmetryGuard,
    check_matrix_symmetry,
)
from .matching import (
    _expr_uses_var,
    _half_extent,
    _make_product,
    _match_contractions,
    _MatchedContraction,
    _mirror_index,
    _rect_isl_set,
    _replace_var_in_expr,
)

if TYPE_CHECKING:
    from loopty.ir.term import Term
    from loopty.schedule import Schedule


def _call_symmetrise(
    given: Mapping[str, Any], guards: Sequence[SymmetryGuard]
) -> None:
    """Dispatch via package namespace so monkeypatches on ``_symmetrise`` apply."""
    from loopty.schedule import algebraic as _algebraic

    _algebraic._symmetrise(given, guards)


def _fold_symmetric_term(
    term: Term,
    axis_name: str,
    *,
    parity: str = "even_odd",
    matrix: Any = None,
    examples: Mapping[str, Any] | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    schedule: Schedule | None = None,
) -> tuple[Term, tuple[SymmetryGuard, ...], tuple[Any, ...]]:
    """Apply checked even/odd symmetric folding to ``term`` along ``axis_name``."""
    import numpy as np
    from lanky.ir import Comparison as _lanky_Comparison
    from lanky.ir import LogicalAnd as _lanky_LogicalAnd
    from lanky.ir import Remainder as _lanky_Remainder
    from lanky.ir import Subscript as _lanky_Subscript
    from lanky.ledger import Fact, Status
    from lanky.terms import Add, Product, Var

    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.expr import Select as _loopty_Select
    from loopty.ir.term import (
        Access,
        ArrType,
        Binder,
        Difference,
        Reduction,
        Stmt,
        Term,
        sequenced,
    )
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast, runs_over

    if parity not in _VALID_PARITIES:
        raise ValueError(
            f"parity must be one of {sorted(_VALID_PARITIES)}, got {parity!r}"
        )

    matches = _match_contractions(term, axis_name)
    if not matches:
        raise IllegalCast(
            f"fold_symmetric({axis_name!r}, parity={parity!r}) found no foldable "
            f"contraction statement along axis {axis_name!r} in {term.name!r}"
        )

    for mc in matches:
        writer = next((s for s in term.stmts if s.assignee.array == mc.M_name), None)
        if writer is not None:
            raise IllegalCast(
                f"fold_symmetric({axis_name!r}, parity={parity!r}) illegal: "
                f"{writer.text or writer.id} writes {mc.M_name}, and the symmetry "
                "of a matrix is checked on the values the kernel is called with"
            )

    arr_types = term.array_types
    tables_map = dict(term.tables)
    examples_map = dict(examples or {})

    # Verify compile-time matrix symmetry wherever concrete values are available,
    # and build runtime guards for every folded matrix.
    guards: list[SymmetryGuard] = []
    seen_guards: set[tuple[str, str, int, int]] = set()
    verified_residuals: dict[str, float] = {}
    for mc in matches:
        m_dt = arr_types[mc.M_name].dtype
        is_f32 = m_dt in (
            np.float32,
            np.dtype(np.float32),
            np.complex64,
            np.dtype(np.complex64),
        )
        eff_rtol = (1e-5 if is_f32 else 1e-12) if rtol is None else float(rtol)
        eff_atol = (1e-6 if is_f32 else 1e-13) if atol is None else float(atol)

        concrete_mat: Any = None
        if matrix is not None:
            if isinstance(matrix, Mapping):
                concrete_mat = matrix.get(mc.M_name)
            else:
                concrete_mat = matrix
        elif mc.M_name in tables_map:
            concrete_mat = tables_map[mc.M_name]
        elif mc.M_name in examples_map:
            concrete_mat = examples_map[mc.M_name]

        if concrete_mat is not None:
            res = check_matrix_symmetry(
                concrete_mat,
                parity,
                matrix_name=mc.M_name,
                m_k_ax=mc.m_k_ax,
                m_j_ax=mc.m_j_ax,
                rtol=eff_rtol,
                atol=eff_atol,
            )
            verified_residuals[mc.M_name] = res

        gkey = (mc.M_name, parity, mc.m_k_ax, mc.m_j_ax)
        if gkey not in seen_guards:
            seen_guards.add(gkey)
            guards.append(
                SymmetryGuard(
                    matrix_name=mc.M_name,
                    parity=parity,
                    m_k_ax=mc.m_k_ax,
                    m_j_ax=mc.m_j_ax,
                    rtol=eff_rtol,
                    atol=eff_atol,
                )
            )

    used_names: set[str] = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | {s.id for s in term.stmts}
        | {inm for s in term.stmts for inm in s.inames}
        | {
            r
            for s in term.stmts
            if isinstance(s.expr, Reduction)
            for r in s.expr.inames
        }
        | {b.name for b in term.binders}
        | set(term.sizes)
    )

    def _fresh(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_names:
            idx += 1
            cand = f"{base}_{idx}"
        used_names.add(cand)
        return cand

    new_temporaries: list[tuple[str, ArrType]] = list(term.temporaries)
    new_binders: list[Binder] = list(term.binders)
    match_by_idx = {mc.stmt_index: mc for mc in matches}
    unmatched_inames: set[str] = {
        inm
        for idx, st in enumerate(term.stmts)
        if idx not in match_by_idx
        for inm in st.inames
    }

    # Cache folded inputs (X_name, x_j_ax) -> (u_e_name, u_o_name) and matrices
    folded_inputs: dict[tuple[str, int], tuple[str, str]] = {}
    folded_matrices: dict[tuple[str, int, int, str], tuple[str, str]] = {}
    new_stmts: list[Stmt] = []
    origins: dict[str, rewrites.Origin | rewrites.Added] = {}
    order_seq = 0

    def _next_order() -> tuple[int, ...]:
        nonlocal order_seq
        order_seq += 1
        return (order_seq,)

    # Without a fold of the rows the contraction stays in its loops, beside the
    # statements it was written with. Only the halves of its input are new, and
    # they go before the whole nest.
    in_place = parity not in _CENTRO_PARITIES
    nest_order = 0
    nest_start = 0

    def _own_order(stmt: Stmt, after: int = 0) -> tuple[int, ...]:
        """Where ``stmt`` was in its nest, with room for one statement after it."""
        inner = (*stmt.order[1:], *(0,) * len(stmt.inames))[: len(stmt.inames)]
        doubled = [2 * place for place in inner]
        if doubled:
            doubled[-1] += after
        return (nest_order, *doubled)

    def _runs(made: Stmt, stmt: Stmt, k_name: str, at: Any, part: str) -> None:
        """Add ``made``, which stores ``stmt`` at ``k_name = at``, or a part of it."""
        others = [name for name in made.inames if not _expr_uses_var(at, name)]
        own = [name for name in stmt.inames if name != k_name]
        places = {old: Var(new) for old, new in zip(own, others, strict=True)}
        origins[made.id] = rewrites.Origin(
            stmt.id,
            tuple((name, places.get(name, at)) for name in stmt.inames),
            rewrites.decided(f"the {parity} symmetry, checked on the matrix"),
            part,
        )
        new_stmts.append(made)

    def _before_nest(made: Stmt) -> None:
        """Put a table of the input's halves in front of the open nest."""
        nonlocal nest_order, nest_start
        if not in_place:
            new_stmts.append(made)
            return
        new_stmts.insert(nest_start, made)
        nest_start += 1
        nest_order += 1
        for at in range(nest_start, len(new_stmts)):
            moved = new_stmts[at]
            new_stmts[at] = dataclasses.replace(
                moved, order=(nest_order, *moved.order[1:])
            )

    def _extents_for_inames(
        inames: Sequence[str],
        mc: _MatchedContraction,
        overrides: Mapping[str, Any],
    ) -> list[tuple[str, Any]]:
        # Recover rectangular extent for each iname from array accesses in stmt/red.
        found: dict[str, Any] = dict(overrides)
        found.setdefault(mc.j_name, mc.N_ext)
        found.setdefault(mc.k_name, mc.M_ext)
        y_type = arr_types[mc.stmt.assignee.array]
        for ix, ax in zip(mc.y_indices, y_type.axes, strict=True):
            if isinstance(ix, VAR_TYPES) and ix.name not in found:
                found[ix.name] = ax
        x_type = arr_types[mc.X_name]
        for ix, ax in zip(mc.x_indices, x_type.axes, strict=True):
            if isinstance(ix, VAR_TYPES) and ix.name not in found:
                found[ix.name] = ax
        for fac in mc.other_factors:
            if isinstance(fac, SUBSCRIPT_TYPES) and isinstance(
                fac.aggregate, VAR_TYPES
            ):
                ft = arr_types.get(fac.aggregate.name)
                if ft is not None:
                    fidx = fac.index if isinstance(fac.index, tuple) else (fac.index,)
                    for ix, ax in zip(fidx, ft.axes, strict=True):
                        if isinstance(ix, VAR_TYPES) and ix.name not in found:
                            found[ix.name] = ax
        return [(nm, found[nm]) for nm in inames]

    for s_idx, stmt in enumerate(term.stmts):
        if s_idx:
            # the halves of an input are those of its values before this write
            stored = term.stmts[s_idx - 1].assignee.array
            for in_key in [key for key in folded_inputs if key[0] == stored]:
                del folded_inputs[in_key]
        if in_place and (
            not s_idx
            or not stmt.order
            or stmt.order[:1] != term.stmts[s_idx - 1].order[:1]
        ):
            nest_order += 1
            nest_start = len(new_stmts)
        if s_idx not in match_by_idx:
            placed = _own_order(stmt) if in_place else _next_order()
            new_stmts.append(dataclasses.replace(stmt, order=placed))
            continue

        mc = match_by_idx[s_idx]
        # every statement below runs over whole arrays
        for domain, names in (
            (stmt.domain, stmt.inames),
            (mc.red.domain, (*stmt.inames, *mc.red.inames)),
        ):
            extents = dict(_extents_for_inames(names, mc, {}))
            if not runs_over(term, domain, names, extents):
                raise IllegalCast(
                    f"fold_symmetric({axis_name!r}, parity={parity!r}) illegal: the "
                    f"loops ({', '.join(names)}) of {stmt.text or stmt.id} do not "
                    "run over the whole arrays, and their halves do"
                )
        m_type = arr_types[mc.M_name]
        x_type = arr_types[mc.X_name]
        y_type = arr_types[stmt.assignee.array]
        N_ext = mc.N_ext
        M_ext = mc.M_ext
        H_j = _half_extent(N_ext)
        H_k = _half_extent(M_ext)
        N_even_known = isinstance(N_ext, int) and N_ext % 2 == 0
        M_even_known = isinstance(M_ext, int) and M_ext % 2 == 0
        is_f32 = y_type.dtype in (
            np.float32,
            np.dtype(np.float32),
            np.complex64,
            np.dtype(np.complex64),
        )
        half_c = np.float32(0.5) if is_f32 else 0.5
        need_even = parity in (
            "even_odd",
            "centrosymmetric",
            "anti_even_odd",
            "antisymmetric",
            "even",
            "alternating",
        )
        need_odd = parity in (
            "even_odd",
            "centrosymmetric",
            "anti_even_odd",
            "antisymmetric",
            "odd",
            "alternating",
        )
        is_centro = parity in _CENTRO_PARITIES
        is_anti = parity in ("anti_even_odd", "antisymmetric")

        # 1. Pre-fold input X[..., j, ...] -> u_even / u_odd of half extent H_j
        in_key = (mc.X_name, mc.x_j_ax)
        if in_key not in folded_inputs:
            u_e_name = _fresh(f"u_even_{mc.X_name}") if need_even else ""
            u_o_name = _fresh(f"u_odd_{mc.X_name}") if need_odd else ""
            u_axes = tuple(
                H_j if ax_i == mc.x_j_ax else ax for ax_i, ax in enumerate(x_type.axes)
            )
            u_type = ArrType(u_axes, x_type.dtype, x_type.ragged)
            if need_even:
                new_temporaries.append((u_e_name, u_type))
            if need_odd:
                new_temporaries.append((u_o_name, u_type))

            # Loop over all axes of X with axis x_j_ax restricted to [0, H_j)
            x_inames = tuple(
                _fresh(f"s_{mc.X_name}_{ax_i}") for ax_i in range(len(x_type.axes))
            )
            x_vars = tuple(Var(nm) for nm in x_inames)
            x_dom = _rect_isl_set(
                [(nm, u_axes[ax_i]) for ax_i, nm in enumerate(x_inames)],
                extra_params=term.sizes,
            )
            j_var = x_vars[mc.x_j_ax]
            x_mirror_vars = tuple(
                _mirror_index(N_ext, j_var) if ax_i == mc.x_j_ax else v
                for ax_i, v in enumerate(x_vars)
            )
            x_lhs_sub = _lanky_Subscript(Var(mc.X_name), x_vars)
            x_mir_sub = _lanky_Subscript(Var(mc.X_name), x_mirror_vars)
            if need_even:
                _before_nest(
                    Stmt(
                        id=_fresh(f"{stmt.id}_ue"),
                        inames=x_inames,
                        domain=x_dom,
                        assignee=Access(u_e_name, x_vars),
                        expr=Add((x_lhs_sub, x_mir_sub)),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(nest_order,) if in_place else _next_order(),
                    )
                )
            if need_odd:
                _before_nest(
                    Stmt(
                        id=_fresh(f"{stmt.id}_uo"),
                        inames=x_inames,
                        domain=x_dom,
                        assignee=Access(u_o_name, x_vars),
                        expr=Difference((x_lhs_sub, Product((-1, x_mir_sub)))),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(nest_order,) if in_place else _next_order(),
                    )
                )
            folded_inputs[in_key] = (u_e_name, u_o_name)
        else:
            u_e_name, u_o_name = folded_inputs[in_key]

        # Helper to build M[k_expr, j_expr] respecting (m_k_ax, m_j_ax)
        def _m_sub(name: str, k_expr: Any, j_expr: Any) -> Any:
            idx = (k_expr, j_expr) if mc.m_k_ax == 0 else (j_expr, k_expr)
            return _lanky_Subscript(Var(name), idx)

        j_v = Var(mc.j_name)
        k_v = Var(mc.k_name)
        other_reds = tuple(r for r in mc.red.inames if r != mc.j_name)
        other_outs = tuple(o for o in stmt.inames if o != mc.k_name)

        if is_centro:
            # 2. Pre-fold operator matrix M -> M_plus, M_minus of shape (H_k, H_j)
            m_key = (mc.M_name, mc.m_k_ax, mc.m_j_ax, parity)
            if m_key not in folded_matrices:
                mp_name = _fresh(f"{mc.M_name}_even")
                mm_name = _fresh(f"{mc.M_name}_odd")
                m_half_axes = (H_k, H_j) if mc.m_k_ax == 0 else (H_j, H_k)
                m_half_type = ArrType(m_half_axes, m_type.dtype, (False, False))
                new_temporaries.append((mp_name, m_half_type))
                new_temporaries.append((mm_name, m_half_type))

                mk_in = _fresh(f"mk_{mc.k_name}")
                mj_in = _fresh(f"mj_{mc.j_name}")
                mk_v, mj_v = Var(mk_in), Var(mj_in)
                m_dom = _rect_isl_set(
                    [(mk_in, H_k), (mj_in, H_j)],
                    extra_params=term.sizes,
                )
                m_orig = _m_sub(mc.M_name, mk_v, mj_v)
                m_mir = _m_sub(mc.M_name, mk_v, _mirror_index(N_ext, mj_v))
                mp_idx = (mk_v, mj_v) if mc.m_k_ax == 0 else (mj_v, mk_v)
                new_stmts.append(
                    Stmt(
                        id=_fresh(f"{stmt.id}_mp"),
                        inames=(mk_in, mj_in),
                        domain=m_dom,
                        assignee=Access(mp_name, mp_idx),
                        expr=Product((half_c, Add((m_orig, m_mir)))),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=_next_order(),
                    )
                )
                new_stmts.append(
                    Stmt(
                        id=_fresh(f"{stmt.id}_mm"),
                        inames=(mk_in, mj_in),
                        domain=m_dom,
                        assignee=Access(mm_name, mp_idx),
                        expr=Product(
                            (half_c, Difference((m_orig, Product((-1, m_mir)))))
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=_next_order(),
                    )
                )
                folded_matrices[m_key] = (mp_name, mm_name)
            else:
                mp_name, mm_name = folded_matrices[m_key]

            # 3. Half-length even and odd contractions into e_buf, o_buf
            e_name = _fresh(f"even_{stmt.assignee.array}")
            o_name = _fresh(f"odd_{stmt.assignee.array}")
            eo_axes = tuple(
                H_k if ax_i == mc.y_k_ax else ax for ax_i, ax in enumerate(y_type.axes)
            )
            eo_type = ArrType(eo_axes, y_type.dtype, y_type.ragged)
            new_temporaries.append((e_name, eo_type))
            new_temporaries.append((o_name, eo_type))

            out_bounds_half = _extents_for_inames(stmt.inames, mc, {mc.k_name: H_k})
            red_bounds_half = _extents_for_inames(
                (*stmt.inames, *mc.red.inames),
                mc,
                {mc.k_name: H_k, mc.j_name: H_j},
            )
            if mc.k_name in unmatched_inames:
                ev_k = _fresh(f"{mc.k_name}_ev")
                ev_inames = tuple(
                    ev_k if nm == mc.k_name else nm for nm in stmt.inames
                )
                ev_out_bounds = [
                    (ev_k if nm == mc.k_name else nm, ext)
                    for nm, ext in out_bounds_half
                ]
                ev_red_bounds = [
                    (ev_k if nm == mc.k_name else nm, ext)
                    for nm, ext in red_bounds_half
                ]
                ev_y_idx = tuple(
                    _replace_var_in_expr(ix, mc.k_name, Var(ev_k))
                    for ix in mc.y_indices
                )
                ev_k_v = Var(ev_k)
            else:
                ev_inames = stmt.inames
                ev_out_bounds = out_bounds_half
                ev_red_bounds = red_bounds_half
                ev_y_idx = mc.y_indices
                ev_k_v = k_v
            dom_out_half = _rect_isl_set(ev_out_bounds, extra_params=term.sizes)
            dom_red_half = _rect_isl_set(ev_red_bounds, extra_params=term.sizes)

            u_e_sub = _lanky_Subscript(Var(u_e_name), mc.x_indices)
            u_o_sub = _lanky_Subscript(Var(u_o_name), mc.x_indices)
            e_body = _make_product(
                (_m_sub(mp_name, ev_k_v, j_v), *mc.other_factors, u_e_sub)
            )
            o_body = _make_product(
                (_m_sub(mm_name, k_v, j_v), *mc.other_factors, u_o_sub)
            )

            new_stmts.append(
                Stmt(
                    id=_fresh(f"{stmt.id}_even"),
                    inames=ev_inames,
                    domain=dom_out_half,
                    assignee=Access(e_name, ev_y_idx),
                    expr=Reduction(
                        op="sum",
                        inames=mc.red.inames,
                        domain=dom_red_half,
                        body=e_body,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_next_order(),
                )
            )
            # Odd-N center contribution to e_buf (guarded by N % 2 == 1)
            if not N_even_known:
                em_rename = {o: _fresh(f"{o}_em") for o in stmt.inames}
                em_inames = tuple(em_rename[o] for o in stmt.inames)

                def _subst_em(expr: Any) -> Any:
                    out_e = expr
                    for old_o, new_o in em_rename.items():
                        out_e = _replace_var_in_expr(out_e, old_o, Var(new_o))
                    return out_e

                em_y_idx = tuple(_subst_em(ix) for ix in mc.y_indices)
                x_mid_idx = tuple(
                    H_j if ax_i == mc.x_j_ax else _subst_em(ix)
                    for ax_i, ix in enumerate(mc.x_indices)
                )
                em_other_factors = tuple(_subst_em(f) for f in mc.other_factors)
                mid_term = _make_product(
                    (
                        _m_sub(mc.M_name, _subst_em(k_v), H_j),
                        *em_other_factors,
                        _lanky_Subscript(Var(mc.X_name), x_mid_idx),
                    )
                )
                em_out_bounds = [(em_rename[nm], ext) for nm, ext in out_bounds_half]
                dom_mid = _rect_isl_set(
                    em_out_bounds, extra_params=term.sizes, odd_checks=(N_ext,)
                )
                if other_reds:
                    mid_red_bounds = [
                        *em_out_bounds,
                        *_extents_for_inames(other_reds, mc, {}),
                    ]
                    mid_expr: Any = Reduction(
                        op="sum",
                        inames=other_reds,
                        domain=_rect_isl_set(
                            mid_red_bounds, extra_params=term.sizes, odd_checks=(N_ext,)
                        ),
                        body=mid_term,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    )
                else:
                    mid_expr = mid_term
                new_stmts.append(
                    Stmt(
                        id=_fresh(f"{stmt.id}_even_mid"),
                        inames=em_inames,
                        domain=dom_mid,
                        assignee=Access(e_name, em_y_idx),
                        expr=Add((_lanky_Subscript(Var(e_name), em_y_idx), mid_expr)),
                        kind="accumulate",
                        guard=_lanky_Comparison(_lanky_Remainder(N_ext, 2), "==", 1),
                        where=stmt.where,
                        order=_next_order(),
                        exactness="approx",
                    )
                )

            od_rename = {o: _fresh(f"{o}_od") for o in stmt.inames}
            od_inames = tuple(od_rename[o] for o in stmt.inames)

            def _subst_od(expr: Any) -> Any:
                out_e = expr
                for old_o, new_o in od_rename.items():
                    out_e = _replace_var_in_expr(out_e, old_o, Var(new_o))
                return out_e

            od_out_bounds = [(od_rename[nm], ext) for nm, ext in out_bounds_half]
            od_red_bounds = [
                *od_out_bounds,
                *_extents_for_inames(mc.red.inames, mc, {mc.j_name: H_j}),
            ]
            od_y_idx = tuple(_subst_od(ix) for ix in mc.y_indices)
            od_body = _subst_od(o_body)
            new_stmts.append(
                Stmt(
                    id=_fresh(f"{stmt.id}_odd"),
                    inames=od_inames,
                    domain=_rect_isl_set(od_out_bounds, extra_params=term.sizes),
                    assignee=Access(o_name, od_y_idx),
                    expr=Reduction(
                        op="sum",
                        inames=mc.red.inames,
                        domain=_rect_isl_set(od_red_bounds, extra_params=term.sizes),
                        body=od_body,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_next_order(),
                )
            )

            # 4. Reconstruct Y[..., k, ...] and Y[..., M-1-k, ...] in a clean nest
            rec_rename = {o: _fresh(f"{o}_rc") for o in stmt.inames}
            rec_inames = tuple(rec_rename[o] for o in stmt.inames)

            def _subst_rec(expr: Any) -> Any:
                out_e = expr
                for old_o, new_o in rec_rename.items():
                    out_e = _replace_var_in_expr(out_e, old_o, Var(new_o))
                return out_e

            rec_out_bounds = [(rec_rename[nm], ext) for nm, ext in out_bounds_half]
            dom_rec = _rect_isl_set(rec_out_bounds, extra_params=term.sizes)
            rec_y_idx = tuple(_subst_rec(ix) for ix in mc.y_indices)
            e_sub_rec = _lanky_Subscript(Var(e_name), rec_y_idx)
            o_sub_rec = _lanky_Subscript(Var(o_name), rec_y_idx)
            rec_k_v = Var(rec_rename[mc.k_name])
            y_mir_idx = tuple(
                _mirror_index(M_ext, rec_k_v) if ax_i == mc.y_k_ax else ix
                for ax_i, ix in enumerate(rec_y_idx)
            )
            _runs(
                Stmt(
                    id=_fresh(f"{stmt.id}_lo"),
                    inames=rec_inames,
                    domain=dom_rec,
                    assignee=Access(stmt.assignee.array, rec_y_idx),
                    expr=Add((e_sub_rec, o_sub_rec)),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_next_order(),
                ),
                stmt,
                mc.k_name,
                rec_k_v,
                "whole",
            )
            hi_expr = (
                Difference((o_sub_rec, Product((-1, e_sub_rec))))
                if is_anti
                else Difference((e_sub_rec, Product((-1, o_sub_rec))))
            )
            _runs(
                Stmt(
                    id=_fresh(f"{stmt.id}_hi"),
                    inames=rec_inames,
                    domain=dom_rec,
                    assignee=Access(stmt.assignee.array, y_mir_idx),
                    expr=hi_expr,
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_next_order(),
                ),
                stmt,
                mc.k_name,
                _mirror_index(M_ext, rec_k_v),
                "whole",
            )

            # Odd-M center row Y[..., H_k, ...] (guarded by M % 2 == 1 via 1-point loop)
            if not M_even_known:
                k_mid_name = _fresh(f"{mc.k_name}_mid")
                k_mid_v = Var(k_mid_name)
                # Give other_outs fresh names in the odd-M branch so Loopy never
                # merges the odd-M domain with the main half-domain loop nest.
                mr_rename = {o: _fresh(f"{o}_mr") for o in other_outs}
                mr_other_outs = tuple(mr_rename[o] for o in other_outs)
                mrow_inames = (*mr_other_outs, k_mid_name)

                def _subst_mr(expr: Any) -> Any:
                    out_e = expr
                    for old_o, new_o in mr_rename.items():
                        out_e = _replace_var_in_expr(out_e, old_o, Var(new_o))
                    return out_e

                y_mid_idx = tuple(
                    k_mid_v if ax_i == mc.y_k_ax else _subst_mr(ix)
                    for ax_i, ix in enumerate(mc.y_indices)
                )
                mr_other_factors = tuple(_subst_mr(f) for f in mc.other_factors)
                mid_out_bounds = [
                    (mr_rename[nm], ext)
                    for nm, ext in _extents_for_inames(other_outs, mc, {})
                ]
                dom_mrow_out = _rect_isl_set(
                    mid_out_bounds,
                    extra_params=term.sizes,
                    odd_checks=(M_ext,),
                    pinned_dims=((k_mid_name, H_k, M_ext),),
                )
                dom_mrow_red = _rect_isl_set(
                    [*mid_out_bounds],
                    extra_params=term.sizes,
                    odd_checks=(M_ext,),
                    pinned_dims=((k_mid_name, H_k, M_ext),),
                )
                red_only_bounds = _extents_for_inames(
                    mc.red.inames, mc, {mc.j_name: H_j}
                )
                for r_name, r_ext in red_only_bounds:
                    r_set = _rect_isl_set([(r_name, r_ext)], extra_params=term.sizes)
                    dom_mrow_red = dom_mrow_red.align_params(r_set.get_space())
                    r_set = r_set.align_params(dom_mrow_red.get_space())
                    dom_mrow_red = dom_mrow_red.flat_product(r_set)

                mrow_u = _subst_mr(u_o_sub if is_anti else u_e_sub)
                mrow_body = _make_product(
                    (_m_sub(mc.M_name, k_mid_v, j_v), *mr_other_factors, mrow_u)
                )
                m_odd_guard = _lanky_Comparison(_lanky_Remainder(M_ext, 2), "==", 1)
                _runs(
                    Stmt(
                        id=_fresh(f"{stmt.id}_mrow"),
                        inames=mrow_inames,
                        domain=dom_mrow_out,
                        assignee=Access(stmt.assignee.array, y_mid_idx),
                        expr=Reduction(
                            op="sum",
                            inames=mc.red.inames,
                            domain=dom_mrow_red,
                            body=mrow_body,
                            exactness=mc.red.exactness,
                            dtype=mc.red.dtype,
                        ),
                        kind="assign",
                        guard=m_odd_guard,
                        where=stmt.where,
                        order=_next_order(),
                    ),
                    stmt,
                    mc.k_name,
                    k_mid_v,
                    "whole",
                )
                if not is_anti and not N_even_known:
                    x_mid_idx = tuple(
                        H_j if ax_i == mc.x_j_ax else _subst_mr(ix)
                        for ax_i, ix in enumerate(mc.x_indices)
                    )
                    m_center_term = _make_product(
                        (
                            _m_sub(mc.M_name, k_mid_v, H_j),
                            *mr_other_factors,
                            _lanky_Subscript(Var(mc.X_name), x_mid_idx),
                        )
                    )
                    dom_mc_out = _rect_isl_set(
                        mid_out_bounds,
                        extra_params=term.sizes,
                        odd_checks=(M_ext, N_ext),
                        pinned_dims=((k_mid_name, H_k, M_ext),),
                    )
                    if other_reds:
                        dom_mc_red = dom_mc_out
                        for r_name, r_ext in _extents_for_inames(other_reds, mc, {}):
                            r_set = _rect_isl_set(
                                [(r_name, r_ext)], extra_params=term.sizes
                            )
                            dom_mc_red = dom_mc_red.align_params(r_set.get_space())
                            r_set = r_set.align_params(dom_mc_red.get_space())
                            dom_mc_red = dom_mc_red.flat_product(r_set)
                        mc_expr: Any = Reduction(
                            op="sum",
                            inames=other_reds,
                            domain=dom_mc_red,
                            body=m_center_term,
                            exactness=mc.red.exactness,
                            dtype=mc.red.dtype,
                        )
                    else:
                        mc_expr = m_center_term
                    _runs(
                        Stmt(
                            id=_fresh(f"{stmt.id}_mrow_mid"),
                            inames=mrow_inames,
                            domain=dom_mc_out,
                            assignee=Access(stmt.assignee.array, y_mid_idx),
                            expr=Add(
                                (
                                    _lanky_Subscript(
                                        Var(stmt.assignee.array), y_mid_idx
                                    ),
                                    mc_expr,
                                )
                            ),
                            kind="accumulate",
                            guard=_lanky_LogicalAnd(
                                (
                                    m_odd_guard,
                                    _lanky_Comparison(
                                        _lanky_Remainder(N_ext, 2), "==", 1
                                    ),
                                )
                            ),
                            where=stmt.where,
                            order=_next_order(),
                            exactness="approx",
                        ),
                        stmt,
                        mc.k_name,
                        k_mid_v,
                        "step",
                    )
        else:
            # Pure "even", "odd", or "alternating" column parity
            out_bounds_full = _extents_for_inames(stmt.inames, mc, {})
            red_bounds_half = _extents_for_inames(
                (*stmt.inames, *mc.red.inames), mc, {mc.j_name: H_j}
            )
            dom_out_full = _rect_isl_set(out_bounds_full, extra_params=term.sizes)
            dom_red_half = _rect_isl_set(red_bounds_half, extra_params=term.sizes)
            u_e_sub = (
                _lanky_Subscript(Var(u_e_name), mc.x_indices) if need_even else None
            )
            u_o_sub = (
                _lanky_Subscript(Var(u_o_name), mc.x_indices) if need_odd else None
            )

            if parity == "even":
                body = _make_product(
                    (_m_sub(mc.M_name, k_v, j_v), *mc.other_factors, u_e_sub)
                )
            elif parity == "odd":
                body = _make_product(
                    (_m_sub(mc.M_name, k_v, j_v), *mc.other_factors, u_o_sub)
                )
            else:
                sel = _loopty_Select(
                    _lanky_Comparison(_lanky_Remainder(k_v, 2), "==", 0),
                    u_e_sub,
                    u_o_sub,
                )
                body = _make_product(
                    (_m_sub(mc.M_name, k_v, j_v), *mc.other_factors, sel)
                )

            _runs(
                Stmt(
                    id=_fresh(f"{stmt.id}_sym"),
                    inames=stmt.inames,
                    domain=dom_out_full,
                    assignee=stmt.assignee,
                    expr=Reduction(
                        op="sum",
                        inames=mc.red.inames,
                        domain=dom_red_half,
                        body=body,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_own_order(stmt),
                ),
                stmt,
                mc.k_name,
                k_v,
                "whole",
            )
            if parity in ("even", "alternating") and not N_even_known:
                x_mid_idx = tuple(
                    H_j if ax_i == mc.x_j_ax else ix
                    for ax_i, ix in enumerate(mc.x_indices)
                )
                mid_term = _make_product(
                    (
                        _m_sub(mc.M_name, k_v, H_j),
                        *mc.other_factors,
                        _lanky_Subscript(Var(mc.X_name), x_mid_idx),
                    )
                )
                dom_mid = _rect_isl_set(
                    out_bounds_full, extra_params=term.sizes, odd_checks=(N_ext,)
                )
                if parity == "alternating":
                    # Only even k rows have non-zero center term
                    import islpy as isl

                    k_pos = dom_mid.find_dim_by_name(isl.dim_type.set, mc.k_name)
                    if k_pos >= 0:
                        k_even_set = isl.Set(
                            f"{{ [{', '.join(stmt.inames)}] : ({mc.k_name}) % 2 = 0 }}"
                        )
                        dom_mid = dom_mid.intersect(
                            k_even_set.align_params(dom_mid.get_space())
                        )
                if other_reds:
                    mc_red_bounds = _extents_for_inames(
                        (*stmt.inames, *other_reds), mc, {}
                    )
                    mid_expr = Reduction(
                        op="sum",
                        inames=other_reds,
                        domain=_rect_isl_set(
                            mc_red_bounds, extra_params=term.sizes, odd_checks=(N_ext,)
                        ),
                        body=mid_term,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    )
                else:
                    mid_expr = mid_term
                _runs(
                    Stmt(
                        id=_fresh(f"{stmt.id}_sym_mid"),
                        inames=stmt.inames,
                        domain=dom_mid,
                        assignee=stmt.assignee,
                        expr=Add(
                            (
                                _lanky_Subscript(
                                    Var(stmt.assignee.array), stmt.assignee.indices
                                ),
                                mid_expr,
                            )
                        ),
                        kind="accumulate",
                        guard=None,
                        where=stmt.where,
                        order=_own_order(stmt, 1),
                        exactness="approx",
                    ),
                    stmt,
                    mc.k_name,
                    k_v,
                    "step",
                )

    folded_name = f"{term.name}_fold_{axis_name}"
    folded_term = Term(
        name=folded_name,
        params=term.params,
        sizes=term.sizes,
        stmts=sequenced(new_stmts),
        post=None,
        reflected=term.reflected,
        temporaries=tuple(new_temporaries),
        # the new ones are the kernel's own arrays, as those of its body are
        scratch=(
            *term.scratch,
            *(made for made, _ in new_temporaries[len(term.temporaries) :]),
        ),
        scoped_temporaries=term.scoped_temporaries,
        offsets=term.offsets,
        where=term.where,
        tables=term.tables,
        binders=tuple(new_binders),
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )

    halves = {made for made, _ in new_temporaries[len(term.temporaries) :]}
    for made in new_stmts:
        if made.assignee.array in halves:
            origins[made.id] = rewrites.Added("the even or odd half of a factor")
    text = f"fold_symmetric({axis_name!r}, parity={parity!r})"
    record = rewrites.kept(
        term,
        folded_term,
        text,
        origins,
        arrays=tuple((name, "a half of a factor") for name in sorted(halves)),
    )
    rewrites.rewritten(
        term,
        folded_term,
        record,
        schedule=schedule,
        recipe=("fold_symmetric", (axis_name,), {"parity": parity}),
    )
    said = {
        "term": None,
        "where": term.where or "<fold_symmetric>",
        "owner": folded_name,
    }
    evidence = rewrites.evidence_of(folded_term)
    left = len(evidence.facts) - evidence.proved
    cells = Fact(
        id=f"fold-symmetric-cells:{term.name}:{axis_name}:{parity}",
        kind="fold-symmetric-cells",
        statement=(
            f"{folded_name} stores into the cells {term.name} stores into, and each "
            "read sees the store it saw before"
        ),
        status=Status.ASSUMED if left else Status.DECIDED,
        decided_by=None if left else "isl",
        provenance={
            "oracle": "isl",
            **({"reason": f"isl left {left} of the checks undecided"} if left else {}),
            "verified_obligations": evidence.proved,
        },
        **said,
    )

    from loopty.verify.same_values import compare

    seen = compare(
        term,
        folded_term,
        adjust=lambda given: _call_symmetrise(given, guards),
        slack=64 * max(guard.rtol for guard in guards),
    )
    if seen.runs and not seen.agree:
        raise IllegalCast(
            f"fold_symmetric({axis_name!r}, parity={parity!r}) made a kernel that "
            f"differs from {term.name} by {seen.worst:.1e} on a matrix with the "
            "symmetry. Please report it, and leave the step out"
        )
    words = (
        f"compared on {seen.runs} drawn inputs with the symmetry, largest difference "
        f"{seen.worst:.1e}, and not proved"
        if seen.runs
        else f"assumed, and not compared: {seen.reason}"
    )
    matrices = [g.matrix_name for g in guards]
    fact = Fact(
        id=f"fold-symmetric:{term.name}:{axis_name}:{parity}",
        kind="fold-symmetric",
        statement=(
            f"for {', '.join(matrices)} with the {parity} symmetry, the half sums "
            f"over {axis_name} of {folded_name} give what {term.name} does: {words}"
        ),
        status=Status.TESTED if seen.runs else Status.ASSUMED,
        decided_by="random numbers" if seen.runs else None,
        provenance={
            "oracle": "random numbers",
            ("detail" if seen.runs else "reason"): words,
            "axis": axis_name,
            "parity": parity,
            "matrices": matrices,
            "verified_residuals": verified_residuals,
            "compared_inputs": seen.runs,
            "max_difference": seen.worst,
        },
        **said,
    )
    return folded_term, tuple(guards), (cells, fact)


def fold_symmetric_schedule(
    schedule: Schedule,
    axis: Any,
    *,
    parity: str = "even_odd",
    matrix: Any = None,
    rtol: float | None = None,
    atol: float | None = None,
) -> Schedule:
    """Apply checked even/odd centrosymmetric folding along ``axis`` on ``schedule``."""
    from loopty.ir.handles import Loop
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast, _called_at

    taken = schedule._history[schedule.__dict__.get("_term_steps", 0) :]
    if taken:
        raise IllegalCast(
            f"fold_symmetric({axis!r}) comes after {taken[0]}: algebraic folding "
            "rewrites the contraction term, so apply .fold_symmetric(...) "
            f"before {taken[0]}"
        )

    if isinstance(axis, str):
        axis_name = axis
    elif isinstance(axis, Loop):
        axis_name = (
            axis.made
            if axis.made is not None
            else (axis.binder.name if axis.binder is not None else str(axis))
        )
    else:
        axis_name = getattr(axis, "name", str(axis))

    folded_term, new_guards, facts = _fold_symmetric_term(
        schedule._term,
        axis_name,
        parity=parity,
        matrix=matrix,
        examples=schedule._examples,
        rtol=rtol,
        atol=atol,
        schedule=schedule,
    )
    out = rewrites.scheduled(
        schedule,
        rewrites.made_kernel(
            folded_term, schedule._source, f"fold_symmetric({axis_name})"
        ),
    )

    prev_meta: SymmetricFoldMeta | None = schedule.__dict__.get("_symmetric_fold_meta")
    prev_guards: tuple[SymmetryGuard, ...] = schedule.__dict__.get(
        "_symmetry_guards", ()
    )
    all_guards = (*prev_guards, *new_guards)
    if prev_meta is not None:
        meta = SymmetricFoldMeta(
            folded_axes=(*prev_meta.folded_axes, axis_name),
            matrices=(*prev_meta.matrices, *(g.matrix_name for g in new_guards)),
            parities=(*prev_meta.parities, parity),
            guards=all_guards,
            facts=(*prev_meta.facts, *facts),
        )
    else:
        meta = SymmetricFoldMeta(
            folded_axes=(axis_name,),
            matrices=tuple(g.matrix_name for g in new_guards),
            parities=(parity,),
            guards=all_guards,
            facts=facts,
        )

    recipe = ("fold_symmetric", (axis_name,), {"parity": parity})
    text = f"fold_symmetric({axis_name!r}, parity={parity!r})"
    out._first_source = schedule._first_source
    out._made_at = schedule._made_at
    out._history = (*schedule._history, text)
    out._steps = (*schedule._steps, recipe)
    out._steps_at = (*schedule._steps_at, _called_at())
    out._term_steps = out._source_steps = len(out._steps)
    out._facts = (*schedule._facts, *facts)
    out._symmetry_guards = all_guards
    out._symmetric_fold_meta = meta
    if schedule._examples is not None:
        out._examples = dict(schedule._examples)
    return out
