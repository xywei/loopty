# SPDX-License-Identifier: MIT
"""Transformed polyhedral schedule -> LIR lowering (zero loopy imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty.ir.lir.affine import (
    _build_affine_expr,
    _conjoin,
    _const_trip_upper,
)
from loopty.ir.lir.lower_term import (
    _aff_constraint_to_cond,
    _aff_to_components,
    _TermLowerer,
)
from loopty.ir.lir.nodes import (
    LIRBinary,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRSelect,
    LIRStmt,
    LIRUnary,
    LIRVar,
)
from loopty.ir.lir.passes import optimize_lir
from loopty.ir.lir.types import BOOL, I64, LIRType

if TYPE_CHECKING:
    from loopty.ir.term import Term

def _isl_aff_to_lir(
    aff: Any,
    p_names: Sequence[str],
    s_names: Sequence[str],
) -> LIRExpr:
    """Convert an ``isl.Aff`` (with optional floor-div terms) to an ``i64`` expr."""
    import islpy as isl

    denom = int(aff.get_denominator_val().to_python())
    # Scale by denominator so coefficients are exact integers.
    scaled = (
        aff.scale_val(isl.Val.int_from_si(aff.get_ctx(), denom))
        if denom != 1
        else aff
    )

    cst = int(scaled.get_constant_val().to_python())
    pos_parts: list[LIRExpr] = []
    neg_parts: list[LIRExpr] = []

    def _add_term(coeff: int, expr: LIRExpr) -> None:
        if coeff == 0:
            return
        if coeff == 1:
            pos_parts.append(expr)
        elif coeff == -1:
            neg_parts.append(expr)
        elif coeff > 0:
            pos_parts.append(LIRBinary("*", LIRConst(coeff, I64), expr, I64))
        else:
            neg_parts.append(LIRBinary("*", LIRConst(-coeff, I64), expr, I64))

    for p_idx, pname in enumerate(p_names):
        c = int(scaled.get_coefficient_val(isl.dim_type.param, p_idx).to_python())
        _add_term(c, LIRVar(pname, I64))
    for d_idx, sname in enumerate(s_names):
        c = int(scaled.get_coefficient_val(isl.dim_type.in_, d_idx).to_python())
        _add_term(c, LIRVar(sname, I64))
    for k in range(scaled.dim(isl.dim_type.div)):
        c = int(scaled.get_coefficient_val(isl.dim_type.div, k).to_python())
        if c != 0:
            div_expr = _isl_aff_to_lir(scaled.get_div(k), p_names, s_names)
            _add_term(c, div_expr)

    if cst > 0:
        pos_parts.append(LIRConst(cst, I64))
    elif cst < 0:
        neg_parts.append(LIRConst(-cst, I64))

    if not pos_parts and not neg_parts:
        num_expr: LIRExpr = LIRConst(0, I64)
    else:
        expr: LIRExpr | None = None
        for part in pos_parts:
            expr = part if expr is None else LIRBinary("+", expr, part, I64)
        if expr is None:
            first = neg_parts[0]
            if isinstance(first, LIRConst):
                expr = LIRConst(-int(first.value), I64)
            else:
                expr = LIRUnary("-", first, I64)
            for part in neg_parts[1:]:
                expr = LIRBinary("-", expr, part, I64)
        else:
            for part in neg_parts:
                expr = LIRBinary("-", expr, part, I64)
        num_expr = expr

    if denom == 1:
        return num_expr
    return LIRBinary("//", num_expr, LIRConst(denom, I64), I64)


def _isl_set_to_cond(
    dom: Any,
    p_names: Sequence[str],
    s_names: Sequence[str],
) -> LIRExpr | None:
    """Convert an ``isl.Set`` to a boolean ``LIRExpr`` guard (``None`` if universal)."""
    import islpy as isl

    if type(dom).__module__.split(".")[0] == "namedisl":
        dom = dom.as_isl()
    if dom.is_empty():
        return LIRConst(False, BOOL)
    disjoint = dom.make_disjoint().coalesce()
    basic_sets = disjoint.get_basic_sets()
    if not basic_sets:
        return LIRConst(False, BOOL)

    bs_conds: list[LIRExpr] = []
    for bs in basic_sets:
        n_param = bs.dim(isl.dim_type.param)
        n_set = bs.dim(isl.dim_type.set)
        bp = [
            bs.get_dim_name(isl.dim_type.param, p) or p_names[p]
            for p in range(n_param)
        ]
        bsn = [
            bs.get_dim_name(isl.dim_type.set, d) or s_names[d]
            for d in range(n_set)
        ]
        c_list: list[LIRExpr] = []
        for c in bs.get_constraints():
            aff = c.get_aff()
            if aff.dim(isl.dim_type.div) == 0:
                cond = _aff_constraint_to_cond(aff, c.is_equality(), bp, bsn)
            else:
                lhs = _isl_aff_to_lir(aff, bp, bsn)
                op = "==" if c.is_equality() else ">="
                cond = LIRBinary(op, lhs, LIRConst(0, I64), BOOL)
            if cond is not None:
                c_list.append(cond)
        if not c_list:
            # Universal basic set => whole union is universally true.
            return None
        conj = _conjoin(c_list)
        if conj is not None:
            bs_conds.append(conj)

    if not bs_conds:
        return None
    acc = bs_conds[0]
    for nxt in bs_conds[1:]:
        acc = LIRBinary("||", acc, nxt, BOOL)
    return acc


def _isl_pw_aff_to_lir(
    pw_aff: Any,
    p_names: Sequence[str],
    s_names: Sequence[str],
) -> LIRExpr:
    """Convert an ``isl.PwAff`` into an ``LIRExpr`` (using ``LIRSelect`` if needed)."""
    pieces: list[tuple[Any, Any]] = []
    pw_aff.foreach_piece(lambda dom, aff: pieces.append((dom, aff)))
    if not pieces:
        return LIRConst(0, I64)
    if len(pieces) == 1:
        return _isl_aff_to_lir(pieces[0][1], p_names, s_names)
    expr = _isl_aff_to_lir(pieces[-1][1], p_names, s_names)
    for dom, aff in reversed(pieces[:-1]):
        val = _isl_aff_to_lir(aff, p_names, s_names)
        cond = _isl_set_to_cond(dom, p_names, s_names)
        if cond is None:
            expr = val
        else:
            expr = LIRSelect(cond, val, expr, I64)
    return expr


def _extract_dim_bounds(
    bs: Any,
    dim_idx: int,
    p_names: Sequence[str],
    level_s_names: Sequence[str],
) -> tuple[LIRExpr, LIRExpr, list[LIRExpr], int | None, int | None]:
    """Extract ``(start, stop, extra_guards, min_const, max_const)`` for ``dim_idx``."""
    import islpy as isl

    lbs: list[LIRExpr] = []
    ubs_excl: list[LIRExpr] = []
    extra_guards: list[LIRExpr] = []
    iname = level_s_names[dim_idx]

    for c in bs.get_constraints():
        aff = c.get_aff()
        ck = int(aff.get_coefficient_val(isl.dim_type.in_, dim_idx).to_python())
        if ck == 0:
            continue

        if aff.dim(isl.dim_type.div) > 0:
            # Check whether any div depends on dim_idx; if not, keep as affine expr.
            for k in range(aff.dim(isl.dim_type.div)):
                d_aff = aff.get_div(k)
                dc = int(
                    d_aff.get_coefficient_val(isl.dim_type.in_, dim_idx).to_python()
                )
                if dc != 0:
                    raise NotImplementedError(
                        f"Div constraint involving loop variable {iname!r} "
                        f"is not yet lowered: {c}"
                    )
            # rest = aff - ck * iname
            rest_aff = aff.set_coefficient_si(isl.dim_type.in_, dim_idx, 0)
            rest_expr = _isl_aff_to_lir(rest_aff, p_names, level_s_names)
            if c.is_equality():
                # ck * i + rest == 0 => i = -rest / ck
                neg_rest = LIRUnary("-", rest_expr, I64) if ck > 0 else rest_expr
                denom = abs(ck)
                if denom == 1:
                    lbs.append(neg_rest)
                    ubs_excl.append(LIRBinary("+", neg_rest, LIRConst(1, I64), I64))
                else:
                    lb = LIRBinary("//", neg_rest, LIRConst(denom, I64), I64)
                    lbs.append(lb)
                    ubs_excl.append(LIRBinary("+", lb, LIRConst(1, I64), I64))
                    extra_guards.append(
                        LIRBinary(
                            "==",
                            LIRBinary("%", neg_rest, LIRConst(denom, I64), I64),
                            LIRConst(0, I64),
                            BOOL,
                        )
                    )
            elif ck > 0:
                neg_rest = LIRUnary("-", rest_expr, I64)
                if ck == 1:
                    lbs.append(neg_rest)
                else:
                    lbs.append(
                        LIRBinary(
                            "//",
                            LIRBinary("+", neg_rest, LIRConst(ck - 1, I64), I64),
                            LIRConst(ck, I64),
                            I64,
                        )
                    )
            else:
                d = -ck
                if d == 1:
                    ubs_excl.append(LIRBinary("+", rest_expr, LIRConst(1, I64), I64))
                else:
                    ubs_excl.append(
                        LIRBinary(
                            "+",
                            LIRBinary("//", rest_expr, LIRConst(d, I64), I64),
                            LIRConst(1, I64),
                            I64,
                        )
                    )
            continue

        cst, rest_terms = _aff_to_components(
            aff, p_names, level_s_names, skip_set_dim=dim_idx
        )
        if c.is_equality():
            if ck > 0:
                num_cst = -cst
                num_terms = [(-coeff, nm) for coeff, nm in rest_terms]
                denom = ck
            else:
                num_cst = cst
                num_terms = rest_terms
                denom = -ck
            if denom == 1:
                lbs.append(_build_affine_expr(num_cst, num_terms))
                ubs_excl.append(_build_affine_expr(num_cst + 1, num_terms))
            else:
                num_expr = _build_affine_expr(num_cst, num_terms)
                lb = LIRBinary("//", num_expr, LIRConst(denom, I64), I64)
                lbs.append(lb)
                ubs_excl.append(LIRBinary("+", lb, LIRConst(1, I64), I64))
                extra_guards.append(
                    LIRBinary(
                        "==",
                        LIRBinary("%", num_expr, LIRConst(denom, I64), I64),
                        LIRConst(0, I64),
                        BOOL,
                    )
                )
        elif ck > 0:
            neg_cst = -cst
            neg_terms = [(-coeff, nm) for coeff, nm in rest_terms]
            if ck == 1:
                lbs.append(_build_affine_expr(neg_cst, neg_terms))
            else:
                num_expr = _build_affine_expr(neg_cst + ck - 1, neg_terms)
                lbs.append(LIRBinary("//", num_expr, LIRConst(ck, I64), I64))
        else:
            d = -ck
            if d == 1:
                ubs_excl.append(_build_affine_expr(cst + 1, rest_terms))
            else:
                num_expr = _build_affine_expr(cst, rest_terms)
                ubs_excl.append(
                    LIRBinary(
                        "+",
                        LIRBinary("//", num_expr, LIRConst(d, I64), I64),
                        LIRConst(1, I64),
                        I64,
                    )
                )

    if not lbs or not ubs_excl:
        raise ValueError(f"Unbounded loop dimension {iname!r} in ISL domain: {bs}")

    start_expr = lbs[0]
    for lb in lbs[1:]:
        start_expr = LIRBinary("max", start_expr, lb, I64)

    stop_expr = ubs_excl[0]
    for ub in ubs_excl[1:]:
        stop_expr = LIRBinary("min", stop_expr, ub, I64)

    # Extract static constant [min_v, max_v] bounds when ISL can bound dim_idx.
    min_const: int | None = None
    max_const: int | None = None
    try:
        full_set = isl.Set.from_basic_set(bs)
        lo_val = full_set.dim_min_val(dim_idx)
        hi_val = full_set.dim_max_val(dim_idx)
        if lo_val.is_int():
            min_const = int(lo_val.to_python())
        if hi_val.is_int():
            max_const = int(hi_val.to_python())
    except Exception:  # noqa: BLE001 - symbolic bounds simply have None
        pass

    return start_expr, stop_expr, extra_guards, min_const, max_const


def _stmt_read_arrays(stmt: Any) -> set[str]:
    """Return every array name read by ``stmt`` (excluding its write target)."""
    from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
    from loopty.ir.term import Access, Reduction

    found: set[str] = set()

    def _walk(node: Any) -> None:
        if node is None or isinstance(node, (bool, int, float, str)):
            return
        if isinstance(node, VAR_TYPES):
            return
        if isinstance(node, Access):
            found.add(node.array)
            for sub in node.indices:
                _walk(sub)
            return
        if isinstance(node, SUBSCRIPT_TYPES):
            if isinstance(node.aggregate, VAR_TYPES):
                found.add(node.aggregate.name)
            idx = node.index
            for sub in (idx if isinstance(idx, tuple) else (idx,)):
                _walk(sub)
            return
        if isinstance(node, Reduction):
            _walk(node.body)
            _walk(node.clause)
            return
        for attr in ("children", "arguments", "parameters"):
            kids = getattr(node, attr, None)
            if callable(kids):
                kids = kids()
            if kids is not None:
                for k in kids:
                    _walk(k)
        for attr in (
            "operand",
            "argument",
            "child",
            "numerator",
            "denominator",
            "base",
            "exponent",
            "left",
            "right",
            "condition",
            "then",
            "else_",
        ):
            sub = getattr(node, attr, None)
            if sub is not None:
                _walk(sub)

    for idx in stmt.assignee.indices:
        _walk(idx)
    _walk(stmt.expr)
    _walk(stmt.guard)
    return found



class _MinimalSpecLowerer(_TermLowerer):
    """Minimal zero-``loopy`` ISL-reindex lowerer for standalone ``LIRScheduleSpec``.

    All real Loopty :class:`~loopty.schedule.Schedule` objects lower through
    ``loopy -> LIRTarget``
    (:func:`~loopty.backends.lir_target.compose.lower_loopy_to_lir`).
    This compact fallback handles simple tiled/reordered/tagged ``LIRScheduleSpec``
    snapshots in processes that explicitly block ``loopy`` imports.
    """

    def __init__(
        self,
        term: Term,
        *,
        layout_coords: Mapping[str, tuple[str, ...]],
        order: Sequence[str],
        domains: Mapping[str, Any],
        reindex: Any | None = None,
        origin_stmt_ids: Sequence[str] | None = None,
        origin_coords: Mapping[str, tuple[str, ...]] | None = None,
        ordered_stmt_ids: Sequence[str] | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(term)
        self.layout_coords = dict(layout_coords)
        self.order = tuple(order)
        self.domains = dict(domains)
        self.reindex = reindex
        self.origin_stmt_ids = (
            tuple(origin_stmt_ids)
            if origin_stmt_ids is not None
            else tuple(s.id for s in term.stmts)
        )
        self.origin_coords = (
            dict(origin_coords)
            if origin_coords is not None
            else {s.id: tuple(s.inames) for s in term.stmts}
        )
        self.ordered_stmt_ids = (
            tuple(ordered_stmt_ids)
            if ordered_stmt_ids is not None
            else tuple(s.id for s in term.stmts)
        )
        self.tags = dict(tags) if tags is not None else {}
        self._var_subst: dict[str, LIRExpr] = {}

    def _lower_expr(
        self,
        expr: Any,
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
        *,
        target_type: LIRType | None = None,
    ) -> LIRExpr:
        from loopty.ir.expr import VAR_TYPES

        if isinstance(expr, VAR_TYPES) and expr.name in self._var_subst:
            val = self._var_subst[expr.name]
            if target_type is not None and val.dtype.scalar != target_type.scalar:
                return LIRCast(val, target_type)
            return val
        return super()._lower_expr(
            expr, outer_inames, prelude, target_type=target_type
        )

    def _build_stmt_nest(self, stmt: Any) -> list[LIRStmt]:
        import islpy as isl

        sid = stmt.id
        orig_c = tuple(self.origin_coords.get(sid, stmt.inames))
        new_c = tuple(self.layout_coords.get(sid, orig_c))
        dom_orig = self.domains.get(sid, stmt.domain)
        if type(dom_orig).__module__.split(".")[0] == "namedisl":
            dom_orig = dom_orig.as_isl()
        nest = tuple(v for v in self.order if v in new_c) + tuple(
            v for v in new_c if v not in self.order
        )
        p_names = tuple(
            dom_orig.get_dim_name(isl.dim_type.param, p) or f"_p{p}"
            for p in range(dom_orig.dim(isl.dim_type.param))
        )

        var_subst: dict[str, LIRExpr] = {}
        if self.reindex is not None and sid in self.origin_stmt_ids:
            s_idx = self.origin_stmt_ids.index(sid)
            w_orig = max((len(c) for c in self.origin_coords.values()), default=0)
            e_orig = _embed_isl_set(dom_orig, s_idx, w_orig)
            m = self.reindex.intersect_domain(e_orig)
            w_out = m.dim(isl.dim_type.out)
            k_new = len(new_c)
            m = m.project_out(isl.dim_type.out, 0, 1)
            if w_out - 1 > k_new:
                m = m.project_out(isl.dim_type.out, k_new, (w_out - 1) - k_new)
            m = m.project_out(isl.dim_type.in_, 0, 1)
            if w_orig > len(orig_c):
                m = m.project_out(isl.dim_type.in_, len(orig_c), w_orig - len(orig_c))
            for idx, nm in enumerate(orig_c):
                m = m.set_dim_name(isl.dim_type.in_, idx, nm)
            for idx, nm in enumerate(new_c):
                m = m.set_dim_name(isl.dim_type.out, idx, nm)
            if new_c != nest:
                m = m.apply_range(_perm_map(new_c, nest))
            dom_nest = m.range().coalesce()
            inv = m.reverse()
            for idx, orig_nm in enumerate(orig_c):
                pa = inv.dim_max(idx)
                var_subst[orig_nm] = _isl_pw_aff_to_lir(pa, p_names, nest)
        else:
            dom_nest = (
                _permute_set_dims(dom_orig, orig_c, nest)
                if orig_c != nest
                else dom_orig
            )
            for orig_nm, new_nm in zip(orig_c, new_c):
                if orig_nm != new_nm:
                    var_subst[orig_nm] = LIRVar(new_nm, I64)

        saved_subst = self._var_subst
        saved_vars = dict(self.var_types)
        self._var_subst = var_subst
        for nm in nest:
            self.var_types[nm] = I64
        try:
            body_stmts = self._lower_stmt_body(stmt, active_inames=nest)
        finally:
            self._var_subst = saved_subst
            self.var_types = saved_vars

        bs_list = dom_nest.make_disjoint().coalesce().get_basic_sets()
        if not bs_list:
            return []
        bs = bs_list[0]
        cur: tuple[LIRStmt, ...] = tuple(body_stmts)
        for lvl in range(len(nest) - 1, -1, -1):
            iname = nest[lvl]
            proj = bs
            if lvl + 1 < len(nest):
                proj = proj.project_out(
                    isl.dim_type.set, lvl + 1, len(nest) - (lvl + 1)
                )
            start_e, stop_e, extra_g, min_c, max_c = _extract_dim_bounds(
                proj, lvl, p_names, nest[: lvl + 1]
            )
            inner = cur
            if extra_g:
                gc = _conjoin(extra_g)
                if gc is not None:
                    inner = (LIRIf(gc, inner, (), uniform=False),)
            tag = self.tags.get(iname, "")
            parallel = False
            schedule_policy: str | None = None
            schedule_chunk: int | None = None
            if tag in ("threads", "parallel", "omp"):
                parallel = True
            elif isinstance(tag, str) and tag.startswith("threads:"):
                parts = tag.split(":")
                if len(parts) in (2, 3) and parts[1] in (
                    "static",
                    "dynamic",
                    "guided",
                    "worksteal",
                ):
                    parallel = True
                    schedule_policy = parts[1]
                    if len(parts) == 3 and parts[2].isdigit():
                        schedule_chunk = int(parts[2])
            lanes = 4 if tag in ("lanes", "simd", "vectorize", "vec") else 1
            unroll: int | None = None
            if tag == "unr":
                unroll = (
                    (max_c - min_c + 1)
                    if (min_c is not None and max_c is not None and max_c >= min_c)
                    else (_const_trip_upper(start_e, stop_e) or 4)
                )
            elif isinstance(tag, str) and tag.startswith("unroll:"):
                unroll = int(tag.split(":", 1)[1])
            cur = (
                LIRFor(
                    var=iname,
                    start=start_e,
                    stop=stop_e,
                    step=LIRConst(1, I64),
                    body=inner,
                    parallel=parallel,
                    unroll=unroll,
                    vector_lanes=lanes,
                    schedule_policy=schedule_policy,
                    schedule_chunk=schedule_chunk,
                ),
            )
        return list(cur)

    def lower(self) -> LIRKernel:
        from loopty.ir.lir.passes import sink_private_allocs_into_parallel_loops

        params, allocs = self._build_params_and_allocs()
        by_id = {s.id: s for s in self.term.stmts}
        stmts_out: list[LIRStmt] = list(allocs)
        for sid in self.ordered_stmt_ids:
            if sid in by_id:
                stmts_out.extend(self._build_stmt_nest(by_id[sid]))
        param_scalars = frozenset(p.name for p in params if not p.is_buffer)
        body = sink_private_allocs_into_parallel_loops(
            tuple(stmts_out), outer_vars=param_scalars
        )
        return LIRKernel(
            name=self.term.name,
            params=tuple(params),
            body=body,
            return_type=None,
        )


def _embed_isl_set(domain: Any, stmt_idx: int, width: int) -> Any:
    """Embed a statement's ``isl.Set`` into the uniform ``[s, x0..x_{w-1}]`` space."""
    import islpy as isl

    k = domain.dim(isl.dim_type.set)
    in_names = [f"i{j}" for j in range(k)]
    out_names = ["s", *(f"x{j}" for j in range(width))]
    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=in_names, out=out_names
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    c0 = isl.Constraint.equality_alloc(ls).set_coefficient_val(
        isl.dim_type.out, 0, 1
    ).set_constant_val(-stmt_idx)
    bmap = bmap.add_constraint(c0)
    for j in range(k):
        cj = (
            isl.Constraint.equality_alloc(ls)
            .set_coefficient_val(isl.dim_type.out, j + 1, 1)
            .set_coefficient_val(isl.dim_type.in_, j, -1)
        )
        bmap = bmap.add_constraint(cj)
    for j in range(k, width):
        cj = isl.Constraint.equality_alloc(ls).set_coefficient_val(
            isl.dim_type.out, j + 1, 1
        )
        bmap = bmap.add_constraint(cj)
    return domain.apply(isl.Map.from_basic_map(bmap))


def _perm_map(src_names: Sequence[str], dst_names: Sequence[str]) -> Any:
    """Build an ``isl.Map`` permuting dimensions from ``src_names`` to ``dst_names``."""
    import islpy as isl

    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=list(src_names), out=list(dst_names)
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    src_pos = {nm: i for i, nm in enumerate(src_names)}
    for out_idx, nm in enumerate(dst_names):
        c = (
            isl.Constraint.equality_alloc(ls)
            .set_coefficient_val(isl.dim_type.out, out_idx, 1)
            .set_coefficient_val(isl.dim_type.in_, src_pos[nm], -1)
        )
        bmap = bmap.add_constraint(c)
    return isl.Map.from_basic_map(bmap)


def _permute_set_dims(
    dom: Any, src_names: Sequence[str], dst_names: Sequence[str]
) -> Any:
    """Permute set dimensions of ``dom`` from ``src_names`` to ``dst_names``."""
    return dom.apply(_perm_map(src_names, dst_names)).coalesce()


def lower_transformed_term_to_lir(
    term: Term,
    *,
    layout_coords: Mapping[str, tuple[str, ...]],
    order: Sequence[str],
    domains: Mapping[str, Any],
    reindex: Any | None = None,
    origin_stmt_ids: Sequence[str] | None = None,
    origin_coords: Mapping[str, tuple[str, ...]] | None = None,
    ordered_stmt_ids: Sequence[str] | None = None,
    tags: Mapping[str, str] | None = None,
    windows: Mapping[str, Any] | None = None,
    gone: Sequence[str] | frozenset[str] = (),
    sums: Mapping[str, tuple[str, ...]] | None = None,
    reduction_splits: Sequence[tuple[str, str, str, int]] = (),
    optimize: bool = True,
) -> LIRKernel:
    """Lower a lightweight zero-``loopy`` ``LIRScheduleSpec`` to :class:`LIRKernel`.

    Real transformed :class:`~loopty.schedule.Schedule` objects lower through
    ``loopy -> LIRTarget`` via :func:`~loopty.backends.lir_lower.lower_schedule_to_lir`.
    """
    if windows or gone or sums or reduction_splits:
        raise NotImplementedError(
            "Contracted windows, eliminated statements, and reduction splits "
            "require lowering a Schedule through loopy -> LIRTarget via "
            "lower_schedule_to_lir(schedule)."
        )
    kernel = _MinimalSpecLowerer(
        term,
        layout_coords=layout_coords,
        order=order,
        domains=domains,
        reindex=reindex,
        origin_stmt_ids=origin_stmt_ids,
        origin_coords=origin_coords,
        ordered_stmt_ids=ordered_stmt_ids,
        tags=tags,
    ).lower()
    if optimize:
        kernel = optimize_lir(kernel)
    return kernel
