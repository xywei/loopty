"""Split-reduce streaming rewrite (``split_reduce_term``) and term listing."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import islpy as isl
from lanky.ir import Add, Call, Product, Subscript, Var
from lanky.terms import init_args

from loopty.ir.expr import EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term
from loopty.schedule.streaming.helpers import (
    AFTER_LAST,
    BEFORE_FIRST,
    EACH_BLOCK,
    IllegalStreaming,
    SplitReduce,
    State,
    Walk,
    _block_extent,
    _condition_at,
    _constrained,
    _constraints_text,
    _dense_arr,
    _describe_if_statable_term,
    _dims,
    _exp,
    _factors,
    _fresh,
    _is_exp,
    _is_number,
    _meet,
    _minus,
    _over,
    _pieces,
    _pinned,
    _product,
    _rename_set_dims,
    _replanted,
    _same,
    _shifted,
    _shown,
    _spelled_of,
    _sub,
    _taken,
    _union_hull,
)
from loopty.schedule.streaming.running import (
    _refuse_gaps,
    output_instances,
)
from loopty.verify.rewriting import Kept


def _sub_t_to_pq(expr: Any, t: str, p: str, q: str, parts: int) -> Any:
    """Substitute ``t -> parts * q + p`` in ``expr`` (excluding reduction binders)."""
    from loopty.verify.hypotheses import substitute

    t_expr = (
        Add((Product((parts, Var(q))), Var(p)))
        if parts > 1
        else Add((Var(q), Var(p)))
    )

    def visit(node: Any) -> Any:
        if isinstance(node, Reduction):
            return dataclasses.replace(node, body=visit(node.body))
        if isinstance(node, VAR_TYPES) and node.name == t:
            return t_expr
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            items = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        if isinstance(node, tuple):
            items = tuple(visit(item) for item in node)
            same = all(a is b for a, b in zip(items, node, strict=True))
            return node if same else items
        return node

    _ = substitute
    return visit(expr)


def _slice_domain(
    domain: isl.Set,
    t: str,
    p: str,
    q: str,
    parts: int,
    target_dims: Sequence[str],
) -> isl.Set:
    """Pull ``domain`` (over ``t``) back along ``t = parts * q + p``."""
    cur_dims = _dims(domain)
    extra = [d for d in (p, q, t) if d not in cur_dims]
    lifted = _over(domain, (*cur_dims, *extra))
    lifted = _constrained(
        lifted, f"0 <= {p} < {parts} and {t} = {parts} * {q} + {p}"
    )
    return _over(lifted, target_dims).coalesce()


def _resolve_split_keep(
    walk: Walk,
    keep: Any,
    taken: set[str],
    term_name: str,
    text: str,
) -> tuple[dict[str, str], str | None]:
    """Resolve partial accumulator names for Stage 1 of :func:`split_reduce_term`."""
    state_names = tuple(state.name for state in walk.states)
    offset_name = walk.offset.name if walk.offset is not None else None
    part_map: dict[str, str] = {}
    offset_part: str | None = None

    existing = set(taken)
    fresh_pool = set(taken)

    if keep is None:
        for sname in state_names:
            part_map[sname] = _fresh(f"{sname}_part", fresh_pool)
        if offset_name is not None:
            offset_part = _fresh(f"{offset_name}_part", fresh_pool)
    elif isinstance(keep, Mapping):
        for sname in state_names:
            if sname in keep:
                part_map[sname] = keep[sname]
            else:
                part_map[sname] = _fresh(f"{sname}_part", fresh_pool)
        if offset_name is not None:
            offset_part = (
                keep[offset_name]
                if offset_name in keep
                else _fresh(f"{offset_name}_part", fresh_pool)
            )
        unknown = set(keep) - set(state_names) - (
            {offset_name} if offset_name is not None else set()
        )
        if unknown:
            raise IllegalStreaming(
                f"{text}: keep= names unknown state(s) {', '.join(sorted(unknown))}"
            )
    else:
        names = (keep,) if isinstance(keep, str) else tuple(keep)
        if offset_name is not None:
            if len(names) == len(state_names) + 1:
                for sname, pname in zip(state_names, names[:-1], strict=True):
                    part_map[sname] = pname
                offset_part = names[-1]
            elif len(names) == len(state_names):
                for sname, pname in zip(state_names, names, strict=True):
                    part_map[sname] = pname
                offset_part = _fresh(f"{offset_name}_part", fresh_pool)
            else:
                raise IllegalStreaming(
                    f"{text}: keep= expects {len(state_names)} or "
                    f"{len(state_names) + 1} names (for {', '.join(state_names)}"
                    f" and optionally {offset_name}), got {len(names)}"
                )
        else:
            if len(names) != len(state_names):
                raise IllegalStreaming(
                    f"{text}: keep= expects {len(state_names)} name(s) for "
                    f"{', '.join(state_names)}, got {len(names)}"
                )
            for sname, pname in zip(state_names, names, strict=True):
                part_map[sname] = pname

    all_names = [part_map[s] for s in state_names]
    if offset_part is not None:
        all_names.append(offset_part)
    for pname in all_names:
        if not isinstance(pname, str) or not pname.isidentifier():
            raise IllegalStreaming(
                f"{text}: keep= names partial output arrays, and {pname!r} is no name"
            )
        if pname in existing or all_names.count(pname) > 1:
            raise IllegalStreaming(
                f"{text}: keep= names new arrays, and {term_name} has a {pname} already"
            )
    taken.update(all_names)
    return part_map, offset_part


def split_reduce_term(
    term: Term,
    walk: Walk,
    parts: int,
    keep: Any,
    text: str,
    where: str,
    made_by: str,
) -> tuple[Term, SplitReduce, tuple[Kept, ...]]:
    """Split a streaming walk into ``parts`` parallel slices plus an associative m..."""
    from loopty.ir.term import Binder, Callsite
    from loopty.verify.hypotheses import substitute

    if isinstance(parts, bool) or not isinstance(parts, int) or parts < 1:
        raise IllegalStreaming(
            f"{text}: parts= must be a positive integer, got {parts!r}"
        )

    stmts_by_id = {stmt.id: stmt for stmt in term.stmts}
    taken = _taken(term)
    part_map, offset_part = _resolve_split_keep(walk, keep, taken, term.name, text)

    t = walk.t
    rows = walk.rows
    rest = walk.rest
    p = _fresh("p", taken)
    q = _fresh("q", taken)
    stage1_walk = (*rows, p, q, *rest)
    stage1_row_loops = (*rows, p, q)

    first_any = stmts_by_id[walk.states[0].start[0]]
    spelled_old = dict(zip(first_any.inames, first_any.spelled, strict=False))
    spelled_s1 = {**spelled_old, p: "p", q: "q"}

    # Partition walk.blocks into parts disjoint slices: t = parts * q + p.
    slice_blocks = _slice_domain(walk.blocks, t, p, q, parts, stage1_walk)
    slice_first = slice_blocks.subtract(
        _shifted(slice_blocks, q, 1).intersect(slice_blocks)
    ).coalesce()
    slice_last = slice_blocks.subtract(
        _shifted(slice_blocks, q, -1).intersect(slice_blocks)
    ).coalesce()
    _refuse_gaps(
        slice_first,
        stage1_walk,
        q,
        spelled_s1,
        text,
        stmts_by_id[walk.stmts[0]],
    )
    has_slice = _over(slice_blocks, (*rows, p)).coalesce()
    covered_rows = _over(has_slice, rows).coalesce()
    q_extent = _block_extent(slice_blocks, q)
    if q_extent is None:
        raise IllegalStreaming(
            f"{text}: the per-slice block extent has multiple pieces and "
            "cannot be given a single temporary shape"
        )

    # Identify row shapes from existing state array types.
    axis_shape: dict[str, Any] = {}
    for st in walk.states:
        st_type = term.array_types[st.name]
        for lp_name, ax in zip(st.indices, st_type.axes, strict=True):
            if lp_name != t:
                axis_shape.setdefault(lp_name, ax)
    row_shapes = tuple(axis_shape[r] for r in rows)

    # Determine whether any state carries a non-zero additive / sink start term.
    state_starts: list[tuple[State, str, Any, Any]] = []
    has_sink = False
    for state in walk.states:
        val = state.start_value
        if val is None or _is_number(val, 0):
            state_starts.append((state, "zero", None, 0.0))
            continue
        has_sink = True
        exps = [f for f in _factors(val) if _is_exp(f)]
        if len(exps) == 1:
            rem = [f for f in _factors(val) if f is not exps[0]]
            state_starts.append((state, "exp", exps[0].parameters[0], _product(rem)))
        else:
            state_starts.append((state, "plain", None, val))

    # Build Stage 1 statements.
    stage1_stmts: list[Stmt] = []
    made: list[tuple[str, str]] = list(walk.made)
    updated_temps: dict[str, ArrType] = {}
    new_temps: list[tuple[str, ArrType]] = []
    extra_kept: list[Kept] = []
    extra_binders: list[Any] = []
    extra_callsites: list[Any] = []

    unpin_rest = bool(rest)
    row_loops_s1 = stage1_row_loops if unpin_rest else stage1_walk
    row_spelled_s1 = tuple(spelled_s1.get(n, n) for n in row_loops_s1)
    at_blocks_row = (
        _over(_pinned(slice_blocks, rest), row_loops_s1)
        if unpin_rest
        else _pinned(slice_blocks, rest)
    )
    at_first_row = (
        _over(_pinned(slice_first, rest), row_loops_s1)
        if unpin_rest
        else _pinned(slice_first, rest)
    )
    at_last_row = (
        _over(_pinned(slice_last, rest), row_loops_s1)
        if unpin_rest
        else _pinned(slice_last, rest)
    )
    if at_blocks_row is None or at_first_row is None or at_last_row is None:
        raise IllegalStreaming(
            f"{text}: pinned slice states require index 0 along "
            f"{', '.join(rest)}, which some row does not have"
        )

    def _rewrite_reduction_to_pq(
        red: Reduction, enclosing: Sequence[str], at_dom: isl.Set
    ) -> Reduction:
        target_dims = (*enclosing, *red.inames)
        dom = _slice_domain(red.domain, t, p, q, parts, target_dims)
        dom = _meet(dom, _over(at_dom, target_dims)).coalesce()
        outer = None
        if red.outer is not None:
            outer = _slice_domain(red.outer, t, p, q, parts, enclosing)
            outer = _meet(outer, _over(at_dom, enclosing)).coalesce()
        body = _sub_t_to_pq(red.body, t, p, q, parts)
        clause = (
            _sub_t_to_pq(red.clause, t, p, q, parts)
            if red.clause is not None
            else None
        )
        return dataclasses.replace(
            red, domain=dom, body=body, loop_domain=None, outer=outer, clause=clause
        )

    def _rewrite_state_reads(
        expr: Any,
        state_idx_map: Mapping[str, tuple[str, ...]],
        t_var: str,
    ) -> Any:
        """Rewrite state array subscripts ``A[rows, t, ...]`` -> ``A[rows, p, q, ...."""
        if isinstance(expr, Reduction):
            return dataclasses.replace(
                expr, body=_rewrite_state_reads(expr.body, state_idx_map, t_var)
            )
        if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(
            expr.aggregate, VAR_TYPES
        ):
            aname = expr.aggregate.name
            if aname in state_idx_map:
                old_idx = state_idx_map[aname]
                cur = expr.index if isinstance(expr.index, tuple) else (expr.index,)
                new_cur: list[Any] = []
                for lp_name, ix in zip(old_idx, cur, strict=True):
                    if lp_name == t_var:
                        new_cur.append(Var(p))
                        if isinstance(ix, VAR_TYPES) and ix.name == t_var:
                            new_cur.append(Var(q))
                        else:
                            new_cur.append(Add((Var(q), 1)))
                    else:
                        new_cur.append(ix)
                return Subscript(expr.aggregate, tuple(new_cur))
            return expr
        if isinstance(expr, EXPR_NODE_TYPES):
            args = init_args(expr)
            items = tuple(
                _rewrite_state_reads(arg, state_idx_map, t_var) for arg in args
            )
            if all(a is b for a, b in zip(items, args, strict=True)):
                return expr
            return type(expr)(*items)
        if isinstance(expr, tuple):
            items = tuple(
                _rewrite_state_reads(item, state_idx_map, t_var) for item in expr
            )
            same = all(a is b for a, b in zip(items, expr, strict=True))
            return expr if same else items
        return expr

    # Collect state index maps for rewriting.
    old_index_map: dict[str, tuple[str, ...]] = {
        st.name: st.indices for st in walk.states
    }
    if walk.offset is not None:
        old_index_map[walk.offset.name] = walk.offset.indices
    if walk.rescale is not None:
        old_index_map[walk.rescale] = (*rows, t)

    # 1a. Offset state (m) in Stage 1: always starts at the slice's first block max.
    offset_state = walk.offset
    m_part_stmts: list[Stmt] = []
    if offset_state is not None:
        m_name = offset_state.name
        m_dtype = term.array_types[m_name].dtype
        m_shape_s1 = (*row_shapes, parts, q_extent)
        updated_temps[m_name] = _dense_arr(m_shape_s1, m_dtype)
        m_cell = tuple(Var(n) for n in (*rows, p, q))
        m_after = (*(Var(n) for n in (*rows, p)), Add((Var(q), 1)))
        m_old_expr = _sub(m_name, m_cell)

        # Extract the block reduction / exponent from original m_step.
        orig_m_step = stmts_by_id[offset_state.step]
        orig_m_fmax_rhs = orig_m_step.expr.parameters[1]
        if isinstance(orig_m_fmax_rhs, Reduction):
            full_m_red = orig_m_fmax_rhs
            for m_start_id in offset_state.start:
                st_expr = stmts_by_id[m_start_id].expr
                if isinstance(st_expr, Reduction):
                    dom_u = _union_hull(full_m_red.domain, st_expr.domain)
                    outer_u = (
                        _union_hull(full_m_red.outer, st_expr.outer)
                        if full_m_red.outer is not None and st_expr.outer is not None
                        else full_m_red.outer
                    )
                    full_m_red = dataclasses.replace(
                        full_m_red, domain=dom_u, outer=outer_u
                    )
            m_step_rhs: Any = _rewrite_reduction_to_pq(
                full_m_red, row_loops_s1, at_blocks_row
            )
        else:
            m_step_rhs = _sub_t_to_pq(orig_m_fmax_rhs, t, p, q, parts)

        shown_m_cell = ", ".join(spelled_s1.get(n, n) for n in (*rows, p, q))
        shown_m_after = ", ".join(
            "q + 1" if n == q else spelled_s1.get(n, n) for n in (*rows, p, q)
        )
        # Initialize slice peak m[..., q_first] = -inf (FlashAttention-2 identity
        for piece in _pieces(at_first_row):
            sid = _fresh(f"{m_name}_start", taken)
            stage1_stmts.append(
                Stmt(
                    id=sid,
                    inames=row_loops_s1,
                    domain=piece,
                    assignee=Access(m_name, m_cell),
                    expr=float("-inf"),
                    kind="assign",
                    guard=None,
                    where=where,
                    text=f"{m_name}[{shown_m_cell}] = -inf",
                    spelled=row_spelled_s1,
                    role=BEFORE_FIRST,
                )
            )
            made.append((sid, made_by))
        sid = _fresh(f"{m_name}_step", taken)
        stage1_stmts.append(
            Stmt(
                id=sid,
                inames=row_loops_s1,
                domain=at_blocks_row,
                assignee=Access(m_name, m_after),
                expr=Call(Var("fmax"), (m_old_expr, m_step_rhs)),
                kind="assign",
                guard=None,
                where=where,
                text=(
                    f"{m_name}[{shown_m_after}] = "
                    f"fmax({m_name}[{shown_m_cell}], reduce_max(...))"
                ),
                spelled=row_spelled_s1,
                role=EACH_BLOCK,
            )
        )
        made.append((sid, made_by))

        # Partial output m_part[rows, p] = m[rows, p, q + 1] at slice_last.
        assert offset_part is not None
        m_part_shape = (*row_shapes, parts)
        new_temps.append((offset_part, _dense_arr(m_part_shape, m_dtype)))
        m_part_indices = (*rows, p)
        m_part_spelled = tuple(spelled_s1.get(n, n) for n in m_part_indices)
        for piece in _pieces(at_last_row):
            sid = _fresh(f"{offset_part}_store", taken)
            m_part_stmts.append(
                Stmt(
                    id=sid,
                    inames=row_loops_s1,
                    domain=piece,
                    assignee=Access(offset_part, tuple(Var(n) for n in m_part_indices)),
                    expr=_sub(m_name, m_after),
                    kind="assign",
                    guard=None,
                    where=where,
                    text=(
                        f"{offset_part}[{', '.join(m_part_spelled)}] = "
                        f"{m_name}[{shown_m_after}]"
                    ),
                    spelled=row_spelled_s1,
                    role=AFTER_LAST,
                )
            )
            made.append((sid, made_by))
            extra_kept.append(
                Kept(offset_part, sid, m_part_indices, m_part_spelled, m_part_shape)
            )
        for lp_name, sp in zip(row_loops_s1, row_spelled_s1, strict=True):
            extra_binders.append(Binder(lp_name, sp, where, scope=(offset_part,)))
        extra_callsites.append(Callsite((offset_part,), offset_part, where))

    # 1b. Materialized weights (P) and rescale (alpha) if present.
    if walk.weights_stmt is not None and walk.weights is not None:
        orig_p = stmts_by_id[walk.weights_stmt]
        extra_p_inames = tuple(
            n for n in orig_p.inames if n not in (*rows, t, *rest)
        )
        p_inames_s1 = (
            (*stage1_row_loops, *extra_p_inames)
            if extra_p_inames
            else stage1_walk
        )
        p_spelled_s1 = tuple(
            spelled_s1.get(
                n,
                orig_p.spelled[orig_p.inames.index(n)] if n in orig_p.inames else n,
            )
            for n in p_inames_s1
        )
        p_dom_s1 = _slice_domain(orig_p.domain, t, p, q, parts, p_inames_s1)
        p_expr_s1 = _sub_t_to_pq(
            _rewrite_state_reads(orig_p.expr, old_index_map, t), t, p, q, parts
        )
        sid = _fresh(f"{walk.weights}_step", taken)
        stage1_stmts.append(
            Stmt(
                id=sid,
                inames=p_inames_s1,
                domain=p_dom_s1,
                assignee=orig_p.assignee,
                expr=p_expr_s1,
                kind="assign",
                guard=None,
                where=where,
                text=orig_p.text,
                spelled=p_spelled_s1,
                role=EACH_BLOCK,
            )
        )
        made.append((sid, made_by))

    if walk.rescale_stmt is not None and walk.rescale is not None:
        orig_a = stmts_by_id[walk.rescale_stmt]
        a_dtype = term.array_types[walk.rescale].dtype
        a_shape_s1 = (*row_shapes, parts, q_extent)
        updated_temps[walk.rescale] = _dense_arr(a_shape_s1, a_dtype)
        a_expr_s1 = _sub_t_to_pq(
            _rewrite_state_reads(orig_a.expr, old_index_map, t), t, p, q, parts
        )
        a_cell = tuple(Var(n) for n in (*rows, p, q))
        sid = _fresh(f"{walk.rescale}_step", taken)
        stage1_stmts.append(
            Stmt(
                id=sid,
                inames=row_loops_s1,
                domain=at_blocks_row,
                assignee=Access(walk.rescale, a_cell),
                expr=a_expr_s1,
                kind="assign",
                guard=None,
                where=where,
                text=orig_a.text,
                spelled=row_spelled_s1,
                role=EACH_BLOCK,
            )
        )
        made.append((sid, made_by))

    # 1c. Running states (O, l, ...) in Stage 1: start at 0.0, store at slice_last.
    part_store_stmts: list[Stmt] = [*m_part_stmts]
    state_part_order: list[str] = []
    for state in walk.states:
        sname = state.name
        pname = part_map[sname]
        state_part_order.append(pname)
        orig_step = stmts_by_id[state.step]
        st_dtype = term.array_types[sname].dtype
        st_rest = tuple(n for n in state.indices if n in rest)
        st_pins = tuple(n for n in rest if n not in st_rest)
        drop_rest = unpin_rest and st_pins == rest
        st_loops = row_loops_s1 if drop_rest else stage1_walk
        st_spelled = tuple(spelled_s1.get(n, n) for n in st_loops)
        at_st_first = (
            at_first_row
            if drop_rest
            else _pinned(slice_first, st_pins)
        )
        at_st_blocks = (
            at_blocks_row
            if drop_rest
            else _pinned(slice_blocks, st_pins)
        )
        at_st_last = (
            at_last_row
            if drop_rest
            else _pinned(slice_last, st_pins)
        )
        assert (
            at_st_first is not None
            and at_st_blocks is not None
            and at_st_last is not None
        )
        st_index = (*rows, p, q, *st_rest)
        st_shape_s1 = (*row_shapes, parts, q_extent, *(axis_shape[r] for r in st_rest))
        updated_temps[sname] = _dense_arr(st_shape_s1, st_dtype)
        st_cell = tuple(Var(n) for n in st_index)
        st_after = tuple(
            Add((Var(q), 1)) if n == q else Var(n) for n in st_index
        )
        shown_st_cell = ", ".join(spelled_s1.get(n, n) for n in st_index)
        shown_st_after = ", ".join(
            "q + 1" if n == q else spelled_s1.get(n, n) for n in st_index
        )

        # Start = 0.0 at slice_first (any sink/start term is merged once in Stage 2).
        for piece in _pieces(at_st_first):
            sid = _fresh(f"{sname}_start", taken)
            stage1_stmts.append(
                Stmt(
                    id=sid,
                    inames=st_loops,
                    domain=piece,
                    assignee=Access(sname, st_cell),
                    expr=0.0,
                    kind="assign",
                    guard=None,
                    where=where,
                    text=f"{sname}[{shown_st_cell}] = 0.0",
                    spelled=st_spelled,
                    role=BEFORE_FIRST,
                )
            )
            made.append((sid, made_by))

        # Step expression rewritten to (p, q).
        def _rewrite_step_expr(node: Any) -> Any:
            if isinstance(node, Reduction):
                node_rewritten = dataclasses.replace(
                    node,
                    body=_rewrite_state_reads(node.body, old_index_map, t),
                )
                return _rewrite_reduction_to_pq(node_rewritten, st_loops, at_st_blocks)
            return _sub_t_to_pq(
                _rewrite_state_reads(node, old_index_map, t), t, p, q, parts
            )

        # orig_step.expr is Sum((prev_term, added_term))
        prev_term = _rewrite_step_expr(orig_step.expr.children[0])
        added_term = _rewrite_step_expr(orig_step.expr.children[1])
        step_expr_s1 = Add((prev_term, added_term))
        step_sid = _fresh(f"{sname}_step", taken)
        stage1_stmts.append(
            Stmt(
                id=step_sid,
                inames=st_loops,
                domain=at_st_blocks,
                assignee=Access(sname, st_after),
                expr=step_expr_s1,
                kind="assign",
                guard=None,
                where=where,
                text=f"{sname}[{shown_st_after}] = ... (slice {p})",
                spelled=st_spelled,
                role=EACH_BLOCK,
            )
        )
        made.append((step_sid, made_by))

        # Store partial result at slice_last:
        # pname[rows, p, *st_rest] = sname[rows, p, q + 1, *st_rest].
        p_indices = (*rows, p, *st_rest)
        p_spelled = tuple(spelled_s1.get(n, n) for n in p_indices)
        p_shape = (*row_shapes, parts, *(axis_shape[r] for r in st_rest))
        new_temps.append((pname, _dense_arr(p_shape, st_dtype)))
        for piece in _pieces(at_st_last):
            sid = _fresh(f"{pname}_store", taken)
            part_store_stmts.append(
                Stmt(
                    id=sid,
                    inames=st_loops,
                    domain=piece,
                    assignee=Access(pname, tuple(Var(n) for n in p_indices)),
                    expr=_sub(sname, st_after),
                    kind="assign",
                    guard=None,
                    where=where,
                    text=f"{pname}[{', '.join(p_spelled)}] = {sname}[{shown_st_after}]",
                    spelled=st_spelled,
                    role=AFTER_LAST,
                )
            )
            made.append((sid, made_by))
            extra_kept.append(Kept(pname, sid, p_indices, p_spelled, p_shape))
        for lp_name, sp in zip(st_loops, st_spelled, strict=True):
            extra_binders.append(Binder(lp_name, sp, where, scope=(pname,)))
        extra_callsites.append(Callsite((pname,), pname, where))

    stage1_stmts.extend(part_store_stmts)
    stage1_cut_array = part_store_stmts[-1].assignee.array

    # 2. Build Stage 2 (completely separate top-level loop nest over fresh loops).
    rows_2 = tuple(_fresh(spelled_old.get(r, r), taken) for r in rows)
    rest_2 = tuple(_fresh(spelled_old.get(r, r), taken) for r in rest)
    p_2 = _fresh("p", taken)
    rename_s2: dict[str, Any] = {
        old: Var(new)
        for old, new in (
            *zip(rows, rows_2, strict=True),
            *zip(rest, rest_2, strict=True),
        )
    }
    dim_rename_s2 = {
        **dict(zip(rows, rows_2, strict=True)),
        **dict(zip(rest, rest_2, strict=True)),
        p: p_2,
    }
    spelled_s2 = {
        **{
            new: spelled_old.get(old, old)
            for old, new in zip(rows, rows_2, strict=True)
        },
        **{
            new: spelled_old.get(old, old)
            for old, new in zip(rest, rest_2, strict=True)
        },
        p_2: "p",
    }

    merge_rows_dom = _rename_set_dims(covered_rows, dim_rename_s2)
    merge_slice_dom = _rename_set_dims(has_slice, dim_rename_s2)

    stage2_stmts: list[Stmt] = []
    merge_temp: str | None = None
    m_global_ref: Any = None
    if offset_state is not None:
        assert offset_part is not None
        m_dtype = term.array_types[offset_state.name].dtype
        merge_temp = _fresh(f"{offset_state.name}_merge", taken)
        new_temps.append((merge_temp, _dense_arr(row_shapes, m_dtype)))
        m_part_at_p2 = _sub(offset_part, (*(Var(r) for r in rows_2), Var(p_2)))
        raw_max = Reduction(
            "max", (p_2,), merge_slice_dom, m_part_at_p2, "exact", outer=merge_rows_dom
        )
        # Include sink / additive-exp start exponent in global max so all weights <= 1.
        start_exps = [x0 for _st, kind, x0, _c in state_starts if kind == "exp"]
        if start_exps:
            m_global_expr: Any = raw_max
            for x0 in start_exps:
                x0_s2 = substitute(x0, rename_s2)
                m_global_expr = Call(Var("fmax"), (x0_s2, m_global_expr))
        else:
            m_global_expr = raw_max
        m_global_ref = _sub(merge_temp, tuple(Var(r) for r in rows_2))
        m_merge_sid = _fresh(f"{merge_temp}_step", taken)
        rows_2_spelled = tuple(spelled_s2[r] for r in rows_2)
        stage2_stmts.append(
            Stmt(
                id=m_merge_sid,
                inames=rows_2,
                domain=merge_rows_dom,
                assignee=Access(merge_temp, tuple(Var(r) for r in rows_2)),
                expr=m_global_expr,
                kind="assign",
                guard=None,
                where=where,
                text=(
                    f"{merge_temp}[{', '.join(rows_2_spelled)}] = "
                    f"reduce_max({offset_part}[..., p])"
                ),
                spelled=rows_2_spelled,
                role="merge partial peaks across slices",
            )
        )
        made.append((m_merge_sid, made_by))
        extra_kept.append(
            Kept(merge_temp, m_merge_sid, rows_2, rows_2_spelled, row_shapes)
        )
        for lp_name, sp in zip(rows_2, rows_2_spelled, strict=True):
            extra_binders.append(Binder(lp_name, sp, where, scope=(merge_temp,)))
        extra_callsites.append(Callsite((merge_temp,), merge_temp, where))

    # Build final output statement(s) in Stage 2 over (*rows_2, *rest_2).
    out_orig = stmts_by_id[walk.stmts[0]]
    out_loops_2 = (*rows_2, *rest_2)
    out_spelled_2 = tuple(spelled_s2[n] for n in out_loops_2)
    out_dom_2 = _rename_set_dims(output_instances(term, walk), dim_rename_s2)
    out_dom_2 = _over(out_dom_2, out_loops_2).coalesce()
    merge_slice_out_dom = _meet(
        _over(merge_slice_dom, (*out_loops_2, p_2)),
        _over(out_dom_2, (*out_loops_2, p_2)),
    ).coalesce()

    # Build the merged expression for each running state.
    merged_state_exprs: dict[str, Any] = {}
    for state, start_kind, start_x0, start_val in state_starts:
        sname = state.name
        pname = part_map[sname]
        st_dtype = term.array_types[sname].dtype
        st_rest_2 = tuple(
            rest_2[rest.index(r)] for r in state.indices if r in rest
        )
        part_read = _sub(
            pname,
            (*(Var(r) for r in rows_2), Var(p_2), *(Var(r) for r in st_rest_2)),
        )
        if offset_state is not None:
            assert offset_part is not None and m_global_ref is not None
            m_part_at_p2 = _sub(offset_part, (*(Var(r) for r in rows_2), Var(p_2)))
            weight = _exp(_minus(m_part_at_p2, m_global_ref))
            merged: Any = Reduction(
                "sum",
                (p_2,),
                merge_slice_out_dom,
                Product((weight, part_read)),
                "approx",
                dtype=st_dtype,
            )
            if start_kind == "exp":
                x0_s2 = substitute(start_x0, rename_s2)
                c_s2 = substitute(start_val, rename_s2)
                sink_term = _product([_exp(_minus(x0_s2, m_global_ref)), c_s2])
                merged = Add((sink_term, merged))
            elif start_kind == "plain":
                v_s2 = substitute(start_val, rename_s2)
                sink_term = _product([v_s2, _exp(Product((-1, m_global_ref)))])
                merged = Add((sink_term, merged))
        else:
            merged = Reduction(
                "sum",
                (p_2,),
                merge_slice_out_dom,
                part_read,
                "approx",
                dtype=st_dtype,
            )
            if start_kind != "zero":
                merged = Add((substitute(state.start_value, rename_s2), merged))
        merged_state_exprs[sname] = merged

    def _replace_out_states(node: Any) -> Any:
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            aname = node.aggregate.name
            if aname in merged_state_exprs:
                return merged_state_exprs[aname]
            if offset_state is not None and aname == offset_state.name:
                assert m_global_ref is not None
                return m_global_ref
            return substitute(node, rename_s2)
        if isinstance(node, VAR_TYPES):
            return rename_s2.get(node.name, node)
        if isinstance(node, Reduction):
            return dataclasses.replace(node, body=_replace_out_states(node.body))
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            items = tuple(_replace_out_states(arg) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        if isinstance(node, tuple):
            items = tuple(_replace_out_states(item) for item in node)
            same = all(a is b for a, b in zip(items, node, strict=True))
            return node if same else items
        return node

    out_expr_2 = _replace_out_states(out_orig.expr)
    out_assignee_2 = Access(
        out_orig.assignee.array,
        tuple(substitute(ix, rename_s2) for ix in out_orig.assignee.indices),
    )
    out_pieces = _pieces(out_dom_2)
    stage2_out_ids: list[str] = []
    for pos_i, piece in enumerate(out_pieces):
        sid = out_orig.id if pos_i == 0 else _fresh(out_orig.id, taken)
        stage2_out_ids.append(sid)
        stage2_stmts.append(
            dataclasses.replace(
                out_orig,
                id=sid,
                inames=out_loops_2,
                domain=piece,
                assignee=out_assignee_2,
                expr=out_expr_2,
                **_condition_at(out_orig, rename_s2, out_loops_2),
                loop_domain=None,
                spelled=out_spelled_2,
                role="merge slices into final output",
            )
        )
        made.append((sid, made_by))

    # Preserve any empty-row output statements (e.g. decode when nk == 0) in
    for eid in walk.empty:
        estmt = stmts_by_id[eid]
        if len(estmt.inames) == len(out_loops_2):
            e_rename = {
                old_n: Var(new_n)
                for old_n, new_n in zip(estmt.inames, out_loops_2, strict=True)
            }
        else:
            e_rename = {
                old_n: rename_s2[old_n]
                for old_n in estmt.inames
                if old_n in rename_s2
            }
        e_inames = tuple(
            e_rename[n].name if n in e_rename else n for n in estmt.inames
        )
        e_dom = estmt.domain
        for pos_e, new_n in enumerate(e_inames):
            e_dom = e_dom.set_dim_name(isl.dim_type.set, pos_e, new_n)
        e_spelled = tuple(
            estmt.spelled[pos_e] if pos_e < len(estmt.spelled) else n
            for pos_e, n in enumerate(e_inames)
        )
        stage2_stmts.append(
            dataclasses.replace(
                estmt,
                inames=e_inames,
                domain=e_dom,
                assignee=Access(
                    estmt.assignee.array,
                    tuple(substitute(ix, e_rename) for ix in estmt.assignee.indices),
                ),
                expr=substitute(estmt.expr, e_rename),
                **_condition_at(estmt, e_rename),
                loop_domain=None,
                spelled=e_spelled,
            )
        )
        stage2_out_ids.append(eid)

    # Replace old walk statements with Stage 1 (block_s1) and Stage 2 (block_s2).
    walk_ids: set[str] = set(walk.stmts) | set(walk.empty)
    for st in walk.states:
        walk_ids.update((*st.start, st.step))
    if offset_state is not None:
        walk_ids.update((*offset_state.start, *offset_state.copies, offset_state.step))
    if walk.weights_stmt is not None:
        walk_ids.add(walk.weights_stmt)
    if walk.rescale_stmt is not None:
        walk_ids.add(walk.rescale_stmt)

    d_q = len(rows) + 2  # (*rows, p, q)
    placed_s1 = [
        dataclasses.replace(
            s,
            order=(
                0,
                *([0] * (len(rows) + 1)),
                pos_i,
                *([0] * max(0, len(s.inames) - d_q)),
            ),
        )
        for pos_i, s in enumerate(stage1_stmts)
    ]
    placed_s2 = [
        dataclasses.replace(
            s,
            order=(0, *([0] * len(s.inames)), pos_i),
        )
        for pos_i, s in enumerate(stage2_stmts)
    ]
    ordered = _replanted(term, tuple(walk_ids), placed_s1, placed_s2)

    # Update temporary shapes for local slice states and append new partial/merge temps.
    final_temps: list[tuple[str, ArrType]] = []
    for tname, ttype in term.temporaries:
        final_temps.append((tname, updated_temps.get(tname, ttype)))
    final_temps.extend(new_temps)

    # Record Stage-2 output loop binders and callsite so phase schedules can
    # address Stage-2 output loops as ``ps.<out>.<loop>`` (e.g. ``ps.o.i``).
    for lp_name, sp in zip(out_loops_2, out_spelled_2, strict=True):
        extra_binders.append(Binder(lp_name, sp, where, scope=(walk.array,)))
    extra_callsites.append(Callsite((walk.array,), walk.array, where))
    binders = (*term.binders, *extra_binders) if term.binders else tuple(extra_binders)
    callsites = (*term.callsites, *extra_callsites)

    after = dataclasses.replace(
        term,
        stmts=ordered,
        temporaries=tuple(final_temps),
        binders=binders,
        callsites=callsites,
    )
    partial_names = tuple(
        (*state_part_order, *( (offset_part,) if offset_part is not None else () ))
    )
    info = SplitReduce(
        array=walk.array,
        parts=parts,
        p=p,
        q=q,
        rows=rows,
        rest=rest,
        stage2_rows=rows_2,
        stage2_rest=rest_2,
        stage2_p=p_2,
        partial_names=partial_names,
        offset_partial=offset_part,
        merge_temp=merge_temp,
        stage1_stmts=tuple(s.id for s in stage1_stmts),
        stage2_stmts=tuple(s.id for s in stage2_stmts),
        stage1_cut_array=stage1_cut_array,
        has_sink=has_sink,
        read_as=walk.read_as,
        slice_blocks=slice_blocks,
        has_slice=has_slice,
        walk=walk,
        made=tuple(made),
    )
    after = _describe_if_statable_term(after)
    return after, info, tuple(extra_kept)


def _reduction_text(
    node: Reduction, spelled: Mapping[str, str], around: isl.Set | None
) -> str:
    """``reduce_sum(term for j if ...)``: the sum and where its binder runs."""
    word = {
        "sum": "reduce_sum",
        "max": "reduce_max",
        "min": "reduce_min",
        "argmin": "argmin",
        "argmax": "argmax",
    }[node.op]
    body = _expr_text(node.body, spelled, None)
    binders = ", ".join(spelled.get(name, name) for name in node.inames)
    names = _dims(node.domain)
    domain = _over(node.domain, names)
    if around is not None:
        context = _over(around, names)
        try:
            domain = domain.gist(context.align_params(domain.get_space()))
        except Exception:  # noqa: BLE001 - the whole domain is as true
            pass
    where = _constraints_text(domain, spelled)
    if where:
        return f"{word}({body} for {binders} if {where})"
    return f"{word}({body} for {binders})"


def _expr_text(expr: Any, spelled: Mapping[str, str], around: isl.Set | None) -> str:
    """``expr`` as a kernel's body would write it, sums with their domains."""
    holes: dict[str, str] = {}

    def visit(node: Any) -> Any:
        if isinstance(node, Reduction):
            key = f"_sum{len(holes)}_"
            holes[key] = _reduction_text(node, spelled, around)
            return Var(key)
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            items = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        if isinstance(node, tuple):
            return tuple(visit(item) for item in node)
        return node

    text = _shown(visit(expr), spelled)
    for key, value in holes.items():
        text = text.replace(key, value)
    return text


def _hull(union: isl.Set) -> isl.Set:
    """One set holding ``union``, with every bound the pieces share."""
    if union.n_basic_set() <= 1:
        return union
    try:
        return isl.Set.from_basic_set(union.polyhedral_hull())
    except Exception:  # noqa: BLE001 - the simple hull holds the union too
        return isl.Set.from_basic_set(union.simple_hull())


def listing(
    term: Term,
    made: Mapping[str, str] | None = None,
    title: str = "",
    roles: Mapping[str, str] | None = None,
) -> str:
    """The term a schedule compiles, as loops and statements a reader can follow."""
    made = dict(made or {})
    roles = dict(roles or {})
    lines: list[str] = []
    if title:
        lines.extend([title, ""])
    groups: list[list[Stmt]] = []
    for stmt in term.stmts:
        if (
            groups
            and groups[-1][0].inames == stmt.inames
            and groups[-1][0].order[:1] == stmt.order[:1]
        ):
            groups[-1].append(stmt)
        else:
            groups.append([stmt])
    for group in groups:
        head = group[0]
        spelled = _spelled_of(head)
        union = head.domain
        for stmt in group[1:]:
            union = union.union(stmt.domain.align_params(union.get_space()))
        nest = _hull(union.coalesce())
        loops = ", ".join(spelled.get(name, name) for name in head.inames)
        lines.append(f"for {loops} in {{{_constraints_text(nest, spelled)}}}:")
        printed: list[tuple[Stmt, isl.Set]] = []
        for stmt in group:
            if printed and (
                printed[-1][0].assignee.array == stmt.assignee.array
                and _same(printed[-1][0].assignee.indices, stmt.assignee.indices)
                and _same(printed[-1][0].expr, stmt.expr)
            ):
                printed[-1] = (
                    printed[-1][0],
                    printed[-1][1].union(
                        stmt.domain.align_params(printed[-1][1].get_space())
                    ),
                )
                continue
            printed.append((stmt, stmt.domain))
        for stmt, domain in printed:
            mine = _spelled_of(stmt)
            gist = domain.coalesce().gist(nest.align_params(domain.get_space()))
            condition = _constraints_text(gist, mine)
            role = roles.get(stmt.id)
            if condition and role:
                where = f"if {condition}: {role}"
            else:
                where = role or (f"if {condition}" if condition else "")
            cell = _shown(
                Subscript(Var(stmt.assignee.array), stmt.assignee.indices)
                if stmt.assignee.indices
                else Var(stmt.assignee.array),
                mine,
            )
            lines.append(f"    {cell} = {_expr_text(stmt.expr, mine, stmt.domain)}")
            notes = []
            if where:
                notes.append(where)
            notes.append(made.get(stmt.id) or stmt.where)
            lines.append(f"        # {'; '.join(note for note in notes if note)}")
    return "\n".join(lines)
