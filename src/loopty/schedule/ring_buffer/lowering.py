"""Modulo and shift-register term lowering for ring-buffer compaction."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .analysis import (
    _MAX_REGISTER_SLICE_ELEMS,
    _MAX_REGISTER_WINDOW,
    RingBufferAnalysis,
    _cell_text,
    _collect_reads,
    _collect_stmt_reads,
    _domain_dim_min_aff,
    _embed_aff_into_space,
    _isl_pw_aff_bounds,
    _lanky_Remainder,
    _lanky_Subscript,
    _lanky_Var,
    _over_sizes,
    _stmt_order_key,
    _stmt_text,
)

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term


def _fresh_name(base: str, taken: set[str]) -> str:
    cand = base
    k = 0
    while cand in taken:
        k += 1
        cand = f"{base}_{k}"
    taken.add(cand)
    return cand


def _typed_zero(dtype: Any) -> Any:
    import numpy as np

    if dtype is np.float32 or dtype == np.dtype(np.float32):
        return np.float32(0.0)
    if dtype is np.float64 or dtype == np.dtype(np.float64):
        return 0.0
    if dtype is np.complex64 or dtype == np.dtype(np.complex64):
        return np.complex64(0.0)
    if dtype is np.complex128 or dtype == np.dtype(np.complex128):
        return complex(0.0)
    if dtype is np.int32 or dtype == np.dtype(np.int32):
        return np.int32(0)
    if dtype is np.int64 or dtype == np.dtype(np.int64):
        return np.int64(0)
    return 0.0


def _rewrite_expr_subscripts(
    expr: Any,
    target: str,
    replace_fn: Any,
) -> Any:
    """Replace every ``target[indices]`` inside ``expr`` via ``replace_fn(indices)``."""
    from lanky.terms import init_args

    from loopty.ir.expr import (
        EXPR_NODE_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    def _walk(node: Any) -> Any:
        if node is None or isinstance(node, bool | int | float | complex | str | bytes):
            return node
        if isinstance(node, tuple):
            items = tuple(_walk(item) for item in node)
            return (
                node if all(a is b for a, b in zip(items, node, strict=True)) else items
            )
        if isinstance(node, Reduction):
            new_body = _walk(node.body)
            new_clause = _walk(node.clause) if node.clause is not None else None
            if new_body is node.body and new_clause is node.clause:
                return node
            return dataclasses.replace(node, body=new_body, clause=new_clause)
        if isinstance(node, SUBSCRIPT_TYPES):
            new_idx = _walk(node.index)
            if (
                isinstance(node.aggregate, VAR_TYPES)
                and node.aggregate.name == target
            ):
                idx_tuple = new_idx if isinstance(new_idx, tuple) else (new_idx,)
                return replace_fn(idx_tuple)
            new_agg = _walk(node.aggregate)
            if new_agg is node.aggregate and new_idx is node.index:
                return node
            return _lanky_Subscript(new_agg, new_idx)
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            new_args = tuple(_walk(a) for a in args)
            if all(a is b for a, b in zip(new_args, args, strict=True)):
                return node
            return type(node)(*new_args)
        return node

    return _walk(expr)


def _lower_modulo_term(
    term: Term,
    analysis: RingBufferAnalysis,
) -> tuple[Term, str]:
    """Rewrite ``term`` compacting ``analysis.buffer`` to a modulo ring buffer."""
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Term
    from loopty.verify.isl_bridge import aff_from_expr, aff_to_expr

    buf = analysis.buffer
    w = analysis.chosen_window
    buf_axis = analysis.buf_axis
    dropped = set(analysis.contracted_outer_axes)

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
    )
    ring_name = _fresh_name(f"{buf}_ring", taken)

    old_type = dict(term.temporaries)[buf]
    new_axes: list[Any] = []
    for d, ext in enumerate(old_type.axes):
        if d in dropped:
            continue
        if d == buf_axis:
            new_axes.append(w)
        else:
            new_axes.append(ext)
    if not new_axes:
        new_axes = [1]
    new_arr_type = ArrType(
        axes=tuple(new_axes),
        dtype=old_type.dtype,
        ragged=(False,) * len(new_axes),
    )

    def _slot(stmt: Stmt, idx_expr: Any) -> Any:
        """The slot of a cell: the step of the loop that stores it, modulo ``w``.

        Counting steps, and not cells, gives a downward recurrence the slots of an
        upward one. The constant is made one of ``0, ..., w - 1``.
        """
        if w == 1:
            return 0
        space = _over_sizes(stmt.domain, term).get_space()
        step = aff_from_expr(space, idx_expr).sub(
            aff_from_expr(space, analysis.offset)
        )
        if analysis.stride == -1:
            step = step.neg()
        ahead = int(step.get_constant_val().to_python())
        step = step.set_constant_val(ahead % w)
        return ahead % w if step.is_cst() else _lanky_Remainder(aff_to_expr(step), w)

    def _compact_indices(stmt: Stmt, idx_tuple: tuple[Any, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for d, idx_expr in enumerate(idx_tuple):
            if d in dropped:
                continue
            if d == buf_axis:
                out.append(_slot(stmt, idx_expr))
            else:
                out.append(idx_expr)
        return tuple(out) if out else (0,)

    new_stmts = []
    for stmt in term.stmts:

        def _replace_sub(idx_tuple: tuple[Any, ...], stmt: Stmt = stmt) -> Any:
            cidx = _compact_indices(stmt, idx_tuple)
            return _lanky_Subscript(Var(ring_name), cidx if len(cidx) > 1 else cidx[0])

        new_assignee = stmt.assignee
        if stmt.assignee.array == buf:
            new_assignee = Access(
                ring_name, _compact_indices(stmt, stmt.assignee.indices)
            )
        else:
            new_a_idx = tuple(
                _rewrite_expr_subscripts(ix, buf, _replace_sub)
                for ix in stmt.assignee.indices
            )
            new_assignee = Access(stmt.assignee.array, new_a_idx)
        new_expr = _rewrite_expr_subscripts(stmt.expr, buf, _replace_sub)
        new_guard = (
            _rewrite_expr_subscripts(stmt.guard, buf, _replace_sub)
            if stmt.guard is not None
            else None
        )
        new_lets = tuple(
            _rewrite_expr_subscripts(le, buf, _replace_sub) for le in stmt.lets
        )
        new_stmts.append(
            dataclasses.replace(
                stmt,
                assignee=new_assignee,
                expr=new_expr,
                guard=new_guard,
                lets=new_lets,
            )
        )

    new_temps = tuple(
        (ring_name, new_arr_type) if n == buf else (n, t) for n, t in term.temporaries
    )
    new_scoped = [st for st in term.scoped_temporaries if st.name != buf]
    if all(isinstance(ax, int) for ax in new_axes):
        new_scoped.append(
            ScopedTemp(
                name=ring_name,
                typ=new_arr_type,
                scope=analysis.contracted_outer_inames,
                memory="private",
            )
        )
    new_scratch = tuple(ring_name if n == buf else n for n in term.scratch)

    new_term = Term(
        name=f"{term.name}_ring_{buf}",
        params=term.params,
        sizes=term.sizes,
        stmts=tuple(new_stmts),
        post=None,
        reflected=term.reflected,
        temporaries=new_temps,
        scratch=new_scratch,
        scoped_temporaries=tuple(new_scoped),
        offsets=term.offsets,
        where=term.where,
        tables=term.tables,
        binders=term.binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )
    return new_term, ring_name


def _extract_outer_domain(
    writer_stmts: Sequence[Stmt],
    outer_inames: tuple[str, ...],
    axis: str,
) -> tuple[Any, Any]:
    """Return ``(outer_domain, loop_domain)`` for init and shift statements."""
    import islpy as isl

    from loopty.verify.isl_bridge import as_isl_set, find_dim_by_name

    # Build union of writer domains projected to (*outer_inames, axis).
    loop_dom: Any = None
    for w in writer_stmts:
        d = as_isl_set(w.domain)
        keep = (*outer_inames, axis)
        # Project out any dims not in keep
        for i in range(d.dim(isl.dim_type.set) - 1, -1, -1):
            nm = d.get_dim_name(isl.dim_type.set, i)
            if nm not in keep:
                d = d.project_out(isl.dim_type.set, i, 1)
        if loop_dom is None:
            loop_dom = d
        else:
            a_al, b_al = isl.align_two(loop_dom, d)
            loop_dom = a_al.union(b_al)
    assert loop_dom is not None
    loop_dom = loop_dom.coalesce()

    # Outer domain: project out `axis` from loop_dom.
    pos_a = find_dim_by_name(loop_dom, isl.dim_type.set, axis)
    outer_dom = (
        loop_dom.project_out(isl.dim_type.set, pos_a, 1).coalesce()
        if pos_a >= 0
        else loop_dom
    )
    return outer_dom, loop_dom


def _lower_registers_term(
    term: Term,
    analysis: RingBufferAnalysis,
) -> tuple[Term, tuple[str, ...]]:
    """Rewrite ``term`` lowering ``analysis.buffer`` into explicit shift registers."""
    from lanky.terms import Var

    from loopty.ir.flow import holds_over
    from loopty.ir.term import (
        Access,
        ArrType,
        ScopedTemp,
        Stmt,
        Term,
        numbered,
        own_places,
    )
    from loopty.schedule.helpers import IllegalCast
    from loopty.verify.isl_bridge import aff_from_expr

    buf = analysis.buffer
    axis = analysis.axis
    w = analysis.chosen_window
    if w > _MAX_REGISTER_WINDOW:
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}, window={w}, mode='registers'): "
            f"register shift mode supports window <= {_MAX_REGISTER_WINDOW}; "
            "use mode='modulo' for larger windows"
        )

    old_type = dict(term.temporaries)[buf]
    # Check remaining non-contracted axes besides buf_axis
    rem_axes = analysis.remaining_axes
    rem_extents: list[int] = []
    if rem_axes:
        total_elems = 1
        for d in rem_axes:
            ext = old_type.axes[d]
            if not isinstance(ext, int) or ext < 1:
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}, mode='registers'): "
                    f"remaining buffer axis {d} has symbolic extent {ext!r}; "
                    "use mode='modulo' for symbolic multi-D slices"
                )
            rem_extents.append(ext)
            total_elems *= ext
        if total_elems > _MAX_REGISTER_SLICE_ELEMS:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}, mode='registers'): "
                f"slice along {axis!r} has {total_elems} elements (> "
                f"{_MAX_REGISTER_SLICE_ELEMS}); use mode='modulo' and unroll loop "
                f"{axis!r} by {w}, which leaves no modulo"
            )

    # Every read site must have a single constant lookback distance (min == max)
    # so it maps statically to a single shift register r_d.
    site_dist: dict[tuple[str, tuple[str, ...]], int] = {}
    for rs in analysis.read_sites:
        if rs.min_distance != rs.max_distance:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}, mode='registers'): read of "
                f"{_cell_text(buf, rs.indices)} in {rs.stmt_id!r} has varying lookback "
                f"distance [{rs.min_distance}, {rs.max_distance}]; "
                "use mode='modulo'"
            )
        # The registers have not moved yet where a start value is read.
        site_dist[(rs.stmt_id, tuple(str(ix) for ix in rs.indices))] = (
            rs.min_distance - rs.before_loop
        )

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
    )
    reg_names = tuple(_fresh_name(f"{buf}_r{d}", taken) for d in range(w))
    reg_axes = tuple(rem_extents) if rem_extents else (1,)
    reg_arr_type = ArrType(
        axes=reg_axes,
        dtype=old_type.dtype,
        ragged=(False,) * len(reg_axes),
    )

    stmt_by_id = {s.id: s for s in term.stmts}
    axis_writers = [stmt_by_id[sid] for sid in analysis.writer_ids]
    # The registers move on in every iteration of the axis loop, so with every
    # loop around it, also those the buffer keeps no axis for. They start over in
    # the innermost loop the buffer had an axis for, inside the loops around it.
    around = analysis.around
    kept = [around.index(name) for name in analysis.contracted_outer_inames]
    outer_inames = around[: max(kept, default=-1) + 1]
    outer_dom, _ = _extract_outer_domain(axis_writers, outer_inames, axis)
    _, loop_dom = _extract_outer_domain(axis_writers, around, axis)

    # Compute order prefixes so:
    #   1. zero-init statements run BEFORE any pre-writers & BEFORE the axis loop,
    #   2. pre-loop base writes run BEFORE the axis loop,
    #   3. shift-at-START statements (r_{d} = r_{d-1} for d = w-1 .. 1) run at
    #      the VERY START of each axis iteration (strictly before all original
    #      axis-loop statements),
    #   4. original statements keep their relative order!
    stmt_idx_map = {s.id: i for i, s in enumerate(term.stmts)}
    axis_stmts = [s for s in term.stmts if axis in s.inames]
    first_axis_ord = min(_stmt_order_key(s, stmt_idx_map[s.id]) for s in axis_stmts)
    # Use a common prefix before the axis-loop block so Loopy places
    # init < pre_writers < axis_loop(shifts < body) < post_reads cleanly!
    # Normalize every original statement's order tuple by tagging its
    # statement-level position.
    base_prefix = first_axis_ord[:-1] if len(first_axis_ord) > 1 else ()
    first_axis_slot = first_axis_ord[-1] if first_axis_ord else 0

    zero_val = _typed_zero(old_type.dtype)
    taken_sids = {s.id for s in term.stmts}

    def _fresh_sid(stem: str) -> str:
        return _fresh_name(stem, taken_sids)

    # For small fixed slices (rem_extents non-empty), unroll the constant slice
    # coordinates directly so there are zero extra loop variables and zero
    # indexing overhead!
    import itertools

    slice_coords: list[tuple[int, ...]] = (
        list(itertools.product(*(range(e) for e in rem_extents)))
        if rem_extents
        else [(0,)]
    )

    shift_stmts: list[Stmt] = []
    for step_idx, d in enumerate(range(w - 1, 0, -1)):
        dst = reg_names[d]
        src = reg_names[d - 1]
        for c_idx, coord in enumerate(slice_coords):
            sub_idx = coord if len(coord) > 1 else coord[0]
            shift_stmts.append(
                Stmt(
                    id=_fresh_sid(f"{buf}_shift_{d}_{c_idx}"),
                    inames=(*around, axis),
                    domain=loop_dom,
                    assignee=Access(dst, coord),
                    expr=_lanky_Subscript(Var(src), sub_idx),
                    kind="assign",
                    guard=None,
                    where=term.where,
                    order=(*base_prefix, first_axis_slot - 1, step_idx, c_idx),
                )
            )

    # Determine write offset c0 and k_min for pre-loop writers if any.
    pre_writer_reg: dict[str, int] = {}
    if analysis.pre_writer_ids:
        import islpy as isl

        union_w_dom: Any = None
        for aw in axis_writers:
            wd = _over_sizes(aw.domain, term)
            union_w_dom = (
                wd
                if union_w_dom is None
                else isl.align_two(union_w_dom, wd)[0].union(
                    isl.align_two(union_w_dom, wd)[1]
                )
            )
        k_min_aff = _domain_dim_min_aff(union_w_dom, axis)
        w0 = axis_writers[0]
        w0_space = _over_sizes(w0.domain, term).get_space()
        w0_aff = aff_from_expr(w0_space, w0.assignee.indices[analysis.buf_axis])
        axis_aff = aff_from_expr(w0_space, _lanky_Var(axis))
        from loopty.verify.isl_bridge import aff_to_expr

        c0_expr = aff_to_expr(w0_aff.sub(axis_aff.scale_val(analysis.stride)))
        for pid in analysis.pre_writer_ids:
            pw = stmt_by_id[pid]
            pw_dom = _over_sizes(pw.domain, term)
            pw_space = pw_dom.get_space()
            wa = aff_from_expr(pw_space, pw.assignee.indices[analysis.buf_axis])
            c0a = aff_from_expr(pw_space, c0_expr)
            kwa = wa.sub(c0a)
            if analysis.stride == -1:
                kwa = kwa.neg()
            kmin_p = _embed_aff_into_space(k_min_aff, pw_space)
            # Before first shift at k_min, slot r_s shifts to r_{s+1}, so a value
            # at age = k_min - k_w (>= 1) must start in register r_{age - 1}!
            age_aff = kmin_p.sub(kwa)
            lo_a, hi_a = _isl_pw_aff_bounds(pw_dom, age_aff)
            if lo_a is None or hi_a is None or lo_a != hi_a or not (1 <= lo_a <= w - 1):
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}, mode='registers'): pre-loop "
                    f"write {pid!r} does not map to a single shift register "
                    f"(age=[{lo_a}, {hi_a}]); use mode='modulo'"
                )
            pre_writer_reg[pid] = lo_a - 1

    def _stores_everywhere(starts: Sequence[Stmt], coord: tuple[int, ...]) -> bool:
        """Whether the start values fill a register wherever the loop starts."""
        import islpy as isl

        left = outer_dom
        for pw in starts:
            at = _over_sizes(pw.domain, term)
            if pw.guard is not None and not holds_over(pw.guard, pw.inames, at):
                continue
            if rem_axes:
                for d, value in zip(rem_axes, coord, strict=True):
                    index = aff_from_expr(at.get_space(), pw.assignee.indices[d])
                    fixed = isl.Aff.zero_on_domain(index.get_domain_space())
                    at = at.intersect(index.eq_set(fixed.add_constant_val(value)))
            for name in pw.inames:
                if name not in outer_inames:
                    k = at.find_dim_by_name(isl.dim_type.set, name)
                    at = at.project_out(isl.dim_type.set, k, 1)
            left = left.subtract(at)
        return bool(left.is_empty())

    init_stmts: list[Stmt] = []
    for r_idx, rname in enumerate(reg_names):
        if 0 < r_idx == w - 1:
            continue  # the registers move before this one is read
        started = [stmt_by_id[p] for p, reg in pre_writer_reg.items() if reg == r_idx]
        for c_idx, coord in enumerate(slice_coords):
            if _stores_everywhere(started, coord):
                continue
            init_stmts.append(
                Stmt(
                    id=_fresh_sid(f"{rname}_init_{c_idx}"),
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=Access(rname, coord),
                    expr=zero_val,
                    kind="assign",
                    guard=None,
                    where=term.where,
                    order=(*base_prefix, first_axis_slot - 2, r_idx, c_idx),
                )
            )

    def _slice_indices(idx_tuple: tuple[Any, ...]) -> tuple[Any, ...]:
        if not rem_axes:
            return (0,)
        return tuple(idx_tuple[d] for d in rem_axes)

    rewritten_stmts: list[Stmt] = []
    for stmt in term.stmts:
        sid = stmt.id

        def _make_replacer(current_sid: str) -> Any:
            def _repl(idx_tuple: tuple[Any, ...]) -> Any:
                d = site_dist[(current_sid, tuple(str(ix) for ix in idx_tuple))]
                sidx = _slice_indices(idx_tuple)
                return _lanky_Subscript(
                    Var(reg_names[d]),
                    sidx if len(sidx) > 1 else sidx[0],
                )

            return _repl

        replacer = _make_replacer(sid)
        if stmt.assignee.array == buf:
            if sid in pre_writer_reg:
                target_reg = reg_names[pre_writer_reg[sid]]
            else:
                target_reg = reg_names[0]
            new_assignee = Access(target_reg, _slice_indices(stmt.assignee.indices))
        else:
            new_a_idx = tuple(
                _rewrite_expr_subscripts(ix, buf, replacer)
                for ix in stmt.assignee.indices
            )
            new_assignee = Access(stmt.assignee.array, new_a_idx)

        new_expr = _rewrite_expr_subscripts(stmt.expr, buf, replacer)
        new_guard = (
            _rewrite_expr_subscripts(stmt.guard, buf, replacer)
            if stmt.guard is not None
            else None
        )
        new_lets = tuple(
            _rewrite_expr_subscripts(le, buf, replacer) for le in stmt.lets
        )
        rewritten_stmts.append(
            dataclasses.replace(
                stmt,
                assignee=new_assignee,
                expr=new_expr,
                guard=new_guard,
                lets=new_lets,
            )
        )

    # Assemble final statement list in execution order:
    # init_stmts, then pre-axis stmts, then shift_stmts + axis stmts, then post stmts.
    pre_stmts = [
        s
        for s in rewritten_stmts
        if axis not in s.inames
        and _stmt_order_key(s, stmt_idx_map[s.id]) < first_axis_ord
    ]
    in_axis_stmts = [s for s in rewritten_stmts if axis in s.inames]
    post_stmts = [
        s
        for s in rewritten_stmts
        if axis not in s.inames
        and _stmt_order_key(s, stmt_idx_map[s.id]) >= first_axis_ord
    ]

    all_stmts = (*init_stmts, *pre_stmts, *shift_stmts, *in_axis_stmts, *post_stmts)
    if all(len(s.order) == len(s.inames) + 1 for s in term.stmts):
        # the registers start in front of all else in the outer loops' body, and
        # shift in front of all else in the axis loop's
        slots: list[tuple[float, ...]] = [
            (at,) for at in first_axis_ord[: len(around) + 1]
        ]
        first = -math.inf
        places = {
            **{s.id: own_places(s) for s in term.stmts},
            **{
                s.id: [*slots[: len(outer_inames)], (first, k)]
                for k, s in enumerate(init_stmts)
            },
            **{s.id: [*slots, (first, k)] for k, s in enumerate(shift_stmts)},
        }
        all_stmts = numbered(all_stmts, [places[s.id] for s in all_stmts])

    # Update temporaries & scoped_temporaries: replace `buf` with `reg_names`.
    new_temps_list: list[tuple[str, ArrType]] = []
    for n, t in term.temporaries:
        if n == buf:
            for rname in reg_names:
                new_temps_list.append((rname, reg_arr_type))
        else:
            new_temps_list.append((n, t))

    new_scoped = [st for st in term.scoped_temporaries if st.name != buf]
    for rname in reg_names:
        new_scoped.append(
            ScopedTemp(
                name=rname,
                typ=reg_arr_type,
                scope=outer_inames,
                memory="private",
            )
        )
    new_scratch_list: list[str] = []
    for n in term.scratch:
        if n == buf:
            new_scratch_list.extend(reg_names)
        else:
            new_scratch_list.append(n)

    new_term = Term(
        name=f"{term.name}_reg_{buf}",
        params=term.params,
        sizes=term.sizes,
        stmts=all_stmts,
        post=None,
        reflected=term.reflected,
        temporaries=tuple(new_temps_list),
        scratch=tuple(new_scratch_list),
        scoped_temporaries=tuple(new_scoped),
        offsets=term.offsets,
        where=term.where,
        tables=term.tables,
        binders=term.binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )
    return new_term, reg_names


def _without_settled_guards(term: Term) -> Term:
    """``term`` without the conditions that hold wherever their statement runs.

    ``if n >= m + 2`` is where the loop over ``n`` starts. Asked again at each step,
    it makes the C compiler plan for a step that stores nothing, and then it keeps
    the window in memory.
    """
    from loopty.ir.flow import holds_over

    return dataclasses.replace(
        term,
        stmts=tuple(
            dataclasses.replace(stmt, guard=None)
            if stmt.guard is not None
            and holds_over(stmt.guard, stmt.inames, _over_sizes(stmt.domain, term))
            else stmt
            for stmt in term.stmts
        ),
    )


def _with_window_copy(term: Term, buf: str, axis: str) -> tuple[Term, str]:
    """``term`` with each value that loop ``axis`` stores in ``buf`` stored twice.

    ``buf`` is an array of the caller's. The start values and the values of the loop
    go into a new array first, and from there into ``buf``. The loop reads the new
    array, which :func:`_lower_registers_term` or :func:`_lower_modulo_term` then
    makes small. isl decides that every value the loop reads from ``buf`` is one of
    those: one that the caller stored, or that is stored after the loop, is not.
    """
    from lanky.terms import Var

    from loopty.ir.flow import statement_accesses
    from loopty.ir.term import Access, ArrType, numbered, own_places
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast
    from loopty.schedule.nest import settled_nest_of

    step = f"ring_buffer({buf!r}, {axis!r})"
    at = {stmt.id: k for k, stmt in enumerate(term.stmts)}
    writers = [s for s in term.stmts if s.assignee.array == buf]
    inside = [s for s in writers if axis in s.inames]
    if not inside:
        raise IllegalCast(
            f"{step}: {buf!r} is an array of the caller's, and nothing in loop "
            f"{axis!r} stores into it, so no recurrence of {buf!r} runs there"
        )
    first = min(_stmt_order_key(s, at[s.id]) for s in inside)
    copied = [
        s for s in writers if axis in s.inames or _stmt_order_key(s, at[s.id]) < first
    ]
    for stmt in copied:
        if stmt.kind != "assign":
            raise IllegalCast(
                f"{step}: '{_stmt_text(stmt)}' adds to {buf!r}, an array of the "
                "caller's; a window needs the whole value stored at once"
            )
        if stmt.guard is not None and _collect_reads(stmt.guard, buf):
            raise IllegalCast(
                f"{step}: '{_stmt_text(stmt)}' runs under a condition on {buf!r}; "
                "keep the recurrence in an array of the kernel's own"
            )

    nest = settled_nest_of(term)
    moved = {
        s.id for s in term.stmts if axis in s.inames and _collect_stmt_reads(s, buf)
    }
    for stmt in term.stmts:
        if stmt.id not in moved:
            continue
        for access in statement_accesses(stmt, term):
            if access[0] != buf or access[2] == "write":
                continue
            found = nest.sources(stmt, access)
            points = _over_sizes(access[4], term)
            if found is None or not points.is_subset(found.domain()):
                raise IllegalCast(
                    f"{step}: '{_stmt_text(stmt)}' reads "
                    f"{_cell_text(buf, access[1])}, and isl does not show that the "
                    f"kernel stored it before. {buf!r} is an array of the caller's, "
                    "and the window would miss what the caller put there. Store the "
                    f"start values in front of loop {axis!r}"
                )
            others = found.intersect_domain(points).range()
            for writer in copied:
                others = others.subtract(nest.embed(writer.id).range())
            if not others.is_empty():
                raise IllegalCast(
                    f"{step}: '{_stmt_text(stmt)}' reads "
                    f"{_cell_text(buf, access[1])}, which a statement after loop "
                    f"{axis!r} may have changed, and the window would miss that"
                )

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
    )
    copy = _fresh_name(f"{buf}_window", taken)
    ids = set(at)

    def read(idx_tuple: tuple[Any, ...]) -> Any:

        return _lanky_Subscript(
            Var(copy), idx_tuple if len(idx_tuple) > 1 else idx_tuple[0]
        )

    def from_copy(expr: Any) -> Any:
        return _rewrite_expr_subscripts(expr, buf, read)

    stmts: list[Stmt] = []
    places: list[list[tuple[float, ...]]] = []
    again = {stmt.id for stmt in copied}
    for stmt in term.stmts:
        *outer, last = own_places(stmt)
        if stmt.id in moved:
            stmt = dataclasses.replace(
                stmt,
                assignee=Access(
                    stmt.assignee.array,
                    tuple(from_copy(index) for index in stmt.assignee.indices),
                ),
                expr=from_copy(stmt.expr),
                guard=None if stmt.guard is None else from_copy(stmt.guard),
                lets=tuple(from_copy(let) for let in stmt.lets),
            )
        if stmt.id in again:
            indices = stmt.assignee.indices
            stmts.append(
                dataclasses.replace(
                    stmt,
                    id=_fresh_name(f"{stmt.id}_window", ids),
                    assignee=Access(copy, indices),
                )
            )
            places.append([*outer, (*last, 0)])
            stmt = dataclasses.replace(stmt, expr=read(indices), lets=())
        stmts.append(stmt)
        places.append([*outer, (*last, 1)])

    typ = dict(term.params)[buf]
    new = dataclasses.replace(
        term,
        stmts=numbered(stmts, places),
        temporaries=(
            *term.temporaries,
            (copy, ArrType(axes=typ.axes, dtype=typ.dtype, ragged=typ.ragged)),
        ),
        scratch=(*term.scratch, copy),
    )
    record = rewrites.replaced(
        term, new, step, f"every value read from {buf} was stored in {copy} before it"
    )
    return rewrites.rewritten(term, new, record), copy
