"""Offset / rescaling streaming rewrite (``offset_term``)."""

from __future__ import annotations

import dataclasses
from typing import Any

import islpy as isl
from lanky.ir import Add, Call, Product, Var
from lanky.terms import render

from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term
from loopty.schedule.streaming.helpers import (
    BEFORE_FIRST,
    EACH_BLOCK,
    FIRST_BLOCK,
    IllegalStreaming,
    State,
    Walk,
    _block_axis_extent,
    _dense_arr,
    _describe_if_statable_term,
    _dims,
    _exp,
    _factors,
    _free,
    _fresh,
    _is_exp,
    _is_number,
    _joined_spelled,
    _meet,
    _minus,
    _over,
    _pieces,
    _pinned,
    _product,
    _replanted,
    _resolve_dtype,
    _same,
    _shifted,
    _shown,
    _sub,
    _sum_spelled,
    _taken,
)
from loopty.schedule.streaming.running import (
    _exponent,
    _logged,
)
from loopty.verify.rewriting import Kept


def offset_term(
    term: Term,
    walk: Walk,
    array: str,
    keep: str,
    text: str,
    where: str,
    made_by: str,
    *,
    weights: str | None = None,
    rescale: str | None = None,
    dtype: Any | None = None,
) -> tuple[Term, Walk, tuple[Kept, ...]]:
    """``term`` with the running maximum of ``exp``'s argument taken out of the st..."""
    if walk.offset is not None:
        raise IllegalStreaming(
            f"{text}: the running states are offset already, by {walk.offset.name}"
        )
    if not isinstance(keep, str) or not keep.isidentifier():
        raise IllegalStreaming(
            f"{text}: keep= names the array the running maximum is kept in, and "
            f"{keep!r} is no name"
        )
    taken = _taken(term)
    if keep in taken:
        raise IllegalStreaming(
            f"{text}: keep= names a new array, and {term.name} has a {keep} already"
        )
    taken.add(keep)
    if weights is not None:
        if not isinstance(weights, str) or not weights.isidentifier():
            raise IllegalStreaming(
                f"{text}: weights= names the array the weights are kept in, and "
                f"{weights!r} is no name"
            )
        if weights in taken:
            raise IllegalStreaming(
                f"{text}: weights= names a new array, and {term.name} has a "
                f"{weights} already"
            )
        taken.add(weights)
    if rescale is not None:
        if not isinstance(rescale, str) or not rescale.isidentifier():
            raise IllegalStreaming(
                f"{text}: rescale= names the array the rescale factor is kept in, "
                f"and {rescale!r} is no name"
            )
        if rescale in taken:
            raise IllegalStreaming(
                f"{text}: rescale= names a new array, and {term.name} has a "
                f"{rescale} already"
            )
        taken.add(rescale)
    state_dtype = term.array_types[walk.states[0].name].dtype
    element = state_dtype if dtype is None else _resolve_dtype(dtype, text)
    stmts = {stmt.id: stmt for stmt in term.stmts}
    t = walk.t
    exponent = None
    block_domain = None
    reduced: list[tuple[State, Any, Any, Any]] = []
    # what each state starts from: ("zero", None, 0), ("exp", x0, c) for
    # exp(x0) * c, or ("plain", None, v)
    found_starts: list[tuple[str, Any, Any]] = []
    for state in walk.states:
        step = stmts[state.step]
        increment = step.expr.children[1]
        if isinstance(increment, Reduction) and increment.op == "sum":
            x, f = _exponent(increment.body, array, text, f"{state.name}'s block")
            if block_domain is None:
                block_domain = (increment.inames, increment.domain)
        else:
            x, f = _exponent(increment, array, text, f"{state.name}'s block")
        if exponent is None:
            exponent = x
        elif not _same(exponent, x):
            raise IllegalStreaming(
                f"{text}: the running states take exp of different terms, "
                f"{render(exponent)} and {render(x)}, and one offset is taken out of "
                "one"
            )
        reduced.append((state, increment, x, f))
        value = state.start_value
        if value is None or _is_number(value, 0):
            found_starts.append(("zero", None, 0.0))
            continue
        exps = [factor for factor in _factors(value) if _is_exp(factor)]
        if len(exps) != 1:
            found_starts.append(("plain", None, value))
            continue
        rest = [factor for factor in _factors(value) if factor is not exps[0]]
        found_starts.append(("exp", exps[0].parameters[0], _product(rest)))
    rows = walk.rows
    pins = walk.rest
    index = (*rows, t)
    at_blocks = _pinned(walk.blocks, pins)
    at_first = _pinned(walk.first, pins)
    if at_blocks is None or at_first is None:
        raise IllegalStreaming(
            f"{text}: the running maximum does not vary along "
            f"{', '.join(pins)}, and is stored once, at 0, which some row does not "
            "have"
        )
    first_any = stmts[walk.states[0].start[0]]
    spelled = dict(zip(first_any.inames, first_any.spelled, strict=False))
    cell = [Var(loop) for loop in index]
    after_cell = [Add((Var(t), 1)) if loop == t else Var(loop) for loop in index]
    shown_index = ", ".join(spelled.get(loop, loop) for loop in index)
    shown_after = ", ".join(
        "t + 1" if loop == t else spelled.get(loop, loop) for loop in index
    )
    m_old = _sub(keep, cell)
    m_new = _sub(keep, after_cell)
    names = {state.name for state in walk.states}
    outputs_now: dict[str, Any] = {}
    read_as = "ratio"
    for output in walk.stmts:
        read = _logged(stmts[output].expr, names, m_new)
        if read is None:
            raise IllegalStreaming(
                f"{text}: {stmts[output].text or output} reads the running states "
                "otherwise than as a ratio of them or through their log, so the "
                "factor the offset puts in them neither cancels nor comes out of a "
                "log; offset a ratio, as a softmax's output is, or a log, as a "
                "log-sum-exp is"
            )
        if read[1]:
            outputs_now[output] = read[0]
            read_as = "log"
    # where m starts: at the states' own start exponent when every start is
    exponents = [x0 for kind, x0, _value in found_starts if kind == "exp"]
    pinned_loops = set(pins)
    own_start = (
        bool(exponents)
        and all(kind != "plain" for kind, _x0, _value in found_starts)
        and not any(_free(x0) & pinned_loops for x0 in exponents)
    )
    distinct: list[Any] = []
    for x0 in exponents:
        if not any(_same(x0, other) for other in distinct):
            distinct.append(x0)
    unpin_rest = weights is not None and block_domain is not None and bool(pins)
    row_loops = walk.loops_without_rest if unpin_rest else walk.loops
    row_spelled = (
        tuple(spelled.get(loop, loop) for loop in walk.loops_without_rest)
        if unpin_rest
        else first_any.spelled
    )
    row_pins: tuple[str, ...] = () if unpin_rest else pins
    at_blocks_row = _over(at_blocks, row_loops) if unpin_rest else at_blocks
    at_first_row = _over(at_first, row_loops) if unpin_rest else at_first

    if own_start:
        start_exponent: Any = distinct[0]
        for other in distinct[1:]:
            start_exponent = Call(Var("fmax"), (start_exponent, other))
    elif block_domain is not None:
        inames, domain = block_domain
        names_m = (*row_loops, *inames)
        domain = _meet(_over(domain, names_m), _over(at_first_row, names_m))
        start_exponent = Reduction(
            "max", tuple(inames), domain, exponent, "exact", outer=at_first_row
        )
    else:
        start_exponent = exponent
    starts: list[tuple[State, Any]] = []
    for state, (kind, x0, value) in zip(walk.states, found_starts, strict=True):
        if kind == "zero":
            starts.append((state, 0.0))
        elif kind == "exp" and own_start and len(distinct) == 1:
            starts.append((state, 1.0 if _is_number(value, 1) else value))
        elif kind == "exp":
            starts.append((state, _product([_exp(_minus(x0, m_old)), value])))
        else:
            starts.append((state, _product([value, _exp(Product((-1, m_old)))])))
    new_starts: list[Stmt] = []
    made: list[tuple[str, str]] = list(walk.made)
    m_start_ids: list[str] = []
    for piece in _pieces(at_first_row):
        identifier = _fresh(f"{keep}_start", taken)
        m_start_ids.append(identifier)
        new_starts.append(
            Stmt(
                id=identifier,
                inames=row_loops,
                domain=piece,
                assignee=Access(keep, tuple(cell)),
                expr=start_exponent,
                kind="assign",
                guard=None,
                where=where,
                text=(
                    f"{keep}[{shown_index}] = {_shown(start_exponent, spelled)}"
                    if own_start
                    else f"{keep}[{shown_index}] = reduce_max(...)"
                ),
                spelled=row_spelled,
                role=BEFORE_FIRST,
            )
        )
        made.append((identifier, made_by))
    if block_domain is not None:
        inames, domain = block_domain
        names_m = (*row_loops, *inames)
        domain = _meet(_over(domain, names_m), _over(at_blocks_row, names_m))
        largest: Any = Reduction(
            "max", tuple(inames), domain, exponent, "exact", outer=at_blocks_row
        )
    else:
        largest = exponent
    step_id = _fresh(f"{keep}_step", taken)
    copies: list[Stmt] = []
    step_domain = at_blocks_row
    if not own_start and block_domain is not None:
        # m starts at the largest exponent of the row's first block, so that
        for piece in _pieces(_meet(at_first_row, at_blocks_row)):
            identifier = _fresh(f"{keep}_first", taken)
            copies.append(
                Stmt(
                    id=identifier,
                    inames=row_loops,
                    domain=piece,
                    assignee=Access(keep, tuple(after_cell)),
                    expr=m_old,
                    kind="assign",
                    guard=None,
                    where=where,
                    text=f"{keep}[{shown_after}] = {keep}[{shown_index}]",
                    spelled=row_spelled,
                    role=FIRST_BLOCK.format(keep=keep),
                )
            )
            made.append((identifier, made_by))
        step_domain = _meet(at_blocks_row, _shifted(at_blocks_row, t, 1))
        largest = dataclasses.replace(
            largest,
            domain=_meet(
                _over(largest.domain, _dims(largest.domain)),
                _over(step_domain, _dims(largest.domain)),
            ),
            outer=step_domain,
        )
    m_step = Stmt(
        id=step_id,
        inames=row_loops,
        domain=step_domain,
        assignee=Access(keep, tuple(after_cell)),
        expr=Call(Var("fmax"), (m_old, largest)),
        kind="assign",
        guard=None,
        where=where,
        text=f"{keep}[{shown_after}] = fmax({keep}[{shown_index}], reduce_max(...))",
        spelled=row_spelled,
        role=EACH_BLOCK,
    )
    made.append((step_id, made_by))
    state_type = term.array_types[walk.states[0].name]
    shape = tuple(
        axis
        for loop, axis in zip(walk.states[0].indices, state_type.axes, strict=True)
        if loop in index
    )
    extra_temps: list[tuple[str, ArrType]] = []
    extra_kept: list[Kept] = []
    extra_binders: list[Any] = []
    middle_stmts: list[Stmt] = []
    weights_stmt_id: str | None = None
    rescale_stmt_id: str | None = None
    if weights is not None:
        from loopty.ir.term import Binder
        from loopty.verify.hypotheses import substitute

        weights_stmt_id = _fresh(f"{weights}_step", taken)
        if block_domain is not None:
            orig_inames, orig_dom = block_domain
            sum_names = _sum_spelled(term)
            p_inames = tuple(_fresh(orig, taken) for orig in orig_inames)
            p_block_spelled = tuple(sum_names.get(orig, orig) for orig in orig_inames)
            p_loop_inames = (*walk.loops_without_rest, *p_inames)
            p_loop_spelled = (
                *(spelled.get(loop, loop) for loop in walk.loops_without_rest),
                *p_block_spelled,
            )
            p_raw_dom = _meet(
                _over(orig_dom, (*walk.loops_without_rest, *orig_inames)),
                _over(at_blocks, (*walk.loops_without_rest, *orig_inames)),
            )
            p_dom = p_raw_dom
            for orig, new_name in zip(orig_inames, p_inames, strict=True):
                pos = p_dom.find_dim_by_name(isl.dim_type.set, orig)
                if pos >= 0:
                    p_dom = p_dom.set_dim_name(isl.dim_type.set, pos, new_name)
            p_rename = {
                orig: Var(new_name)
                for orig, new_name in zip(orig_inames, p_inames, strict=True)
            }
            p_exponent = substitute(exponent, p_rename)
            p_index = (*rows, *p_inames)
            p_index_spelled = (
                *(spelled.get(loop, loop) for loop in rows),
                *p_block_spelled,
            )
            p_cell = tuple(Var(loop) for loop in p_index)
            p_shape_list: list[Any] = [
                axis
                for loop, axis in zip(
                    walk.states[0].indices, state_type.axes, strict=True
                )
                if loop in rows
            ]
            for orig in orig_inames:
                ext = _block_axis_extent(term, array, exponent, orig, p_raw_dom)
                if ext is None:
                    raise IllegalStreaming(
                        f"{text}: the block axis {sum_names.get(orig, orig)} of "
                        f"{weights} has no single extent loopty can read off the domain"
                    )
                p_shape_list.append(ext)
            p_shape = tuple(p_shape_list)
        else:
            p_loop_inames = walk.loops
            p_loop_spelled = first_any.spelled
            p_dom = at_blocks
            p_exponent = exponent
            p_index = index
            p_index_spelled = tuple(spelled.get(loop, loop) for loop in index)
            p_cell = tuple(cell)
            p_shape = shape
        p_spelled_map = dict(zip(p_loop_inames, p_loop_spelled, strict=False))
        p_expr = _exp(_minus(p_exponent, m_new))
        p_stmt = Stmt(
            id=weights_stmt_id,
            inames=p_loop_inames,
            domain=p_dom,
            assignee=Access(weights, p_cell),
            expr=p_expr,
            kind="assign",
            guard=None,
            where=where,
            text=(
                f"{weights}[{', '.join(p_index_spelled)}] = "
                f"{_shown(p_expr, p_spelled_map)}"
            ),
            spelled=p_loop_spelled,
            role=EACH_BLOCK,
        )
        middle_stmts.append(p_stmt)
        made.append((weights_stmt_id, made_by))
        extra_temps.append((weights, _dense_arr(p_shape, element)))
        extra_kept.append(
            Kept(weights, weights_stmt_id, p_index, p_index_spelled, p_shape)
        )
        for loop, sp in zip(p_loop_inames, p_loop_spelled, strict=True):
            extra_binders.append(Binder(loop, sp, where, scope=(weights,)))

    if rescale is not None:
        from loopty.ir.term import Binder

        rescale_stmt_id = _fresh(f"{rescale}_step", taken)
        a_expr = _exp(_minus(m_old, m_new))
        a_stmt = Stmt(
            id=rescale_stmt_id,
            inames=row_loops,
            domain=at_blocks_row,
            assignee=Access(rescale, tuple(cell)),
            expr=a_expr,
            kind="assign",
            guard=None,
            where=where,
            text=f"{rescale}[{shown_index}] = {_shown(a_expr, spelled)}",
            spelled=row_spelled,
            role=EACH_BLOCK,
        )
        middle_stmts.append(a_stmt)
        made.append((rescale_stmt_id, made_by))
        extra_temps.append((rescale, _dense_arr(shape, element)))
        extra_kept.append(
            Kept(
                rescale,
                rescale_stmt_id,
                index,
                tuple(spelled.get(n, n) for n in index),
                shape,
            )
        )
        for loop, sp in zip(row_loops, row_spelled, strict=True):
            extra_binders.append(Binder(loop, sp, where, scope=(rescale,)))

    replaced: dict[str, Stmt] = {}
    updated_states: list[State] = []
    for (state, value), (_state, increment, x, f) in zip(starts, reduced, strict=True):
        drop_rest = unpin_rest and state.pinned == pins
        for identifier in state.start:
            stmt = stmts[identifier]
            if drop_rest:
                replaced[identifier] = dataclasses.replace(
                    stmt,
                    inames=row_loops,
                    domain=_over(stmt.domain, row_loops),
                    spelled=row_spelled,
                    expr=value,
                    text=f"{state.name}[{_joined_spelled(state.indices, spelled)}]"
                    f" = {_shown(value, spelled)}",
                )
            else:
                replaced[identifier] = dataclasses.replace(
                    stmt,
                    expr=value,
                    text=f"{state.name}[{_joined_spelled(state.indices, spelled)}]"
                    f" = {_shown(value, spelled)}",
                )
        step = stmts[state.step]
        if weights is not None:
            if isinstance(increment, Reduction):
                weight = _sub(
                    weights,
                    (
                        *(Var(loop) for loop in rows),
                        *(Var(b) for b in increment.inames),
                    ),
                )
            else:
                weight = _sub(weights, cell)
        else:
            weight = _exp(_minus(x, m_new))
        if isinstance(increment, Reduction):
            inc_dom = (
                _over(increment.domain, (*row_loops, *increment.inames))
                if drop_rest
                else increment.domain
            )
            added = dataclasses.replace(
                increment, domain=inc_dom, body=_product([weight, f])
            )
        else:
            added = _product([weight, f])
        rescale_factor = (
            _sub(rescale, cell) if rescale is not None else _exp(_minus(m_old, m_new))
        )
        expr = Add((Product((rescale_factor, step.expr.children[0])), added))
        scale_text = f"{rescale}[{shown_index}]" if rescale is not None else "exp(...)"
        if drop_rest:
            replaced[state.step] = dataclasses.replace(
                step,
                inames=row_loops,
                domain=_over(step.domain, row_loops),
                spelled=row_spelled,
                expr=expr,
                text=step.text.replace(" = ", f" = {scale_text} * ", 1),
            )
            updated_states.append(dataclasses.replace(state, pinned=()))
        else:
            replaced[state.step] = dataclasses.replace(
                step,
                expr=expr,
                text=step.text.replace(" = ", f" = {scale_text} * ", 1),
            )
            updated_states.append(state)
    walk_ids = set(walk.stmts) | {
        identifier for state in walk.states for identifier in (*state.start, state.step)
    }
    starts_now = [
        replaced[identifier] for state in walk.states for identifier in state.start
    ]
    steps_now = [replaced[state.step] for state in walk.states]
    outputs = [
        dataclasses.replace(stmts[identifier], expr=outputs_now[identifier])
        if identifier in outputs_now
        else stmts[identifier]
        for identifier in walk.stmts
    ]
    if unpin_rest:
        row_starts = [s for s in starts_now if s.inames == row_loops]
        rest_starts = [s for s in starts_now if s.inames != row_loops]
        row_steps = [s for s in steps_now if s.inames == row_loops]
        rest_steps = [s for s in steps_now if s.inames != row_loops]
        new = [
            *new_starts,
            *row_starts,
            *copies,
            m_step,
            *middle_stmts,
            *row_steps,
            *rest_starts,
            *rest_steps,
            *outputs,
        ]
    else:
        new = [
            *new_starts,
            *starts_now,
            *copies,
            m_step,
            *middle_stmts,
            *steps_now,
            *outputs,
        ]
    if weights is not None and block_domain is not None:
        d_t = len(walk.rows) + 1
        placed = [
            dataclasses.replace(
                stmt,
                order=(
                    0,
                    *([0] * len(walk.rows)),
                    position,
                    *([0] * max(0, len(stmt.inames) - d_t)),
                ),
            )
            for position, stmt in enumerate(new)
        ]
    else:
        placed = [
            dataclasses.replace(stmt, order=(0, *([0] * len(walk.loops)), position))
            for position, stmt in enumerate(new)
        ]
    ordered = _replanted(term, tuple(walk_ids), placed)
    binders = (
        (*term.binders, *extra_binders)
        if (term.binders and extra_binders)
        else term.binders
    )
    after = dataclasses.replace(
        term,
        stmts=ordered,
        temporaries=(
            *term.temporaries,
            (keep, _dense_arr(shape, element)),
            *extra_temps,
        ),
        binders=binders,
    )
    copy_ids = tuple(copy.id for copy in copies)
    kept = (
        *(
            Kept(
                keep, identifier, index, tuple(spelled.get(n, n) for n in index), shape
            )
            for identifier in (*m_start_ids, *copy_ids, step_id)
        ),
        *extra_kept,
    )
    state = State(
        keep,
        index,
        tuple(m_start_ids),
        step_id,
        start_exponent,
        exponent,
        row_pins,
        copies=copy_ids,
    )
    info = dataclasses.replace(
        walk,
        states=tuple(updated_states),
        offset=state,
        made=tuple(made),
        read_as=read_as,
        weights=weights,
        weights_stmt=weights_stmt_id,
        rescale=rescale,
        rescale_stmt=rescale_stmt_id,
    )
    after = _describe_if_statable_term(after)
    return after, info, kept
