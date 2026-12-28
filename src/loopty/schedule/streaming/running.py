"""Running-accumulation streaming rewrite (``running_term``)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import islpy as isl
from lanky.ir import Add, Var
from lanky.terms import init_args, render

from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    EXPR_NODE_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term
from loopty.schedule.streaming.helpers import (
    AFTER_LAST,
    BEFORE_FIRST,
    EACH_BLOCK,
    IllegalStreaming,
    State,
    Walk,
    _addends,
    _block_extent,
    _condition_at,
    _constrained,
    _dense_arr,
    _depends,
    _describe_if_statable_term,
    _dims,
    _extent_of,
    _factors,
    _free,
    _fresh,
    _is_exp,
    _meet,
    _over,
    _pieces,
    _pinned,
    _product,
    _reads,
    _replaced,
    _replanted,
    _resolve_dtype,
    _shifted,
    _shown,
    _spelled_of,
    _sub,
    _sum_spelled,
    _taken,
    _the_statement,
)
from loopty.verify.rewriting import Kept


def running_term(
    term: Term,
    array: str,
    targets_of: Any,
    keep: Sequence[str],
    text: str,
    where: str,
    made_by: str,
    *,
    dtype: Any | None = None,
) -> tuple[Term, Walk, tuple[Kept, ...]]:
    """``term`` with the sums ``targets_of`` picks in ``array``'s statement running."""
    stmt = _the_statement(term, array, text)
    spelled = _spelled_of(stmt)
    targets = list(targets_of(stmt))
    if not targets:
        raise IllegalStreaming(f"{text}: {stmt.text or stmt.id} has no such sum")
    names = (keep,) if isinstance(keep, str) else tuple(keep)
    taken = _taken(term)
    for name in names:
        if not isinstance(name, str) or not name.isidentifier():
            raise IllegalStreaming(
                f"{text}: keep= names the arrays the running sums are kept in, and "
                f"{name!r} is no name"
            )
        if name in taken or names.count(name) > 1:
            raise IllegalStreaming(
                f"{text}: keep= names new arrays, and {term.name} has a {name} already"
            )
    if len(names) != len(targets):
        raise IllegalStreaming(
            f"{text}: keep= names one array per running sum, and "
            f"{stmt.text or stmt.id} has {len(targets)}; name {len(targets)}"
        )
    t_names = {target.inames[0] for target in targets}
    if any(len(target.inames) != 1 or target.op != "sum" for target in targets) or (
        len(t_names) != 1
    ):
        raise IllegalStreaming(
            f"{text}: running keeps sums over one loop, and the sums named are over "
            + ", ".join(", ".join(target.inames) for target in targets)
        )
    (t,) = t_names
    if t in stmt.inames:
        t = _fresh(t, taken)
    addends, reduced = _addends(stmt.expr, targets)
    # the loops each state is stored over: those its terms and its start read
    loops = list(stmt.inames)
    reads: list[list[str]] = []
    for target in targets:
        domain = _over(target.domain, (*loops, target.inames[0]))
        free = _free(target.body) | _free(addends[id(target)])
        mine = [loop for loop in loops if loop in free]
        for loop in loops:
            if loop not in mine and _depends(domain, loop):
                mine.append(loop)
        reads.append([loop for loop in loops if loop in mine])
    rows = tuple(loop for loop in loops if all(loop in mine for mine in reads))
    rest = tuple(loop for loop in loops if loop not in rows)
    walk = (*rows, t, *rest)
    blocks = _over(
        _meet(
            _over(targets[0].domain, (*loops, targets[0].inames[0])),
            _over(stmt.domain, (*loops, targets[0].inames[0])),
        ),
        (*loops, targets[0].inames[0]),
    )
    if targets[0].inames[0] != t:
        blocks = blocks.set_dim_name(
            isl.dim_type.set,
            blocks.find_dim_by_name(isl.dim_type.set, targets[0].inames[0]),
            t,
        )
    blocks = _over(blocks, walk)
    for target in targets[1:]:
        other = _over(target.domain, (*loops, target.inames[0]))
        other = other.set_dim_name(isl.dim_type.set, len(loops), t)
        if not _over(other, walk).is_equal(blocks):
            raise IllegalStreaming(
                f"{text}: the sums kept running run over different blocks, and one "
                "walk keeps them all"
            )
    first = blocks.subtract(_shifted(blocks, t, 1).intersect(blocks))
    last = blocks.subtract(_shifted(blocks, t, -1).intersect(blocks))
    _refuse_gaps(first, walk, t, spelled, text, stmt)
    covered = _over(blocks, loops)
    domain = _over(stmt.domain, loops)
    # where a row has no block the sums are over nothing, 0, and the statement
    # stores what is added beside them, in a statement of its own
    missing = domain.subtract(_meet(covered, domain)).coalesce()
    element = (
        term.array_types[stmt.assignee.array].dtype
        if dtype is None
        else _resolve_dtype(dtype, text)
    )
    extent = _block_extent(blocks, t)
    if extent is None:
        raise IllegalStreaming(
            f"{text}: the largest block isl finds has several pieces, so the "
            "states have no one size loopy can be given"
        )
    spelled_walk = {**spelled, t: _sum_spelled(term).get(t, "t")}
    states: list[State] = []
    temporaries: list[tuple[str, ArrType]] = []
    kept: list[Kept] = []
    starts: list[Stmt] = []
    steps: list[Stmt] = []
    made: list[tuple[str, str]] = []
    for name, target, mine in zip(names, targets, reads, strict=True):
        pins = tuple(loop for loop in rest if loop not in mine)
        index = tuple(loop for loop in walk if loop == t or loop in mine)
        shape: list[Any] = []
        for loop in index:
            if loop == t:
                shape.append(extent)
                continue
            size = _extent_of(term, stmt, loop)
            if size is None:
                raise IllegalStreaming(
                    f"{text}: the loop {spelled.get(loop, loop)} of {name} has no "
                    "extent loopty can read off the statement"
                )
            shape.append(size)
        at_blocks = _pinned(blocks, pins)
        at_first = _pinned(first, pins)
        if at_blocks is None or at_first is None:
            shown = ", ".join(spelled.get(pin, pin) for pin in pins)
            raise IllegalStreaming(
                f"{text}: {name} does not vary along {shown}, and is stored once, "
                f"at {shown} = 0, which some row does not have"
            )
        cell = [Var(loop) for loop in index]
        after_cell = [
            Add((Var(t), 1)) if loop == t else Var(loop) for loop in index
        ]
        shown_index = ", ".join(spelled_walk.get(loop, loop) for loop in index)
        shown_after = ", ".join(
            f"{spelled_walk[t]} + 1" if loop == t else spelled_walk.get(loop, loop)
            for loop in index
        )
        start_value = addends[id(target)]
        start_ids: list[str] = []
        for piece in _pieces(at_first):
            identifier = _fresh(f"{name}_start", taken)
            start_ids.append(identifier)
            value = 0.0 if start_value is None else start_value
            starts.append(
                Stmt(
                    id=identifier,
                    inames=walk,
                    domain=piece,
                    assignee=Access(name, tuple(cell)),
                    expr=value,
                    kind="assign",
                    guard=None,
                    where=where,
                    text=f"{name}[{shown_index}] = {_shown(value, spelled_walk)}",
                    spelled=tuple(spelled_walk.get(loop, loop) for loop in walk),
                    role=BEFORE_FIRST,
                )
            )
            made.append((identifier, made_by))
        body = _in_walk(target.body, target.inames[0], t, walk, at_blocks)
        step_id = _fresh(f"{name}_step", taken)
        steps.append(
            Stmt(
                id=step_id,
                inames=walk,
                domain=at_blocks,
                assignee=Access(name, tuple(after_cell)),
                expr=Add((_sub(name, cell), body)),
                kind="assign",
                guard=None,
                where=where,
                text=f"{name}[{shown_after}] = {name}[{shown_index}] + reduce_sum(...)",
                spelled=tuple(spelled_walk.get(loop, loop) for loop in walk),
                role=EACH_BLOCK,
            )
        )
        made.append((step_id, made_by))
        states.append(
            State(
                name,
                index,
                tuple(start_ids),
                step_id,
                start_value,
                target.body,
                pins,
            )
        )
        temporaries.append((name, _dense_arr(shape, element)))
        for identifier in (*start_ids, step_id):
            kept.append(
                Kept(
                    name,
                    identifier,
                    index,
                    tuple(spelled_walk.get(loop, loop) for loop in index),
                    tuple(shape),
                )
            )
    # the statement reads each state after its row's last block
    expr = reduced
    for name, target, state in zip(names, targets, states, strict=True):
        read = _sub(
            name,
            [
                Add((Var(t), 1)) if loop == t else Var(loop)
                for loop in state.indices
            ],
        )
        expr = _replaced(expr, target, read)
    outputs: list[Stmt] = []
    pieces = _pieces(_meet(last, _over(stmt.domain, walk)))
    for position, piece in enumerate(pieces):
        identifier = stmt.id if position == 0 else _fresh(stmt.id, taken)
        outputs.append(
            dataclasses.replace(
                stmt,
                id=identifier,
                inames=walk,
                domain=piece,
                expr=expr,
                loop_domain=None,
                **_condition_at(stmt, {}, walk),
                spelled=tuple(spelled_walk.get(loop, loop) for loop in walk),
                role=AFTER_LAST,
            )
        )
    empty: list[Stmt] = []
    if not missing.is_empty():
        nothing = stmt.expr
        for target in targets:
            nothing = _replaced(nothing, target, 0.0)
        from loopty.verify.hypotheses import substitute

        # When ``missing`` is a pure parameter-guarded slice of ``stmt.domain``
        stmt_dom_aligned = stmt.domain.align_params(missing.get_space())
        pure_param_missing = walk == (*loops, t) and missing.is_equal(
            stmt_dom_aligned.intersect_params(missing.params())
        )
        for piece in _pieces(missing):
            identifier = _fresh(f"{stmt.id}_no_block", taken)
            if pure_param_missing:
                empty.append(
                    dataclasses.replace(
                        stmt,
                        id=identifier,
                        inames=loops,
                        domain=piece,
                        assignee=stmt.assignee,
                        expr=nothing,
                        loop_domain=None,
                        order=(0, *([0] * len(loops))),
                        spelled=tuple(spelled.get(loop, loop) for loop in loops),
                    )
                )
            else:
                # loops of their own: loopy defines each loop variable once
                fresh = {loop: _fresh(loop, taken) for loop in loops}
                for position, loop in enumerate(loops):
                    piece = piece.set_dim_name(isl.dim_type.set, position, fresh[loop])
                renamed = {old: Var(new) for old, new in fresh.items()}
                empty.append(
                    dataclasses.replace(
                        stmt,
                        id=identifier,
                        inames=tuple(fresh[loop] for loop in loops),
                        domain=piece,
                        assignee=Access(
                            stmt.assignee.array,
                            tuple(
                                substitute(i, renamed) for i in stmt.assignee.indices
                            ),
                        ),
                        expr=substitute(nothing, renamed),
                        **_condition_at(stmt, renamed),
                        loop_domain=None,
                        order=(0, *([0] * len(loops))),
                        spelled=tuple(spelled.get(loop, loop) for loop in loops),
                    )
                )
            made.append((identifier, made_by))
    ordered = _replanted(
        term,
        (stmt.id,),
        [
            dataclasses.replace(other, order=(0, *([0] * len(walk)), position))
            for position, other in enumerate([*starts, *steps, *outputs])
        ],
        empty,
    )
    after = _describe_if_statable_term(
        dataclasses.replace(
            term,
            stmts=ordered,
            temporaries=(*term.temporaries, *temporaries),
        )
    )
    info = Walk(
        array=array,
        empty=tuple(other.id for other in empty),
        stmts=tuple(output.id for output in outputs),
        t=t,
        rows=rows,
        rest=rest,
        blocks=blocks,
        first=first,
        last=last,
        states=tuple(states),
        made=tuple(made),
    )
    return after, info, tuple(kept)


def first_cells_refuting(first: isl.Set, instances: isl.Set, t: str) -> isl.Set:
    """The instances with no cell before their row's first block, or more than one."""
    position = first.find_dim_by_name(isl.dim_type.set, t)
    others = [name for name in _dims(first) if name != t]
    later = _fresh(f"{t}_later", set(_dims(first)))
    walk = _dims(first)
    one = _over(first, (*walk, later))
    two = _over(first.set_dim_name(isl.dim_type.set, position, later), (*walk, later))
    several = _over(_constrained(_meet(one, two), f"{t} < {later}"), others)
    instances = _over(instances, others)
    has = _over(first, others)
    missing = instances.subtract(_meet(has, instances))
    return missing.union(_meet(several, instances)).coalesce()


def output_instances(term: Term, walk: Walk) -> isl.Set:
    """The instances of the statements a walk's output is, over its loops but ``t``."""
    others = [loop for loop in walk.loops if loop != walk.t]
    found: isl.Set | None = None
    for identifier in walk.stmts:
        piece = _over(term.stmt(identifier).domain, others)
        if found is None:
            found = piece
        else:
            found = found.align_params(piece.get_space()).union(
                piece.align_params(found.get_space())
            )
    assert found is not None
    return found


def _refuse_gaps(
    first: isl.Set,
    walk: Sequence[str],
    t: str,
    spelled: Mapping[str, str],
    text: str,
    stmt: Stmt,
) -> None:
    """Refuse a row whose blocks have a gap: two first blocks, isl's witness."""
    later = _fresh(f"{t}_later", set(walk))
    one = _over(first, (*walk, later))
    renamed = first.set_dim_name(
        isl.dim_type.set, first.find_dim_by_name(isl.dim_type.set, t), later
    )
    two = _over(renamed, (*walk, later))
    both = _constrained(_meet(one, two), f"{t} < {later}")
    if both.is_empty():
        return
    point = both.sample_point()
    names = [*walk, later]
    values = {
        name: point.get_coordinate_val(isl.dim_type.set, position).to_python()
        for position, name in enumerate(names)
    }
    rows = ", ".join(
        f"{spelled.get(name, name)}={values[name]}" for name in walk if name != t
    )
    raise IllegalStreaming(
        f"{text}: at {rows} the blocks of {stmt.assignee.array}'s sums start twice, "
        f"at t = {values[t]} and at t = {values[later]} (isl's witness), so the "
        f"cell before t = {values[later]} is stored by no block; a running state "
        "needs the blocks of a row one after another: split by a block that "
        "leaves no gap"
    )


def _in_walk(body: Any, binder: str, t: str, walk: Sequence[str], at: isl.Set) -> Any:
    """``body``, a block's term, at the walk's instances: its sums over the walk."""
    if binder != t:
        from loopty.verify.hypotheses import substitute

        body = substitute(body, {binder: Var(t)})

    def visit(node: Any) -> Any:
        if isinstance(node, Reduction):
            names = (*walk, *node.inames)
            domain = node.domain
            if binder != t and domain.find_dim_by_name(isl.dim_type.param, binder) >= 0:
                position = domain.find_dim_by_name(isl.dim_type.param, binder)
                domain = domain.set_dim_name(isl.dim_type.param, position, t)
            domain = _meet(_over(domain, names), _over(at, names))
            return dataclasses.replace(node, domain=domain, loop_domain=None)
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            items = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        return node

    return visit(body)


def _exponent(body: Any, array: str, text: str, what: str) -> tuple[Any, Any]:
    """``(x, f)`` with ``body == exp(x) * f``, ``x`` reading ``array`` and ``f`` not."""
    factors = _factors(body)
    found = [
        factor for factor in factors if _is_exp(factor) and array in _reads(factor)
    ]
    others = [factor for factor in factors if not any(factor is f for f in found)]
    if len(found) != 1 or any(array in _reads(other) for other in others):
        outside = [other for other in others if array in _reads(other)]
        shown = render(outside[0]) if outside else render(body)
        raise IllegalStreaming(
            f"{text}: {what} reads {array} outside one exponential, {shown}; only "
            f"exp({array}) has an offset to take out"
        )
    return found[0].parameters[0], _product(others)


def _degree(expr: Any, states: set[str]) -> int | None:
    """How many state reads each term of ``expr`` multiplies; ``None`` if not one."""
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        if expr.aggregate.name in states:
            return 1
        return 0 if not (_reads(expr) & states) else None
    if not (_reads(expr) & states):
        return 0
    if isinstance(expr, PRODUCT_TYPES):
        degrees = [_degree(child, states) for child in expr.children]
        return None if None in degrees else sum(degrees)  # type: ignore[arg-type]
    if isinstance(expr, QUOTIENT_TYPES):
        top, bottom = _degree(expr.numerator, states), _degree(expr.denominator, states)
        return None if top is None or bottom is None else top - bottom
    if isinstance(expr, ADD_TYPES):
        degrees = {_degree(child, states) for child in expr.children}
        return degrees.pop() if len(degrees) == 1 else None
    return None


def _is_log(node: Any) -> bool:
    return (
        isinstance(node, CALL_TYPES)
        and isinstance(node.function, VAR_TYPES)
        and node.function.name == "log"
        and len(node.parameters) == 1
    )


def _logged(expr: Any, states: set[str], offset: Any) -> tuple[Any, bool] | None:
    """``expr`` with each ``log(S)``, ``S`` of degree one in the states, as ``offs..."""
    found = False

    def visit(node: Any, hole: bool) -> Any:
        nonlocal found
        if _is_log(node) and _degree(node.parameters[0], states) == 1:
            found = True
            return Var("_log_") if hole else Add((offset, node))
        if isinstance(node, Reduction):
            return node
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            items = tuple(visit(arg, hole) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        return node

    if _degree(visit(expr, True), states) != 0:
        return None
    return visit(expr, False), found
