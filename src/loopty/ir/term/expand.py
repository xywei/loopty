"""Term-level reduction expansion and held-sum rewriting."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING, Any

import islpy as isl
from lanky.ir import (
    Add,
    Subscript,
    Var,
)

from loopty import _lazy_module
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

from .nodes import (
    Access,
    ArrType,
    Expression,
    Reduction,
    Stmt,
    numbered,
    own_places,
)
from .term import (
    Binder,
    Term,
)

if TYPE_CHECKING:
    import numpy as np
else:
    np: Any = _lazy_module("numpy", globals(), "np")


@dataclass(frozen=True)
class ExpandedReduction:
    """Result of expanding a ``reduce_sum`` into explicit accumulation loops."""

    after: Term
    stmt_id: str
    zero_id: str | None
    array: str
    exactness: str
    is_integer: bool
    reassociates: bool
    #: The binders of the sum that became loops, and the names they got.
    binders: tuple[str, ...]
    expanded_binders: tuple[str, ...]
    outer_loops: tuple[str, ...]
    inner_loops: tuple[str, ...]
    aliased_binders: tuple[tuple[Binder, str], ...]
    #: For each statement of ``after``, in order: the statement of the term it
    #: runs a part of, and where among its own loops that statement's loops are.
    origins: tuple[tuple[str, tuple[int, ...]], ...]
    #: The term with the sum in an array of its own, :func:`held_sum_term`, where
    #: the output's sort is another one. ``origins`` then names its statements.
    held: Term | None = None


def _permute_isl_set(
    domain: isl.Set,
    old_names: tuple[str, ...],
    new_names: tuple[str, ...],
) -> isl.Set:
    """Permute/project set dimensions of ``domain`` to ``new_names``."""
    if old_names == new_names:
        return domain
    params = [
        domain.get_dim_name(isl.dim_type.param, i)
        for i in range(domain.dim(isl.dim_type.param))
    ]
    pstr = "[" + ", ".join(params) + "] -> " if params else ""
    src = ", ".join(f"_a{i}" for i in range(len(old_names)))
    index = {name: i for i, name in enumerate(old_names)}
    dst = ", ".join(f"_a{index[name]}" for name in new_names)
    mapping = isl.Map(f"{pstr}{{ [{src}] -> [{dst}] }}")
    out = domain.apply(mapping)
    for i, name in enumerate(new_names):
        out = out.set_dim_name(isl.dim_type.set, i, name)
    return out


def _rename_isl_set_dims(domain: isl.Set, rename: dict[str, str]) -> isl.Set:
    """Rename set dimensions of ``domain`` according to ``rename``."""
    out = domain
    for i in range(out.dim(isl.dim_type.set)):
        name = out.get_dim_name(isl.dim_type.set, i)
        if name in rename:
            out = out.set_dim_name(isl.dim_type.set, i, rename[name])
    return out


def _fresh_term_name(stem: str, taken: set[str]) -> str:
    candidate = stem
    suffix = 0
    while candidate in taken:
        candidate = f"{stem}_{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def _same_expr(a: Any, b: Any) -> bool:
    """Structural equality on pymbolic/lanky expressions without symbolic bool."""
    if type(a) is not type(b):
        return False
    if isinstance(a, VAR_TYPES):
        return a.name == b.name
    if isinstance(a, int | float | complex | str | bool | np.generic):
        return a == b
    if isinstance(a, tuple | list):
        return len(a) == len(b) and all(
            _same_expr(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, EXPR_NODE_TYPES):
        import dataclasses

        if dataclasses.is_dataclass(a):
            return all(
                _same_expr(getattr(a, f.name), getattr(b, f.name))
                for f in dataclasses.fields(a)
            )
        return _same_expr(a.__getinitargs__(), b.__getinitargs__())
    return repr(a) == repr(b)


def _same_subscript(node: Any, assignee: Access) -> bool:
    if not isinstance(node, SUBSCRIPT_TYPES):
        return False
    if not isinstance(node.aggregate, VAR_TYPES):
        return False
    if node.aggregate.name != assignee.array:
        return False
    return _same_expr(node.index_tuple, assignee.indices)


def _has_reduction(node: Any) -> bool:
    """Return True if ``node`` contains any :class:`Reduction` subexpression."""
    import dataclasses

    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Reduction):
            return True
        if isinstance(cur, tuple | list):
            stack.extend(cur)
        elif isinstance(cur, EXPR_NODE_TYPES):
            if dataclasses.is_dataclass(cur):
                for fld in dataclasses.fields(cur):
                    stack.append(getattr(cur, fld.name))
            else:
                stack.extend(cur.__getinitargs__())
    return False


def _extract_top_sum(stmt: Stmt) -> tuple[Reduction, bool, Any]:
    """Return ``(reduction, is_accumulate, init_expr)`` for a top-level sum."""
    if stmt.kind == "assign":
        if isinstance(stmt.expr, Reduction) and stmt.expr.op == "sum":
            return stmt.expr, False, 0
        if isinstance(stmt.expr, ADD_TYPES) and len(stmt.expr.children) == 2:
            left, right = stmt.expr.children
            if (
                isinstance(right, Reduction)
                and right.op == "sum"
                and not _has_reduction(left)
            ):
                return right, False, left
            if (
                isinstance(left, Reduction)
                and left.op == "sum"
                and not _has_reduction(right)
            ):
                return left, False, right
        raise ValueError(
            f"expand_reduction requires a statement assigning a top-level "
            f"reduce_sum(...), not {stmt.text or stmt.id}"
        )
    if stmt.kind == "accumulate" and isinstance(stmt.expr, ADD_TYPES):
        children = stmt.expr.children
        if len(children) == 2:
            left, right = children
            if _same_subscript(left, stmt.assignee) and (
                isinstance(right, Reduction) and right.op == "sum"
            ):
                return right, True, None
            if _same_subscript(right, stmt.assignee) and (
                isinstance(left, Reduction) and left.op == "sum"
            ):
                return left, True, None
    raise ValueError(
        f"expand_reduction requires a statement of the form "
        f"out[...] = reduce_sum(...) or out[...] += reduce_sum(...), "
        f"not {stmt.text or stmt.id}"
    )


def _expr_var_names(expr: Any) -> set[str]:
    """Collect all variable names referenced anywhere inside ``expr``."""
    from loopty.ir.description import fast_init_args

    out: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, VAR_TYPES):
            out.add(node.name)
        elif isinstance(node, SUBSCRIPT_TYPES):
            stack.append(node.aggregate)
            stack.append(node.index)
        elif isinstance(node, tuple | list):
            stack.extend(node)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in fast_init_args(node):
                stack.append(arg)
    return out


def _isl_dims_independent(
    domain: isl.Set,
    loop: str,
    others: tuple[str, ...],
) -> bool:
    """True when ``domain`` has no constraint coupling ``loop`` with ``others``."""
    pos = domain.find_dim_by_name(isl.dim_type.set, loop)
    if pos < 0:
        return True
    without_loop = domain.eliminate(isl.dim_type.set, pos, 1)
    without_others = domain
    for other in others:
        opos = without_others.find_dim_by_name(isl.dim_type.set, other)
        if opos >= 0:
            without_others = without_others.eliminate(isl.dim_type.set, opos, 1)
    return bool(domain.is_equal(without_loop.intersect(without_others)))


def _adds_in_another_sort(red: Reduction, held: ArrType) -> bool:
    """Whether ``red`` names an accumulator of another sort than ``held`` stores."""
    from lanky.terms import structurally_equal

    from loopty.ir.contract import compiled_storage

    if red.dtype is None or structurally_equal(red.dtype, held.dtype):
        return False
    sorts = compiled_storage(red.dtype), compiled_storage(held.dtype)
    return None in sorts or sorts[0] != sorts[1]


def plain_sums(expr: Any) -> tuple[Reduction, ...]:
    """The sums that ``expr`` always adds up: outermost, and under no condition."""
    from loopty.ir.trace import init_args

    if isinstance(expr, Reduction):
        return (expr,) if expr.op == "sum" else ()
    if isinstance(
        expr, SUBSCRIPT_TYPES | IF_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
    ):
        return ()
    if isinstance(expr, tuple | list):
        return tuple(red for child in expr for red in plain_sums(child))
    if isinstance(expr, EXPR_NODE_TYPES):
        return plain_sums(init_args(expr))
    return ()


def _with_node(expr: Any, old: Any, new: Any) -> Any:
    """``expr`` with ``new`` where the node ``old`` itself stands."""
    from loopty.ir.trace import init_args

    if expr is old:
        return new
    if isinstance(expr, tuple | list):
        parts = [_with_node(child, old, new) for child in expr]
        same = all(a is b for a, b in zip(parts, expr, strict=True))
        return expr if same else type(expr)(parts)
    if isinstance(expr, EXPR_NODE_TYPES) and not isinstance(expr, Reduction):
        args = tuple(init_args(expr))
        parts = _with_node(args, old, new)
        return expr if parts is args else type(expr)(*parts)
    return expr


def held_sum_term(
    term: Term, stmt_id: str, into: str | None = None
) -> tuple[Term, str]:
    """``term`` with the sum of ``stmt_id`` stored on its own first, in its sort.

    ``y[i] = reduce_sum(..., dtype=wide)`` becomes ``y_sum[i] = reduce_sum(...)``
    and ``y[i] = y_sum[i]``, where ``y_sum`` has the sort the sum adds in.
    ``into`` names the array. The sum may then stand anywhere in the expression that
    is always computed, and it is the first there.
    Returns the term and the id of the statement with the sum.
    """
    from dataclasses import replace

    from loopty.ir import flow

    stmt = term.stmt(stmt_id)
    target = stmt.assignee
    typ = term.array_types[target.array]
    if into is None:
        red = _extract_top_sum(stmt)[0]
    else:
        found = plain_sums(stmt.expr)
        if not found:
            raise ValueError(
                f"{stmt.text or stmt.id} has no reduce_sum(...) that is always "
                f"computed, so there is nothing to keep in {into}"
            )
        red = found[0]
    why = (
        f"cannot expand reduction into {target.array}: it adds in "
        f"{getattr(red.dtype, 'name', red.dtype)}, and {target.array} holds "
        f"{getattr(typ.dtype, 'name', typ.dtype)}, so the sum needs an array of its "
        "own, and "
        if into is None
        else f"cannot keep the sum of {target.array} in {into}: "
    )
    if any(typ.ragged) or typ.domain is not None:
        raise ValueError(
            f"{why}one with rows of their own lengths is not made here"
            if into is None
            else f"{why}{target.array} has rows of their own lengths, and an array the "
            "kernel makes for itself has not. Give its rows one length, such as "
            "Arr[b, most, R]"
        )
    try:
        cells = flow.access_relation(stmt.inames, stmt.domain, target.indices)
        apart = cells.is_injective()
    except (flow.NonAffine, ValueError):
        apart = False
    if not apart:
        raise ValueError(f"{why}two instances of the statement may store one cell")

    taken = {
        *(name for name, _ in term.params),
        *(name for name, _ in term.temporaries),
        *term.sizes,
        *(name for name, _ in term.reflected),
        *(name for name, _ in term.tables),
        *(name for other in term.stmts for name in (other.id, *other.inames)),
        *(name for binder in term.binders for name in (binder.name, binder.binder)),
    }
    if into is not None and into in taken:
        raise ValueError(f"{why}{term.name} has something of that name already")
    array = into or _fresh_term_name(f"{target.array}_sum", taken)
    made = _fresh_term_name(f"{stmt.id}_sum", taken)
    cell = Subscript(Var(array), target.indices)
    summed = replace(
        stmt,
        id=made,
        assignee=Access(array, target.indices),
        expr=red,
        kind="assign",
        exactness=red.exactness,
        unnarrowed=(),
        role="sum in its own sort" if into is None else f"the sum kept in {into}",
    )
    stored = replace(
        stmt,
        expr=_with_node(stmt.expr, red, cell),
    )
    stmts: list[Stmt] = []
    places: list[list[tuple[float, ...]]] = []
    for other in term.stmts:
        for one, position in (
            ((summed, 0), (stored, 1)) if other.id == stmt.id else ((other, 0),)
        ):
            stmts.append(one)
            *above, last = own_places(other)
            places.append([*above, (*last, position)])

    def with_sum(group: Any) -> Any:
        return replace(
            group,
            statements=tuple(
                name
                for old in group.statements
                for name in ((made, old) if old == stmt.id else (old,))
            ),
        )

    after = replace(
        term,
        stmts=numbered(stmts, places),
        temporaries=(
            *term.temporaries,
            (
                array,
                ArrType(axes=typ.axes, dtype=red.dtype or typ.dtype, ragged=typ.ragged),
            ),
        ),
        scopes=tuple(map(with_sum, term.scopes)),
        calls=tuple(map(with_sum, term.calls)),
    )
    return after, made


def _sums_in_loops(expr: Any, old: tuple[str, ...], new: tuple[str, ...]) -> Any:
    """``expr`` where its statement has the loops ``new``, and not ``old``.

    The domain of a sum names the loops of its statement first. What is bound by a sum
    around it is a parameter there, and becomes one of the loops with that sum.
    """
    from loopty.ir.trace import init_args

    def moved(domain: isl.Set | None) -> isl.Set | None:
        if domain is None:
            return None
        names = tuple(domain.get_var_names(isl.dim_type.set))
        if names[: len(old)] != old:
            return domain  # a term written by hand may leave them out
        for loop in new:
            at = domain.find_dim_by_name(isl.dim_type.param, loop)
            if loop in names:
                continue
            count = domain.dim(isl.dim_type.set)
            if at < 0:
                domain = domain.add_dims(isl.dim_type.set, 1).set_dim_name(
                    isl.dim_type.set, count, loop
                )
            else:
                domain = domain.move_dims(
                    isl.dim_type.set, count, isl.dim_type.param, at, 1
                )
        have = tuple(domain.get_var_names(isl.dim_type.set))
        return _permute_isl_set(domain, have, (*new, *names[len(old):]))

    if isinstance(expr, Reduction):
        return replace(
            expr,
            domain=moved(expr.domain),
            loop_domain=moved(expr.loop_domain),
            body=_sums_in_loops(expr.body, old, new),
        )
    if isinstance(expr, tuple | list):
        return type(expr)([_sums_in_loops(child, old, new) for child in expr])
    if isinstance(expr, EXPR_NODE_TYPES) and _has_reduction(expr):
        return type(expr)(*_sums_in_loops(tuple(init_args(expr)), old, new))
    return expr


def _loops_read_by_bounds(term: Term, domain: isl.Set) -> set[str]:
    """The loops that index what the bounds of ``domain`` read, as in ``near[t]``."""
    reflected = dict(term.reflected)
    out: set[str] = set()
    for name in domain.get_var_names(isl.dim_type.param):
        if name in reflected:
            out |= _expr_var_names(reflected[name])
    return out


def bounds_need(
    term: Term, red: Reduction, loop: str, binders: tuple[str, ...] | None = None
) -> bool:
    """Whether which terms ``red`` has depends on the loop ``loop`` around it."""
    domain = red.loop_domain if red.loop_domain is not None else red.domain
    if loop in _loops_read_by_bounds(term, domain):
        return True
    return not _isl_dims_independent(
        domain, loop, red.inames if binders is None else binders
    )


def expand_reduction_term(
    term: Term,
    stmt_id: str,
    *,
    inner_loops: tuple[str, ...] | None = None,
    binders: tuple[str, ...] | None = None,
    into: str | None = None,
) -> ExpandedReduction:
    """Expand a top-level ``reduce_sum`` in ``stmt_id`` into explicit loops.

    ``into`` names an array that the sum gets of its own, :func:`held_sum_term`.
    """
    from dataclasses import replace

    from loopty.ir.compose import rename_expr
    from loopty.ir.trace import accesses_in

    stmt = term.stmt(stmt_id)
    if into is None:
        red, is_accumulate, init_expr = _extract_top_sum(stmt)
    if into is not None or _adds_in_another_sort(
        red, term.array_types[stmt.assignee.array]
    ):
        # The steps of the sum add in the cell they store it in.
        held, summed = held_sum_term(term, stmt_id, into)
        expanded = expand_reduction_term(
            held, summed, inner_loops=inner_loops, binders=binders
        )
        return replace(expanded, held=held, array=stmt.assignee.array)

    # Guard against clobbering: if the summand reads the output array, zeroing
    # or incrementally updating out[...] before all terms are read changes semantics.
    if any(a.array == stmt.assignee.array for a in accesses_in(red.body)):
        raise ValueError(
            f"cannot expand reduction into {stmt.assignee.array}: the summand "
            f"reads {stmt.assignee.array}, so initializing or updating cells "
            "before all terms are evaluated would overwrite values still read"
        )
    if (
        not is_accumulate
        and stmt.guard is not None
        and any(a.array == stmt.assignee.array for a in accesses_in(stmt.guard))
    ):
        raise ValueError(
            f"cannot expand reduction into {stmt.assignee.array}: the guard "
            f"reads {stmt.assignee.array}"
        )

    if binders is None:
        expanded_binders = red.inames
    else:
        expanded_binders = tuple(binders)
        if not expanded_binders:
            raise ValueError("expand_reduction requires at least one reduction binder")
        if len(set(expanded_binders)) != len(expanded_binders):
            raise ValueError("expand_reduction names a reduction binder twice")
        unknown = [b for b in expanded_binders if b not in red.inames]
        if unknown:
            raise ValueError(
                f"expand_reduction: {', '.join(unknown)} is not a binder of the "
                f"reduction over {', '.join(red.inames)}"
            )
    remaining_binders = tuple(b for b in red.inames if b not in expanded_binders)
    reordered_binders = (expanded_binders + remaining_binders) != red.inames
    init_is_zero = (
        isinstance(init_expr, int | float)
        and not isinstance(init_expr, bool)
        and init_expr == 0
    )
    reassociates = is_accumulate or reordered_binders or (not init_is_zero)

    # Determine which statement loops have reduction bounds depending on them.
    check_dom = red.loop_domain if red.loop_domain is not None else red.domain
    reflected_deps = _loops_read_by_bounds(term, check_dom)

    def can_move_inside(loop: str) -> bool:
        return not bounds_need(term, red, loop, expanded_binders)

    if inner_loops is None:
        last_dep = -1
        for idx, loop in enumerate(stmt.inames):
            if not can_move_inside(loop):
                last_dep = idx
        if last_dep >= 0:
            outer = stmt.inames[: last_dep + 1]
            inner = stmt.inames[last_dep + 1 :]
        elif len(stmt.inames) >= 2:
            outer = stmt.inames[:-1]
            inner = stmt.inames[-1:]
        else:
            outer = ()
            inner = stmt.inames
    else:
        inner = tuple(inner_loops)
        if len(set(inner)) != len(inner):
            raise ValueError("expand_reduction names a statement loop twice")
        unknown = [loop for loop in inner if loop not in stmt.inames]
        if unknown:
            raise ValueError(
                f"expand_reduction: {', '.join(unknown)} is not a loop of "
                f"{stmt.text or stmt.id}"
            )
        for loop in inner:
            if not can_move_inside(loop):
                raise ValueError(
                    f"expand_reduction: the reduction's bounds depend on {loop}, "
                    f"so {loop} cannot be moved inside {', '.join(expanded_binders)}"
                )
        outer = tuple(loop for loop in stmt.inames if loop not in inner)
        stmt_check_dom = (
            stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
        )
        for oloop in outer:
            if not _isl_dims_independent(stmt_check_dom, oloop, inner):
                raise ValueError(
                    f"expand_reduction: {oloop} and {', '.join(inner)} have "
                    "coupled bounds and cannot be separated"
                )

    if (
        not is_accumulate
        and not init_is_zero
        and (*outer, *inner) != stmt.inames
        and any(a.array == stmt.assignee.array for a in accesses_in(init_expr))
    ):
        raise ValueError(
            f"cannot expand reduction into {stmt.assignee.array}: "
            f"reordering loops around an initializer that reads "
            f"{stmt.assignee.array} is not supported"
        )

    # Check if any inverted pair of reduction binders has coupled bounds.
    if reordered_binders:
        orig_pos = {name: idx for idx, name in enumerate(red.inames)}
        ordered_binders = (*expanded_binders, *remaining_binders)
        for i, earlier in enumerate(ordered_binders):
            for later in ordered_binders[i + 1 :]:
                if orig_pos[earlier] <= orig_pos[later]:
                    continue
                if later in reflected_deps or not _isl_dims_independent(
                    check_dom, earlier, (later,)
                ):
                    raise ValueError(
                        f"expand_reduction: {earlier} has bounds depending on "
                        f"{later} and cannot be ordered outside it"
                    )

    # Collect all taken identifiers so fresh zeroing loops/ids never collide.
    stmt_inames_all: set[str] = set()
    other_stmt_inames: set[str] = set()
    taken: set[str] = {
        *(name for name, _ in term.params),
        *(name for name, _ in term.temporaries),
        *term.sizes,
        *(name for name, _ in term.reflected),
        *(s.id for s in term.stmts),
        *(b.name for b in term.binders),
    }
    for s in term.stmts:
        taken.update(s.inames)
        stmt_inames_all.update(s.inames)
        if s.id != stmt.id:
            other_stmt_inames.update(s.inames)

    # Rename any promoted reduction binder whose raw name already belongs to a
    # statement loop in the term, and any moved-inside loop shared with another
    # statement so Loopy does not force the wider loop outside the expanded
    # reduction binder.
    exp_rename: dict[str, str] = {}
    for b in expanded_binders:
        if b in stmt_inames_all:
            exp_rename[b] = _fresh_term_name(f"{b}_exp", taken)
    for loop in inner:
        if loop in other_stmt_inames:
            exp_rename[loop] = _fresh_term_name(f"{loop}_acc", taken)
    # The statement leaves the loops it has with others at depth k. A loop of its new
    # nests below that is no longer the one the others run in.
    k = 0
    while k < len(outer) and outer[k] == stmt.inames[k]:
        k += 1
    moved = tuple(loop for loop in outer[k:] if loop in other_stmt_inames)
    for loop in moved:
        if loop in reflected_deps:
            raise ValueError(
                f"expand_reduction: the reduction has a row of its own for each "
                f"{loop}, and {', '.join(inner)} runs outside {loop}; write the loop "
                f"over {loop} first, so that it is the outer one"
            )
        exp_rename[loop] = _fresh_term_name(f"{loop}_acc", taken)
    promoted_binders = tuple(exp_rename.get(b, b) for b in expanded_binders)
    acc_inner = tuple(exp_rename.get(loop, loop) for loop in inner)

    raw_acc_inames = (*outer, *expanded_binders, *inner)
    acc_outer = tuple(exp_rename.get(loop, loop) for loop in outer)
    acc_inames = (*acc_outer, *promoted_binders, *acc_inner)
    red_dom_names = tuple(
        red.domain.get_dim_name(isl.dim_type.set, i)
        for i in range(red.domain.dim(isl.dim_type.set))
    )
    red_loop_names = (
        None
        if red.loop_domain is None
        else tuple(
            red.loop_domain.get_dim_name(isl.dim_type.set, i)
            for i in range(red.loop_domain.dim(isl.dim_type.set))
        )
    )
    acc_assignee = (
        Access(
            stmt.assignee.array,
            tuple(rename_expr(ix, exp_rename, {}) for ix in stmt.assignee.indices),
        )
        if exp_rename
        else stmt.assignee
    )
    lhs = Subscript(Var(acc_assignee.array), acc_assignee.indices)
    red_body = _sums_in_loops(red.body, stmt.inames, raw_acc_inames)
    if exp_rename:
        red_body = rename_expr(red_body, exp_rename, {})
    if not remaining_binders:
        acc_domain = _permute_isl_set(red.domain, red_dom_names, raw_acc_inames)
        acc_loop_domain = (
            None
            if red.loop_domain is None or red_loop_names is None
            else _permute_isl_set(red.loop_domain, red_loop_names, raw_acc_inames)
        )
        if exp_rename:
            acc_domain = _rename_isl_set_dims(acc_domain, exp_rename)
            if acc_loop_domain is not None:
                acc_loop_domain = _rename_isl_set_dims(acc_loop_domain, exp_rename)
        acc_expr: Any = Add((lhs, red_body))
        acc_unnarrowed = (*stmt.unnarrowed, *red.unnarrowed)
    else:
        acc_domain = _permute_isl_set(red.domain, red_dom_names, raw_acc_inames)
        acc_loop_domain = (
            None
            if red.loop_domain is None or red_loop_names is None
            else _permute_isl_set(red.loop_domain, red_loop_names, raw_acc_inames)
        )
        full_new = (*raw_acc_inames, *remaining_binders)
        rem_domain = _permute_isl_set(red.domain, red_dom_names, full_new)
        rem_loop_domain = (
            None
            if red.loop_domain is None or red_loop_names is None
            else _permute_isl_set(red.loop_domain, red_loop_names, full_new)
        )
        if exp_rename:
            acc_domain = _rename_isl_set_dims(acc_domain, exp_rename)
            rem_domain = _rename_isl_set_dims(rem_domain, exp_rename)
            if acc_loop_domain is not None:
                acc_loop_domain = _rename_isl_set_dims(acc_loop_domain, exp_rename)
            if rem_loop_domain is not None:
                rem_loop_domain = _rename_isl_set_dims(rem_loop_domain, exp_rename)
        inner_red = Reduction(
            op="sum",
            inames=remaining_binders,
            domain=rem_domain,
            body=red_body,
            exactness=red.exactness,
            loop_domain=rem_loop_domain,
            unnarrowed=red.unnarrowed,
            clause=red.clause,
            outer=None,
            dtype=red.dtype,
        )
        acc_expr = Add((lhs, inner_red))
        acc_unnarrowed = stmt.unnarrowed

    orig_order = stmt.order or (0,) * (len(stmt.inames) + 1)
    prefix = orig_order[:k]
    slot = orig_order[k] if k < len(orig_order) else 0

    zero_id: str | None = None
    s_zero: Stmt | None = None
    zero_rename: dict[str, str] = {}
    if not is_accumulate:
        for loop in inner:
            zero_rename[loop] = _fresh_term_name(f"{loop}_zero", taken)
        zero_inames = (*acc_outer, *zero_rename.values())
        zero_rename |= {loop: exp_rename[loop] for loop in moved}
        stmt_dom_names = tuple(
            stmt.domain.get_dim_name(isl.dim_type.set, i)
            for i in range(stmt.domain.dim(isl.dim_type.set))
        )
        ordered_stmt_names = (*outer, *inner)
        zero_domain = _rename_isl_set_dims(
            _permute_isl_set(stmt.domain, stmt_dom_names, ordered_stmt_names),
            zero_rename,
        )
        zero_loop_domain = (
            None
            if stmt.loop_domain is None
            else _rename_isl_set_dims(
                _permute_isl_set(
                    stmt.loop_domain,
                    tuple(
                        stmt.loop_domain.get_dim_name(isl.dim_type.set, i)
                        for i in range(stmt.loop_domain.dim(isl.dim_type.set))
                    ),
                    ordered_stmt_names,
                ),
                zero_rename,
            )
        )
        zero_assignee = Access(
            stmt.assignee.array,
            tuple(rename_expr(ix, zero_rename, {}) for ix in stmt.assignee.indices),
        )
        zero_guard = (
            None if stmt.guard is None else rename_expr(stmt.guard, zero_rename, {})
        )
        zero_path = tuple(
            (
                rename_expr(cond, zero_rename, {}),
                _rename_isl_set_dims(
                    _permute_isl_set(
                        pdom,
                        tuple(
                            pdom.get_dim_name(isl.dim_type.set, i)
                            for i in range(pdom.dim(isl.dim_type.set))
                        ),
                        ordered_stmt_names,
                    ),
                    zero_rename,
                ),
            )
            for cond, pdom in stmt.path
        )
        zero_id = _fresh_term_name(f"{stmt.id}_zero", taken)
        zero_expr = (
            0 if init_is_zero else rename_expr(init_expr, zero_rename, {})
        )
        s_zero = Stmt(
            id=zero_id,
            inames=zero_inames,
            domain=zero_domain,
            assignee=zero_assignee,
            expr=zero_expr,
            kind="assign",
            guard=zero_guard,
            where=stmt.where,
            loop_domain=zero_loop_domain,
            unnarrowed=stmt.unnarrowed,
            exactness=None,
            text=f"{stmt.assignee.array}[...] = {'0' if init_is_zero else 'init'}",
            spelled=zero_inames,
            path=zero_path,
            role="expanded reduction zero",
        )

    # Map original spelled names onto acc_inames.
    spelled_map = dict(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))
    for binder in term.binders:
        if binder.name in expanded_binders:
            target_name = exp_rename.get(binder.name, binder.name)
            spelled_map.setdefault(target_name, binder.binder)
    for orig_b, new_b in exp_rename.items():
        spelled_map.setdefault(new_b, orig_b)
    acc_spelled = tuple(spelled_map.get(name, name) for name in acc_inames)

    # Extend stmt.path domains to acc_inames if guarded.
    acc_guard = (
        None
        if stmt.guard is None
        else (rename_expr(stmt.guard, exp_rename, {}) if exp_rename else stmt.guard)
    )
    acc_path: tuple[tuple[Expression, isl.Set], ...] = ()
    if stmt.path:
        # Intersect each path condition with acc_domain's extra dims when present.
        acc_path = tuple(
            (
                rename_expr(cond, exp_rename, {}) if exp_rename else cond,
                acc_domain,
            )
            for cond, _pdom in stmt.path
        )

    s_acc = Stmt(
        id=stmt.id,
        inames=acc_inames,
        domain=acc_domain,
        assignee=acc_assignee,
        expr=acc_expr,
        kind="accumulate",
        guard=acc_guard,
        where=stmt.where,
        loop_domain=acc_loop_domain,
        unnarrowed=acc_unnarrowed,
        exactness=red.exactness,
        text=stmt.text,
        spelled=acc_spelled,
        path=acc_path,
        role=stmt.role,
    )

    # If any moved-inside loop appears in siblings BOTH before and after stmt,
    # Loopy cannot place a single loop around stmt (which now runs in its own
    # expanded loops in between) without creating a schedule cycle. Split the
    # pre-stmt siblings onto a fresh loop name so both halves remain acyclic.
    stmt_pos = next(i for i, s in enumerate(term.stmts) if s.id == stmt.id)
    before_inames = {
        name for s in term.stmts[:stmt_pos] for name in s.inames
    }
    after_inames = {
        name for s in term.stmts[stmt_pos + 1 :] for name in s.inames
    }
    pre_rename: dict[str, str] = {}
    for loop in (*inner, *moved):
        if loop in before_inames and loop in after_inames:
            pre_rename[loop] = _fresh_term_name(f"{loop}_pre", taken)

    new_stmts: list[Stmt] = []
    for idx_other, other in enumerate(term.stmts):
        if other.id == stmt.id:
            if s_zero is not None:
                new_stmts.append(s_zero)
            new_stmts.append(s_acc)
        else:
            if idx_other < stmt_pos and pre_rename and any(
                n in pre_rename for n in other.inames
            ):
                other_ren = {
                    n: pre_rename[n] for n in other.inames if n in pre_rename
                }
                other_inames = tuple(other_ren.get(n, n) for n in other.inames)
                other_dom = _rename_isl_set_dims(other.domain, other_ren)
                other_ldom = (
                    None
                    if other.loop_domain is None
                    else _rename_isl_set_dims(other.loop_domain, other_ren)
                )
                other_assignee = Access(
                    other.assignee.array,
                    tuple(
                        rename_expr(ix, other_ren, {})
                        for ix in other.assignee.indices
                    ),
                )
                other_expr = rename_expr(other.expr, other_ren, {})
                other_guard = (
                    None
                    if other.guard is None
                    else rename_expr(other.guard, other_ren, {})
                )
                other_path = tuple(
                    (
                        rename_expr(cond, other_ren, {}),
                        _rename_isl_set_dims(pdom, other_ren),
                    )
                    for cond, pdom in other.path
                )
                other = replace(
                    other,
                    inames=other_inames,
                    domain=other_dom,
                    loop_domain=other_ldom,
                    assignee=other_assignee,
                    expr=other_expr,
                    guard=other_guard,
                    path=other_path,
                )
            new_stmts.append(other)

    # The statement leaves its loops for a nest of its own, or two: what stood
    # before it in them stays before, and what stood after it runs after.
    places = {other.id: own_places(other) for other in new_stmts}
    for other in term.stmts:
        at = other.order or (0,) * (len(other.inames) + 1)
        if other.id != stmt.id and at[: k + 1] == (*prefix, slot):
            places[other.id][k] = (slot, -1 if at < orig_order else 2)
    for made, position in ((s_zero, 0), (s_acc, 1)):
        if made is not None:
            places[made.id] = [*((n,) for n in prefix), (slot, 0)]
            places[made.id] += [(0,)] * (len(made.inames) - k)
            places[made.id][len(outer)] = (
                *places[made.id][len(outer)][:1], position
            )
    new_stmts = list(numbered(new_stmts, [places[other.id] for other in new_stmts]))

    # Update binders: flip expanded sum binders from sum=True -> sum=False and
    # record the original sum=True Binder so existing loop handles keep working.
    stmt_scope: tuple[str, ...] = ()
    for binder in term.binders:
        if not binder.sum and binder.name in stmt.inames:
            stmt_scope = binder.scope
            break
    aliased: list[tuple[Binder, str]] = []
    new_binders: list[Binder] = []
    if term.binders:
        promoted_seen: set[str] = set()
        for binder in term.binders:
            if (
                binder.sum
                and binder.name in expanded_binders
                and binder.scope == stmt_scope
            ):
                new_name = exp_rename.get(binder.name, binder.name)
                aliased.append((binder, new_name))
                new_binders.append(replace(binder, name=new_name, sum=False))
                promoted_seen.add(new_name)
            else:
                new_binders.append(binder)
        for orig_b, new_b in zip(expanded_binders, promoted_binders, strict=True):
            if new_b not in promoted_seen:
                new_binders.append(
                    Binder(
                        name=new_b,
                        binder=orig_b,
                        where=stmt.where,
                        sum=False,
                        scope=stmt_scope,
                    )
                )
        for orig_in, new_in in zip(
            (*outer, *inner), (*acc_outer, *acc_inner), strict=True
        ):
            if new_in != orig_in:
                new_binders.append(
                    Binder(
                        name=new_in,
                        binder=orig_in,
                        where=stmt.where,
                        sum=False,
                        scope=stmt_scope,
                    )
                )
        for zname in zero_rename.values():
            if zname in acc_outer:
                continue
            new_binders.append(
                Binder(
                    name=zname,
                    binder=zname,
                    where=stmt.where,
                    sum=False,
                    scope=stmt_scope,
                )
            )
        for orig_p, pname in pre_rename.items():
            new_binders.append(
                Binder(
                    name=pname,
                    binder=orig_p,
                    where=stmt.where,
                    sum=False,
                    scope=stmt_scope,
                )
            )
    else:
        # Hand-built terms with empty binders: synthesize sum=True aliases for
        # any handles created from binders_of(term).
        from loopty.ir.handles import binders_of

        for binder in binders_of(term):
            if binder.sum and binder.name in expanded_binders:
                new_name = exp_rename.get(binder.name, binder.name)
                aliased.append((binder, new_name))

    # Update scopes and calls to include s_zero right before stmt.id.
    new_scopes = term.scopes
    new_calls = term.calls
    if s_zero is not None:
        if term.scopes:
            updated_scopes = []
            for scope in term.scopes:
                if stmt.id in scope.statements:
                    pos = scope.statements.index(stmt.id)
                    updated_scopes.append(
                        replace(
                            scope,
                            statements=(
                                *scope.statements[:pos],
                                s_zero.id,
                                *scope.statements[pos:],
                            ),
                        )
                    )
                else:
                    updated_scopes.append(scope)
            new_scopes = tuple(updated_scopes)
        if term.calls:
            updated_calls = []
            for call in term.calls:
                if stmt.id in call.statements:
                    pos = call.statements.index(stmt.id)
                    updated_calls.append(
                        replace(
                            call,
                            statements=(
                                *call.statements[:pos],
                                s_zero.id,
                                *call.statements[pos:],
                            ),
                        )
                    )
                else:
                    updated_calls.append(call)
            new_calls = tuple(updated_calls)

    is_integer = f"{stmt.id}:0" in term.integer_accumulations
    origins: list[tuple[str, tuple[int, ...]]] = []
    for new in new_stmts:
        if new.id in (stmt.id, zero_id):
            renamed = exp_rename if new.id == stmt.id else zero_rename
            places = tuple(
                new.inames.index(renamed.get(name, name)) for name in stmt.inames
            )
            origins.append((stmt.id, places))
        else:
            origins.append((new.id, tuple(range(len(new.inames)))))
    after = replace(
        term,
        stmts=tuple(new_stmts),
        binders=tuple(new_binders),
        scopes=new_scopes,
        calls=new_calls,
    )
    return ExpandedReduction(
        after=after,
        stmt_id=stmt.id,
        zero_id=zero_id,
        array=stmt.assignee.array,
        exactness=red.exactness,
        is_integer=is_integer,
        reassociates=reassociates,
        binders=tuple(expanded_binders),
        expanded_binders=promoted_binders,
        outer_loops=outer,
        inner_loops=acc_inner,
        aliased_binders=tuple(aliased),
        origins=tuple(origins),
    )
