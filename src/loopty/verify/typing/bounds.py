"""In-bounds access checking, guard justification, and mixed/offset facts."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import islpy as isl
from lanky.ir import Add as _lanky_Add
from lanky.ir import Product as _lanky_Product
from lanky.ir import Var as _lanky_Var
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import FinType
from lanky.terms import Var, init_args, render, structurally_equal

from loopty.ir import flow
from loopty.ir.expr import (
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    LOGICAL_AND_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import ArrType, FiberSelector, Term
from loopty.ir.trace import accesses_in, reductions_in
from loopty.verify.decided import CAUSE, Cause, why_not
from loopty.verify.obligations import (
    Stated,
    in_bounds_obligation,
    mixed_in_bounds_obligation,
    offset_in_bounds_obligation,
)
from loopty.verify.oracle import Subset

from .common import (
    _access_text,
    _align_both,
    _by_type_rests_on,
    _element_sort_ids,
    _index_type,
    _is_widened,
    _justified_by_type,
    _listed,
    _names,
    _sort_reason,
    _unnarrowed,
    _within,
)
from .layouts import _read_behind, _rewritten_layouts, layout_fact_ids


def _guard_conjuncts(guard: Any) -> tuple[Any, ...]:
    """Flatten top-level ``LogicalAnd`` conjuncts of ``guard``."""
    from loopty.ir.expr import simplify_bool_guard

    guard = simplify_bool_guard(guard)
    if guard is None or guard is True:
        return ()
    if isinstance(guard, LOGICAL_AND_TYPES):
        out: list[Any] = []
        for child in guard.children:
            out.extend(_guard_conjuncts(child))
        return tuple(out)
    return (guard,)


def _guard_bounds_axis(index: Any, size: Any, conjuncts: tuple[Any, ...]) -> str | None:
    """Return a proof reason if ``conjuncts`` directly bound ``0 <= index < size``."""
    has_lower = False
    upper_reason: str | None = None
    for cond in conjuncts:
        if not isinstance(cond, COMPARISON_TYPES):
            continue
        left, op, right = cond.left, cond.operator, cond.right
        if structurally_equal(left, index):
            if (
                op == ">="
                and isinstance(right, int)
                and not isinstance(right, bool)
                and right >= 0
            ) or (
                op == ">"
                and isinstance(right, int)
                and not isinstance(right, bool)
                and right >= -1
            ):
                has_lower = True
            elif op == "<" and _within(right, size):
                upper_reason = f"{render(index)} < {render(right)}"
            elif (
                op == "<="
                and isinstance(right, int)
                and not isinstance(right, bool)
                and _within(right + 1, size)
            ):
                upper_reason = f"{render(index)} <= {right}"
        elif structurally_equal(right, index):
            if (
                op == "<="
                and isinstance(left, int)
                and not isinstance(left, bool)
                and left >= 0
            ) or (
                op == "<"
                and isinstance(left, int)
                and not isinstance(left, bool)
                and left >= -1
            ):
                has_lower = True
            elif op == ">" and _within(left, size):
                upper_reason = f"{render(index)} < {render(left)}"
            elif (
                op == ">="
                and isinstance(left, int)
                and not isinstance(left, bool)
                and _within(left + 1, size)
            ):
                upper_reason = f"{render(index)} <= {left}"
    if has_lower and upper_reason is not None:
        return f"0 <= {upper_reason}"
    return None


def _justified_by_guard(
    indices: Sequence[Any], arrtype: ArrType, guard: Any, types: dict[str, Any]
) -> str | None:
    """Explain why every index is in bounds from explicit guard bounds + types."""
    if guard is None:
        return None
    conjuncts = _guard_conjuncts(guard)
    if not conjuncts:
        return None
    reasons: list[str] = []
    used_guard = False
    for axis, index in enumerate(indices):
        if axis >= len(arrtype.axes) or arrtype.ragged[axis]:
            return None
        size = arrtype.axes[axis]
        declared = _index_type(index, types)
        if isinstance(declared, FinType) and _within(declared.bound, size):
            reasons.append(_sort_reason(index, declared, size))
            continue
        if (
            isinstance(index, int)
            and not isinstance(index, bool)
            and index >= 0
            and _within(index + 1, size)
        ):
            reasons.append(f"0 <= {index} < {render(size)}")
            continue
        g_reason = _guard_bounds_axis(index, size, conjuncts)
        if g_reason is None:
            return None
        used_guard = True
        reasons.append(g_reason)
    return ", ".join(reasons) if (reasons and used_guard) else None


def _fiber_access(
    inames: tuple[str, ...], domain: isl.Set, indices: tuple[Any, ...],
    cells: isl.Set, selectors: dict[str, Any],
) -> isl.Map | None:
    """Read one instance's immutable selector at the same point as its fiber."""
    here = [
        (name, selectors[name]) for name in domain.get_var_names(isl.dim_type.param)
        if name in selectors
    ]
    if not here:
        return None
    coordinates = tuple(
        next((Var(name) for name, expr in here if structurally_equal(expr, index)),
             index)
        for index in indices
    )
    relation = flow.access_relation(inames, domain, coordinates)
    reached, available = _align_both(relation.range(), cells)
    return relation if reached.is_subset(available) else None


def in_bounds_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None,
    include_temporaries: bool = False,
) -> list[Fact]:
    """One fact per array access: the cells it reaches are cells the array has."""
    from loopty.ir.table import table_type

    types = dict(term.params)
    if include_temporaries:
        types.update(term.temporaries)
    else:
        types.update(
            (name, typ) for name, typ in term.temporaries if typ.layout is not None
        )
    types.update(
        (name, table_type(values, for_indices=True)) for name, values in term.tables
    )
    # The rows of a family whose offsets nobody declares, which a row's length
    # read as a size selects from (flow.row_selections).
    implicit = flow.implicit_rows(term)
    types.update(
        (family, typ) for family, typ in implicit.items() if family not in types
    )
    sizes = flow.size_names(term)
    sorts = _element_sort_ids(term, owner, module=module, line=line)
    layouts = layout_fact_ids(
        term, owner, module=module, line=line, need="layout-in-bounds"
    )
    # One table for the whole term: the cells an array has and the cells an
    # access reaches are two isl sets that get compared, so both have to call
    # ``cnt[r]`` by the parameter the statement domains already use.
    reflections = term.reflections
    written = {stmt.assignee.array for stmt in term.stmts}
    selectors = {
        name: expr.then for name, expr in term.reflected
        if isinstance(expr, FiberSelector)
        and all(access.array not in written for access in accesses_in(expr))
    }
    families = _rewritten_layouts(term)
    stmt_name = _names(term)
    facts: list[Fact] = []
    for stmt in term.stmts:
        listed: dict[
            tuple[str, str, str],
            list[tuple[tuple[Any, ...], tuple[str, ...], isl.Set]],
        ] = {}
        early = _early_reads(stmt)
        selected = flow.row_selections(stmt, term) if implicit else ()
        for array, indices, kind, inames, domain in (
            *flow.statement_accesses(stmt, term),
            *(layout.read for layout in selected),
            *(read for read, _why in early),
        ):
            if not isinstance(types.get(array), ArrType) or array == term.result:
                # A rule's result is the one cell its value is written into,
                # which the rule's body never names.
                continue
            text = _access_text(array, indices)
            listed.setdefault((array, kind, text), []).append(
                (tuple(indices), inames, domain)
            )
        roles = _layout_roles(stmt, term)
        listed, over = _gathered_over_unrolled(stmt, listed, types, roles, sizes)
        masked = _masked_reads(stmt)
        for (array, kind, text), places in listed.items():
            arrtype = types[array]
            indices = places[0][0]
            unrolled = over.get((array, kind, text))
            each = "" if unrolled is None else " for every {} in Fin({})".format(
                *unrolled
            )
            # "for every d in Fin(3) and every instance of y[i] = ... (f.py:3)":
            # the binder first, which a table that cuts the row keeps on screen
            instances = (
                f"{each}{' and' if each else ' for'} every instance of "
                f"{stmt_name(stmt.id)}"
            )
            identifier = fact_id(
                "in-bounds",
                owner,
                module=module,
                line=line,
                detail=f"{stmt.id}:{kind}:{text}",
            )
            role = roles.get((array, kind, text))
            subject = text if role is None else f"{text}, {role},"
            layout = {} if role is None else {"layout": role}
            behind = None
            for _indices, inames, domain in places if families else ():
                behind = _read_behind(term, stmt, array, inames, domain, families)
                if behind is not None:
                    break
            if behind is not None:
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds{instances}",
                        term=None,
                        status=Status.ASSUMED,
                        provenance={"reason": behind, **layout},
                        where=stmt.where,
                        owner=owner,
                        rests_on=layouts.get(array, ()),
                    )
                )
                continue
            reasons = [
                _justified_by_type(place[0], arrtype, types) for place in places
            ]
            reason = reasons[0] if None not in reasons else None
            if reason is not None:
                rests_on = _by_type_rests_on(
                    [place[0] for place in places], types, sorts, layouts
                )
                rests_on += layouts.get(array, ())
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds by type ({reason})",
                        term=None,
                        status=Status.DECIDED,
                        decided_by="type",
                        provenance={
                            "rule": "index type",
                            "reason": reason,
                            **layout,
                        },
                        where=stmt.where,
                        owner=owner,
                        rests_on=rests_on,
                    )
                )
                continue
            guard_reasons = [
                _justified_by_guard(place[0], arrtype, stmt.guard, types)
                for place in places
            ]
            guard_reason = guard_reasons[0] if None not in guard_reasons else None
            if guard_reason is not None:
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds by guard ({guard_reason})",
                        term=None,
                        status=Status.DECIDED,
                        decided_by="guard",
                        provenance={
                            "rule": "guard bounds",
                            "reason": guard_reason,
                            **layout,
                        },
                        where=stmt.where,
                        owner=owner,
                        rests_on=layouts.get(array, ()),
                    )
                )
                continue
            mixed = _mixed_fact(
                term,
                stmt,
                places,
                arrtype,
                types,
                identifier=identifier,
                subject=subject,
                text=text,
                array=array,
                owner=owner,
                layout=layout,
                rests_on=(
                    *_by_type_rests_on(
                        [place[0] for place in places], types, sorts, layouts
                    ),
                    *layouts.get(array, ()),
                ),
            )
            if mixed is not None:
                facts.append(mixed)
                continue
            offset = _offset_fact(
                term,
                stmt,
                places,
                arrtype,
                types,
                identifier=identifier,
                subject=subject,
                text=text,
                array=array,
                owner=owner,
                layout=layout,
                sorts=sorts,
                layouts=layouts,
            )
            if offset is not None:
                facts.append(offset)
                continue
            from loopty.verify.isl_quota import isl_quota

            try:
                with isl_quota(label="typing.in_bounds_facts"):
                    widened = False
                    reached = None
                    described = flow.cell_set(
                        arrtype, indices, reflections=reflections
                    )
                    for place_indices, inames, domain in places:
                        relation = flow.access_relation(
                            inames, domain, place_indices
                        )
                        if (
                            selectors
                            and arrtype.domain is not None
                            and _is_widened(relation, place_indices)
                        ):
                            matched = _fiber_access(
                                inames, domain, place_indices, described, selectors
                            )
                            if matched is not None:
                                relation = matched
                        widened = widened or _is_widened(relation, place_indices)
                        part = relation.range()
                        if reached is not None:
                            reached, part = _align_both(reached, part)
                            part = reached.union(part).coalesce()
                        reached = part
                    reached, cells = _align_both(reached, described)
                    reached = flow.assume_extents(
                        flow.assume_sizes(reached, sizes), term
                    )
                    cells = flow.assume_extents(
                        flow.assume_sizes(cells, sizes), term
                    )
            except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds{each}",
                        term=None,
                        status=Status.ASSUMED,
                        provenance={**why_not(exc), **layout},
                        where=stmt.where,
                        owner=owner,
                    )
                )
                continue
            if widened:
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds{each}",
                        term=None,
                        status=Status.ASSUMED,
                        provenance={
                            CAUSE: Cause.NOT_AFFINE.value,
                            "reason": (
                                "the index is not quasi-affine and its type does "
                                "not bound it, so isl is not asked"
                            ),
                            **layout,
                        },
                        where=stmt.where,
                        owner=owner,
                    )
                )
                continue
            exact = _exact_guard_places(stmt)
            wide = any(id(place[2]) not in exact for place in places)
            masks = masked.get((array, text), ())
            order = [
                why for read, why in early
                if kind == "read" and read[0] == array
                and _access_text(array, read[1]) == text
            ]
            description = f"cells {text} reaches are cells {array} has"
            if order and not reached.is_subset(cells):
                description = f"{description} ({order[0]})"
            facts.append(
                Fact(
                    id=identifier,
                    kind="in-bounds",
                    statement=f"{subject} is in bounds{instances}",
                    term=Subset(
                        reached,
                        cells,
                        description=description,
                        labels=tuple(f"a{k}" for k in range(len(indices))),
                        lean=Stated(
                            partial(
                                in_bounds_obligation,
                                term,
                                tuple(places),
                                described,
                                array,
                                text,
                            )
                        ),
                    ),
                    status=Status.ASSUMED,
                    provenance={
                        "access": text,
                        "statement": stmt.id,
                        **layout,
                        **_unnarrowed(stmt, wide=wide, masks=masks),
                    },
                    where=stmt.where,
                    owner=owner,
                    rests_on=layouts.get(array, ()),
                )
            )
    return facts


def _early_reads(stmt: Any) -> list[tuple[Any, str]]:
    """The reads a sum's conditions make before a later condition bounds the sum.

    Each read is over the points at which Python makes it, with what to write
    instead; see :func:`loopty.ir.trace.guards.asked_first`.
    """
    from loopty.ir.trace.guards import asked_first, constraints_of

    out: list[tuple[Any, str]] = []
    for reduction in reductions_in(stmt.expr):
        early = asked_first(reduction)
        if not early:
            continue
        points = _where_it_runs(reduction.loop_domain, stmt.domain)
        inames = (*stmt.inames, *reduction.inames)
        for part, why in early:
            if why is None:
                for text in constraints_of(part):
                    points = _where(points, text)
                continue
            for access in accesses_in(part):
                out.append(
                    ((access.array, access.indices, "read", inames, points), why)
                )
    return out


def _where_it_runs(points: isl.Set, statement: isl.Set) -> isl.Set:
    """``points`` of a sum's loops at which its statement runs."""
    names = points.get_var_names(isl.dim_type.set)
    outer = statement.get_var_names(isl.dim_type.set)
    if names[: len(outer)] != outer:
        return points
    runs = statement.add_dims(isl.dim_type.set, len(names) - len(outer))
    for k in range(len(outer), len(names)):
        runs = runs.set_dim_name(isl.dim_type.set, k, names[k])
    runs, points = _align_both(runs, points)
    narrowed = points.intersect(runs)
    return points if narrowed.is_equal(points) else narrowed


def _where(points: isl.Set, text: str) -> isl.Set:
    """``points`` where the constraint ``text`` holds."""
    dims = points.get_var_names(isl.dim_type.set)
    params = dict.fromkeys(points.get_var_names(isl.dim_type.param))
    params.update(dict.fromkeys(sorted(flow.free_names(text) - set(dims))))
    held = isl.Set(f"[{', '.join(params)}] -> {{ [{', '.join(dims)}] : {text} }}")
    points, held = _align_both(points, held)
    return points.intersect(held)


def _gathered_over_unrolled(
    stmt: Any,
    listed: dict[tuple[str, str, str], list[Any]],
    types: dict[str, Any],
    roles: Mapping[tuple[str, str, str], str],
    sizes: Any,
) -> tuple[dict[tuple[str, str, str], list[Any]], dict[tuple[str, str, str], Any]]:
    """``listed`` with the accesses of an unrolled sum's terms gathered into one."""
    if not stmt.unrolled:
        return listed, {}
    groups: dict[tuple[str, str, str], list[tuple[Any, Any, list[int]]]] = {}
    for key, places in listed.items():
        array, kind, _ = key
        arrtype = types[array]
        indices = places[0][0]
        if (
            any(arrtype.ragged)
            or key in roles
            or len({_access_text(array, place[0]) for place in places}) != 1
            or any(_justified_by_type(place[0], arrtype, types) for place in places)
            or _mixed_axes(indices, arrtype, types) is not None
        ):
            continue
        leaves: list[int] = []
        holed = _holed(tuple(indices), leaves)
        if not leaves:
            continue
        groups.setdefault((array, kind, _access_text(array, holed)), []).append(
            (key, holed, leaves)
        )
    taken = {*stmt.inames, *(str(size) for size in sizes)}
    gathered: dict[tuple[str, str, str], tuple[tuple[str, str, str], Any]] = {}
    over: dict[tuple[str, str, str], Any] = {}
    for (array, kind, skeleton), members in groups.items():
        names = taken | set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", skeleton))
        for binder, count in stmt.unrolled:
            if len(members) != count or count < 2 or binder in names:
                continue
            forms = _progression([leaves for _, _, leaves in members])
            if forms is None:
                continue
            indices = _filled(members[0][1], forms, binder)
            merged = (array, kind, _access_text(array, indices))
            for key, _, _ in members:
                gathered[key] = (merged, members[0][0])
            over[merged] = (binder, count)
            break
    if not gathered:
        return listed, {}
    out: dict[tuple[str, str, str], list[Any]] = {}
    for key, places in listed.items():
        if key not in gathered:
            out[key] = places
            continue
        merged, _first = gathered[key]
        out.setdefault(merged, []).extend(places)
    return out, over


def _holed(expr: Any, leaves: list[int]) -> Any:
    """``expr`` with each integer in it a hole, the integers appended to ``leaves``."""
    if isinstance(expr, bool):
        return expr
    if isinstance(expr, int):
        leaves.append(expr)
        return _lanky_Var(f"_hole{len(leaves) - 1}")
    if isinstance(expr, tuple):
        return tuple(_holed(item, leaves) for item in expr)
    if isinstance(expr, EXPR_NODE_TYPES) and not isinstance(expr, VAR_TYPES):
        return type(expr)(*(_holed(arg, leaves) for arg in init_args(expr)))
    return expr


def _progression(lists: Sequence[Sequence[int]]) -> list[tuple[int, int]] | None:
    """Each position's ``(a, b)``: its integers are ``a * v + b``, ``v = 0, 1, ...``."""
    for order in (list(lists), sorted(lists)):
        forms = []
        for position in range(len(order[0])):
            values = [leaves[position] for leaves in order]
            step, start = values[1] - values[0], values[0]
            if any(value != step * v + start for v, value in enumerate(values)):
                break
            forms.append((step, start))
        else:
            if any(step for step, _ in forms):
                return forms
    return None


def _filled(holed: Any, forms: Sequence[tuple[int, int]], binder: str) -> Any:
    """``holed`` with each hole ``a * binder + b``, as :func:`_progression` read it."""
    if isinstance(holed, VAR_TYPES) and holed.name.startswith("_hole"):
        step, start = forms[int(holed.name.removeprefix("_hole"))]
        if not step:
            return start
        var = _lanky_Var(binder)
        moved = var if step == 1 else _lanky_Product((step, var))
        return moved if not start else _lanky_Add((moved, start))
    if isinstance(holed, tuple):
        return tuple(_filled(item, forms, binder) for item in holed)
    if isinstance(holed, EXPR_NODE_TYPES) and not isinstance(holed, VAR_TYPES):
        return type(holed)(*(_filled(arg, forms, binder) for arg in init_args(holed)))
    return holed


def _mixed_axes(
    indices: Sequence[Any], arrtype: ArrType, types: dict[str, Any]
) -> tuple[list[tuple[int, Any, str]], list[int]] | None:
    """The axes of an access in bounds by type, and the affine others; ``None`` else."""
    if any(arrtype.ragged) or arrtype.domain is not None:
        return None
    if len(indices) != len(arrtype.axes):
        return None
    typed: list[tuple[int, Any, str]] = []
    affine: list[int] = []
    for axis, index in enumerate(indices):
        declared = _index_type(index, types)
        if isinstance(declared, FinType) and _within(
            declared.bound, arrtype.axes[axis]
        ):
            reason = _sort_reason(index, declared, arrtype.axes[axis])
            typed.append((axis, declared.bound, reason))
            continue
        try:
            flow.expr_text(index, None, None)
        except (flow.NonAffine, ValueError):
            return None
        affine.append(axis)
    if not typed or not affine:
        return None
    return typed, affine


def _mixed_fact(
    term: Term,
    stmt: Any,
    places: Sequence[tuple[tuple[Any, ...], tuple[str, ...], Any]],
    arrtype: ArrType,
    types: dict[str, Any],
    *,
    identifier: str,
    subject: str,
    text: str,
    array: str,
    owner: str,
    layout: dict[str, Any],
    rests_on: tuple[str, ...],
) -> Fact | None:
    """The in-bounds fact of an access with mixed subscripts, or ``None``."""
    places = _distinct_places(places)
    if len(places) != 1:
        return None
    (place_indices, inames, domain) = places[0]
    found = _mixed_axes(place_indices, arrtype, types)
    if found is None:
        return None
    typed, affine = found
    sizes = flow.size_names(term)
    kept = tuple(place_indices[axis] for axis in affine)
    virtual = ArrType(
        axes=tuple(arrtype.axes[axis] for axis in affine),
        dtype=arrtype.dtype,
        ragged=(False,) * len(affine),
    )
    try:
        relation = flow.access_relation(inames, domain, kept)
        described = flow.cell_set(virtual, kept, reflections=term.reflections)
        reached, cells = _align_both(relation.range(), described)
        reached = flow.assume_extents(flow.assume_sizes(reached, sizes), term)
        cells = flow.assume_extents(flow.assume_sizes(cells, sizes), term)
    except Exception:  # noqa: BLE001 - left to the rules after this one
        return None
    reason = ", ".join(said for _axis, _bound, said in typed)
    return Fact(
        id=identifier,
        kind="in-bounds",
        statement=(
            f"{subject} is in bounds for every instance of "
            f"{_names(term)(stmt.id)} ({reason}, by type)"
        ),
        term=Subset(
            reached,
            cells,
            description=(
                f"cells {text} reaches on its affine axes are cells {array} has"
            ),
            labels=tuple(f"a{axis}" for axis in affine),
            lean=Stated(
                partial(
                    mixed_in_bounds_obligation,
                    term,
                    places[0],
                    tuple((axis, bound) for axis, bound, _said in typed),
                    flow.cell_set(arrtype, place_indices, reflections=term.reflections),
                    text,
                )
            ),
        ),
        status=Status.ASSUMED,
        provenance={
            "access": text,
            "statement": stmt.id,
            "rule": "index type and isl",
            "by_type": reason,
            **layout,
        },
        where=stmt.where,
        owner=owner,
        rests_on=rests_on,
    )


def _cell_bounds(
    cell: Any, types: dict[str, Any]
) -> tuple[Any, Any, str, str | None] | None:
    """What a cell of an index array holds by its sort: ``(low, high, said, name)``."""
    import numpy as np

    from loopty.ir.contract import _base_sort

    if not (
        isinstance(cell, SUBSCRIPT_TYPES) and isinstance(cell.aggregate, VAR_TYPES)
    ):
        return None
    name = cell.aggregate.name
    declared = types.get(name)
    if not isinstance(declared, ArrType):
        return None
    sort = _base_sort(declared.dtype)
    if isinstance(sort, FinType):
        return 0, sort.bound, f"{render(cell)} : {sort}", name
    try:
        dtype = np.dtype(sort)
    except TypeError:
        return None
    if dtype.kind not in "iu":
        return None
    info = np.iinfo(dtype)
    return int(info.min), int(info.max) + 1, f"{render(cell)} : {dtype}", None


def _offset_fact(
    term: Term,
    stmt: Any,
    places: Sequence[tuple[tuple[Any, ...], tuple[str, ...], Any]],
    arrtype: ArrType,
    types: dict[str, Any],
    *,
    identifier: str,
    subject: str,
    text: str,
    array: str,
    owner: str,
    layout: dict[str, Any],
    sorts: Mapping[str, tuple[str, ...]],
    layouts: Mapping[str, tuple[str, ...]],
) -> Fact | None:
    """The in-bounds fact of an access that does arithmetic on index cells, or ``None``.
    """
    from loopty.ir.idx import Reflections

    if any(arrtype.ragged) or arrtype.domain is not None or layout:
        return None
    places = _distinct_places(places)
    if len(places) != 1:
        return None
    (place_indices, inames, domain) = places[0]
    if len(place_indices) != len(arrtype.axes):
        return None
    sizes = flow.size_names(term)
    try:
        taken = {
            *inames,
            *domain.get_var_names(isl.dim_type.param),
            *sizes,
            *(name for name, _ in term.params),
        }
        table = Reflections(reserved=taken)
        reflected: dict[str, Any] = {}
        texts = [
            flow.expr_text(index, None, reflected, table) for index in place_indices
        ]
        if not reflected or any(
            structurally_equal(index, cell)
            for index in place_indices
            for cell in reflected.values()
        ):
            # No arithmetic on a cell, or an index that is a cell alone, which
            # the rules by type state as they always have.
            return None
        bounds = []
        for name, cell in reflected.items():
            found = _cell_bounds(cell, types)
            if found is None:
                return None
            low, high, said, written_name = found
            bounds.append((name, cell, low, high, said, written_name))
        constraints = []
        for name, _cell, low, high, _said, _written in bounds:
            low_text = flow.expr_text(low, None, None)
            high_text = flow.expr_text(high, None, None)
            constraints.append(f"{low_text} <= {name} < {high_text}")
        dims = [*inames, *(name for name, *_ in bounds)]
        free: set[str] = set()
        for piece in (*texts, *constraints):
            free |= flow.free_names(piece)
        params = sorted(free - set(dims))
        head = f"[{', '.join(params)}] -> " if params else ""
        relation = isl.Map(
            f"{head}{{ [{', '.join(dims)}] -> [{', '.join(texts)}] : "
            f"{' and '.join(constraints)} }}"
        )
        extended = domain.add_dims(isl.dim_type.set, len(bounds))
        for k, (name, *_rest) in enumerate(bounds):
            extended = extended.set_dim_name(
                isl.dim_type.set, len(inames) + k, name
            )
        relation = relation.intersect_domain(
            flow._align(extended, relation.get_space())
        )
        described = flow.cell_set(arrtype, place_indices, reflections=term.reflections)
        reached, cells = _align_both(relation.range(), described)
        reached = flow.assume_extents(flow.assume_sizes(reached, sizes), term)
        cells = flow.assume_extents(flow.assume_sizes(cells, sizes), term)
        if not reached.is_bounded():
            return None
        known = {
            *sizes,
            *(name for name, typ in term.params if not isinstance(typ, ArrType)),
        } - {name for name, _expr in term.reflected}
        if any(
            name not in known
            for found in (reached, cells)
            for name in found.get_var_names(isl.dim_type.param)
        ):
            # A row's length or another value read from the data: the
            # obligation is left to the rules that read rows.
            return None
    except Exception:  # noqa: BLE001 - left to the rules after this one
        return None
    reason = ", ".join(said for *_rest, said, _written in bounds)
    rested = [written for *_rest, written in bounds if written is not None]
    rests_on = tuple(
        dict.fromkeys(
            [
                *(sort_id for name in rested for sort_id in sorts.get(name, ())),
                *(layout_id for name in rested for layout_id in layouts.get(name, ())),
                *layouts.get(array, ()),
            ]
        )
    )
    return Fact(
        id=identifier,
        kind="in-bounds",
        statement=(
            f"{subject} is in bounds for every instance of "
            f"{_names(term)(stmt.id)} ({reason}, by type and isl)"
        ),
        term=Subset(
            reached,
            cells,
            description=f"cells {text} reaches, its cells in their sorts, are "
            f"cells {array} has",
            labels=tuple(f"a{k}" for k in range(len(place_indices))),
            lean=Stated(
                partial(
                    offset_in_bounds_obligation,
                    term,
                    places[0],
                    tuple((cell, low, high) for _n, cell, low, high, *_ in bounds),
                    described,
                    text,
                )
            ),
        ),
        status=Status.ASSUMED,
        provenance={
            "access": text,
            "statement": stmt.id,
            "rule": "index type and isl",
            "by_type": reason,
            **layout,
        },
        where=stmt.where,
        owner=owner,
        rests_on=rests_on,
    )


def _distinct_places(
    places: Sequence[tuple[tuple[Any, ...], tuple[str, ...], Any]],
) -> list[tuple[tuple[Any, ...], tuple[str, ...], Any]]:
    """``places`` without repeats: one access text over the same loops and domain."""
    distinct: list[tuple[tuple[Any, ...], tuple[str, ...], Any]] = []
    for place in places:
        _indices, inames, domain = place
        repeated = False
        for _seen, seen_inames, seen_domain in distinct:
            if tuple(inames) != tuple(seen_inames):
                continue
            try:
                repeated = bool(domain.is_equal(seen_domain))
            except Exception:  # noqa: BLE001 - spaces isl cannot compare differ
                repeated = False
            if repeated:
                break
        if not repeated:
            distinct.append(place)
    return distinct


def _layout_roles(stmt: Any, term: Term) -> dict[tuple[str, str, str], str]:
    """What each read a ragged layout makes is to the accesses and loops it serves."""
    spelled = {
        (array, kind, _access_text(array, indices))
        for array, indices, kind, _inames, _domain in flow.source_accesses(
            stmt, term
        )
    }
    served: dict[tuple[str, str, str], dict[tuple[str, str, str], list[str]]] = {}
    for layout in (*flow.layout_reads(stmt, term), *flow.row_selections(stmt, term)):
        array, indices, kind, _inames, _domain = layout.read
        key = (array, kind, _access_text(array, indices))
        if layout.access is not None:
            how = "index"
            users = [_access_text(layout.access[0], layout.access[1])]
        else:
            how = "bound"
            users = list(layout.loops)
        clause = served.setdefault(key, {}).setdefault(
            (how, layout.part, render(layout.row)), []
        )
        clause.extend(user for user in users if user not in clause)
    out: dict[tuple[str, str, str], str] = {}
    for key, clauses in served.items():
        role = _listed(
            [
                _layout_clause(how, part, row, users)
                for (how, part, row), users in clauses.items()
            ]
        )
        out[key] = f"read directly and as {role}" if key in spelled else role
    return out


def _layout_clause(how: str, part: str, row: str, users: Sequence[str]) -> str:
    """One clause of :func:`_layout_roles`: what a layout read is to its users."""
    if how == "index":
        verb = "is" if len(users) == 1 else "are"
        spelled = _listed(users)
        return f"the {part} of row {row} that {spelled} {verb} flattened through"
    loops = (
        "a loop"
        if not users
        else f"the loop over {users[0]}"
        if len(users) == 1
        else f"the loops over {_listed(users)}"
    )
    if part == "extent":
        return f"a value read to bound {loops}"
    if part == "size":
        return f"a read for the length of row {row}, which the body reads as a size"
    if part == "size-row":
        return f"the index of row {row}, whose length the body reads as a size"
    if part == "rows":
        return (
            f"row {row} of the ragged family, whose length the body reads as a "
            "size from offsets the lowering adds"
        )
    if part == "length":
        return f"the length of row {row} that bounds {loops}"
    if part == "row":
        return f"the index of the row whose length bounds {loops}"
    return f"the {part} of row {row} whose length bounds {loops}"


def _masked_reads(stmt: Any) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """The reads a sum's masked term makes in ``stmt``, with the conjuncts masking each.
    """
    from loopty.ir.term import Reduction
    from loopty.ir.trace import Masked, _index_tuple

    masked: dict[tuple[str, str], list[tuple[str, str]]] = {}
    plain: set[tuple[str, str]] = set()

    def visit(node: Any, masks: tuple[tuple[str, str], ...]) -> None:
        if isinstance(node, Reduction):
            body = node.body
            if isinstance(body, Masked) and node.unnarrowed:
                inner = (*masks, *node.unnarrowed)
                for access in accesses_in(body.condition, into_reductions=False):
                    text = _access_text(access.array, access.indices)
                    plain.add((access.array, text))
                visit(body.condition, masks)
                visit(body.then, inner)
                return
            visit(body, masks)
            return
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            if masks:
                name = node.aggregate.name
                key = (name, _access_text(name, _index_tuple(node.index)))
                known = masked.setdefault(key, [])
                known.extend(mask for mask in masks if mask not in known)
            visit(node.index, masks)
            return
        if isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg, masks)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item, masks)

    for source in (stmt.expr, tuple(stmt.assignee.indices), stmt.guard):
        if source is not None:
            visit(source, ())
    return {key: masks for key, masks in masked.items() if key not in plain}


def _exact_guard_places(stmt: Any) -> set[int]:
    """The domains a guard of ``stmt`` is read over that hold no masked point, by id."""
    from loopty.ir.trace import _shown

    exact = {id(stmt.loop_domain)} if stmt.loop_domain is not None else set()
    unstated = {conjunct for conjunct, _why in stmt.unnarrowed}
    widened = False
    for condition, domain in stmt.path:
        if not widened:
            exact.add(id(domain))
        widened = widened or any(
            _shown(part) in unstated for part in _conjuncts_of(condition)
        )
    return exact


def _conjuncts_of(condition: Any) -> list[Any]:
    """The conjuncts of a path condition, as the statement lists unnarrowed ones."""
    if isinstance(condition, LOGICAL_AND_TYPES):
        return [part for child in condition.children for part in _conjuncts_of(child)]
    return [condition]
