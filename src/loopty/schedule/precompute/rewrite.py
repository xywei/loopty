"""Precompute term rewriting, table inlining, and structural equality checks."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from lanky.ledger import Status
from lanky.terms import Var, init_args, render

from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.handles import Expression
from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term
from loopty.verify.oracle import settle

from .selection import (
    IllegalPrecompute,
    Precomputed,
    Table,
    _filled,
    _index_tuple,
    _key,
    _Selection,
    _short,
    _shown,
    axes_of,
)


def _part_dtype(part: Any, term: Term, promotion: Any) -> Any:
    """The type a table of ``part`` stores: the one ``part`` is computed in."""
    from lanky.prelude import Complex, Real

    from loopty.ir.contract import compiled_storage

    dtype = promotion.types(part)[1]
    if dtype is None:
        raise IllegalPrecompute(
            f"the type {_shown(part)} is computed in is unknown, so a table of it "
            "has no element type"
        )
    for typ in term.array_types.values():
        if typ.dtype in (Real, Complex) and compiled_storage(typ.dtype) == dtype:
            return typ.dtype
    return dtype


def statement_of(
    term: Term,
    array: str,
    text: str,
    shown: str,
    *,
    selector: Expression | None = None,
) -> Stmt:
    """The one statement that stores ``array``, its zeros aside."""
    writers = [
        stmt
        for stmt in term.stmts
        if stmt.assignee.array == array and stmt.id != f"{array}.zeros"
    ]
    if not writers:
        raise IllegalPrecompute(f"{text}: {term.name} stores nothing in {shown}")
    if (
        len(writers) > 1
        and selector is not None
        and getattr(selector, "reading", None) is not None
    ):
        from loopty.ir.trace import accesses_in

        read_name = selector.reading.name
        filtered = [
            stmt
            for stmt in writers
            if any(acc.array == read_name for acc in accesses_in(stmt.expr))
        ]
        if len(filtered) == 1:
            return filtered[0]
    if len(writers) > 1:
        listed = ", ".join(stmt.text or stmt.id for stmt in writers)
        raise IllegalPrecompute(
            f"{text}: {len(writers)} statements store {shown} ({listed}), and a "
            "precompute takes the part of one"
        )
    return writers[0]


def precompute_term(
    term: Term,
    array: str,
    items: Sequence[tuple[str, str, str, str]],
    names: Sequence[str] | None,
    text: str,
    shown: str,
    at: str = "",
    *,
    selector: Expression | None = None,
    allow_redundant: bool = False,
) -> Precomputed:
    """``term`` with the parts of ``array``'s statement over ``items`` in tables."""
    from loopty.ir.flow import domain_set
    from loopty.ir.term import Binder, Callsite
    from loopty.verify.rewriting import _binders, _fresh_name, _renumbered, _taken

    stmt = statement_of(term, array, text, shown, selector=selector)
    target = None
    if selector is not None:
        from loopty.verify.selection import SelectionError, resolve

        try:
            target = resolve(selector, stmt, text)
        except SelectionError as exc:
            raise IllegalPrecompute(str(exc)) from exc
    axes = axes_of(term, stmt, items, text)
    taken = _taken(term)
    given = tuple(names) if names is not None else ()
    for name in given:
        if not isinstance(name, str) or not name.isidentifier():
            raise IllegalPrecompute(
                f"{text}: name= names the tables the parts are stored in, and "
                f"{name!r} is no name"
            )
        if name in taken or given.count(name) > 1:
            raise IllegalPrecompute(
                f"{text}: name= names a new array, and {term.name} has a {name} already"
            )
    selection = _Selection(term, stmt, axes, given, target)
    expr = selection.run()
    groups = selection.groups
    if selection.conflicts and not groups:
        first, second = selection.conflicts[0]
        raise IllegalPrecompute(
            f"{text}: the part reads {render(first)} and {render(second)}, two "
            f"cells of {first.aggregate.name}, and a table has one axis for it"
        )
    if not groups:
        where = stmt.text or stmt.id
        if selection.notes:
            listed = "; ".join(selection.notes)
            loops = ", ".join(axis.spelled for axis in axes)
            raise IllegalPrecompute(
                f"{text}: no part of {where} reads only {loops}: {listed}; over= "
                "would need those loops too"
            )
        raise IllegalPrecompute(
            f"{text}: no part of {where} computes a floating value from "
            f"{', '.join(a.spelled for a in axes)} "
            "and arrays nothing writes"
        )
    if target is not None and (len(groups) != 1 or groups[0].count != len(target)):
        raise IllegalPrecompute(f"{text}: cannot store all selected reads together")
    if names is None:
        if len(groups) > 1:
            listed = "; ".join(_shown(group.part) for group in groups)
            raise IllegalPrecompute(
                f"{text}: {len(groups)} parts of {stmt.text or stmt.id} read only "
                f"these axes ({listed}); name= names one table per part, in this "
                "order"
            )
        given = (_fresh_name(f"{array}_table", taken),)
        selection = _Selection(term, stmt, axes, given, target)
        expr = selection.run()
        groups = selection.groups
    elif len(given) != len(groups):
        listed = "; ".join(_shown(group.part) for group in groups)
        raise IllegalPrecompute(
            f"{text}: name= names {len(given)} tables and {stmt.text or stmt.id} "
            f"has {len(groups)} parts over these axes ({listed})"
        )
    taken |= set(given)
    if not allow_redundant:
        for group in groups:
            missing = [
                axis.spelled for axis in axes if axis.name not in group.reads.hit
            ]
            if missing:
                raise IllegalPrecompute(
                    f"{text}: {_shown(group.part)} reads no {', '.join(missing)}, so "
                    f"a table over {', '.join(missing)} would repeat it; drop "
                    f"{', '.join(missing)} from over="
                )
    where = at or stmt.where
    promotion = selection.promotion
    fills: list[Stmt] = []
    tables: list[Table] = []
    temporaries: list[tuple[str, ArrType]] = []
    binders: list[Any] = []
    callsites: list[Any] = []
    for depth, group in enumerate(groups):
        name = given[group.index]
        stems = []
        for axis in axes:
            stem = axis.spelled if axis.kind != "index" else axis.name[0]
            stems.append(stem)
        loops = tuple(_fresh_name(stem, taken) for stem in stems)
        mapping = {axis.name: loop for axis, loop in zip(axes, loops, strict=True)}
        fill = _filled(group.part, axes, group.reads, mapping)
        shape = tuple(axis.extent for axis in axes)
        stored = _part_dtype(group.part, term, promotion)
        fill_id = _fresh_name(f"{stmt.id}_{name}", taken)
        fills.append(
            Stmt(
                id=fill_id,
                inames=loops,
                domain=domain_set(loops, shape, reflections=term.reflections),
                assignee=Access(name, tuple(Var(loop) for loop in loops)),
                expr=fill,
                kind="assign",
                guard=None,
                where=where,
                # a block of its own, before every other statement: it reads
                # only arrays no statement writes, so it may run first
                order=(-1 - len(groups) + depth, *([0] * len(loops))),
                text=_short(f"{name}[{', '.join(stems)}] = {render(group.part)}"),
                spelled=tuple(stems),
            )
        )
        temporaries.append(
            (name, ArrType(axes=shape, dtype=stored, ragged=(False,) * len(shape)))
        )
        for loop, stem in zip(loops, stems, strict=True):
            binders.append(Binder(loop, stem, where, scope=(name,)))
        callsites.append(Callsite((name,), name, where))
        tables.append(
            Table(
                name=name,
                stmt=fill_id,
                reader=stmt.id,
                axes=axes,
                loops=loops,
                spelled=tuple(stems),
                shape=shape,
                fill=fill,
                part=group.part,
                reads=group.count,
                dtype=stored,
                leading=group.leading,
            )
        )
    ordered = [*fills]
    for other in term.stmts:
        ordered.append(
            dataclasses.replace(other, expr=expr) if other.id == stmt.id else other
        )
    after = dataclasses.replace(
        term,
        stmts=_renumbered(ordered),
        temporaries=(*term.temporaries, *temporaries),
        binders=(*_binders(term), *binders),
        callsites=(*term.callsites, *callsites),
    )
    if selector is not None:
        # The unguarded fill can run where the original reader never ran.
        # Check the whole footprint before storing an explicit selection.
        from loopty.verify.typing import in_bounds_facts

        bounds = [
            fact
            for fact in in_bounds_facts(after, text, include_temporaries=True)
            if fact.provenance.get("statement") == tables[0].stmt
        ]
        established = (Status.DECIDED, Status.PROVED, Status.CERTIFIED)
        if not bounds or any(settle(f).status not in established for f in bounds):
            raise IllegalPrecompute(f"{text}: cannot establish bounds for the fill")
    return Precomputed(
        array=array,
        shown=shown,
        text=text,
        before=term,
        after=after,
        tables=tuple(tables),
    )


def count_parts(
    term: Term, array: str, items: Sequence[tuple[str, str, str, str]]
) -> int:
    """How many tables a precompute of ``array``'s statement over ``items`` makes."""
    text = "precompute(...)"
    stmt = statement_of(term, array, text, array)
    axes = axes_of(term, stmt, items, text)
    selection = _Selection(term, stmt, axes, ())
    selection.run()
    if selection.conflicts:
        return 0
    for group in selection.groups:
        if any(axis.name not in group.reads.hit for axis in axes):
            return 0
    return len(selection.groups)


def fresh_names(term: Term, stem: str, count: int) -> tuple[str, ...]:
    """``count`` names of new arrays, ``stem``, ``stem_0``, ..., ``term`` has not."""
    from loopty.verify.rewriting import _fresh_name, _taken

    taken = _taken(term)
    return tuple(_fresh_name(stem, taken) for _ in range(count))


def _table_read(expr: Any, tables: Mapping[str, Table]) -> Table | None:
    if (
        isinstance(expr, SUBSCRIPT_TYPES)
        and isinstance(expr.aggregate, VAR_TYPES)
        and expr.aggregate.name in tables
    ):
        return tables[expr.aggregate.name]
    return None


def _inlined(expr: Any, tables: Mapping[str, Table]) -> Any:
    """``expr`` with each read of a table replaced by its fill at the read's indices."""
    from loopty.verify.hypotheses import substitute

    if isinstance(expr, Reduction):
        body = _inlined(expr.body, tables)
        return expr if body is expr.body else dataclasses.replace(expr, body=body)
    if isinstance(expr, ADD_TYPES | PRODUCT_TYPES) and expr.children:
        table = _table_read(expr.children[0], tables)
        if table is not None and table.leading:
            lead = _inlined(expr.children[0], tables)
            if isinstance(lead, ADD_TYPES | PRODUCT_TYPES):
                rest = tuple(_inlined(child, tables) for child in expr.children[1:])
                return type(expr)((*lead.children, *rest))
    if _table_read(expr, tables) is not None:
        table = tables[expr.aggregate.name]
        indices = _index_tuple(expr)
        if len(indices) != len(table.loops):
            return expr
        values = [_inlined(index, tables) for index in indices]
        return substitute(table.fill, dict(zip(table.loops, values, strict=True)))
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new = tuple(_inlined(arg, tables) for arg in args)
        if all(a is b for a, b in zip(new, args, strict=True)):
            return expr
        return type(expr)(*new)
    if isinstance(expr, tuple):
        new = tuple(_inlined(item, tables) for item in expr)
        return expr if all(a is b for a, b in zip(new, expr, strict=True)) else new
    return expr


def inline_term(term: Term, tables: Sequence[Table]) -> Term:
    """``term`` with ``tables`` computed where they are read, and stored nowhere."""
    from loopty.verify.rewriting import _renumbered

    by_name = {table.name: table for table in tables}
    fills = {table.stmt for table in tables}
    stmts = []
    for stmt in term.stmts:
        if stmt.id in fills:
            continue
        expr = _inlined(stmt.expr, by_name)
        guard = None if stmt.guard is None else _inlined(stmt.guard, by_name)
        if expr is stmt.expr and guard is stmt.guard:
            stmts.append(stmt)
        else:
            stmts.append(dataclasses.replace(stmt, expr=expr, guard=guard))
    names = set(by_name)
    return dataclasses.replace(
        term,
        stmts=_renumbered(stmts),
        temporaries=tuple(
            (name, typ) for name, typ in term.temporaries if name not in names
        ),
        binders=tuple(
            binder
            for binder in term.binders
            if binder.scope[:1] not in {(n,) for n in names}
        ),
        callsites=tuple(
            site for site in term.callsites if site.labels not in {(n,) for n in names}
        ),
    )


def same(a: Any, b: Any) -> str | None:
    """``None`` where ``a`` and ``b`` are one term node for node, else a difference."""
    if isinstance(a, Reduction) or isinstance(b, Reduction):
        if type(a) is not type(b):
            return f"{_shown(a)} where it had {_shown(b)}"
        if (a.op, a.inames, a.exactness) != (b.op, b.inames, b.exactness):
            return (
                f"a sum over {', '.join(a.inames)} where it had one over "
                f"{', '.join(b.inames)}"
            )
        if a.domain is not b.domain:
            try:
                equal = a.domain.is_equal(b.domain)
            except Exception:  # noqa: BLE001 - two domains isl cannot compare differ
                equal = False
            if not equal:
                return f"the sum over {', '.join(a.inames)} runs over another domain"
        return same(a.body, b.body)
    if isinstance(a, EXPR_NODE_TYPES) or isinstance(b, EXPR_NODE_TYPES):
        if type(a) is not type(b):
            return f"{_shown(a)} where it had {_shown(b)}"
        left, right = init_args(a), init_args(b)
        if len(left) != len(right):
            return f"{_shown(a)} where it had {_shown(b)}"
        for x, y in zip(left, right, strict=True):
            found = same(x, y)
            if found is not None:
                return found
        return None
    if isinstance(a, tuple | list) or isinstance(b, tuple | list):
        if type(a) is not type(b) or len(a) != len(b):
            return f"{a!r} where it had {b!r}"
        for x, y in zip(a, b, strict=True):
            found = same(x, y)
            if found is not None:
                return found
        return None
    if type(a) is not type(b) or _key(a) != _key(b):
        return f"{a!r} where it had {b!r}"
    return None


def same_statements(after: Term, before: Term) -> str | None:
    """``None`` where the two terms' statements are one, node for node."""
    if len(after.stmts) != len(before.stmts):
        return f"{len(after.stmts)} statements where there were {len(before.stmts)}"
    for mine, theirs in zip(after.stmts, before.stmts, strict=True):
        where = theirs.text or theirs.id
        if mine.id != theirs.id or mine.inames != theirs.inames:
            return f"{mine.text or mine.id} where there was {where}"
        if mine.assignee.array != theirs.assignee.array:
            return f"{where} stores another array"
        for found in (
            same(mine.assignee.indices, theirs.assignee.indices),
            same(mine.guard, theirs.guard),
            same(mine.expr, theirs.expr),
        ):
            if found is not None:
                return f"in {where}: {found}"
    return None


def structural_check(done: Precomputed) -> str | None:
    """Whether reading the tables leaves the statement as it was, node for node."""
    return same_statements(inline_term(done.after, done.tables), done.before)
