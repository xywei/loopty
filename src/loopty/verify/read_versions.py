"""Read the source value seen between two stores to an affine array cell."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import Int
from lanky.terms import Forall, LogicalNot, Var

from loopty.ir import flow
from loopty.ir.description import Unstatable, conjunction, description_of
from loopty.ir.expr import (
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Stmt, Term
from loopty.verify.hypotheses import substitute
from loopty.verify.obligations import (
    Claim,
    _affine,
    _equal,
    _source_time,
    lexicographically_before,
)


def _selection(term, reader, cell, writer, coords, writers):
    """Source conditions for one writer to supply a subscript on every reader."""
    from loopty.verify.dataflow import decide_postcondition

    before = lexicographically_before
    depth = flow.instance_space_depth(term)
    reader_coords = [Var(name) for name in reader.inames]
    read_at = _source_time(reader, depth, reader_coords)
    stored_at = _source_time(writer, depth, coords)
    selected_before = before(stored_at, read_at)
    if selected_before is False:
        return None
    r_domain = description_of(reader.domain)
    w_domain = description_of(writer.domain)
    if r_domain is None or w_domain is None:
        return None
    source_read = r_domain.predicate(reader_coords)
    binders = tuple((coord, Int) for coord in reader_coords)
    parts = [
        Forall(
            binders,
            conjunction(
                [
                    w_domain.predicate(coords),
                    selected_before,
                    _equal(
                        cell.index_tuple,
                        [
                            substitute(i, dict(zip(writer.inames, coords, strict=True)))
                            for i in writer.assignee.indices
                        ],
                    ),
                ]
            ),
            source_read,
        )
    ]
    for other in writers:
        domain = description_of(other.domain)
        if domain is None:
            return None
        fresh = Claim(term)
        z = fresh.coordinates(other.inames, "intervening")
        other_at = _source_time(other, depth, z)
        after = before(stored_at, other_at)
        earlier = before(other_at, read_at)
        if after is False or earlier is False:
            continue
        rename = dict(zip(other.inames, z, strict=True))
        indices = [substitute(index, rename) for index in other.assignee.indices]
        same = _equal(cell.index_tuple, indices)
        conflict = conjunction([after, earlier, same])
        goal = not conflict if isinstance(conflict, bool) else LogicalNot(conflict)
        parts.append(
            Forall(
                (*binders, *((coord, Int) for coord in z)),
                goal,
                conjunction([source_read, domain.predicate(z)]),
            )
        )
    return decide_postcondition(replace(term, post=conjunction(parts)), ())


def _source_value(term, reader, cell, written):
    """Find a source writer with an available value and a checked read domain."""
    from loopty.verify.dataflow import Decision
    from loopty.verify.obligations import stated_writers

    array = cell.aggregate.name
    writers = [s for s in term.stmts if s.assignee.array == array]
    if (
        not all(_affine(index) for index in cell.index_tuple)
        or len(stated_writers(term, writers)) != len(writers)
        or any(not _affine(i) for w in writers for i in w.assignee.indices)
    ):
        return None
    for writer in reversed(writers):
        # Give each writer loop its coordinate from the subscript being read.
        # An indirect or non-invertible store supplies no coordinate this way.
        address = writer.assignee.indices
        if (
            len(address) != len(cell.index_tuple)
            or not all(isinstance(i, VAR_TYPES) for i in address)
            or len(set(i.name for i in address)) != len(address)
            or set(i.name for i in address) != set(writer.inames)
        ):
            continue
        if any(
            name in written and kind == "read"
            for name, _, kind, _, _ in flow.statement_accesses(writer, term)
        ):
            continue
        # Preserve the conversion at the original store. This first case
        # admits exact constants and copies between arrays of the same sort.
        types = dict((*term.params, *term.temporaries))
        value = writer.expr
        if isinstance(value, int) and types[array].dtype == Int:
            if not -(2**63) <= value < 2**63:
                continue
        elif isinstance(value, SUBSCRIPT_TYPES) and isinstance(
            value.aggregate, VAR_TYPES
        ):
            source = types.get(value.aggregate.name)
            if source is None or source.dtype != types[array].dtype:
                continue
        else:
            continue
        coords = dict(zip((i.name for i in address), cell.index_tuple, strict=True))
        try:
            selected = _selection(
                term, reader, cell, writer, [coords[i] for i in writer.inames], writers
            )
        except Unstatable:
            continue
        if isinstance(selected, Decision):
            return substitute(value, coords), selected.question, writer
    return None


def read_versions(
    term: Term,
    reader: Stmt,
    mutable: set[str],
    written: set[str],
    owner: str,
    module: str | None,
    line: int | None,
) -> tuple[Stmt, list[Fact]] | None:
    """Rewrite supported reads and retain a separate evidence row per source version."""
    from loopty.ir.trace import reductions_in
    from loopty.math import _mapped
    from loopty.verify.hypotheses import cells_in, structural_key

    if term.reflected or reductions_in(reader.expr):
        return None
    cells = cells_in(reader.expr)
    if not mutable <= {cell.aggregate.name for cell in cells}:
        return None
    # The argument to a guard or a subscript can depend on *when* it was
    # evaluated too. Rewriting the value alone cannot replace such a read.
    if any(
        cell.aggregate.name in mutable
        for expr in (reader.guard, *reader.assignee.indices)
        for cell in cells_in(expr)
    ):
        return None
    replacements = {}
    facts = []
    for cell in cells:
        if cell.aggregate.name not in mutable:
            continue
        key = structural_key(cell)
        if key in replacements:
            continue
        result = _source_value(term, reader, cell, written)
        if result is None:
            return None
        value, question, writer = result
        replacements[key] = value
        facts.append(
            Fact(
                id=fact_id(
                    "read-version",
                    owner,
                    module=module,
                    line=line,
                    detail=f"{reader.id}:{len(facts)}",
                ),
                kind="read-version",
                statement=f"{reader.id} reads {cell} as stored by {writer.id}",
                term=question,
                status=Status.DECIDED,
                decided_by="isl",
                owner=owner,
                where=reader.where,
                provenance={
                    "reader": reader.id,
                    "writer": writer.id,
                    "cell": str(cell),
                },
            )
        )

    def leaf(expr: Any) -> Any:
        if isinstance(expr, SUBSCRIPT_TYPES):
            return replacements.get(structural_key(expr))
        return None

    return replace(reader, expr=_mapped(reader.expr, leaf)), facts
