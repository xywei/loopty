"""What a kernel's statements store, as equations about what it leaves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import islpy as isl
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import Int
from lanky.terms import Comparison, Forall, Subscript, Var

from loopty.ir import flow
from loopty.ir.description import Unstatable, description_of
from loopty.ir.expr import VAR_TYPES
from loopty.ir.handles import statement_names
from loopty.ir.source import as_spelled
from loopty.ir.term import Hypothesis, Stmt, Term
from loopty.verify.oracle import Empty

#: The kind of the fact that an array is stored at most once, and read after.
KIND = "single-assignment"


def single_assignment_id(
    owner: str, array: str, *, module: str | None = None, line: int | None = None
) -> str:
    """``single-assignment:spmv.scan@69:off``: the kernel's definition and the array."""
    return fact_id(KIND, owner, module=module, line=line, detail=array)


# {{{ what the statements store


@dataclass(frozen=True)
class Stores:
    """What a kernel's statements store, as equations about what it leaves."""

    facts: Mapping[str, Fact] = field(default_factory=dict)
    equations: tuple[Hypothesis, ...] = ()
    why: Mapping[str, str] = field(default_factory=dict)


def stores(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> Stores:
    """The ``single-assignment`` facts of a kernel's arrays and its value equations."""
    if term.scopes or term.temporaries:
        return Stores()
    return _stored(term, owner, module=module, line=line)


def program_stores(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> Stores:
    """What each call of a program stores, as equations about what the program leaves.
    """
    from dataclasses import replace

    position = {stmt.id: k for k, stmt in enumerate(term.stmts)}
    facts: dict[str, Fact] = {}
    equations: list[Hypothesis] = []
    why: dict[str, str] = {}
    for scope in term.scopes:
        statements = set(scope.statements)
        mine = [stmt for stmt in term.stmts if stmt.id in statements]
        if not mine:
            continue
        last = max(position[stmt.id] for stmt in mine)
        later = {stmt.assignee.array for stmt in term.stmts[last + 1 :]}
        found = _stored(
            replace(term, stmts=tuple(mine)),
            owner,
            module=module,
            line=line,
            call=scope.call,
        )
        for array, reason in found.why.items():
            why[f"{array} in {scope.call}"] = reason
        by_id = {fact.id: fact for fact in found.facts.values()}
        for equation in found.equations:
            if equation.mentions & later:
                continue
            equations.append(equation)
            for identifier in equation.rests_on:
                facts.setdefault(identifier, by_id[identifier])
    for fact, equation in _zeros_at_exit(term, owner, module, line):
        facts[fact.id] = fact
        equations.append(equation)
    return Stores(facts, tuple(equations), why)


def _zeros_at_exit(term: Term, owner: str, module: str | None, line: int | None):
    """The initialized cells outside the images of all later writes at return."""
    from loopty.verify.obligations import _set_term, stated_writers

    temporaries = dict(term.temporaries)
    for pos, zero in enumerate(term.stmts):
        array = zero.assignee.array
        if array not in temporaries or zero.id != f"{array}.zeros" or zero.expr != 0:
            continue
        later = [s for s in term.stmts[pos + 1 :] if s.assignee.array == array]
        if not later or not stated_writers(term, [zero]):
            continue
        initialized = flow.access_relation(
            zero.inames, zero.domain, zero.assignee.indices
        ).range()
        written = isl.Set.empty(initialized.get_space())
        for stmt in later:
            # A data-dependent guard or indirect index overapproximates writes.
            # Subtracting the larger image only discards potential zero cells.
            image = flow.access_relation(
                stmt.inames, flow.independent_fibers(term, stmt.domain),
                stmt.assignee.indices
            ).range()
            written = written.union(image)
        survived = initialized.subtract(written).coalesce()
        if survived.is_empty() or len(zero.inames) != survived.dim(isl.dim_type.set):
            continue
        coords = tuple(Var(name) for name in zero.inames)
        params = {
            name: Var(name) for name in survived.get_var_names(isl.dim_type.param)
        }
        try:
            guard = _set_term(survived, coords, params)
        except Unstatable:
            continue
        identifier = fact_id(
            "unchanged-zeros", owner, module=module, line=line, detail=zero.id
        )
        statement = (
            f"the initialized cells of {array} in {survived} receive no later write"
        )
        fact = Fact(
            id=identifier,
            kind="unchanged-zeros",
            statement=statement,
            term=Empty(survived.intersect(written), statement),
            status=Status.DECIDED,
            decided_by="isl",
            where=zero.where,
            owner=owner,
            provenance={"initializer": zero.id, "writers": [s.id for s in later]},
        )
        cell = Subscript(Var(array), coords[0] if len(coords) == 1 else coords)
        yield (
            fact,
            Hypothesis(
                claim=Forall(
                    tuple((x, Int) for x in coords), Comparison(cell, "==", 0), guard
                ),
                source=f"the zeros still in {array} at return",
                rests_on=(identifier,),
                mentions=frozenset({array}),
            ),
        )


def _stored(
    term: Term,
    owner: str,
    *,
    module: str | None = None,
    line: int | None = None,
    call: str | None = None,
) -> Stores:
    """:func:`stores` of ``term``'s statements, or of one call's, with ``call``."""
    from loopty.verify.obligations import (
        Stated,
        last_write_obligation,
        single_assignment_obligation,
    )

    written = list(dict.fromkeys(stmt.assignee.array for stmt in term.stmts))
    facts: dict[str, Fact] = {}
    why: dict[str, str] = {}
    for array in written:
        found = _single_assignment(term, array)
        if isinstance(found, str):
            why[array] = found
            continue
        question, writers, places = found
        readers = list(dict.fromkeys(stmt.id for stmt, *_ in places))
        if call is None:
            identifier = single_assignment_id(owner, array, module=module, line=line)
            statement = f"no cell of {array} is stored twice, or read before its store"
        else:
            identifier = single_assignment_id(
                owner, f"{call}:{array}", module=module, line=line
            )
            statement = (
                f"{call} stores no cell of {array} twice, and reads none before "
                "its store"
            )
        facts[array] = Fact(
            id=identifier,
            kind=KIND,
            statement=statement,
            term=Empty(
                question,
                description=(
                    f"instances that store a cell of {array} another instance "
                    "stores, or that one reads before"
                ),
                lean=Stated(
                    partial(
                        single_assignment_obligation,
                        term,
                        array,
                        tuple(writers),
                        tuple(places),
                    )
                ),
            ),
            # decided where it is made, since what the postcondition is
            # decided under rests on it; the check asks isl, and Lean, again
            status=Status.DECIDED,
            decided_by="isl",
            provenance={
                "array": array,
                "writers": [writer.id for writer in writers],
                "readers": readers,
                **({"call": call} if call is not None else {}),
            },
            where=writers[0].where,
            owner=owner,
        )
    single = set(facts)
    final: dict[str, tuple[LastWriterPiece, ...]] = {}
    for array in tuple(why):
        writers = tuple(stmt for stmt in term.stmts if stmt.assignee.array == array)
        selected = _last_writes(term, writers)
        if selected is None:
            continue
        regions, conflicts = selected
        pieces = tuple(
            piece
            for writer in writers
            if writer.id in regions
            for piece in _final_pieces(term, writer, regions[writer.id])
        )
        detail = array if call is None else f"{call}:{array}"
        identifier = fact_id(
            "last-writer", owner, module=module, line=line, detail=detail
        )
        facts[array] = Fact(
            id=identifier,
            kind="last-writer",
            owner=owner,
            where=writers[0].where,
            statement=f"each selected final store of {array} is its cell's last writer",
            term=Empty(
                conflicts,
                f"a selected {array} store followed by another",
                lean=Stated(partial(last_write_obligation, term, writers, pieces)),
            ),
            status=Status.DECIDED,
            decided_by="isl",
            provenance={
                "array": array,
                "writers": [w.id for w in writers],
                "selected": {k: str(v) for k, v in regions.items()},
                **({"call": call} if call else {}),
            },
        )
        for writer in writers:
            final[writer.id] = tuple(p for p in pieces if p.writer == writer.id)
    equations: list[Hypothesis] = []
    named = statement_names(term)
    for stmt in term.stmts:
        array = stmt.assignee.array
        if array not in facts:
            continue
        accesses = list(flow.statement_accesses(stmt, term))
        accessed = {name for name, *_ in accesses}
        reads = {
            name
            for name, _, kind, _, _ in accesses
            if kind == "read" and name in written
        }
        mutable = reads - single
        if not reads <= set(facts):
            continue
        versions = []
        if mutable:
            from loopty.verify.read_versions import read_versions

            versioned = read_versions(
                term, stmt, mutable, set(written), owner, module, line
            )
            if versioned is None:
                continue
            stmt, versions = versioned
        if stmt.id in final:
            claims = [
                equation for piece in final[stmt.id]
                for equation in piece.equations(stmt)
            ]
        else:
            claims = [_equation(stmt)]
        needs = [array, *sorted(reads - mutable - {array})]
        for fact in versions:
            facts[fact.id] = fact
        mentions = {array, *reads}
        if versions:
            # A later call can invalidate the earlier writer's inputs too.
            from loopty.ir.trace import accesses_in

            mentions |= {access.array for access in accesses_in(stmt.expr)}
        if call is not None:
            mentions |= set(accessed)
        equations.extend(
            Hypothesis(
                claim=claim,
                source=f"what {named(stmt.id)} stores in {array}",
                rests_on=tuple(facts[name].id for name in needs)
                + tuple(f.id for f in versions),
                mentions=frozenset(mentions),
            )
            for claim in claims
            if claim is not None
        )
    return Stores(facts, tuple(equations), why)


@dataclass(frozen=True)
class LastWriterPiece:
    """A source writer instance as a function of a logical output cell."""

    writer: str
    cell: tuple[Any, ...]
    guard: Any
    instance: tuple[Any, ...]

    def equations(self, stmt: Stmt) -> tuple[Any, ...]:
        from loopty.ir.description import conjunction
        from loopty.verify.hypotheses import substitute

        into = self.cell[0] if len(self.cell) == 1 else self.cell
        stored = Subscript(Var(stmt.assignee.array), into)
        value = substitute(
            stmt.expr, dict(zip(stmt.inames, self.instance, strict=True))
        )
        body = Comparison(stored, "==", value)
        by_cell = Forall(tuple((x, Int) for x in self.cell), body, self.guard)
        direct = {
            index.name for index in stmt.assignee.indices
            if isinstance(index, VAR_TYPES)
        }
        if set(stmt.inames) <= direct:
            return (by_cell,)
        # A claim may read x[i] through y[2*i] or name the i of a store to
        # y[0]. Keep the checked source instance in those coordinates too.
        address = stmt.assignee.indices
        actual = dict(zip((x.name for x in self.cell), address, strict=True))
        guard = conjunction([
            substitute(self.guard, actual),
            *(Comparison(Var(name), "==", substitute(coord, actual))
              for name, coord in zip(stmt.inames, self.instance, strict=True)),
        ])
        indices = address[0] if len(address) == 1 else address
        assigned = Subscript(Var(stmt.assignee.array), indices)
        by_instance = Forall(tuple((Var(name), Int) for name in stmt.inames),
                             Comparison(assigned, "==", stmt.expr), guard)
        return by_cell, by_instance


def _final_pieces(
    term: Term, stmt: Stmt, region: isl.Set
) -> tuple[LastWriterPiece, ...]:
    from loopty.ir.domain import dimension_names
    from loopty.verify.hypotheses import _names
    from loopty.verify.obligations import _aff_term, _set_term

    access = flow.access_relation(stmt.inames, region, stmt.assignee.indices)
    inverse = isl.PwMultiAff.from_map(access.reverse())
    pieces = []
    inverse.foreach_piece(lambda where, at: pieces.append((where, at)))
    names = dimension_names(
        len(stmt.assignee.indices),
        set(term.sizes) | set(stmt.inames) | set(term.array_types) | _names(stmt.expr),
    )
    cells = tuple(Var(name) for name in names)
    params = {name: Var(name) for name in region.get_var_names(isl.dim_type.param)}
    return tuple(
        LastWriterPiece(
            stmt.id,
            cells,
            _set_term(where, cells, params),
            tuple(
                _aff_term(at.get_at(k), cells, params) for k in range(len(stmt.inames))
            ),
        )
        for where, at in pieces
    )


def _last_writes(
    term: Term, writers: Sequence[Stmt]
) -> tuple[dict[str, isl.Set], isl.UnionSet] | None:
    """Final writer instances, keyed on the *cell* and ordered in source time."""
    from loopty.verify.obligations import _affine, _both, _time_map, stated_writers

    if not writers or len(stated_writers(term, writers)) != len(writers):
        return None
    for writer in writers:
        domain = description_of(writer.domain)
        # A reflected bound such as counts[i] can differ at each source
        # instance. In a relation between two instances, a single isl
        # parameter would give both rows the same count.
        if (
            writer.kind != "assign"
            or domain is None
            or domain.reflected
            or not all(_affine(i) for i in writer.assignee.indices)
        ):
            return None
    depth = flow.instance_space_depth(term)
    cells = {}
    times = {}
    by_cell = None
    for writer in writers:
        cells[writer.id] = flow.access_relation(
            writer.inames, writer.domain, writer.assignee.indices
        )
        times[writer.id] = _time_map(writer, writer.inames, depth)
        candidates = cells[writer.id].reverse().apply_range(times[writer.id])
        if by_cell is None:
            by_cell = candidates
        else:
            total, candidates = _both(by_cell, candidates)
            by_cell = total.union(candidates)
    if by_cell.is_single_valued():
        # The existing rule already handles this case when its reads are final.
        return None
    latest = by_cell.lexmax()
    regions = {}
    covered = None
    for writer in writers:
        access = cells[writer.id]
        at = access.apply_range(latest).intersect(times[writer.id]).domain().coalesce()
        if at.is_empty():
            continue
        regions[writer.id] = at
        written = access.intersect_domain(at).range()
        covered = written if covered is None else covered.union(written)
    if covered is None or not by_cell.domain().is_equal(covered):
        return None
    # Recheck the selections directly against actual same-cell stores, including
    # ties in a corrupted schedule. Completeness above and maximality below do
    # not rely on how lexmax produced the proposed regions.
    conflicts = isl.UnionSet("{ }")
    for k, last in enumerate(writers):
        if last.id not in regions:
            continue
        for j, other in enumerate(writers):
            same = (
                cells[last.id]
                .intersect_domain(regions[last.id])
                .apply_range(cells[other.id].reverse())
            )
            if other is last:
                same = same.subtract(isl.Map.identity(same.get_space()))
            order = isl.Map.lex_le(times[last.id].get_space().range())
            after = (
                times[last.id].apply_range(order).apply_range(times[other.id].reverse())
            )
            conflict = same.intersect(after).domain().set_tuple_name(f"last_{k}_{j}")
            conflicts = conflicts.union(isl.UnionSet.from_set(conflict))
    if not conflicts.is_empty():
        return None
    return regions, conflicts


def _single_assignment(term: Term, array: str) -> tuple[Any, list[Stmt], list] | str:
    """isl's empty set of conflicts, the writers and the reads; or why there is none."""
    from loopty.verify.obligations import _affine, _both, _time_map, stated_writers

    writers = [stmt for stmt in term.stmts if stmt.assignee.array == array]
    named = statement_names(term)
    for stmt in writers:
        if stmt.kind == "assign":
            continue
        if stmt.exactness is None:
            # y[i] = 2 * y[i]: the store reads the cell it stores, first
            return f"{named(stmt.id)} reads a cell of {array} before it stores it"
        # an update, y[i] += v or a scatter-add y[cell[c, k]] += v: the cell
        # holds what it held on entry and every update, which is no one
        # statement's value
        shown = ", ".join(
            str(index) for index in as_spelled(stmt, *stmt.assignee.indices)
        )
        return (
            f"{named(stmt.id)} updates {array}[{shown}] in place, so a cell of {array} "
            "holds what it held on entry plus every update, not what one "
            "statement stores"
        )
    if any(flow.fiber_parameters(term, stmt.domain) for stmt in writers):
        return f"the writers of {array} may select a different row at each instance"
    if len(stated_writers(term, writers)) != len(writers):
        return (
            f"a statement stores into {array} under a guard isl cannot state, so "
            "its domain is wider than where it stores"
        )
    if not all(_affine(index) for stmt in writers for index in stmt.assignee.indices):
        return f"a statement stores into {array} at an index isl does not read exactly"
    places = [
        (stmt, tuple(indices), tuple(inames), domain)
        for stmt in term.stmts
        for name, indices, kind, inames, domain in flow.statement_accesses(stmt, term)
        if name == array and kind == "read"
    ]
    sizes = flow.size_names(term)
    depth = flow.instance_space_depth(term)
    pieces: list[Any] = []

    def keep(pairs: Any, tag: str) -> bool:
        found = flow.assume_sizes(pairs.domain(), sizes)
        pieces.append(found.set_tuple_name(tag))
        return found.is_empty()

    for k, first in enumerate(writers):
        stores_first = flow.access_relation(
            first.inames, first.domain, first.assignee.indices
        )
        for second in writers[k:]:
            stores_second = flow.access_relation(
                second.inames, second.domain, second.assignee.indices
            )
            mine, theirs = _both(stores_first, stores_second.reverse())
            pairs = mine.apply_range(theirs)
            if second is first:
                identity = isl.Map.identity(pairs.get_space())
                pairs, identity = _both(pairs, identity)
                pairs = pairs.subtract(identity)
            if not keep(pairs, f"store{len(pieces)}"):
                if second is first:
                    return (
                        f"two instances of {named(first.id)} store into one cell "
                        f"of {array}"
                    )
                return (
                    f"{named(first.id)} and {named(second.id)} store into one cell "
                    f"of {array}"
                )
    for stmt, indices, inames, domain in places:
        reads = flow.access_relation(inames, domain, indices)
        reading = _reading_time(stmt, inames, depth)
        for writer in writers:
            stores_writer = flow.access_relation(
                writer.inames, writer.domain, writer.assignee.indices
            )
            mine, theirs = _both(reads, stores_writer.reverse())
            same = mine.apply_range(theirs)
            # a store at the read's own time is the store of the instance
            # that reads, which comes after the read: lex_le, not lex_lt
            after = reading.apply_range(isl.Map.lex_le(reading.get_space().range()))
            after = after.apply_range(_time_map(writer, writer.inames, depth).reverse())
            same, after = _both(same, after)
            if not keep(same.intersect(after), f"read{len(pieces)}"):
                if writer is stmt:
                    return (
                        f"{named(stmt.id)} reads a cell of {array} before it "
                        "stores it"
                    )
                return (
                    f"{named(stmt.id)} reads a cell of {array} before "
                    f"{named(writer.id)} stores it"
                )
    question = None
    for piece in pieces:
        found = isl.UnionSet.from_set(piece)
        question = found if question is None else question.union(found)
    if question is None:
        question = isl.UnionSet("{ }")
    return question, writers, places


def _reading_time(stmt: Stmt, inames: Sequence[str], depth: int) -> Any:
    """``{ [loops] -> [time] }``: when a read over ``inames`` of ``stmt`` is made."""
    from loopty.verify.obligations import _time_map

    if len(inames) >= len(stmt.inames):
        return _time_map(stmt, inames, depth)
    full = _time_map(stmt, stmt.inames, depth)
    inner = len(stmt.inames) - len(inames)
    return full.project_out(isl.dim_type.in_, len(inames), inner)


def _equation(stmt: Stmt) -> Any:
    """The value equation of one statement: the cell it stores is what it stores there.
    """
    described = description_of(stmt.domain)
    if described is None:
        return None
    coords = [Var(name) for name in stmt.inames]
    try:
        guard = described.predicate(coords)
    except Unstatable:
        return None
    indices = tuple(stmt.assignee.indices)
    cell = Subscript(
        Var(stmt.assignee.array), indices[0] if len(indices) == 1 else indices
    )
    body = Comparison(cell, "==", stmt.expr)
    if not coords:
        return body if guard is True else Forall((), body, guard)
    binders = tuple((coord, Int) for coord in coords)
    return Forall(binders, body, None if guard is True else guard)


# }}}

