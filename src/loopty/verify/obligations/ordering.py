"""Source-order dependence and definedness obligations within a kernel."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import islpy as isl
from lanky.prelude import Int
from lanky.terms import Comparison, Var, render

from loopty.ir import flow
from loopty.ir.description import Unstatable, conjunction, disjunction
from loopty.ir.term import Stmt, Term
from loopty.verify.hypotheses import substitute

from .access import lexicographically_before
from .claim import (
    Claim,
    _affine,
    _cell,
    _described,
    _equal,
    _lanky_obligations,
    _renamed,
    _said,
)
from .core import _declined, _obligation
from .hints import _aff_term, _set_term


def _source_time(stmt: Stmt, depth: int, coords: Sequence[Any]) -> list[Any]:
    """A statement's 2d+1 time vector, as :func:`loopty.ir.flow.schedule_of` writes it.
    """
    order = stmt.order or (0,) * (len(stmt.inames) + 1)
    out: list[Any] = []
    for k in range(depth):
        out.append(order[k] if k < len(order) else 0)
        out.append(coords[k] if k < len(stmt.inames) else 0)
    out.append(order[depth] if depth < len(order) else 0)
    return out


def _footprint_place(
    claim: Claim,
    stmt: Stmt,
    coords: Sequence[Any],
    inames: Sequence[str],
    domain: Any,
    tag: str,
) -> list[Any]:
    """The loops one access of ``stmt`` is made in, at an instance ``coords``."""
    own = len(stmt.inames)
    if len(inames) > own:
        extra = claim.coordinates(inames[own:], tag)
        place = [*coords, *extra]
    else:
        place = list(coords[: len(inames)])
    described = _described(
        domain, f"the loops {', '.join(inames)} of {_said(claim.term, stmt.id)}"
    )
    claim.hypotheses.append(described.predicate(place))
    return place


def _access_label(
    term: Term, a: Stmt, first: tuple, b: Stmt, second: tuple
) -> str:
    """``u[t + 1, i] = ... (f.py:3) writes u[t + 1, i] before the same statement
    reads u[t, i - 1]``: one pair of accesses, each statement named as a
    message names it."""
    verbs = {"write": "writes", "read": "reads", "acc": "updates"}

    def said(stmt: Stmt, access: tuple, name: str) -> str:
        cell = _cell(term, stmt, access[0], access[1])
        return f"{name} {verbs.get(access[2], access[2])} {cell}"

    other = "the same statement" if a.id == b.id else _said(term, b.id)
    return f"{said(a, first, _said(term, a.id))} before {said(b, second, other)}"


def ordering_obligation(term: Term, verdict: Any) -> Any:
    """The source order runs every dependence forward, one part per pair of accesses."""
    lanky = _lanky_obligations()
    depth = flow.instance_space_depth(term)
    try:
        accesses = [
            (stmt, access)
            for stmt in term.stmts
            for access in flow.statement_accesses(stmt, term)
        ]
        parts = []
        for n, ((a, first), (b, second)) in enumerate(
            (one, other) for one in accesses for other in accesses
        ):
            if first[0] != second[0]:
                continue
            if first[2] not in ("write", "acc") and second[2] not in ("write", "acc"):
                continue
            if len(first[1]) != len(second[1]):
                continue
            claim = Claim(term)
            x = claim.coordinates(a.inames, "a")
            y = claim.coordinates(b.inames, "b")
            for stmt, coords in ((a, x), (b, y)):
                domain = _described(
                    stmt.domain, f"the loops of {_said(term, stmt.id)}"
                )
                claim.hypotheses.append(domain.predicate(coords))
            at_a = _footprint_place(claim, a, x, first[3], first[4], "c")
            at_b = _footprint_place(claim, b, y, second[3], second[4], "d")
            if all(_affine(index) for index in (*first[1], *second[1])):
                claim.hypotheses.append(
                    _equal(
                        [_renamed(i, first[3], at_a) for i in first[1]],
                        [_renamed(i, second[3], at_b) for i in second[1]],
                    )
                )
            before = lexicographically_before(
                _source_time(a, depth, x), _source_time(b, depth, y)
            )
            claim.hypotheses.append(before)
            parts.append(
                lanky.Part(
                    f"dependence_{n}",
                    _access_label(term, a, first, b, second),
                    claim.close(before),
                )
            )
    except Unstatable as exc:
        return _declined(str(exc))
    if not parts:
        return _declined("the term has no two accesses a dependence could join")
    return _obligation(parts, refuted=verdict.ok is False)


def _both(first: Any, second: Any) -> tuple[Any, Any]:
    """Two isl objects with one list of parameters, so that isl combines them."""
    second = second.align_params(first.get_space())
    first = first.align_params(second.get_space())
    return first, second


def _time_map(stmt: Stmt, inames: Sequence[str], depth: int) -> Any:
    """``{ [loops] -> [time] }``: the 2d+1 vector of :func:`loopty.ir.flow.schedule_of`.
    """
    order = stmt.order or (0,) * (len(stmt.inames) + 1)
    time: list[str] = []
    for k in range(depth):
        time.append(str(order[k]) if k < len(order) else "0")
        time.append(stmt.inames[k] if k < len(stmt.inames) else "0")
    time.append(str(order[depth]) if depth < len(order) else "0")
    return isl.Map(f"{{ [{', '.join(inames)}] -> [{', '.join(time)}] }}")


def stated_writers(term: Term, writers: Sequence[Stmt]) -> list[Stmt]:
    """Writers whose domain is where they store: none under a guard isl cannot state."""
    from lanky.terms import Subscript

    flags = {
        render(Comparison(Subscript(Var(flag), 0), "==", 0)) for flag, _ in term.checks
    }
    return [
        writer
        for writer in writers
        if all(conjunct in flags for conjunct, _why in writer.unnarrowed)
        and not flow.fiber_parameters(term, writer.domain)
    ]


def written_before(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    places: Sequence[tuple],
    owed: bool = False,
) -> tuple[Any, list[list[Any]]] | None:
    """Whether every read of ``array`` sees a cell an earlier instance wrote."""
    depth = flow.instance_space_depth(term)
    sizes = flow.size_names(term)
    if not writers or len(stated_writers(term, writers)) != len(writers):
        # an instance of a writer whose domain is wider than where it
        # stores witnesses nothing; the callers leave such writers out
        return None
    if not all(_affine(index) for w in writers for index in w.assignee.indices):
        return None
    scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
    question = None
    relations: list[list[Any]] = []
    for k, (stmt, indices, inames, domain) in enumerate(places):
        if len(inames) < len(stmt.inames) or not all(_affine(i) for i in indices):
            return None
        read_indices = (*scope_vars, *indices) if scope_vars else indices
        reads = flow.access_relation(inames, domain, read_indices)
        reading = _time_map(stmt, inames, depth)
        per_writer = []
        covered = None
        for writer in writers:
            write_indices = (
                (*scope_vars, *writer.assignee.indices)
                if scope_vars
                else writer.assignee.indices
            )
            writes = flow.access_relation(writer.inames, writer.domain, write_indices)
            first, second = _both(reads, writes.reverse())
            same = first.apply_range(second)
            later = reading.apply_range(isl.Map.lex_gt(reading.get_space().range()))
            later = later.apply_range(_time_map(writer, writer.inames, depth).reverse())
            same, later = _both(same, later)
            pairs = same.intersect(later)
            per_writer.append(pairs)
            found = pairs.domain()
            if covered is None:
                covered = found
            else:
                covered, found = _both(covered, found)
                covered = covered.union(found)
        read_points = reads.domain()
        if covered is not None:
            read_points, covered = _both(read_points, covered)
            missing = read_points.subtract(covered)
        else:
            missing = read_points
        missing = flow.assume_sizes(missing, sizes)
        if not missing.is_empty() and not owed:
            # a read of what the array held when the kernel was called; a
            # scratch holds nothing then, and its fact is ``owed``: the reads
            # no earlier write precedes are the question, which refutes it
            return None
        relations.append(per_writer)
        piece = isl.UnionSet.from_set(missing.set_tuple_name(f"read{k}"))
        question = piece if question is None else question.union(piece)
    if question is None:
        return None
    return question, relations


def surely_written(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    places: Sequence[tuple],
) -> Any | None:
    """The reads of ``array`` that no earlier write is shown to precede, or ``None``.

    This asks less than :func:`written_before`, for where that has no question. An
    empty answer proves the fact, and a point of a set that is not empty refutes
    nothing:

    * A write under a guard isl cannot state counts for a read under the same
      guard, at the loop values the guard names, where nothing writes what the
      guard reads between the two. A read the guard itself makes is not under it.
    * A write through a subscript isl cannot follow counts for nothing.
    * A read through one is a read of any cell the array has.
    """
    from loopty.ir.trace.reductions import accesses_in

    arrtype = term.array_types[array]
    if any(arrtype.ragged):
        return None
    depth = flow.instance_space_depth(term)
    scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
    question = None
    for k, (stmt, indices, inames, domain) in enumerate(places):
        if len(inames) < len(stmt.inames) or flow.fiber_parameters(term, domain):
            return None
        reads = flow.access_relation(inames, domain, (*scope_vars, *indices))
        if not all(_affine(index) for index in indices):
            cells = flow.cell_set(arrtype, indices, reflections=term.reflections)
            cells = cells.insert_dims(isl.dim_type.set, 0, len(scope_vars))
            reads, cells = _both(reads, cells)
            reads = reads.intersect_range(cells)
        missing = reads
        in_guard = any(
            access.array == array and tuple(access.indices) == tuple(indices)
            for condition, _domain in stmt.path
            for access in accesses_in(condition)
        )
        reading = _time_map(stmt, inames, depth)
        for writer in writers:
            if not all(map(_affine, writer.assignee.indices)):
                continue
            if flow.fiber_parameters(term, writer.domain):
                continue
            if in_guard and not stated_writers(term, [writer]):
                continue
            before = _under_one_guard(term, writer, stmt, inames)
            if before is None:
                continue
            writes = flow.access_relation(
                writer.inames, writer.domain, (*scope_vars, *writer.assignee.indices)
            )
            later = reading.apply_range(
                isl.Map.lex_gt(reading.get_space().range())
            ).apply_range(_time_map(writer, writer.inames, depth).reverse())
            later, before = _both(later, before)
            later, writes = _both(later.intersect(before), writes)
            missing, covered = _both(missing, later.apply_range(writes))
            missing = missing.subtract(covered)
        unshown = flow.assume_sizes(missing.domain(), flow.size_names(term))
        piece = isl.UnionSet.from_set(unshown.set_tuple_name(f"read{k}"))
        question = piece if question is None else question.union(piece)
    return question


def _under_one_guard(
    term: Term, writer: Stmt, reader: Stmt, inames: Sequence[str]
) -> Any | None:
    """``{ read -> write }``: the pairs whose guards isl cannot state agree.

    ``None`` where a guard of ``writer`` is not one of ``reader``, or reads an array
    that is written where isl cannot follow.
    """
    depth = flow.instance_space_depth(term)
    universe = _time_map(reader, inames, depth).domain()
    pairs = isl.Map.from_domain_and_range(
        universe, _time_map(writer, writer.inames, depth).domain()
    )
    if stated_writers(term, [writer]):
        return pairs
    from loopty.ir.trace.reductions import accesses_in
    from loopty.verify.typing import _conjuncts_of

    def unstated(stmt: Stmt) -> dict[str, tuple[Any, str, tuple[str, ...]]]:
        """Each guard isl cannot state, its text with loops numbered, and the loops."""
        found: dict[str, Any] = {name: None for name, _why in stmt.unnarrowed}
        for condition, _domain in stmt.path:
            for part in _conjuncts_of(condition):
                text = render(part)
                if text in found:
                    found[text] = (part, *_loops_numbered(text, stmt.inames))
        return found

    held = [guard for guard in unstated(reader).values() if guard is not None]
    for guard in unstated(writer).values():
        if guard is None:
            return None
        condition, shape, loops = guard
        agreeing = None
        for _condition, other, others in held:
            if other != shape:
                continue
            same = pairs
            for loop, matching in zip(loops, others, strict=True):
                same = same.equate(
                    isl.dim_type.in_, list(inames).index(matching),
                    isl.dim_type.out, writer.inames.index(loop),
                )
            agreeing = same if agreeing is None else agreeing.union(same)
        if agreeing is None:
            return None
        pairs = agreeing
        for access in accesses_in(condition):
            changed = _changed_between(term, writer, reader, inames, access)
            if changed is None:
                return None
            pairs, changed = _both(pairs, changed)
            pairs = pairs.subtract(changed)
    return pairs


def _loops_numbered(text: str, inames: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """``c[i_0] == 0`` as ``c[<0>] == 0`` with ``i_0``, so that two loops compare."""
    loops: list[str] = []

    def numbered(name: re.Match[str]) -> str:
        if name[0] not in inames:
            return name[0]
        if name[0] not in loops:
            loops.append(name[0])
        return f"<{loops.index(name[0])}>"

    return re.sub(r"[^\W\d]\w*", numbered, text), tuple(loops)


def _changed_between(
    term: Term, writer: Stmt, reader: Stmt, inames: Sequence[str], access: Any
) -> Any | None:
    """``{ read -> write }``: the pairs between which the cell of ``access`` is written.

    The cell is the one ``access`` reads at the write's loop values.
    """
    depth = flow.instance_space_depth(term)
    reading = _time_map(reader, inames, depth)
    writing = _time_map(writer, writer.inames, depth)
    after = isl.Map.lex_gt(reading.get_space().range())
    changed = isl.Map.from_domain_and_range(reading.domain(), writing.domain())
    changed = changed.subtract(changed)
    for stmt in term.stmts:
        if stmt.assignee.array != access.array:
            continue
        if not all(map(_affine, (*access.indices, *stmt.assignee.indices))):
            return None
        time = _time_map(stmt, stmt.inames, depth)
        cell = flow.access_relation(writer.inames, writer.domain, access.indices)
        stored = flow.access_relation(stmt.inames, stmt.domain, stmt.assignee.indices)
        stored, cell = _both(stored, cell)
        since = time.apply_range(after).apply_range(writing.reverse())
        since, same = _both(since, stored.apply_range(cell.reverse()))
        until = reading.apply_range(after).apply_range(time.reverse())
        until, since = _both(until, since.intersect(same))
        changed, between = _both(changed, until.apply_range(since))
        changed = changed.union(between)
    return changed


def defined_obligation(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    places: Sequence[tuple],
    relations: Sequence[Sequence[Any]],
    verdict: Any,
) -> Any:
    """Every read of ``array`` sees a cell an earlier instance wrote: a ∀∃, witnessed.
    """
    lanky = _lanky_obligations()
    depth = flow.instance_space_depth(term)
    reflected = dict(term.reflected)
    parts = []
    try:
        for k, ((stmt, indices, inames, domain), per_writer) in enumerate(
            zip(places, relations, strict=True)
        ):
            claim = Claim(term)
            coords = claim.coordinates(inames)
            at = dict(zip(inames, coords, strict=True))
            loops = ", ".join(inames)
            described = _described(
                domain, f"the loops {loops} of {_said(term, stmt.id)}"
            )
            claim.hypotheses.append(described.predicate(coords))
            scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
            read_indices = (*scope_vars, *indices) if scope_vars else indices
            read = [_renamed(index, inames, coords) for index in read_indices]
            now = _source_time(stmt, depth, coords[: len(stmt.inames)])
            options = []
            for writer in writers:
                ys = claim.fresh_all(writer.inames, "w")
                values = [ys[name] for name in writer.inames]
                written = _described(
                    writer.domain, f"the loops of {_said(term, writer.id)}"
                )
                write_indices = (
                    (*scope_vars, *writer.assignee.indices)
                    if scope_vars
                    else writer.assignee.indices
                )
                body = conjunction(
                    [
                        written.predicate(values),
                        _equal(
                            [
                                _renamed(i, writer.inames, values)
                                for i in write_indices
                            ],
                            read,
                        ),
                        lexicographically_before(
                            _source_time(writer, depth, values), now
                        ),
                    ]
                )
                if values:
                    from lanky.terms import Exists

                    binders = tuple((ys[name], Int) for name in writer.inames)
                    body = Exists(binders, body)
                options.append(body)
            goal = disjunction(options) if len(options) > 1 else options[0]
            pieces = _writer_pieces(
                per_writer, coords, at, reflected, multiple=len(options) > 1
            )
            hints = lanky.Hints(witness=tuple(pieces)) if pieces else lanky.Hints()
            label = f"{_said(term, stmt.id)} reads {_cell(term, stmt, array, indices)}"
            parts.append(lanky.Part(f"read_{k}", label, claim.close(goal), hints))
    except Unstatable as exc:
        return _declined(str(exc))
    return _obligation(parts, refuted=verdict.ok is False)


def _writer_pieces(
    per_writer: Sequence[Any],
    coords: Sequence[Any],
    at: Mapping[str, Any],
    reflected: Mapping[str, Any],
    multiple: bool,
) -> list[Any]:
    """isl's witness of who wrote each cell read: ``lexmax``, writer after writer."""
    lanky = _lanky_obligations()
    pieces = []
    taken = None
    try:
        for index, pairs in enumerate(per_writer):
            region = pairs.domain()
            if taken is not None:
                region, earlier = _both(region, taken)
                region = region.subtract(earlier)
            if region.is_empty():
                continue
            params = {
                name: (
                    substitute(reflected[name], dict(at))
                    if name in reflected
                    else Var(name)
                )
                for name in pairs.get_var_names(isl.dim_type.param)
            }
            best = isl.PwMultiAff.from_map(pairs.intersect_domain(region).lexmax())
            found: list[tuple[Any, Any]] = []
            best.foreach_piece(lambda where, value: found.append((where, value)))
            for where, value in found:
                condition = _set_term(where, list(coords), params)
                values = tuple(
                    _aff_term(value.get_at(k), list(coords), params)
                    for k in range(value.dim(isl.dim_type.out))
                )
                pieces.append(
                    lanky.Piece(values, condition, index if multiple else None)
                )
            if taken is None:
                taken = pairs.domain()
            else:
                taken, more = _both(taken, pairs.domain())
                taken = taken.union(more)
    except (Unstatable, isl.Error, KeyError, ValueError):
        return []
    if pieces:
        last = pieces[-1]
        pieces[-1] = lanky.Piece(last.values, None, last.disjunct)
    return pieces
