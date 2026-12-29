"""Definedness analysis, human-readable ISL cell text, and dependence relations."""

from __future__ import annotations

from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
    replace,
)
from typing import Any

import islpy as isl
import pymbolic.primitives as prim

from loopty.ir.term import (
    Stmt,
    Term,
    commuting_op,
)

from .domains import (
    NonAffine,
    _align,
    _instance_dims,
    _names_in,
    _schedule_piece_map,
    cell_set,
    expr_text,
    instance_domain,
    instance_space_depth,
)
from .footprints import (
    Footprint,
    access_relation,
    fiber_parameters,
    footprints,
    independent_fibers,
    statement_accesses,
)


@dataclass(frozen=True)
class Definedness:
    """Whether the cells some statements read of an array are cells others store."""

    ok: bool | None
    witness: tuple[int, ...] | None = None
    parameters: tuple[tuple[str, int], ...] = ()
    reader: str = ""
    detail: str = ""
    read: Any = None
    stored: Any = None
    zeros: Any = None


def definedness(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    readers: Sequence[Stmt],
    own: Sequence[Stmt] = (),
    zeros: Sequence[Stmt] = (),
) -> Definedness:
    """Are the cells of ``array`` that ``readers`` read cells ``writers`` store?"""
    from lanky.terms import Comparison, Subscript, Var, render

    from loopty.ir.domain import dimension_names
    from loopty.ir.handles import statement_names

    named = statement_names(term)
    arrtype = term.array_types[array]
    scope = term.scope_of(array)
    scope_vars = tuple(prim.Variable(iname) for iname in scope)
    # one name per axis, the axes of a domain's points included, none a size
    avoid = _names_in(arrtype.shape_terms)
    names = dimension_names(len(scope) + arrtype.ndim, avoid)
    if scope:
        base_cells = cell_set(arrtype, names=names[len(scope) :])
        universe = base_cells.insert_dims(isl.dim_type.set, 0, len(scope))
        for k, dim in enumerate(names[: len(scope)]):
            universe = universe.set_dim_name(isl.dim_type.set, k, dim)
    else:
        universe = cell_set(arrtype, names=names)
    #: What cannot be listed, in words: every read, and every write.
    unlisted_reads: dict[str, list[str]] = {}
    unlisted_writes: list[str] = []
    #: The statements whose stores cannot be listed.
    blind: list[str] = []
    flags = {
        render(Comparison(Subscript(Var(flag), 0), "==", 0)) for flag, _ in term.checks
    }

    def unstated(stmt: Stmt) -> list[str]:
        """The conjuncts of the statement's guard isl cannot state, but flags."""
        return [
            conjunct for conjunct, _ in stmt.unnarrowed if conjunct not in flags
        ]

    def unlisted(stmt: Stmt, writing: bool, why: str) -> None:
        if writing:
            unlisted_writes.append(why)
            if stmt.id not in blind:
                blind.append(stmt.id)
        else:
            unlisted_reads.setdefault(stmt.id, []).append(why)

    def cells(stmt: Stmt, kinds: tuple[str, ...], writing: bool) -> isl.Set | None:
        out: isl.Set | None = None
        for name, indices, kind, inames, domain in statement_accesses(stmt, term):
            if name != array or kind not in kinds:
                continue
            try:
                for index in indices:
                    expr_text(index, None, None)
            except NonAffine:
                shown = ", ".join(str(index) for index in indices)
                unlisted(
                    stmt,
                    writing,
                    f"{named(stmt.id)} {'stores' if writing else 'reads'} "
                    f"{array}[{shown}], whose index is not affine",
                )
                if writing:
                    continue
            if fiber_parameters(term, domain):
                unlisted(
                    stmt, writing, f"{named(stmt.id)} selects a row at each instance"
                )
                if writing:
                    continue
                domain = independent_fibers(term, domain)
            guard = unstated(stmt)
            if guard:
                unlisted(
                    stmt,
                    writing,
                    f"{named(stmt.id)} {'stores' if writing else 'reads'} {array} "
                    f"under a guard isl cannot state ({', '.join(guard)})",
                )
                if writing:
                    continue
            logical = (*scope_vars, *indices) if scope_vars else indices
            reached = access_relation(inames, domain, logical).range()
            for k, dim in enumerate(names):
                reached = reached.set_dim_name(isl.dim_type.set, k, dim)
            reached = _align(reached, universe.get_space())
            reached = reached.intersect(_align(universe, reached.get_space()))
            out = reached if out is None else _union(out, reached)
        return out

    def stores(stmts: Sequence[Stmt]) -> isl.Set:
        out = universe.subtract(universe)
        for stmt in stmts:
            found = cells(stmt, ("write", "acc"), writing=True)
            if found is not None:
                out = _union(out, found)
        return out

    stored = stores(writers)
    who = named.listed(stmt.id for stmt in writers)
    # What the readers' own call stores, which may come before a read: no
    # witness of a cell nothing stored. One of them that cannot be listed
    # leaves every cell outside the stored ones unknown.
    theirs = stores(own)
    zeroed = stores(zeros)
    mine = named.listed((other.id for other in own), "or")
    read = universe.subtract(universe)
    seen: list[tuple[Stmt, isl.Set]] = []
    for stmt in readers:
        found = cells(stmt, ("read", "acc"), writing=False)
        if found is None:
            continue
        read = _union(read, found)
        outside = found.subtract(_align(stored, found.get_space()))
        if outside.is_empty():
            continue
        # Given the zeros, a cell outside the stored ones is a zero or what a
        # write isl cannot list stored, both defined, and only a read listed
        # wider than it is made leaves the cells it reads them at unknown.
        unknown = (
            unlisted_reads.get(stmt.id, [])
            if zeros
            else [
                *(why for whys in unlisted_reads.values() for why in whys),
                *unlisted_writes,
            ]
        )
        if unknown:
            return Definedness(None, detail="; ".join(dict.fromkeys(unknown)))
        unstored = outside.subtract(_align(theirs, outside.get_space()))
        if zeros:
            unstored = unstored.subtract(_align(zeroed, unstored.get_space()))
            if unstored.is_empty():
                seen.append((stmt, outside))
                continue
            if unlisted_writes:
                return Definedness(
                    None, detail="; ".join(dict.fromkeys(unlisted_writes))
                )
        elif unstored.is_empty():
            return Definedness(
                None,
                detail=(
                    f"{named(stmt.id)} reads cells of {array} that {who} does not "
                    f"store and that {mine} stores, before the read or after it, which "
                    "is not asked"
                ),
            )
        witness, parameters = _sampled(unstored)
        at = ", ".join(f"{name}={value}" for name, value in parameters)
        cell = ", ".join(str(value) for value in witness)
        return Definedness(
            False,
            witness=witness,
            parameters=parameters,
            reader=stmt.id,
            detail=(
                f"{named(stmt.id)} reads {array}[{cell}], which {who} does not store"
                + (f", nor {mine}" if own else "")
                + (f", nor the zeros {array} was made with" if zeros else "")
                + (f" (at {at})" if at else "")
            ),
        )
    if seen:
        parts: list[str] = []
        for stmt, outside in seen:
            certain = outside.subtract(_align(theirs, outside.get_space()))
            maybe = outside.intersect(_align(theirs, outside.get_space()))
            if not certain.is_empty():
                parts.append(
                    f"{named(stmt.id)} reads the zeros at "
                    f"{cells_text(certain, array, universe)}"
                    + (
                        f", unless {named.listed(blind, 'or')} stored them, which isl "
                        "cannot list"
                        if blind
                        else ""
                    )
                )
            if not maybe.is_empty():
                first = named.listed([*blind, *(o.id for o in own)], "or")
                parts.append(
                    f"{named(stmt.id)} reads {cells_text(maybe, array, universe)}, the "
                    f"zeros there unless {first} stored them before the read, "
                    "which is not asked"
                )
        found_zeros = universe.subtract(universe)
        for _stmt, outside in seen:
            found_zeros = _union(found_zeros, outside)
        return Definedness(
            True,
            detail="; ".join(parts),
            read=read.coalesce(),
            stored=_union(_align(stored, read.get_space()), zeroed).coalesce(),
            zeros=found_zeros.coalesce(),
        )
    return Definedness(
        True,
        detail=f"every cell of {array} read is one {who} stores",
        read=read.coalesce(),
        stored=_align(stored, read.get_space()).coalesce(),
    )


def _union(first: isl.Set, second: isl.Set) -> isl.Set:
    """The union of two sets of cells, over the parameters of both."""
    return _align(first, second.get_space()).union(_align(second, first.get_space()))


def _sampled(cells: isl.Set) -> tuple[tuple[int, ...], tuple[tuple[str, int], ...]]:
    """One cell of a non-empty set, and the sizes it is one at, sampled once."""
    point = cells.sample_point()
    witness = tuple(
        point.get_coordinate_val(isl.dim_type.set, k).to_python()
        for k in range(cells.dim(isl.dim_type.set))
    )
    parameters = tuple(
        (
            cells.get_dim_name(isl.dim_type.param, k),
            point.get_coordinate_val(isl.dim_type.param, k).to_python(),
        )
        for k in range(cells.dim(isl.dim_type.param))
    )
    return witness, parameters


def cells_text(cells: isl.Set, array: str, within: isl.Set | None = None) -> str:
    """The cells of ``array`` in ``cells``, in words: ``f[0] and f[n - 1]``."""
    pieces = cells.coalesce().get_basic_sets()
    rendered = [_piece_text(piece, array) for piece in pieces]
    if not pieces or any(text is None for text in rendered):
        return f"the cells {cells} of {array}"
    shown = [text for text in rendered if text is not None]
    drop = False
    if within is not None:
        loose = cells.subtract(cells)
        for _cell, _when, piece in shown:
            loose = _union(loose, isl.Set.from_basic_set(piece))
        loose = loose.intersect(_align(within, loose.get_space()))
        drop = bool(loose.is_equal(_align(cells, loose.get_space())))
    texts = [
        cell + ("" if drop or not when else f" when {', '.join(when)}")
        for cell, when, _piece in shown
    ]
    if len(texts) == 1:
        return texts[0]
    if all(" for " not in text and " when " not in text for text in texts):
        return ", ".join(texts[:-1]) + f" and {texts[-1]}"
    return "; ".join(texts)


def _piece_text(
    piece: isl.BasicSet, array: str
) -> tuple[str, list[str], isl.BasicSet] | None:
    """One piece of :func:`cells_text`: the cells, the conditions on the sizes
    alone, and the piece without those, or ``None`` where isl needs a quotient."""
    if piece.dim(isl.dim_type.div):
        return None
    dims = [
        piece.get_dim_name(isl.dim_type.set, k)
        for k in range(piece.dim(isl.dim_type.set))
    ]
    params = [
        piece.get_dim_name(isl.dim_type.param, k)
        for k in range(piece.dim(isl.dim_type.param))
    ]
    fixed: dict[int, str] = {}
    ranges: list[tuple[list[tuple[str, int]], list[tuple[str, int]], int, bool]] = []
    when: list[str] = []
    loose = isl.BasicSet.universe(piece.get_space())
    for constraint in piece.get_constraints():
        on = [
            (
                dims[k],
                int(constraint.get_coefficient_val(isl.dim_type.set, k).to_python()),
            )
            for k in range(len(dims))
        ]
        on = [(name, coefficient) for name, coefficient in on if coefficient]
        by = [
            (
                params[k],
                int(constraint.get_coefficient_val(isl.dim_type.param, k).to_python()),
            )
            for k in range(len(params))
        ]
        by = [(name, coefficient) for name, coefficient in by if coefficient]
        constant = int(constraint.get_constant_val().to_python())
        equality = bool(constraint.is_equality())
        if not on and not by:
            if constant < 0 or (equality and constant):
                return None
            continue
        if not on:
            when.append(_constraint_text(by, [], constant, equality))
            continue
        loose = loose.add_constraint(constraint)
        if equality and len(on) == 1 and abs(on[0][1]) == 1:
            k = dims.index(on[0][0])
            if k not in fixed:
                sign = on[0][1]
                fixed[k] = _affine_text(
                    [(name, -sign * value) for name, value in by], -sign * constant
                )
                continue
        ranges.append((on, by, constant, equality))
    for on, _by, _constant, _equality in ranges:
        if any(dims.index(name) in fixed for name, _ in on):
            return None
    cell = f"{array}[{', '.join(fixed.get(k, dim) for k, dim in enumerate(dims))}]"
    if ranges:
        cell += " for " + ", ".join(_ranges_text(ranges))
    return cell, when, loose


def _ranges_text(
    ranges: Sequence[tuple[list[tuple[str, int]], list[tuple[str, int]], int, bool]],
) -> list[str]:
    """The constraints of a piece on its dimensions, a lower and an upper
    bound of one expression written as one range (``2 <= a0 <= n - 1``)."""
    bounds: dict[tuple, list[list[str]]] = {}
    texts: list[str] = []
    for on, by, constant, equality in ranges:
        if equality:
            texts.append(_constraint_text(on, by, constant, True))
            continue
        sign = 1 if on[0][1] > 0 else -1
        key = tuple((name, sign * value) for name, value in on)
        rest = _affine_text(
            [(name, -sign * value) for name, value in by], -sign * constant
        )
        lower, upper = bounds.setdefault(key, [[], []])
        # sign * (on + by + constant) >= 0 when sign is 1, and <= 0 otherwise.
        (lower if sign > 0 else upper).append(rest)
    for key, (lower, upper) in bounds.items():
        middle = _affine_text(list(key), 0)
        if len(lower) == 1 and len(upper) == 1:
            texts.append(f"{lower[0]} <= {middle} <= {upper[0]}")
            continue
        texts.extend(f"{middle} >= {bound}" for bound in lower)
        texts.extend(f"{middle} <= {bound}" for bound in upper)
    return texts


def _constraint_text(
    on: Sequence[tuple[str, int]],
    by: Sequence[tuple[str, int]],
    constant: int,
    equality: bool,
) -> str:
    """``on + by + constant >= 0`` (or ``= 0``), ``on`` on the left with its
    first coefficient positive: ``a0 <= n - 1``; with no ``on``, ``by`` is
    on the left: ``n >= 3``."""
    left_terms = list(on) if on else list(by)
    right_terms = list(by) if on else []
    sign = 1 if left_terms[0][1] > 0 else -1
    left = _affine_text([(name, sign * value) for name, value in left_terms], 0)
    right = _affine_text(
        [(name, -sign * value) for name, value in right_terms], -sign * constant
    )
    relation = "=" if equality else (">=" if sign > 0 else "<=")
    return f"{left} {relation} {right}"


def _affine_text(terms: Sequence[tuple[str, int]], constant: int) -> str:
    """``n - 1``, ``2*a0``, ``0``: an affine expression as loopty prints one."""
    parts: list[str] = []
    for name, value in terms:
        if not value:
            continue
        body = name if abs(value) == 1 else f"{abs(value)}*{name}"
        if not parts:
            parts.append(body if value > 0 else f"-{body}")
        else:
            parts.append(f"+ {body}" if value > 0 else f"- {body}")
    if not parts:
        return str(constant)
    if constant:
        parts.append(f"+ {constant}" if constant > 0 else f"- {-constant}")
    return " ".join(parts)


def schedule_of(term: Term) -> isl.Map:
    """The source schedule: instance -> logical time, as a 2d+1 vector."""
    cached = term.__dict__.get("_flow_schedule_of")
    if cached is not None:
        return cached
    depth = instance_space_depth(term)
    union: isl.Map | None = None
    for index, stmt in enumerate(term.stmts):
        order = tuple(stmt.order) if stmt.order else (0,) * (len(stmt.inames) + 1)
        piece = _schedule_piece_map(depth, len(stmt.inames), order)
        instances = independent_fibers(term, instance_domain(stmt, index, depth))
        piece = piece.intersect_domain(_align(instances, piece.get_space()))
        if union is None:
            union = piece
        else:
            union = union.union(_align(piece, union.get_space()))
    if union is None:
        dims_str = ", ".join(_instance_dims(0))
        nothing = isl.Set(f"{{ [{dims_str}] : 1 = 0 }}")
        union = isl.Map(f"{{ [{dims_str}] -> [0] }}").intersect_domain(nothing)
    term.__dict__["_flow_schedule_of"] = union
    return union


def program_order(term: Term) -> isl.Map:
    """Pairs of instances that the source order runs one strictly before the other."""
    cached = term.__dict__.get("_flow_program_order")
    if cached is not None:
        return cached
    schedule = schedule_of(term).coalesce()
    lex = isl.Map.lex_lt(schedule.get_space().range())
    result = schedule.apply_range(_align(lex, schedule.get_space())).apply_range(
        schedule.reverse()
    )
    term.__dict__["_flow_program_order"] = result
    return result


def _access_families(
    accesses: tuple[Footprint, ...], updates: Mapping[str, str]
) -> list[Footprint]:
    """Merge accesses that use the same collision rule in dependences()."""
    groups: dict[tuple, list[Footprint]] = {}
    for access in accesses:
        key = (
            access.array,
            access.kind,
            access.index_arrays,
            updates.get(access.stmt) if access.kind == "acc" else None,
        )
        groups.setdefault(key, []).append(access)
    result = []
    for group in groups.values():
        head = group[0]
        if len(group) == 1:
            result.append(head)
            continue
        relation = head.relation
        inputs = head.input_cells
        for other in group[1:]:
            relation = relation.union(other.relation)
            if inputs is not None:
                assert other.input_cells is not None
                inputs = inputs.union(other.input_cells)
        result.append(
            replace(
                head,
                relation=relation.coalesce(),
                input_cells=inputs.coalesce() if inputs is not None else None,
            )
        )
    return result


def dependences(term: Term) -> isl.Map:
    """The dependence relation of ``term``, defined from its footprints."""
    cached = term.__dict__.get("_flow_dependences")
    if cached is not None:
        return cached
    before = program_order(term)
    updates = {
        stmt.id: op
        for stmt in term.stmts
        if (op := commuting_op(stmt, term)) is not None
    }
    prints = _access_families(footprints(term), updates)
    deps: isl.Map | None = None
    for first in prints:
        for second in prints:
            if first.array != second.array:
                continue
            if not (first.touches_memory or second.touches_memory):
                continue
            if (
                first.kind == second.kind == "acc"
                and (first_op := updates.get(first.stmt)) is not None
                and updates.get(second.stmt) == first_op
            ):
                continue
            shared = first.sharing(second)
            pairs = shared.intersect(_align(before, shared.get_space()))
            if pairs.is_empty():
                continue
            if deps is None:
                deps = pairs
            else:
                deps = deps.union(_align(pairs, deps.get_space()))
    if deps is None:
        empty = before.copy()
        deps = empty.subtract(empty)
    term.__dict__["_flow_dependences"] = deps
    return deps
