"""Access relations, layout/bound reads, fibers, and statement footprints."""

from __future__ import annotations

import functools
from collections.abc import (
    Collection,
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

from loopty.ir.description import (
    describe,
    description_of,
)
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    structural_value_key,
)
from loopty.ir.names import check_names
from loopty.ir.term import (
    Access,
    ArrType,
    FiberSelector,
    Reduction,
    Stmt,
    Term,
    count_param_names,
)

from .domains import (
    NonAffine,
    _access_base_linear,
    _access_base_parsed,
    _align,
    _alloc_map_space,
    _free_names_frozen,
    _linear_coeffs,
    _universe_cells,
    expr_text,
    instance_space_depth,
    is_isl_keyword,
    pad_map,
)


def index_coordinates(
    indices: Sequence[Any], distinct: Collection[str], inames: Sequence[str]
) -> tuple[tuple[str | None, ...], tuple[Any, ...]]:
    """Coordinates proving equality for reads of the same injective array."""
    sources: list[str | None] = []
    coordinates = []
    for index in indices:
        if isinstance(index, Access):
            name, at = index.array, index.indices
        elif isinstance(index, SUBSCRIPT_TYPES) and isinstance(
            index.aggregate, VAR_TYPES
        ):
            name, at = index.aggregate.name, index.index_tuple
        else:
            name, at = None, ()
        if name in distinct and all(
            isinstance(k, int) or (isinstance(k, VAR_TYPES) and k.name in inames)
            for k in at
        ):
            sources.append(name)
            coordinates.extend(at)
        else:
            sources.append(None)
            coordinates.append(index)
    return tuple(sources) if any(sources) else (), tuple(coordinates)


@dataclass(frozen=True)
class Footprint:
    """What one statement does to one array, as a map instance -> cell."""

    stmt: str
    index: int
    array: str
    kind: str
    relation: isl.Map
    index_arrays: tuple[str | None, ...] = ()
    input_cells: isl.Map | None = None

    @property
    def equality_coordinates(self) -> isl.Map:
        """The coordinates whose equality decides a collision with this same access."""
        return self.relation if self.input_cells is None else self.input_cells

    def sharing(self, other: Footprint) -> isl.Map:
        """Instance pairs that can reach the same output cell."""
        if self.input_cells is not None and self.index_arrays == other.index_arrays:
            assert other.input_cells is not None
            return self.input_cells.apply_range(other.input_cells.reverse())
        return self.relation.apply_range(other.relation.reverse())

    @property
    def touches_memory(self) -> bool:
        """Whether this footprint writes, hence can carry a dependence."""
        return self.kind in ("write", "acc")


def access_relation(
    inames: Sequence[str],
    domain: isl.Set,
    indices: Sequence[Any],
) -> isl.Map:
    """The map from the points of ``domain`` to the cells one access reaches."""
    names = tuple(inames)
    per_axis: list[str | None] = []
    lin_axes: list[tuple[int, tuple[tuple[str, int], ...]] | None] = []
    all_linear = True
    for index in indices:
        lin = _linear_coeffs(index)
        if lin is not None:
            lin_axes.append(lin)
            per_axis.append(None)  # computed only if needed for label/fallback
            continue
        try:
            text = expr_text(index, None, None)
        except NonAffine:
            per_axis.append(None)
            lin_axes.append(None)
        else:
            per_axis.append(text)
            lin_axes.append(None)
            all_linear = False
    if all(
        t is None and lin is None for t, lin in zip(per_axis, lin_axes, strict=True)
    ):
        cells = _universe_cells(len(indices))
        return isl.Map.from_domain_and_range(domain, _align(cells, domain.get_space()))
    names_set = set(names)
    if all_linear and len(names_set) == len(names) and not any(
        is_isl_keyword(n) for n in names
    ):
        free: set[str] = set()
        for lin in lin_axes:
            if lin is not None:
                for vname, _ in lin[1]:
                    free.add(vname)
        params_t = tuple(sorted(free - names_set))
        if not any(is_isl_keyword(p) for p in params_t):
            relation = _access_base_linear(names, params_t, tuple(lin_axes))
            return check_names(
                relation.intersect_domain(_align(domain, relation.get_space())),
                f"the access over {', '.join(names)}",
                positional=(isl.dim_type.out,),
            )
    # Fallback for quasi-affine (floord/mod/min/max) or non-standard names.
    full_axis: list[str | None] = []
    for index, text, lin in zip(indices, per_axis, lin_axes, strict=True):
        if text is not None:
            full_axis.append(text)
        elif lin is not None:
            full_axis.append(expr_text(index, None, None))
        else:
            full_axis.append(None)
    source = ", ".join(names)
    free = set()
    for text in full_axis:
        if text is not None:
            free |= _free_names_frozen(text)
    params = sorted(free - names_set)
    head = f"[{', '.join(params)}] -> " if params else ""
    if all(text is not None for text in full_axis):
        relation = _access_base_parsed(
            f"{head}{{ [{source}] -> [{', '.join(full_axis)}] }}"  # type: ignore[arg-type]
        )
        label = f"the access [{', '.join(full_axis)}] over {', '.join(names)}"  # type: ignore[arg-type]
    else:
        used = names_set | set(params)
        out_dims: list[str] = []
        constraints: list[str] = []
        for k, text in enumerate(full_axis):
            dim = f"a{k}"
            while dim in used:
                dim = f"{dim}_"
            used.add(dim)
            out_dims.append(dim)
            if text is not None:
                constraints.append(f"{dim} = {text}")
        cond = " and ".join(constraints)
        relation = _access_base_parsed(
            f"{head}{{ [{source}] -> [{', '.join(out_dims)}] : {cond} }}"
        )
        shown = ", ".join(t if t is not None else "*" for t in full_axis)
        label = f"the access [{shown}] over {', '.join(names)}"
    # The loops are named, and the cells positional (loopty.ir.names).
    return check_names(
        relation.intersect_domain(_align(domain, relation.get_space())),
        label,
        positional=(isl.dim_type.out,),
    )


#: One entry of :func:`statement_accesses`: array, indices, kind, inames, domain.
_Access = tuple[str, tuple[Any, ...], str, tuple[str, ...], isl.Set]


def statement_accesses(stmt: Stmt, term: Term) -> tuple[_Access, ...]:
    """Every cell family a statement touches, with the domain it touches it over."""
    cache = term.__dict__.get("_flow_stmt_accesses")
    if cache is None:
        cache = {}
        term.__dict__["_flow_stmt_accesses"] = cache
    key = id(stmt)
    hit = cache.get(key)
    if hit is not None and hit[0] is stmt:
        return hit[1]
    result = tuple(_with_layout_reads(stmt, term))
    cache[key] = (stmt, result)
    return result


def source_accesses(stmt: Stmt, term: Term) -> tuple[_Access, ...]:
    """The accesses of :func:`statement_accesses` that the source spells."""
    cache = term.__dict__.get("_flow_source_accesses")
    if cache is None:
        cache = {}
        term.__dict__["_flow_source_accesses"] = cache
    key = id(stmt)
    hit = cache.get(key)
    if hit is not None and hit[0] is stmt:
        return hit[1]

    from loopty.ir.trace import accesses_in, reductions_in

    out: list[_Access] = []
    written = stmt.assignee
    kind = "acc" if stmt.kind == "accumulate" else "write"
    if stmt.kind != "evaluate":
        out.append((written.array, written.indices, kind, stmt.inames, stmt.domain))
    # The right-hand side first, so that the order the rules see is the order
    # the source reads in; then the assignee's own subscripts and the guard.
    guard_domain = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
    guards = (
        tuple(stmt.path) if stmt.path else ((stmt.guard, guard_domain),)
    )
    for source, domain in (
        (stmt.expr, stmt.domain),
        (tuple(written.indices), stmt.domain),
        *guards,
    ):
        if source is None:
            continue
        for access in accesses_in(source, into_reductions=False):
            # The right-hand side's read of the accumulated cell is already
            # covered by the "acc" footprint; a read of another cell of the same
            # array is not, and dropping it would lose a dependence. The guard's
            # read of that same cell is kept even so: it happens over the
            # un-narrowed loop domain, which the "acc" footprint does not cover.
            if (
                source is stmt.expr
                and stmt.kind == "accumulate"
                and access.array == written.array
                and structural_value_key(access.indices)
                == structural_value_key(written.indices)
            ):
                continue
            out.append((access.array, access.indices, "read", stmt.inames, domain))
        for reduction in reductions_in(source):
            inames = (*stmt.inames, *reduction.inames)
            for access in accesses_in(reduction.body, into_reductions=False):
                out.append(
                    (access.array, access.indices, "read", inames, reduction.domain)
                )
    result = tuple(out)
    cache[key] = (stmt, result)
    return result


def reading_accesses(stmt: Stmt, term: Term) -> tuple[_Access, ...]:
    """The accesses of :func:`statement_accesses` that read, where they do.

    An update reads the cell it writes, so it is listed as ``"acc"`` over the
    statement's own domain. In ``t[0] = reduce_sum(t[0] * x[p] for p in Fin[n])``
    only the terms of the sum read ``t[0]``. They are listed as reads over the range
    of the sum, and there are none where it is empty, so the ``"acc"`` is no read.
    """
    return tuple(
        access
        for access in statement_accesses(stmt, term)
        if access[2] == "read"
        or (access[2] == "acc" and not _reads_only_in_reductions(stmt))
    )


def _reads_only_in_reductions(stmt: Stmt) -> bool:
    """Whether every read of the cell an update writes is in the body of a reduction."""
    from lanky.terms import structurally_equal

    from loopty.ir.trace import accesses_in, reductions_in

    written = stmt.assignee

    def reads(source: Any, *, into_reductions: bool) -> bool:
        return any(
            access.array == written.array
            and structurally_equal(access.indices, written.indices)
            for access in accesses_in(source, into_reductions=into_reductions)
        )

    if reads(stmt.expr, into_reductions=False):
        return False
    # The condition of a reduction can be read at more points than its body.
    if any(
        reads(reduction.clause, into_reductions=True)
        for reduction in reductions_in(stmt.expr)
        if reduction.clause is not None
    ):
        return False
    return reads(stmt.expr, into_reductions=True)


@dataclass(frozen=True)
class LayoutRead:
    """One read the layout of a ragged array makes, which the source never spells."""

    read: _Access
    part: str
    row: Any
    access: _Access | None = None
    loops: tuple[str, ...] = ()


def layout_reads(stmt: Stmt, term: Term) -> tuple[LayoutRead, ...]:
    """Every read the layout of a ragged array makes in ``stmt``, and why."""
    out: list[LayoutRead] = []
    for access in source_accesses(stmt, term):
        for read in _index_reads(term, access):
            out.append(LayoutRead(read, "start", read[1][0], access=access))
    out.extend(_bound_reads(stmt, term))
    out.extend(_length_reads(stmt, term))
    return tuple(out)


def _index_reads(term: Term, access: _Access) -> tuple[_Access, ...]:
    """The read of the offsets that one access makes through its flat index."""
    array, indices, _kind, inames, domain = access
    typ = term.array_types.get(array)
    if not isinstance(typ, ArrType):
        return ()
    axis = next((k for k, flag in enumerate(typ.ragged) if flag), None)
    if axis is None or axis == 0 or axis > len(indices):
        return ()
    counts = typ.axes[axis]
    if not isinstance(counts, VAR_TYPES):
        return ()
    offsets = term.offsets_of(counts.name)
    if offsets is None:
        return ()
    return ((offsets, (indices[axis - 1],), "read", inames, domain),)


def counts_families(term: Term) -> tuple[str, ...]:
    """The counts name of every ragged parameter, in signature order."""
    names: list[str] = []
    for _name, typ in term.params:
        if not isinstance(typ, ArrType):
            continue
        for size, ragged in zip(typ.axes, typ.ragged, strict=True):
            if ragged and isinstance(size, VAR_TYPES) and size.name not in names:
                names.append(size.name)
    return tuple(names)


def _counts_subscript(
    expr: Any, families: Collection[str], inames: Collection[str]
) -> tuple[str, str] | None:
    """``(counts, iname)`` if ``expr`` is ``cnt[r]`` for a counts array and iname."""
    if not isinstance(expr, SUBSCRIPT_TYPES):
        return None
    if not isinstance(expr.aggregate, VAR_TYPES):
        return None
    if expr.aggregate.name not in families:
        return None
    index = expr.index
    if isinstance(index, tuple):
        if len(index) != 1:
            return None
        index = index[0]
    if not isinstance(index, VAR_TYPES) or index.name not in inames:
        return None
    return (expr.aggregate.name, index.name)


def ragged_bound_params(term: Term) -> dict[str, tuple[str, str]]:
    """Domain parameters standing for a ragged bound: name -> ``(counts, iname)``."""
    families = counts_families(term)
    inames = {iname for stmt in term.stmts for iname in stmt.inames}
    out: dict[str, tuple[str, str]] = {}
    for counts in families:
        for stmt in term.stmts:
            for iname in stmt.inames:
                for param in count_param_names(counts, iname):
                    out.setdefault(param, (counts, iname))
    for symbol, expr in term.reflected:
        pair = _counts_subscript(expr, families, inames)
        if pair is not None:
            out.setdefault(symbol, pair)
    return out


def bounds_dimension(domain: isl.Set, position: int, param: int) -> bool:
    """Does parameter ``param`` bound set dimension ``position`` of ``domain``?"""
    found = False

    def visit_basic_set(basic_set: isl.BasicSet) -> None:
        nonlocal found
        for constraint in basic_set.get_constraints():
            if constraint.get_coefficient_val(isl.dim_type.set, position).is_zero():
                continue
            if not constraint.get_coefficient_val(
                isl.dim_type.param, param
            ).is_zero():
                found = True
                return

    domain.foreach_basic_set(visit_basic_set)
    return found


def loops_outside(domain: isl.Set, keep: int) -> isl.Set:
    """``domain`` over its first ``keep`` dimensions, whatever the loops inside do."""
    total = domain.dim(isl.dim_type.set)
    if keep >= total:
        return domain
    inner = total - keep
    dropped = domain.drop_constraints_involving_dims(
        isl.dim_type.set, keep, inner
    ).project_out(isl.dim_type.set, keep, inner)
    if dropped.is_bounded():
        # the same loops as loopty wrote them: the constraints of the outer
        # loops alone (loopty.ir.description)
        described = description_of(domain)
        if described is not None:
            describe(dropped, described.outside(keep))
        return dropped
    return domain.project_out(isl.dim_type.set, keep, inner)


def _bound_rows(term: Term) -> dict[str, tuple[str, Any]]:
    """Domain parameters that stand for the length of a row: name -> ``(counts, row)``.
    """
    families = counts_families(term)
    out: dict[str, tuple[str, Any]] = {
        param: (counts, prim.Variable(iname))
        for param, (counts, iname) in ragged_bound_params(term).items()
    }
    for symbol, expr in term.reflected:
        if symbol in out or not isinstance(expr, SUBSCRIPT_TYPES):
            continue
        if not isinstance(expr.aggregate, VAR_TYPES):
            continue
        if expr.aggregate.name not in families:
            continue
        index = expr.index
        if isinstance(index, tuple):
            if len(index) != 1:
                continue
            index = index[0]
        out[symbol] = (expr.aggregate.name, index)
    return out


def _bounded_domains(stmt: Stmt) -> list[tuple[isl.Set, tuple[str | None, ...], int]]:
    """The domains a ragged bound can occur in, with names and a first loop."""
    from loopty.ir.trace import reductions_in

    loops = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
    out: list[tuple[isl.Set, tuple[str | None, ...], int]] = [
        (loops, tuple(stmt.inames), 0)
    ]
    for source in (stmt.expr, tuple(stmt.assignee.indices), stmt.guard):
        if source is None:
            continue
        for reduction in reductions_in(source):
            summed = (
                reduction.domain
                if reduction.loop_domain is None
                else reduction.loop_domain
            )
            names: tuple[str | None, ...] = (*stmt.inames, *reduction.inames)
            n_dim = summed.dim(isl.dim_type.set)
            if len(names) != n_dim:
                lead = n_dim - len(reduction.inames)
                names = (*(None,) * max(lead, 0), *reduction.inames)[-n_dim:]
            out.append((summed, names, n_dim - len(reduction.inames)))
    return out


def _bound_reads(stmt: Stmt, term: Term) -> list[LayoutRead]:
    """The reads the bounds of the ragged loops of ``stmt`` make."""
    rows = _bound_rows(term)
    lowered = ragged_bound_params(term)
    params = dict(term.params)
    base = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
    per_row: dict[tuple[str, str], tuple[Any, list[str]]] = {}
    elsewhere: list[tuple[str, Any, tuple[str, ...], isl.Set, list[str]]] = []
    for domain, names, first in _bounded_domains(stmt):
        for param_position, param in enumerate(
            domain.get_var_names(isl.dim_type.param)
        ):
            row_of = rows.get(param)
            if row_of is None:
                continue
            bounded = [
                position
                for position in range(first, len(names))
                if bounds_dimension(domain, position, param_position)
            ]
            if not bounded:
                continue
            loops = [name for name in (names[k] for k in bounded) if name is not None]
            counts, row = row_of
            pair = lowered.get(param)
            if pair is not None and pair[1] in stmt.inames:
                _, seen = per_row.setdefault(pair, (row, []))
                seen.extend(name for name in loops if name not in seen)
                continue
            start = bounded[0]
            inames = tuple(name or f"i{k}" for k, name in enumerate(names[:start]))
            elsewhere.append(
                (counts, row, inames, loops_outside(domain, start), loops)
            )
    out: list[LayoutRead] = []
    for (counts, iname), (row, loops) in per_row.items():
        depth = stmt.inames.index(iname) + 1
        read_over = (tuple(stmt.inames[:depth]), loops_outside(base, depth))
        out.extend(_row_length_reads(term, params, counts, row, read_over, loops))
    for counts, row, inames, domain, loops in elsewhere:
        out.extend(
            _row_length_reads(term, params, counts, row, (inames, domain), loops)
        )
    from loopty.ir.trace import accesses_in

    for site in direct_bounds(stmt, term):
        for access in accesses_in(site.value):
            read = (access.array, access.indices, "read", site.inames, site.domain)
            row = access.indices[0] if len(access.indices) == 1 else access.indices
            out.append(LayoutRead(read, "extent", row, loops=site.loops))
    return out


@dataclass(frozen=True)
class DirectBound:
    """A data bound, its value, and the outer loops in which it is read."""

    name: str
    value: Any
    inames: tuple[str, ...]
    domain: isl.Set
    loops: tuple[str, ...]
    guard: Any


def direct_bounds(stmt: Stmt, term: Term) -> list[DirectBound]:
    """Reflected accesses in explicit Fin bounds, at the entry to their loop."""
    expressions = term.explicit_data_bounds
    if not expressions:
        return []
    out = []
    for domain, names, first in _bounded_domains(stmt):
        for position, name in enumerate(domain.get_var_names(isl.dim_type.param)):
            if name not in expressions:
                continue
            bounded = [
                k for k in range(first, len(names))
                if bounds_dimension(domain, k, position)
            ]
            described = description_of(domain)
            axes = (
                [axis for selector, axis in described.fibers
                 if selector == name and first <= axis < len(names)]
                if described is not None else []
            )
            bounded = sorted(set(bounded).union(axes))
            if not bounded:
                continue
            start = bounded[0]
            inames = tuple(n for n in names[:start] if n is not None)
            guard = stmt.guard if start >= len(stmt.inames) else None
            outer = loops_outside(domain, start)
            if axes:
                # The selector is read before the conditions on its value are
                # known, even when no iteration of this row will run.
                before = description_of(outer)
                outer = outer.drop_constraints_involving_dims(
                    isl.dim_type.param, position, 1
                )
                if before is not None:
                    describe(outer, before.without_selector(name))
            if guard is not None and len(inames) == len(stmt.inames):
                outer = outer.intersect(stmt.domain.align_params(outer.get_space()))
            out.append(DirectBound(
                name, expressions[name], inames, outer,
                tuple(n for k in bounded if (n := names[k]) is not None), guard,
            ))
    return out


def _row_length_reads(
    term: Term,
    params: Mapping[str, Any],
    counts: str,
    row: Any,
    read_over: tuple[tuple[str, ...], isl.Set],
    loops: Sequence[str],
    *,
    logical: bool = False,
) -> list[LayoutRead]:
    """The reads computing the length of row ``row``, over ``read_over``."""
    from loopty.ir.trace import accesses_in

    inames, domain = read_over
    bounded = tuple(loops)
    if isinstance(params.get(counts), ArrType):
        out = [
            LayoutRead(
                (counts, (row,), "read", inames, domain), "length", row, loops=bounded
            )
        ]
        for access in accesses_in(row):
            if isinstance(params.get(access.array), ArrType):
                read = (access.array, access.indices, "read", inames, domain)
                out.append(LayoutRead(read, "row", row, loops=bounded))
        return out
    offsets = term.offsets_of(counts)
    if offsets is None:
        if not logical:
            return []
        read = (counts, (row,), "read", inames, domain)
        return [LayoutRead(read, "length", row, loops=bounded)]
    return [
        LayoutRead(
            (offsets, (index,), "read", inames, domain), part, row, loops=bounded
        )
        for part, index in (("start", row), ("end", row + 1))
    ]


def _with_layout_reads(stmt: Stmt, term: Term) -> list[_Access]:
    """The source's accesses, each ragged one followed by its offsets read, and then the
    reads the ragged loops' bounds make."""
    from lanky.terms import structurally_equal

    out: list[_Access] = []

    def add(read: _Access) -> None:
        if not any(
            seen[0] == read[0]
            and seen[2] == read[2]
            and seen[3] == read[3]
            and seen[4] is read[4]
            and structurally_equal(seen[1], read[1])
            for seen in out
        ):
            out.append(read)

    for access in source_accesses(stmt, term):
        out.append(access)
        for read in _index_reads(term, access):
            add(read)
    for layout in (*_bound_reads(stmt, term), *_length_reads(stmt, term)):
        add(layout.read)
    return out


def _length_reads(
    stmt: Stmt, term: Term, *, logical: bool = False
) -> list[LayoutRead]:
    """The reads a row's length makes where the body reads it as a value."""
    lengths = term.lengths_read
    if not lengths:
        return []
    from loopty.ir.trace import accesses_in, reductions_in

    rows = _bound_rows(term)
    params = dict(term.params)
    guard_domain = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
    guards = tuple(stmt.path) if stmt.path else ((stmt.guard, guard_domain),)
    out: list[LayoutRead] = []
    for source, domain in (
        (stmt.expr, stmt.domain),
        (tuple(stmt.assignee.indices), stmt.domain),
        *guards,
    ):
        if source is None:
            continue
        sites = [(tuple(stmt.inames), domain, _lengths_in(source, lengths))]
        for reduction in reductions_in(source):
            sites.append((
                (*stmt.inames, *reduction.inames),
                reduction.domain,
                _lengths_in(reduction.body, lengths),
            ))
        for inames, at, named in sites:
            for name in named:
                counts, row = rows[name]
                for layout in _row_length_reads(
                    term, params, counts, row, (inames, at), (), logical=logical
                ):
                    part = "size-row" if layout.part == "row" else "size"
                    out.append(replace(layout, part=part))
                if isinstance(params.get(counts), ArrType):
                    continue  # the counts' reads list the row's own
                for access in accesses_in(row):
                    if isinstance(params.get(access.array), ArrType):
                        read = (access.array, access.indices, "read", inames, at)
                        out.append(LayoutRead(read, "size-row", row))
    return out


def implicit_rows(term: Term) -> dict[str, ArrType]:
    """The rows of each family whose offsets the kernel does not declare."""
    from lanky.prelude import Nat

    params = dict(term.params)
    out: dict[str, ArrType] = {}
    for _name, typ in term.params:
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        if len(typ.axes) < 2 or not typ.ragged[1]:
            continue
        family = typ.axes[1]
        if not isinstance(family, VAR_TYPES) or family.name in out:
            continue
        if family.name in params or term.offsets_of(family.name) is not None:
            continue
        out[family.name] = ArrType(axes=(typ.axes[0],), dtype=Nat, ragged=(False,))
    return out


def row_selections(stmt: Stmt, term: Term) -> tuple[LayoutRead, ...]:
    """The rows ``stmt`` takes the length of through offsets nobody declares."""
    implicit = implicit_rows(term)
    if not implicit:
        return ()
    return tuple(
        replace(layout, part="rows")
        for layout in _length_reads(stmt, term, logical=True)
        if layout.part == "size" and layout.read[0] in implicit
    )


def _lengths_in(expr: Any, lengths: Collection[str]) -> list[str]:
    """The row lengths ``expr`` reads as values, outside any sum in it."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, Reduction):
            return
        if isinstance(node, VAR_TYPES):
            if node.name in lengths and node.name not in out:
                out.append(node.name)
            return
        if isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                walk(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return out


@functools.lru_cache(maxsize=512)
def _lift(n_inames: int, n_prefix: int) -> isl.Map:
    """``{ [i0, i1, i2] -> [i0, i1] }``: a statement's instance to a loop prefix."""
    space = _alloc_map_space(
        isl.DEFAULT_CONTEXT,
        (),
        [f"i{k}" for k in range(n_inames)],
        [f"i{k}" for k in range(n_prefix)],
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    dt_in, dt_out = isl.dim_type.in_, isl.dim_type.out
    for k in range(n_prefix):
        bmap = bmap.add_constraint(
            isl.Constraint.equality_alloc(ls)
            .set_coefficient_val(dt_out, k, 1)
            .set_coefficient_val(dt_in, k, -1)
        )
    return isl.Map.from_basic_map(bmap)


def fiber_parameters(term: Term, domain: isl.Set) -> tuple[str, ...]:
    """Parameters whose selected row may differ at a different instance."""
    lengths = term.lengths_read
    return tuple(
        name for name, value in term.reflected
        if (isinstance(value, FiberSelector) or name in lengths)
        and domain.find_dim_by_name(isl.dim_type.param, name) >= 0
    )


def independent_fibers(term: Term, domain: isl.Set) -> isl.Set:
    """Allow a distinct selector for each instance in a dependence comparison."""
    for name in fiber_parameters(term, domain):
        position = domain.find_dim_by_name(isl.dim_type.param, name)
        domain = domain.project_out(isl.dim_type.param, position, 1)
    return domain


def footprints(term: Term) -> tuple[Footprint, ...]:
    """Every read, write and accumulation of every statement in ``term``."""
    cached = term.__dict__.get("_flow_footprints")
    if cached is not None:
        return cached
    depth = instance_space_depth(term)
    out: list[Footprint] = []
    for index, stmt in enumerate(term.stmts):
        pad = _align(pad_map(len(stmt.inames), index, depth), stmt.domain.get_space())
        into_instances = pad.reverse()
        for array, indices, kind, inames, domain in statement_accesses(stmt, term):
            domain = independent_fibers(term, domain)

            def padded(at: Sequence[Any]) -> isl.Map:
                relation = access_relation(inames, domain, at)
                extra = len(inames) - len(stmt.inames)
                if extra > 0:
                    relation = relation.project_out(
                        isl.dim_type.in_, len(stmt.inames), extra
                    )
                elif extra < 0:
                    lift = _lift(len(stmt.inames), len(inames))
                    lift = _align(lift, relation.get_space())
                    relation = lift.apply_range(_align(relation, lift.get_space()))
                relation = _align(relation, into_instances.get_space())
                return into_instances.apply_range(relation)

            sources, at = index_coordinates(indices, term.distinct_inputs, inames)
            scope_vars = tuple(prim.Variable(name) for name in term.scope_of(array))
            logical_indices = (*scope_vars, *indices) if scope_vars else indices
            logical_at = (*scope_vars, *at) if scope_vars else at
            input_cells = padded(logical_at) if sources else None
            out.append(
                Footprint(
                    stmt.id,
                    index,
                    array,
                    kind,
                    padded(logical_indices),
                    sources,
                    input_cells,
                )
            )
    result = tuple(out)
    term.__dict__["_flow_footprints"] = result
    return result
