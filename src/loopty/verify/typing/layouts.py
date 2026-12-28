"""Layout-preservation typing facts, row-starts rules, and induction proofs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import islpy as isl
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import FinType
from lanky.terms import Var, render

from loopty.ir import flow
from loopty.ir.expr import ADD_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.term import ArrType, Term
from loopty.ir.trace import accesses_in
from loopty.verify.obligations import Stated
from loopty.verify.oracle import Empty

from .common import (
    _access_text,
    _align_both,
    _is_widened,
    _listed,
    _names,
    instance_labels,
    requirement_id,
)


def _rewritten_layouts(term: Term) -> dict[str, dict[str, Any]]:
    """Every counts family whose layout the term writes, with what writes it."""
    types = term.array_types
    families: dict[str, list[str]] = {}
    for name, typ in types.items():
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        for size, ragged in zip(typ.axes, typ.ragged, strict=True):
            if ragged and isinstance(size, VAR_TYPES):
                families.setdefault(size.name, []).append(name)
    out: dict[str, dict[str, Any]] = {}
    for counts, arrays in families.items():
        layout = [counts] if isinstance(types.get(counts), ArrType) else []
        offsets = term.offsets_of(counts)
        if offsets is not None and offsets not in layout:
            layout.append(offsets)
        writers = [stmt for stmt in term.stmts if stmt.assignee.array in layout]
        if not writers:
            continue
        assigned = {stmt.assignee.array for stmt in writers}
        written = [name for name in layout if name in assigned]
        out[counts] = {
            "arrays": arrays,
            "layout": layout,
            "written": written,
            "statements": writers,
        }
    return out


def layout_fact_ids(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None,
    need: str | None = None
) -> dict[str, tuple[str, ...]]:
    """Dependencies of logical accesses on ragged or declared physical layouts."""
    kinds = (need,) if need else ("layout-in-bounds", "layout-one-for-one")
    out = {
        name: tuple(
            f.id for f in typ.layout.facts() if f.kind in kinds
        )
        for name, typ in (*term.params, *term.temporaries)
        if isinstance(typ, ArrType) and typ.layout is not None
    }
    for counts, family in _rewritten_layouts(term).items():
        identifier = fact_id("layout", owner, module=module, line=line, detail=counts)
        for array in family["arrays"]:
            out[array] = (*out.get(array, ()), identifier)
    return out


def layout_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """One fact per counts family whose layout the term rewrites."""
    facts: list[Fact] = []
    stmt_name = _names(term)
    for counts, family in _rewritten_layouts(term).items():
        arrays = _listed(family["arrays"])
        written = _listed(family["written"])
        writers = [stmt.id for stmt in family["statements"]]
        said = stmt_name.listed(writers)
        write = "writes" if len(set(map(stmt_name, writers))) == 1 else "write"
        provenance: dict[str, Any] = {
            "counts": counts,
            "arrays": list(family["arrays"]),
            "layout": list(family["layout"]),
            "written": list(family["written"]),
            "statements": writers,
        }
        question = _row_starts_question(term, counts, family)
        if isinstance(question, str):
            invariant = "ordered"
            induced = _layout_by_induction(term, counts, family)
            if isinstance(induced, str) and counts in term.array_types:
                apart = _layout_by_induction(term, counts, family, apart=True)
                if not isinstance(apart, str):
                    induced = apart
                    invariant = "apart"
            if isinstance(induced, str):
                provenance["reason"] = (
                    f"{said} {write} {written}, which the rows of "
                    f"{arrays} are read through. Their accesses are in bounds "
                    "against the length of their row, and their cells are told "
                    "apart as [r, j], which holds of the flat buffer while every "
                    "row lies inside it and apart from the others, as the "
                    "contract checks when the call starts; nothing states what "
                    f"the kernel writes there during the run: {question}; and "
                    f"{induced}"
                )
            else:
                question, rule, ordered = induced
                provenance["rule"] = rule
                provenance[invariant] = ordered
        else:
            question, restated, fixed = question
            provenance["rule"] = _row_starts_rule(
                term.offsets_of(counts) or "",
                counts,
                [stmt_name(stmt_id) for stmt_id in restated],
                [stmt_name(stmt_id) for stmt_id in fixed],
            )
            provenance["restated"] = restated
            provenance["fixed"] = fixed
        # In a program, the offsets a call reads rows through after an
        # earlier call wrote them are a requirement of that call, decided or
        # checked there (loopty.ir.compose); the rows lie as the counts say
        # wherever they are read on the strength of those too.
        offsets = term.offsets_of(counts)
        checked = tuple(
            requirement_id(
                owner,
                requirement.call,
                requirement.kind,
                requirement.param,
                module=module,
                line=line,
            )
            for requirement in term.requirements
            if (requirement.kind, requirement.array) in {
                ("layout", offsets), ("counts", counts)
            }
        )
        if counts in term.deferred_counts:
            provenance["deferred_counts"] = (
                f"{counts} is checked against the stored lengths at its first ragged "
                "call, after the program writes it"
            )
        if offsets in term.deferred_offsets:
            provenance["deferred"] = (
                f"{offsets} is written before any call reads rows through it, so "
                "the program's contract does not compare it with the rows' own "
                "offsets when it starts; the calls that read through it after a "
                "write require it, and this fact rests on those requirements"
            )
        facts.append(
            Fact(
                id=fact_id("layout", owner, module=module, line=line, detail=counts),
                kind="layout",
                statement=(
                    f"the rows of {arrays} stay inside their buffers and apart "
                    f"while {said} {write} {written}"
                ),
                term=None if isinstance(question, str) else question,
                status=Status.ASSUMED,
                provenance=provenance,
                where=family["statements"][0].where,
                owner=owner,
                rests_on=checked,
            )
        )
    return facts


def _row_starts_rule(
    offsets: str, counts: str, restated: Sequence[str], fixed: Sequence[str]
) -> str:
    """What a decided layout fact rests on, in words."""
    def verb(ids: Sequence[str]) -> str:
        return "writes" if len(ids) == 1 else "write"

    parts = []
    if restated:
        parts.append(
            f"{_listed(restated)} {verb(restated)} {offsets}[q] = "
            f"{offsets}[q - 1] + {counts}[q - 1] at 1 <= q <= the number of "
            "rows, the value the contract checked there, which leaves the "
            "offsets as they were"
        )
    if fixed:
        parts.append(
            f"{_listed(fixed)} {verb(fixed)} a start that reads no array, "
            f"which is the start the counts give its row only for "
            f"{offsets}[0] = 0"
        )
    return (
        "; ".join(parts)
        + f", and nothing writes {counts}: the rows stay as the contract "
        "checked them if no instance writes another start"
    )


def _row_starts_question(
    term: Term, counts: str, family: Mapping[str, Any]
) -> tuple[Empty, list[str], list[str]] | str:
    """The question that decides a family's layout fact, or why there is none."""
    types = term.array_types
    counts_type = types.get(counts)
    if not isinstance(counts_type, ArrType):
        return (
            f"the rows are as long as the offsets say, {counts} being no "
            "array of the kernel, and no rule follows their differences"
        )
    if len(counts_type.axes) != 1:
        # The rows are the cells of the counts, laid out one after another,
        # and the start of row q is not the start of the q-th row of the first
        # axis: the question below counts the rows by that axis alone.
        return (
            f"{counts} has {len(counts_type.axes)} axes, and the rule follows "
            "the starts of the rows of a counts array with one"
        )
    stmt_name = _names(term)
    if counts in family["written"]:
        writers = [s.id for s in family["statements"] if s.assignee.array == counts]
        verb = "writes" if len(writers) == 1 else "write"
        return (
            f"{stmt_name.listed(writers)} {verb} {counts}, the lengths of the "
            "rows, and no rule follows what a row's new length reaches"
        )
    offsets = term.offsets_of(counts)
    unchecked = [
        name
        for name in (counts, offsets)
        if name is not None and name not in term.param_names
    ]
    if unchecked:
        # A program's own array starts as zeros, not as the contract checked.
        return (
            f"{_listed(unchecked)} {'is' if len(unchecked) == 1 else 'are'} "
            "no argument, so the contract checks nothing about them on entry"
        )
    try:
        rows = flow.expr_text(counts_type.axes[0], None, None)
    except Exception:  # noqa: BLE001 - said as the reason
        return f"the number of rows, {render(counts_type.axes[0])}, is not affine"
    sizes = flow.size_names(term)
    allowed = set(sizes) - set(dict(term.reflected))
    depth = flow.instance_space_depth(term)
    restated: list[str] = []
    fixed: list[tuple[int, Any, isl.Set]] = []
    for index, stmt in enumerate(term.stmts):
        if not any(stmt is writer for writer in family["statements"]):
            continue
        if _restates_start(stmt, offsets, counts, rows, sizes):
            restated.append(stmt.id)
            continue
        instances = _fixed_starts(stmt, rows, allowed)
        if instances is None:
            cell = _access_text(stmt.assignee.array, stmt.assignee.indices)
            return (
                f"{stmt_name(stmt.id)} writes {cell} = {render(stmt.expr)}, which "
                f"is neither the start the counts give the row, {offsets}[q - 1] "
                f"+ {counts}[q - 1] at q >= 1, nor a value of the loop "
                "variables and the sizes alone"
            )
        fixed.append((index, stmt, instances))
    if len(fixed) == 1 and fixed[0][1].inames:
        # One statement: its instances in its own loop variables, which is
        # how a witness reads best, ``[r=1]``.
        ((_index, stmt, found),) = fixed
        labels: tuple[str, ...] = tuple(stmt.inames)
    else:
        labels = instance_labels(term)
        found = isl.Set(f"{{ [{', '.join(labels)}] : 1 = 0 }}")
        for index, stmt, instances in fixed:
            pad = flow.pad_map(len(stmt.inames), index, depth)
            piece = instances.apply(pad.align_params(instances.get_space()))
            found, piece = _align_both(found, piece)
            found = found.union(piece)
    ids = [stmt.id for _index, stmt, _instances in fixed]
    from loopty.verify.obligations import row_starts_obligation

    question = Empty(
        flow.assume_sizes(found, sizes),
        description=(
            f"instances of {stmt_name.listed(ids) or 'no statement'} that write into "
            f"{offsets} the start of a row which the counts in {counts} can "
            "put elsewhere (the start of row q is the sum of the counts before "
            "it, and only row 0 starts at 0 whatever they are)"
        ),
        labels=labels,
        # Lean's statement: every write stores the value its cell holds where
        # the contract's invariant holds, the induction step (#186)
        lean=Stated(
            partial(
                row_starts_obligation,
                term,
                offsets,
                counts,
                counts_type.axes[0],
                tuple(
                    stmt
                    for stmt in term.stmts
                    if any(stmt is writer for writer in family["statements"])
                ),
            )
        ),
    )
    return question, restated, ids


def _restates_start(
    stmt: Any, offsets: str | None, counts: str, rows: str, sizes: Any
) -> bool:
    """Whether ``stmt`` writes ``off[q] = off[q - 1] + cnt[q - 1]``, ``1 <= q <= n``."""
    if offsets is None or stmt.kind != "assign" or len(stmt.assignee.indices) != 1:
        return False
    (cell,) = stmt.assignee.indices
    value = stmt.expr
    if not isinstance(value, ADD_TYPES) or len(value.children) != 2:
        return False
    reads: dict[str, Any] = {}
    for child in value.children:
        if not (
            isinstance(child, SUBSCRIPT_TYPES)
            and isinstance(child.aggregate, VAR_TYPES)
        ):
            return False
        index = child.index
        indices = index if isinstance(index, tuple) else (index,)
        if len(indices) != 1:
            return False
        reads[child.aggregate.name] = indices[0]
    if set(reads) != {offsets, counts}:
        return False
    try:
        before = flow.access_relation(stmt.inames, stmt.domain, (cell - 1,))
        if _is_widened(before, (cell,)):
            return False
        for name in (offsets, counts):
            read = flow.access_relation(stmt.inames, stmt.domain, (reads[name],))
            left, right = _align_both(before, read)
            if _is_widened(read, (reads[name],)) or not left.is_equal(right):
                return False
        cells = flow.access_relation(stmt.inames, stmt.domain, (cell,))
        names = sorted(flow.free_names(rows))
        inside = isl.Set(
            f"[{', '.join(names)}] -> {{ [q] : 1 <= q <= {rows} }}"
        )
        cells, inside = _align_both(cells, inside)
        outside = flow.assume_sizes(
            cells.intersect_range(inside.complement()).domain(), sizes
        )
        return bool(outside.is_empty())
    except Exception:  # noqa: BLE001 - not the shape, then
        return False


def _fixed_starts(stmt: Any, rows: str, allowed: set[str]) -> isl.Set | None:
    """The instances of ``stmt`` that write a start of a row other than 0 at 0."""

    if stmt.kind != "assign" or stmt.unnarrowed or len(stmt.assignee.indices) != 1:
        return None
    (cell,) = stmt.assignee.indices
    if accesses_in((cell, stmt.expr)):
        return None
    if not set(stmt.domain.get_var_names(isl.dim_type.param)) <= allowed:
        return None
    try:
        relation = flow.access_relation(stmt.inames, stmt.domain, (cell, stmt.expr))
    except Exception:  # noqa: BLE001 - not affine
        return None
    if _is_widened(relation, (cell, stmt.expr)):
        return None
    if not set(relation.get_var_names(isl.dim_type.param)) <= allowed:
        return None
    names = sorted(flow.free_names(rows))
    elsewhere = isl.Set(
        f"[{', '.join(names)}] -> {{ [q, v] : 0 <= q < {rows} and "
        "(q > 0 or v < 0 or v > 0) }"
    )
    relation, elsewhere = _align_both(relation, elsewhere)
    return relation.intersect_range(elsewhere).domain()


#: What a layout fact decided by induction over the run rests on, in words.
_INDUCTION_RULE = (
    "every write keeps the rows of {arrays} in order inside the buffer: "
    "{laid}, which the contract checks when the call starts, and which isl "
    "shows each of {writers} leaves true where it held before the write, so "
    "it holds throughout the run; rows so laid out are inside the buffer and "
    "apart"
)


def _beyond_the_order(
    term: Term, lengths: str, offsets: str | None, family: Mapping[str, Any]
) -> str | None:
    """Why the rows in order would not carry what rests on the layout, if so."""

    def verb(ids: Sequence[str]) -> str:
        return "writes" if len(ids) == 1 else "write"

    statements = family["statements"]
    arrays = list(family["arrays"])
    stmt_name = _names(term)
    if offsets is not None:
        movers = [stmt.id for stmt in statements if stmt.assignee.array == offsets]
        stored = [
            name
            for name in arrays
            if any(stmt.assignee.array == name for stmt in term.stmts)
        ]
        if movers and stored:
            writers = [stmt.id for stmt in term.stmts if stmt.assignee.array in stored]
            return (
                f"{stmt_name.listed(movers)} {verb(movers)} {offsets}, which can "
                f"move a row of {_listed(arrays)}, and {stmt_name.listed(writers)} "
                f"{verb(writers)} "
                f"{_listed(stored)}, whose disjoint writes and dependences tell "
                "its cells apart as [r, j]: one cell of the buffer each only "
                "while every row keeps its start, which the rows in order do not "
                "say"
            )
    reads = {
        name: {access.array for access in accesses_in(expr)}
        for name, expr in term.reflected
    }
    for stmt in statements:
        if stmt.assignee.array != lengths:
            continue
        # The loops around the write, before a guard narrowed them.
        nest = stmt.domain if stmt.loop_domain is None else stmt.loop_domain
        bounds = [
            name
            for index, name in enumerate(nest.get_var_names(isl.dim_type.param))
            if lengths in reads.get(name, ())
            and any(
                flow.bounds_dimension(nest, position, index)
                for position in range(nest.dim(isl.dim_type.set))
            )
        ]
        if bounds:
            return (
                f"{stmt_name(stmt.id)} writes {lengths} inside a loop over a row, "
                "which runs "
                f"to the length it read as {_listed(bounds)} when it started: the "
                "in-bounds facts of the row's entries are stated against that "
                "reading, which a write that shortens the row leaves behind, and "
                "which the rows in order do not keep"
            )
    return None


def _read_behind(
    term: Term,
    stmt: Any,
    array: str,
    inames: Sequence[str],
    domain: isl.Set,
    families: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Why an access is stated against a row length a write left behind, if it is."""

    reflected = dict(term.reflected)
    own = tuple(inames) == tuple(stmt.inames) and stmt.loop_domain is not None
    nest = stmt.loop_domain if own else domain
    loops = len(stmt.inames)
    for family in families.values():
        if array not in family["arrays"]:
            continue
        for index, name in enumerate(nest.get_var_names(isl.dim_type.param)):
            if name not in reflected:
                continue
            read = [
                access
                for access in accesses_in(reflected[name])
                if access.array in family["layout"]
            ]
            depths = [
                depth
                for depth in range(nest.dim(isl.dim_type.set))
                if flow.bounds_dimension(nest, depth, index)
            ]
            if not read or not depths or depths[-1] >= loops:
                continue
            around = tuple(stmt.inames[: depths[-1] + 1])
            for writer in family["statements"]:
                if tuple(writer.inames[: len(around)]) != around:
                    continue
                if not _may_write_a_read(writer, read):
                    continue
                stmt_name = _names(term)
                return (
                    f"{stmt_name(writer.id)} writes {writer.assignee.array} inside "
                    f"the loop over {around[-1]}, which read the length of the row "
                    f"as {name} when it started: from the write on, "
                    f"{stmt_name(stmt.id)} reads "
                    "the row against the length the write left, which isl cannot "
                    "read, and not against that reading"
                )
    return None


def _may_write_a_read(writer: Any, reads: Sequence[Any]) -> bool:
    """Can ``writer`` write a cell one of ``reads`` reads, at its own instance?"""
    for read in reads:
        if read.array != writer.assignee.array:
            continue
        try:
            written = flow.access_relation(
                writer.inames, writer.domain, tuple(writer.assignee.indices)
            )
            cell = flow.access_relation(
                writer.inames, writer.domain, tuple(read.indices)
            )
            written, cell = _align_both(written, cell)
            if not written.intersect(cell).is_empty():
                return True
        except Exception:  # noqa: BLE001 - what isl cannot say may be written
            return True
    return False


def _layout_by_induction(
    term: Term, counts: str, family: Mapping[str, Any], *, apart: bool = False,
) -> tuple[Empty, str, list[str]] | str:
    """The question that decides a layout by induction over the run, or why not."""
    from lanky.prelude import Refined
    from lanky.terms import (
        Comparison,
        Forall,
        LogicalAnd,
        LogicalNot,
        LogicalOr,
        Subscript,
    )

    from loopty.ir.contract import integral_sort
    from loopty.ir.term import Hypothesis
    from loopty.ir.trace import accesses_in
    from loopty.verify.hypotheses import discharge

    types = term.array_types
    arrays = list(family["arrays"])
    counts_type = types.get(counts)
    offsets = term.offsets_of(counts)
    by_counts = isinstance(counts_type, ArrType)
    if by_counts:
        if len(counts_type.axes) != 1:
            return (
                f"{counts} has {len(counts_type.axes)} axes, and the order of the "
                "rows is stated of a counts array with one"
            )
        rows = counts_type.axes[0]
    else:
        if offsets is None:
            return "nothing names the offsets of the rows"
        rows = types[arrays[0]].axes[0]
    unchecked = [
        name
        for name in ((counts if by_counts else None), offsets)
        if name is not None and name not in term.param_names
    ]
    if unchecked:
        return (
            f"{_listed(unchecked)} {'is' if len(unchecked) == 1 else 'are'} no "
            "argument, so the contract checks nothing about them on entry"
        )
    sizes = flow.size_names(term)
    written = {stmt.assignee.array for stmt in term.stmts}
    beyond = _beyond_the_order(term, counts if by_counts else offsets, offsets, family)
    if beyond is not None:
        return beyond
    taken = {
        *term.param_names,
        *sizes,
        *types,
        *(name for name, _ in term.reflected),
        *(name for stmt in term.stmts for name in stmt.inames),
    }

    def fresh(stem: str) -> str:
        name, suffix = stem, 2
        while name in taken:
            name = f"{stem}_{suffix}"
            suffix += 1
        taken.add(name)
        return name

    # A family whose offsets are its arrays' own: nothing in the term names
    # them, and nothing writes them, but the order is about them all the same.
    starts = offsets if offsets is not None else fresh(f"{arrays[0]}_off")
    buffer = Var(fresh(f"{arrays[0]}_cells"))
    q = Var(fresh("q"))
    verb = "is" if len(arrays) == 1 else "are"
    named = (
        f"{buffer.name} the cells of the buffer"
        if offsets is not None
        else f"{starts} the offsets {_listed(arrays)} {verb} stored by and "
        f"{buffer.name} the cells of its buffer"
    )

    def at(array: str, index: Any) -> Any:
        return Subscript(Var(array), index)

    def below(left: Any, right: Any) -> Any:
        return Comparison(left, "<=", right)

    def rows_of(bound: Any) -> Any:
        return FinType(bound)

    off = starts
    p = Var(fresh("other_row")) if apart else None

    def disjoint(start: Any, length: Any, other: Any) -> Any:
        return LogicalOr((
            Comparison(length, "==", 0), Comparison(at(counts, other), "==", 0),
            below(start + length, at(off, other)),
            below(at(off, other) + at(counts, other), start),
        ))

    if apart:
        assert by_counts and p is not None
        laid = f"the rows are in the buffer and each distinct pair is disjoint, {named}"
        order = LogicalAnd((
            Forall(((q, rows_of(rows)),), below(0, at(off, q))),
            Forall(((q, rows_of(rows)),), below(0, at(counts, q))),
            Forall(((q, rows_of(rows)),), below(at(off, q) + at(counts, q), buffer)),
            Forall(((q, rows_of(rows)), (p, rows_of(rows))),
                   disjoint(at(off, q), at(counts, q), p), Comparison(q, "!=", p)),
        ))
    elif by_counts:
        laid = (
            f"{off}[q] + {counts}[q] <= {off}[q + 1] for every row q but the "
            f"last, and 0 <= {off}[q], 0 <= {counts}[q] and {off}[q] + "
            f"{counts}[q] <= {buffer.name} for every row, {named}"
        )
        order = LogicalAnd(
            (
                Forall(
                    ((q, rows_of(rows - 1)),),
                    below(at(off, q) + at(counts, q), at(off, q + 1)),
                ),
                Forall(
                    ((q, rows_of(rows)),), below(at(off, q) + at(counts, q), buffer)
                ),
                Forall(((q, rows_of(rows)),), below(0, at(off, q))),
                Forall(((q, rows_of(rows)),), below(0, at(counts, q))),
            )
        )
    else:
        laid = (
            f"{off}[q] <= {off}[q + 1] for every row q, and 0 <= {off}[q] <= "
            f"{buffer.name} for every q up to the number of rows, {named}"
        )
        order = LogicalAnd(
            (
                Forall(((q, rows_of(rows)),), below(at(off, q), at(off, q + 1))),
                Forall(((q, rows_of(rows + 1)),), below(at(off, q), buffer)),
                Forall(((q, rows_of(rows + 1)),), below(0, at(off, q))),
            )
        )
    before = Hypothesis(
        claim=order,
        source=f"the rows of {_listed(arrays)} "
               f"{'apart' if apart else 'in order'} inside the buffer before the write",
    )
    sorts: list[Hypothesis] = []
    for name, typ in types.items():
        if name in written or name in (starts, counts) or any(typ.ragged):
            continue
        if name not in term.param_names:
            # A program's temporary: no contract checked its type on entry.
            continue
        if typ.domain is not None or not integral_sort(typ.dtype):
            continue
        sort = typ.dtype.base if isinstance(typ.dtype, Refined) else typ.dtype
        binders = tuple(
            (Var(fresh(f"c{k}")), FinType(axis)) for k, axis in enumerate(typ.axes)
        )
        index = tuple(var for var, _ in binders)
        cell = at(name, index[0] if len(index) == 1 else index)
        if isinstance(sort, FinType):
            body = LogicalAnd((below(0, cell), Comparison(cell, "<", sort.bound)))
        else:
            if getattr(sort, "name", None) != "Nat":
                continue
            body = below(0, cell)
        sorts.append(
            Hypothesis(
                claim=Forall(binders, body) if binders else body,
                source=f"the type of {name}, which the contract checks when the "
                "call starts and nothing writes",
            )
        )
    integral = {
        name
        for name, typ in types.items()
        if integral_sort(getattr(typ, "dtype", None))
    } | {starts}
    scalars = {
        name
        for name, sort in term.params
        if not isinstance(sort, ArrType) and integral_sort(sort)
    }
    known = {*sizes, *scalars, buffer.name}
    if apart:
        known.add(p.name)

    def unless(*conditions: Any) -> Any:
        return lambda claim: LogicalOr((*conditions, claim))

    questions: list[tuple[int, Any, Any]] = []
    #: Each statement's question as discharge stated it, for Lean.
    stated: list[tuple[str, Any]] = []
    writers: list[str] = []
    stmt_name = _names(term)
    for index, stmt in enumerate(term.stmts):
        if not any(stmt is writer for writer in family["statements"]):
            continue
        writers.append(stmt.id)
        cell_text = _access_text(stmt.assignee.array, stmt.assignee.indices)
        if len(stmt.assignee.indices) != 1:
            return (
                f"{stmt_name(stmt.id)} writes {cell_text}, which has more than "
                "one index"
            )
        (c,) = stmt.assignee.indices
        v = stmt.expr
        inside = unless(Comparison(c, "<", 0), Comparison(c, ">=", rows))
        if apart:
            start = v if stmt.assignee.array == starts else at(off, c)
            length = v if stmt.assignee.array == counts else at(counts, c)
            parts = [
                inside(below(0, start)), inside(below(0, length)),
                inside(below(start + length, buffer)),
            ]
            # With a short fixed row domain, use the actual row coordinates.
            # At a symbolic index, isl treats off[p] and off[1] as separate
            # parameters even in a branch where p = 1.
            others = range(rows) if isinstance(rows, int) and 0 <= rows <= 16 else (p,)
            for other in others:
                parts.append(inside(unless(
                    Comparison(other, "<", 0), Comparison(other, ">=", rows),
                    Comparison(other, "==", c),
                )(disjoint(start, length, other))))
        elif stmt.assignee.array == starts and by_counts:
            parts = [
                inside(below(0, v)),
                inside(below(v + at(counts, c), buffer)),
                unless(Comparison(c, "<", 0), Comparison(c + 1, ">=", rows))(
                    below(v + at(counts, c), at(off, c + 1))
                ),
                unless(Comparison(c, "<", 1), Comparison(c, ">=", rows))(
                    below(at(off, c - 1) + at(counts, c - 1), v)
                ),
            ]
        elif stmt.assignee.array == starts:
            up_to = unless(Comparison(c, "<", 0), Comparison(c, ">", rows))
            parts = [
                up_to(below(0, v)),
                up_to(below(v, buffer)),
                inside(below(v, at(off, c + 1))),
                unless(Comparison(c, "<", 1), Comparison(c, ">", rows))(
                    below(at(off, c - 1), v)
                ),
            ]
        else:
            parts = [
                inside(below(0, v)),
                inside(below(at(off, c) + v, buffer)),
                unless(Comparison(c, "<", 0), Comparison(c + 1, ">=", rows))(
                    below(at(off, c) + v, at(off, c + 1))
                ),
            ]
        claim: Any = LogicalAnd(tuple(parts))
        if stmt.guard is not None:
            # The guard is about this instance, so it is the claim's
            # antecedent, read toward the safe side where isl cannot state it.
            claim = LogicalOr((LogicalNot(stmt.guard), claim))
        params = set(stmt.domain.get_var_names(isl.dim_type.param))
        # A bound read from an array the term writes is the value its loop
        # read, which need not be the cell's value at the write.
        reflected = {
            name: expr
            for name, expr in term.reflected
            if name in params
            and not ({access.array for access in accesses_in(expr)} & written)
        }
        outcome = discharge(
            stmt.domain,
            claim,
            [before, *sorts],
            integral=integral,
            known=known | params,
            nonneg={*sizes, buffer.name},
            reflected=reflected,
            description=(
                f"instances of {stmt_name(stmt.id)} whose write of {cell_text} "
                f"breaks the {'disjointness' if apart else 'order'} "
                f"of the rows of {_listed(arrays)} where it held"
            ),
        )
        if not outcome.decided:
            reason = outcome.reason
            if outcome.unstated:
                shown = list(outcome.unstated[:3])
                reason += "; isl cannot state " + "; ".join(shown)
            return (
                f"by induction over the run, {stmt_name(stmt.id)} writes "
                f"{cell_text} = "
                f"{render(v)}, and the rows in order before it leave room for a "
                f"write out of order: {reason}"
            )
        questions.append((index, stmt, outcome.question.obj))
        stated.append((stmt.id, outcome.question))
    if len(questions) == 1 and questions[0][1].inames:
        ((_index, stmt, found),) = questions
        labels: tuple[str, ...] = tuple(stmt.inames)
    else:
        labels = instance_labels(term)
        depth = flow.instance_space_depth(term)
        found = None
        for index, stmt, piece in questions:
            pad = flow.pad_map(len(stmt.inames), index, depth)
            piece = piece.apply(pad.align_params(piece.get_space()))
            if found is None:
                found = piece
            else:
                found, piece = _align_both(found, piece)
                found = found.union(piece)
    from loopty.verify.obligations import Stated, merged_obligation

    question = Empty(
        flow.assume_sizes(found, {*sizes, buffer.name}),
        description=(
            f"instances of {stmt_name.listed(writers)} whose write breaks the "
            f"{'disjointness' if apart else 'order'} of the "
            f"rows of {_listed(arrays)} where it held"
        ),
        labels=labels,
        # Lean's statement: each write keeps the order where it held, as isl
        # decided it under that order, the induction step (#186)
        lean=Stated(partial(merged_obligation, tuple(stated))),
    )
    rule = _INDUCTION_RULE.format(
        arrays=_listed(arrays), laid=laid, writers=stmt_name.listed(writers)
    )
    if apart:
        rule = (
            f"each of {stmt_name.listed(writers)} preserves pairwise disjoint row "
            f"intervals and their buffer bounds for {_listed(arrays)}; the contract "
            "establishes the initial layout"
        )
    return question, rule, writers
