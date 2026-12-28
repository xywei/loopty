"""Write disjointness, kernel definedness, ordering, and reduction facts."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from functools import partial
from typing import Any

import islpy as isl
from lanky.ledger import Fact, Status, fact_id
from lanky.terms import render

from loopty.ir import flow
from loopty.ir.source import Named
from loopty.ir.term import Term, commutes
from loopty.ir.trace import reductions_in
from loopty.verify.decided import CAUSE, Cause, why_not
from loopty.verify.obligations import (
    Stated,
    disjoint_writes_obligation,
    ordering_obligation,
)
from loopty.verify.oracle import Empty, Monotone

from .common import (
    _access_text,
    _align_both,
    _is_widened,
    _names,
    _unnarrowed,
    instance_labels,
)
from .layouts import layout_fact_ids


def write_disjointness_facts(
    term: Term,
    owner: str,
    *,
    module: str | None = None,
    line: int | None = None,
    private: Collection[str] = (),
) -> list[Fact]:
    """One fact per writing statement: distinct instances write distinct cells.

    ``private`` names arrays nothing outside one run of the kernel sees. A
    statement that writes a cell of one again does not owe distinct cells. It
    gets an ``overwrites`` fact instead (:func:`_overwrites_fact`).
    """
    labels = instance_labels(term)
    sizes = flow.size_names(term)
    layouts = layout_fact_ids(
        term, owner, module=module, line=line, need="layout-one-for-one"
    )
    by_statement = {stmt.id: stmt for stmt in term.stmts}
    sums = accumulating(term)
    stmt_name = _names(term)
    facts: list[Fact] = []
    for footprint in flow.footprints(term):
        if not footprint.touches_memory or footprint.array == term.result:
            continue
        stmt = by_statement[footprint.stmt]
        if footprint.kind == "acc" and stmt.id in sums:
            continue
        identifier = fact_id(
            "disjoint-writes",
            owner,
            module=module,
            line=line,
            detail=f"{stmt.id}:{footprint.array}",
        )
        statement = (
            f"distinct instances of {stmt_name(stmt.id)} write distinct cells of "
            f"{footprint.array}"
        )
        relation = footprint.equality_coordinates
        if _is_widened(relation, stmt.assignee.indices):
            subscript = _access_text(footprint.array, stmt.assignee.indices)
            facts.append(
                Fact(
                    id=identifier,
                    kind="disjoint-writes",
                    statement=statement,
                    term=None,
                    status=Status.ASSUMED,
                    provenance={
                        "statement": stmt.id,
                        "array": footprint.array,
                        "kind": footprint.kind,
                        "native": True,
                        CAUSE: Cause.NOT_AFFINE.value,
                        "reason": (
                            f"the cell {subscript} is read from an array, which "
                            "isl cannot follow, so the kernel's native runs "
                            "decide it"
                        ),
                        **_unnarrowed(stmt),
                    },
                    where=stmt.where,
                    owner=owner,
                    rests_on=layouts.get(footprint.array, ()),
                )
            )
            continue
        identity = isl.Map.identity(relation.get_space().domain().map_from_set())
        collisions = flow.assume_sizes(
            relation.apply_range(relation.reverse()).subtract(
                identity.align_params(relation.get_space())
            ),
            sizes,
        )
        if not collisions.is_empty() and flow.fiber_parameters(term, stmt.domain):
            facts.append(Fact(
                id=identifier, kind="disjoint-writes", statement=statement,
                term=None, status=Status.ASSUMED, where=stmt.where, owner=owner,
                provenance={
                    "statement": stmt.id, "array": footprint.array,
                    "kind": footprint.kind, "native": True,
                    "reason": "different instances can select different rows; "
                              "native writes check whether their cells coincide",
                },
                rests_on=layouts.get(footprint.array, ()),
            ))
            continue
        if footprint.input_cells is not None and collisions.is_empty():
            facts.append(Fact(
                id=identifier, kind="disjoint-writes", statement=statement,
                term=Empty(collisions, description=statement, labels=labels),
                status=Status.DECIDED, decided_by="type",
                provenance={
                    "statement": stmt.id, "array": footprint.array,
                    "kind": footprint.kind,
                    "distinct_indices": tuple(
                        name for name in footprint.index_arrays if name
                    ),
                },
                where=stmt.where, owner=owner,
                rests_on=layouts.get(footprint.array, ()),
            ))
            continue
        if footprint.array in private and not collisions.is_empty():
            facts.append(
                _overwrites_fact(
                    term, stmt, footprint, collisions, owner,
                    module=module, line=line,
                )
            )
            continue
        facts.append(
            Fact(
                id=identifier,
                kind="disjoint-writes",
                statement=statement,
                term=Empty(
                    collisions,
                    description=(
                        f"pairs of instances of {stmt_name(stmt.id)} writing the "
                        "same cell"
                    ),
                    labels=labels,
                    lean=Stated(
                        partial(
                            disjoint_writes_obligation,
                            term,
                            stmt,
                            footprint.array,
                            tuple(stmt.assignee.indices),
                        )
                    ),
                ),
                status=Status.ASSUMED,
                provenance={
                    "statement": stmt.id,
                    "array": footprint.array,
                    "kind": footprint.kind,
                    **_unnarrowed(stmt),
                },
                where=stmt.where,
                owner=owner,
                rests_on=layouts.get(footprint.array, ()),
            )
        )
    return facts


def _overwrites_fact(
    term: Term,
    stmt: Any,
    footprint: Any,
    collisions: isl.Map,
    owner: str,
    **key: Any,
) -> Fact:
    """A statement writes cells of the kernel's own array more than once, in order.

    That is how a kernel keeps a running value or reuses a buffer, and it is
    safe while the writes to one cell run one after another: every read then
    sees the last write before it, which the ``definedness`` fact shows to
    exist. ``isl`` is asked for a pair of writes to one cell that the source
    order leaves unordered. A cast that changes the order is checked against
    the dependences of these writes, and one that runs them side by side
    against the writes that share a cell.
    """
    order = flow.program_order(term)
    ordered = order.union(order.reverse())
    collisions, ordered = _align_both(collisions, ordered)
    name = _names(term)(stmt.id)
    return Fact(
        id=fact_id(
            "overwrites", owner, detail=f"{stmt.id}:{footprint.array}", **key
        ),
        kind="overwrites",
        statement=(
            f"{name} writes some cells of {footprint.array} more than once, and "
            "the writes to one cell run one after another in the source order"
        ),
        term=Empty(
            collisions.subtract(ordered),
            description=(
                f"pairs of instances of {name} writing the same cell in no order"
            ),
            labels=instance_labels(term),
        ),
        status=Status.ASSUMED,
        provenance={
            "statement": stmt.id,
            "array": footprint.array,
            "kind": footprint.kind,
            **_unnarrowed(stmt),
        },
        where=stmt.where,
        owner=owner,
    )


def _own_arrays(term: Term) -> frozenset[str]:
    """The arrays a kernel makes for itself, or none where it has others too.

    They are those its body declares, ``s: Arr[...]``, and its ``scratch(...)``
    ones, except where a work group shares them (``memory="local"``).
    """
    own = _declared_inside(term)
    if term.scopes or set(dict(term.temporaries)) - own:
        return frozenset()
    return own


def _declared_inside(term: Term) -> frozenset[str]:
    """The arrays a kernel's body declares, except one that a work group shares."""
    return frozenset({
        *term.scratch,
        *(made.name for made in term.scoped_temporaries if made.memory != "local"),
    })


def _private_arrays(term: Term) -> frozenset[str]:
    """The kernel's own arrays that only one run of it sees.

    Empty where that cannot be told: a kernel that calls another may pass its
    array on, and storage chosen by a program can outlive a run. An array that a
    step stores besides them, such as a running sum, takes nothing from them.
    """
    if (
        term.calls or term.callsites or term.fibers or term.temporary_storage
        or term.scopes
    ):
        return frozenset()
    return _declared_inside(term)


def accumulating(term: Term) -> dict[str, tuple[str, ...]]:
    """The updates whose instances may add to one cell, and the loops they sum over."""
    sizes = flow.size_names(term)
    by_statement = {stmt.id: stmt for stmt in term.stmts}
    out: dict[str, tuple[str, ...]] = {}
    for footprint in flow.footprints(term):
        stmt = by_statement[footprint.stmt]
        if footprint.kind != "acc" or (
            stmt.exactness is None and stmt.kind != "accumulate"
        ):
            continue
        indices = tuple(stmt.assignee.indices)
        relation = footprint.equality_coordinates
        if _is_widened(relation, indices):
            out[stmt.id] = tuple(stmt.inames)
            continue
        identity = isl.Map.identity(relation.get_space().domain().map_from_set())
        collisions = flow.assume_sizes(
            relation.apply_range(relation.reverse()).subtract(
                identity.align_params(relation.get_space())
            ),
            sizes,
        )
        if collisions.is_empty():
            continue
        named = flow._names_in(indices)
        over = tuple(name for name in stmt.inames if name not in named)
        out[stmt.id] = over or tuple(stmt.inames)
    return out


def kernel_definedness_facts(
    term: Term,
    owner: str,
    *,
    module: str | None = None,
    line: int | None = None,
    owed: frozenset[str] | None = None,
) -> list[Fact]:
    """One fact per array a kernel reads only where it wrote it before.

    ``owed`` names the arrays the term makes, where they are more than a kernel's own.
    """
    if owed is None:
        owed = _own_arrays(term)
        if term.scopes or (term.temporaries and not owed):
            return []
    if term.temporaries:
        term = dataclasses.replace(
            term, params=(*term.params, *term.temporaries), temporaries=()
        )
    from loopty.verify.obligations import (
        defined_obligation,
        stated_writers,
        surely_written,
        written_before,
    )

    facts: list[Fact] = []

    def undecided(
        array: str, places: Sequence[tuple], why: Mapping[str, str]
    ) -> Fact:
        """The fact of an array of the kernel's own that no question states."""
        readers = list(dict.fromkeys(stmt.id for stmt, *_ in places))
        storing = [s.id for s in term.stmts if s.assignee.array == array]
        return Fact(
            id=fact_id("definedness", owner, module=module, line=line, detail=array),
            kind="definedness",
            statement=_defined_text(_names(term), array, readers, storing),
            term=None,
            status=Status.ASSUMED,
            provenance={
                "array": array, "readers": readers, "writers": storing, **why,
            },
            where=places[0][0].where,
            owner=owner,
        )

    arrays = list(dict.fromkeys(stmt.assignee.array for stmt in term.stmts))
    for array in arrays:
        # a write under a guard isl cannot state may not have stored the cell
        # its domain says, so it witnesses nothing (stated_writers)
        writers = stated_writers(
            term, [stmt for stmt in term.stmts if stmt.assignee.array == array]
        )
        if not writers and array not in owed:
            continue
        places = [
            (stmt, tuple(indices), inames, domain)
            for stmt in term.stmts
            for name, indices, _kind, inames, domain in flow.reading_accesses(
                stmt, term
            )
            if name == array
        ]
        if not places:
            continue
        why = {
            CAUSE: Cause.NOT_AFFINE.value,
            "reason": (
                f"a write of {array} is under a guard isl cannot state"
                if not writers
                else f"a subscript of {array} is not quasi-affine, so isl cannot "
                "follow which cells are written"
            ),
        }
        try:
            found = written_before(
                term, array, writers, places, owed=array in owed
            )
            if array in owed and _leaves_a_read(term, array, writers, found):
                # What the writes left out store is not in the question, which
                # so refutes nothing.
                found = None
            unshown = (
                surely_written(
                    term,
                    array,
                    [stmt for stmt in term.stmts if stmt.assignee.array == array],
                    places,
                )
                if found is None and array in owed
                else None
            )
            shown = unshown is not None and unshown.is_empty()
        except Exception as exc:  # noqa: BLE001 - undecided, and said why
            found, shown, why = None, False, why_not(exc)
        if found is None:
            # An argument holds what the caller passed, so its reads owe nothing.
            if array in owed:
                fact = undecided(array, places, why)
                if shown:
                    provenance = {
                        "array": array,
                        "readers": fact.provenance["readers"],
                        "writers": fact.provenance["writers"],
                    }
                    fact = dataclasses.replace(
                        fact,
                        term=Empty(
                            unshown,
                            description=(
                                f"reads of {array} that no earlier write of it is "
                                "shown to precede"
                            ),
                        ),
                        provenance=provenance,
                    )
                facts.append(fact)
            continue
        question, relations = found
        readers = list(dict.fromkeys(stmt.id for stmt, *_ in places))
        statement = _defined_text(
            _names(term), array, readers, [writer.id for writer in writers]
        )
        facts.append(
            Fact(
                id=fact_id(
                    "definedness", owner, module=module, line=line, detail=array
                ),
                kind="definedness",
                statement=statement,
                term=Empty(
                    question,
                    description=(
                        f"reads of {array} that no earlier write of it precedes"
                    ),
                    explain=partial(
                        _unwritten_read, _names(term), array, tuple(places), question
                    ),
                    lean=Stated(
                        partial(
                            defined_obligation,
                            term,
                            array,
                            tuple(writers),
                            tuple(places),
                            tuple(tuple(per) for per in relations),
                        )
                    ),
                ),
                status=Status.ASSUMED,
                provenance={
                    "array": array,
                    "readers": readers,
                    "writers": [writer.id for writer in writers],
                },
                where=places[0][0].where,
                owner=owner,
            )
        )
    return facts


def _leaves_a_read(
    term: Term, array: str, writers: Sequence[Any], found: Any
) -> bool:
    """Whether a question that leaves out a write of ``array`` has a point."""
    if found is None or len(writers) == sum(
        stmt.assignee.array == array for stmt in term.stmts
    ):
        return False
    return not found[0].is_empty()


def _unwritten_read(
    named: Named, array: str, places: Sequence[tuple], question: Any, verdict: Any
) -> str:
    """
    ``t[0] is read by y[i] = t[i] + x[i] (f.py:3) at i=0 before any statement writes it
    (at n=1)``: the cell, the read and its instance, in words.
    """
    import islpy as isl
    from lanky.terms import evaluate

    from loopty.verify.oracle import _at_text

    witness = getattr(verdict, "witness", None)
    if not isinstance(witness, tuple) or not isinstance(question, isl.UnionSet):
        return ""
    sets = question.get_set_list()
    found = next(
        (
            piece
            for piece in (sets.get_at(k) for k in range(sets.n_set()))
            if not piece.is_empty()
        ),
        None,
    )
    name = found.get_tuple_name() if found is not None else None
    if not name or not name.startswith("read") or not name[4:].isdigit():
        return ""
    stmt, indices, inames, _ = places[int(name[4:])]
    if len(inames) != len(witness):
        return ""
    values = dict(zip(inames, witness, strict=True))
    values.update(getattr(verdict, "parameters", None) or {})
    try:
        cell = ", ".join(str(int(evaluate(index, values))) for index in indices)
    except Exception:  # noqa: BLE001 - words, never a failure
        return ""
    spelled = dict(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))
    at = ", ".join(
        f"{spelled.get(loop, loop)}={value}"
        for loop, value in zip(inames, witness, strict=True)
    )
    sizes = _at_text(getattr(verdict, "parameters", None)).removeprefix(" at ")
    sizes = f" (at {sizes.strip('[]')})" if sizes else ""
    return (
        f"{array}[{cell}] is read by {named(stmt.id)} at {at} before any statement "
        f"writes it{sizes}"
    )


def _defined_text(
    named: Named, array: str, readers: Sequence[str], writers: Sequence[str]
) -> str:
    """``every cell of off that b reads was written before the read, by a or itself``.
    """
    verb = "reads" if len(readers) == 1 else "read"
    alone = readers[0] if len(readers) == 1 else None
    by = list(dict.fromkeys(named(writer) for writer in writers if writer != alone))
    if alone in writers:
        by.append("itself")
    if len(by) > 2:
        by = [", ".join(by[:-1]), by[-1]]
    return (
        f"every cell of {array} that {named.listed(readers)} {verb} was written "
        f"before the read, by {' or '.join(by)}"
    )


def ordering_facts(
    term: Term,
    owner: str,
    where: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[Fact]:
    """One fact: the order the body was written in respects its own dependences."""
    if not term.stmts:
        return []
    identifier = fact_id("ordering", owner, module=module, line=line)
    try:
        sizes = flow.size_names(term)
        schedule = flow.assume_sizes(flow.schedule_of(term), sizes)
        deps = flow.assume_sizes(flow.dependences(term), sizes)
    except Exception as exc:  # noqa: BLE001 - a term we cannot analyse is ASSUMED
        return [
            Fact(
                id=identifier,
                kind="ordering",
                statement="the source order runs every dependence forward in time",
                term=None,
                status=Status.ASSUMED,
                provenance=why_not(exc),
                where=where,
                owner=owner,
            )
        ]
    # A statement whose guard is only partly stated contributes dependences
    # from instances that write nothing; see _unnarrowed.
    provenance: dict[str, Any] = {"dependences": str(deps)}
    stmt_name = _names(term)
    wide = {
        stmt_name(stmt.id): _unnarrowed(stmt)["unnarrowed"]
        for stmt in term.stmts
        if stmt.unnarrowed
    }
    if wide:
        provenance["unnarrowed"] = wide
    return [
        Fact(
            id=identifier,
            kind="ordering",
            statement="the source order runs every dependence forward in time",
            term=Monotone(
                schedule,
                deps,
                description="the source schedule is monotone on the dependences",
                labels=instance_labels(term),
                lean=Stated(partial(ordering_obligation, term)),
            ),
            status=Status.ASSUMED,
            provenance=provenance,
            where=where,
            owner=owner,
        )
    ]


def reduction_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """One fact per reduction: the exactness class its accumulation is allowed."""
    facts: list[Fact] = []
    sums = accumulating(term)
    for stmt in term.stmts:
        start = len(facts)
        if stmt.id in sums:
            target = _access_text(stmt.assignee.array, stmt.assignee.indices)
            loops = sums[stmt.id]
            over = f" over {', '.join(loops)}" if loops else ""
            facts.append(
                Fact(
                    id=fact_id(
                        "exactness",
                        owner,
                        module=module,
                        line=line,
                        detail=f"{stmt.id}:update",
                    ),
                    kind="exactness",
                    statement=(
                        f"the accumulation into {target}{over} is {stmt.exactness}"
                    ),
                    term=None,
                    status=Status.DECIDED,
                    decided_by="type",
                    provenance={
                        "exactness": stmt.exactness,
                        "op": "update",
                        "inames": list(loops),
                        "commutes": commutes(stmt, term),
                    },
                    where=stmt.where,
                    owner=owner,
                )
            )
        for position, reduction in enumerate(reductions_in(stmt.expr)):
            written = stmt.assignee
            indices = ", ".join(render(i) for i in written.indices)
            target = f"{written.array}[{indices}]"
            if written.array == term.result:
                target = f"the value {term.name} returns"
            what = (
                "the accumulation into"
                if reduction.op == "sum"
                else f"the {_EXTREME_WORDS[reduction.op]} stored in"
            )
            facts.append(
                Fact(
                    id=fact_id(
                        "exactness",
                        owner,
                        module=module,
                        line=line,
                        detail=f"{stmt.id}:{position}",
                    ),
                    kind="exactness",
                    statement=(
                        f"{what} {target} over "
                        f"{', '.join(reduction.inames)} is {reduction.exactness}"
                    ),
                    term=None,
                    status=Status.DECIDED,
                    decided_by="type",
                    provenance={
                        "exactness": reduction.exactness,
                        "op": reduction.op,
                        "inames": list(reduction.inames),
                    },
                    where=stmt.where,
                    owner=owner,
                )
            )
            if reduction.op in _EXTREME_WORDS:
                facts.append(
                    nonempty_fact(
                        stmt, reduction, position, target, owner,
                        sizes=term.sizes, module=module, line=line,
                    )
                )
        facts[start:] = _once_over_unrolled(stmt, facts[start:])
    return facts


#: The word a row uses for a reduction that is not a sum, by its operation.
_EXTREME_WORDS = {
    "max": "maximum",
    "min": "minimum",
    "argmin": "argmin",
    "argmax": "argmax",
}


def nonempty_fact(
    stmt: Any,
    reduction: Any,
    position: int,
    target: str,
    owner: str,
    *,
    sizes: Collection[str] = (),
    module: str | None = None,
    line: int | None = None,
) -> Fact:
    """``the maximum stored in m[i] over j has a term at every instance``, by isl."""
    word = _EXTREME_WORDS[reduction.op]
    over = ", ".join(reduction.inames)
    statement = (
        f"the {word} stored in {target} over {over} has a term at every "
        "instance, so it has a value"
    )
    identifier = fact_id(
        "nonempty", owner, module=module, line=line, detail=f"{stmt.id}:{position}"
    )
    # A rewrite that makes a maximum of a sum has no instances to record. The
    # statement's own then stand in: the reduction runs at no others, so a term
    # at each of them proves the fact, and an instance without one refutes
    # nothing, since the reduction may not run there.
    recorded = reduction.outer is not None
    outer = reduction.outer if recorded else stmt.domain
    count = outer.dim(isl.dim_type.set)
    reached = reduction.domain.project_out(
        isl.dim_type.set, count, reduction.domain.dim(isl.dim_type.set) - count
    )
    reached = reached.align_params(outer.get_space())
    instances = outer.align_params(reached.get_space())
    empty = instances.subtract(reached)
    for k in range(empty.dim(isl.dim_type.param)):
        name = empty.get_dim_name(isl.dim_type.param, k)
        if name in sizes:
            empty = empty.lower_bound_val(isl.dim_type.param, k, 0)
    provenance = {
        "op": reduction.op,
        "instances": str(outer),
        "domain": str(reduction.domain),
    }
    if empty.is_empty():
        return Fact(
            id=identifier,
            kind="nonempty",
            statement=statement,
            term=None,
            status=Status.DECIDED,
            decided_by="isl",
            provenance=provenance,
            where=stmt.where,
            owner=owner,
        )
    point = empty.sample_point()
    if not recorded:
        return Fact(
            id=identifier,
            kind="nonempty",
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            decided_by=None,
            provenance={
                **provenance,
                "reason": (
                    f"the domain of the {word} is empty at {point}, and the term "
                    "does not record whether the reduction runs there"
                ),
            },
            where=stmt.where,
            owner=owner,
        )
    return Fact(
        id=identifier,
        kind="nonempty",
        statement=statement,
        term=None,
        status=Status.REFUTED,
        decided_by="isl",
        provenance={
            **provenance,
            "reason": f"the domain of the {word} is empty at {point}",
        },
        where=stmt.where,
        owner=owner,
    )


def _once_over_unrolled(stmt: Any, facts: list[Fact]) -> list[Fact]:
    """A statement's exactness facts, those of an unrolled sum's terms as one."""
    if not stmt.unrolled:
        return facts
    alike: dict[str, list[int]] = {}
    for k, fact in enumerate(facts):
        alike.setdefault(fact.statement, []).append(k)
    out = list(facts)
    gone: set[int] = set()
    for positions in alike.values():
        unrolled = [
            (binder, count)
            for binder, count in stmt.unrolled
            if count == len(positions) and count >= 2
        ]
        if len(unrolled) != 1:
            continue
        binder, count = unrolled[0]
        first = facts[positions[0]]
        out[positions[0]] = dataclasses.replace(
            first,
            statement=f"{first.statement} for every {binder} in Fin({count})",
            provenance={**first.provenance, "unrolled": [binder, count]},
        )
        gone.update(positions[1:])
    return [fact for k, fact in enumerate(out) if k not in gone]
