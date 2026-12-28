"""Element-sort checking and published store fact builders."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

from lanky.ledger import Fact, Status
from lanky.prelude import FinType, Nat
from lanky.terms import render

from loopty.ir import flow
from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.term import ArrType, Term
from loopty.verify.obligations import Stated, element_sort_obligation
from loopty.verify.oracle import Empty, settle

from .common import (
    _access_text,
    _align_both,
    _by_type_rests_on,
    _element_sort_id,
    _element_sort_ids,
    _fin_sort,
    _index_type,
    _is_widened,
    _justified_by_type,
    _names,
    _unasked,
    _unnarrowed,
)
from .layouts import layout_fact_ids


def element_sort_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None,
    naturals: bool = False,
) -> list[Fact]:
    """One fact per finite-index store, also natural-number stores when requested."""
    types = dict(term.params)
    types.update(term.temporaries)
    sizes = flow.size_names(term)
    reflections = term.reflections
    sorts = _element_sort_ids(term, owner, module=module, line=line, naturals=naturals)
    layouts = layout_fact_ids(term, owner, module=module, line=line)
    stmt_name = _names(term)
    facts: list[Fact] = []
    for stmt in term.stmts:
        written = stmt.assignee
        typ = types.get(written.array)
        sort = _fin_sort(typ)
        if sort is None:
            if not naturals or getattr(typ, "dtype", None) is not Nat:
                continue
            sort = Nat
        cell = _access_text(written.array, written.indices)
        value = stmt.expr
        shown = render(value)
        identifier = _element_sort_id(stmt, owner, module=module, line=line)
        if written.array == term.result:
            statement = f"the value {term.name} returns, {shown}, is a point of {sort}"
        elif not stmt.text:
            statement = (
                f"the value {stmt.id} writes into {cell}, {shown}, is a point of "
                f"{sort}"
            )
        elif "..." in stmt.text:
            # the text keeps what it writes into, and the value where it is whole
            statement = (
                f"the value {stmt_name(stmt.id)} writes, {shown}, is a point of "
                f"{sort}"
            )
        else:
            statement = f"the value {stmt_name(stmt.id)} writes is a point of {sort}"
        common = {
            "statement": stmt.id,
            "array": written.array,
            "value": shown,
            "sort": str(sort),
        }
        # Nat cells use signed 64-bit native storage. A proof in unbounded
        # integers must also keep a computed result representable there.
        bound = 1 << 63 if sort is Nat else sort.bound
        virtual = ArrType(axes=(bound,), dtype=sort, ragged=(False,))
        reason = _justified_by_type((value,), virtual, types)
        if sort is Nat:
            value_sort = _index_type(value, types)
            if isinstance(value, VAR_TYPES):
                value_sort = types.get(value.name)
            if value_sort is Nat or isinstance(value_sort, FinType):
                reason = f"{shown} : {value_sort}"
        if reason is not None:
            facts.append(
                Fact(
                    id=identifier,
                    kind="element-sort",
                    statement=f"{statement} by type ({reason})",
                    term=None,
                    status=Status.DECIDED,
                    decided_by="type",
                    provenance={**common, "rule": "index type", "reason": reason},
                    where=stmt.where,
                    owner=owner,
                    rests_on=_by_type_rests_on([(value,)], types, sorts, layouts),
                )
            )
            continue
        try:
            relation = flow.access_relation(stmt.inames, stmt.domain, (value,))
            if _is_widened(relation, (value,)):
                raise flow.NonAffine("widened")
            described = flow.cell_set(virtual, (value,), reflections=reflections)
            relation, points = _align_both(relation, described)
            outside = relation.intersect_range(points.complement()).domain()
            outside = flow.assume_sizes(outside, sizes)
        except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
            why = _unasked(
                exc,
                "the value is not quasi-affine and its type does not say it is "
                f"a point of {sort}, so isl is not asked",
            )
            facts.append(
                Fact(
                    id=identifier,
                    kind="element-sort",
                    statement=statement,
                    term=None,
                    status=Status.ASSUMED,
                    provenance={**common, **why},
                    where=stmt.where,
                    owner=owner,
                )
            )
            continue
        facts.append(
            Fact(
                id=identifier,
                kind="element-sort",
                statement=statement,
                term=Empty(
                    outside,
                    description=(
                        f"instances of {stmt_name(stmt.id)} writing a value "
                        f"outside {sort} into {written.array}"
                    ),
                    labels=tuple(stmt.inames),
                    lean=Stated(
                        partial(element_sort_obligation, term, stmt, described, sort)
                    ),
                ),
                status=Status.ASSUMED,
                provenance={**common, **_unnarrowed(stmt)},
                where=stmt.where,
                owner=owner,
            )
        )
    return facts


def _settled_stores(source: Term, facts: Sequence[Fact]) -> dict[str, Fact]:
    """Writes proved for their actual arithmetic and all their dependencies."""
    from loopty.ir.promotion import Promotion, _weak_integers

    promotion = Promotion(source)
    justified: dict[str, Fact] = {}
    remaining = []
    for fact in facts:
        value = source.stmt(fact.provenance["statement"]).expr
        # isl's integer question describes exact arithmetic. Arithmetic on a
        # NumPy scalar can wrap even when its operands fit. A direct cell or
        # scalar copy introduces no such arithmetic.
        if not isinstance(value, (VAR_TYPES, SUBSCRIPT_TYPES)) and (
            not _weak_integers(promotion.types(value)[0])
        ):
            continue
        fact = settle(fact)
        if fact.status in (Status.DECIDED, Status.PROVED):
            remaining.append(fact)
    # An index copy can depend on other writes. An assumed dependency, an
    # unverified layout, or a cycle is insufficient to drop a checked point.
    while remaining:
        ready = [fact for fact in remaining if justified.keys() >= set(fact.rests_on)]
        if not ready:
            break
        justified.update((fact.id, fact) for fact in ready)
        remaining = [fact for fact in remaining if fact.id not in justified]
    return justified


def established_element_writes(kernel: Any, array: str) -> tuple[Fact, ...]:
    """All stores on which this array's preservation relies, including copies."""
    source = kernel.term
    facts = element_sort_facts(
        source, kernel.qualname, module=kernel.module, line=kernel.line,
        naturals=True,
    )
    writes = [fact for fact in facts if fact.provenance["array"] == array]
    if not writes:
        return ()
    settled = _settled_stores(source, facts)
    if any(fact.id not in settled for fact in writes):
        return ()
    needed = {fact.id for fact in writes}
    # _settled_stores inserted dependencies before the facts using them.
    for fact in reversed(settled.values()):
        if fact.id in needed:
            needed.update(fact.rests_on)
    return tuple(fact for fact in settled.values() if fact.id in needed)


def _published_stores(term: Term, owner: str, **key: Any) -> list[Fact]:
    """Finite sort obligations and proved preservation of native Nat arrays."""
    facts = element_sort_facts(term, owner, naturals=True, **key)
    natural = [fact for fact in facts if fact.provenance["sort"] == str(Nat)]
    if not natural:
        return facts
    settled = _settled_stores(term, facts)
    # A natural-number invariant covers the whole array. A source with an
    # unestablished store (including a wrapping scan) cannot supply it.
    incomplete = {f.provenance["array"] for f in natural if f.id not in settled}
    return [
        settled.get(fact.id, fact) if fact.provenance["sort"] == str(Nat) else fact
        for fact in facts if fact.provenance["array"] not in incomplete
    ]
