"""Kernel call typing facts: arguments, gathers, and distinctness."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

import islpy as isl
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import FinType
from lanky.terms import init_args, render, structurally_equal

from loopty.ir import flow
from loopty.ir.expr import EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.term import Argument, ArrType, Term
from loopty.verify.obligations import (
    Stated,
    argument_obligation,
    distinct_arguments_obligation,
    in_bounds_obligation,
)
from loopty.verify.oracle import Empty, Subset

from .common import (
    _access_text,
    _align_both,
    _by_type_rests_on,
    _element_sort_ids,
    _is_widened,
    _justified_by_type,
    _listed,
    _unasked,
)
from .contracts import RestatedPostcondition, postcondition_statement
from .layouts import layout_fact_ids


def call_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """What each call of another kernel in the body owes, at every point it is made."""
    facts: list[Fact] = []
    for call in term.calls:
        facts.extend(_call_facts(term, call, owner, module=module, line=line))
    return facts


def _call_facts(
    term: Term, call: Any, owner: str, *, module: str | None, line: int | None
) -> list[Fact]:
    """The facts of one call; see :func:`call_facts`."""
    from loopty.ir.table import table_type

    types = dict(term.params)
    types.update(term.temporaries)
    types.update((name, table_type(values)) for name, values in term.tables)
    sorts = _element_sort_ids(term, owner, module=module, line=line)
    layouts = layout_fact_ids(term, owner, module=module, line=line)
    key = {"module": module, "line": line}
    at = f"wherever {call.label} is called at {call.where}"
    common = {"call": call.label, "callee": call.callee, **_call_unnarrowed(call)}
    facts: list[Fact] = []

    def assumed(
        identifier: str, kind: str, statement: str, why: str | Mapping[str, str]
    ) -> Fact:
        return Fact(
            id=identifier,
            kind=kind,
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            provenance={
                **common,
                **({"reason": why} if isinstance(why, str) else why),
            },
            where=call.where,
            owner=owner,
        )

    def row_fact(argument: Any, what: str) -> Fact | None:
        array = argument.array
        arrtype = types.get(array)
        if not isinstance(arrtype, ArrType):
            return None
        prefix = tuple(argument.prefix)
        text = _access_text(array, prefix)
        identifier = fact_id(
            "in-bounds", owner, detail=f"{call.label}:{argument.param}:{text}", **key
        )
        statement = f"{text}, {what}, is in bounds {at}"
        if call.unknown:
            return assumed(identifier, "in-bounds", statement, call.unknown)
        virtual = ArrType(
            axes=tuple(arrtype.axes[: len(prefix)]),
            dtype=arrtype.dtype,
            ragged=tuple(arrtype.ragged[: len(prefix)]),
            domain=(
                arrtype.domain.leading(len(prefix))
                if arrtype.domain is not None else None
            ),
        )
        reason = _justified_by_type(prefix, virtual, types)
        if reason is not None:
            return Fact(
                id=identifier,
                kind="in-bounds",
                statement=f"{text}, {what}, is in bounds by type ({reason})",
                term=None,
                status=Status.DECIDED,
                decided_by="type",
                provenance={**common, "rule": "index type", "reason": reason},
                where=call.where,
                owner=owner,
                rests_on=_by_type_rests_on([prefix], types, sorts, layouts),
            )
        try:
            relation = flow.access_relation(call.inames, call.domain, prefix)
            if _is_widened(relation, prefix):
                raise flow.NonAffine("widened")
            described = flow.cell_set(virtual, prefix, reflections=term.reflections)
            reached, cells = _align_both(relation.range(), described)
            sizes = flow.size_names(term)
            reached = flow.assume_extents(flow.assume_sizes(reached, sizes), term)
            cells = flow.assume_extents(flow.assume_sizes(cells, sizes), term)
        except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
            why = _unasked(
                exc,
                "the index is not quasi-affine and its type does not bound it, "
                "so isl is not asked",
            )
            return assumed(identifier, "in-bounds", statement, why)
        return Fact(
            id=identifier,
            kind="in-bounds",
            statement=statement,
            term=Subset(
                reached,
                cells,
                description=f"rows {text} reaches are rows {array} has",
                labels=tuple(f"a{k}" for k in range(len(prefix))),
                lean=Stated(
                    partial(
                        in_bounds_obligation,
                        term,
                        ((prefix, tuple(call.inames), call.domain),),
                        described,
                        array,
                        text,
                    )
                ),
            ),
            status=Status.ASSUMED,
            provenance={**common, "access": text},
            where=call.where,
            owner=owner,
        )

    rows: dict[str, list[Any]] = {}
    # One fact for an index row however many gathers read through it, which
    # names them all: X[cell[c]] and Y[cell[c]] read cell[c] once each.
    indices: dict[str, tuple[Any, list[str]]] = {}
    for argument in call.arguments:
        index = argument.index
        if argument.kind == "gather" and index.kind == "row":
            text = _access_text(index.array, index.prefix)
            indices.setdefault(text, (index, []))[1].append(argument.param)
    def read_facts(param: str, expr: Any, what: str) -> None:
        """Every cell read to compute ``expr`` when the call is made, in bounds."""
        for array, indices, summed in _reads_of(expr):
            read = Argument(param, "row", "", array, indices)
            if summed:
                text = _access_text(array, indices)
                facts.append(
                    assumed(
                        fact_id(
                            "in-bounds",
                            owner,
                            detail=f"{call.label}:{param}:{text}",
                            **key,
                        ),
                        "in-bounds",
                        f"{text}, {what}, is in bounds {at}",
                        "it is read inside a sum the value computes, whose "
                        "points the call's facts do not state",
                    )
                )
                continue
            fact = row_fact(read, what)
            if fact is not None:
                facts.append(fact)

    for index, params in indices.values():
        what = f"the indices of the cells passed as {_listed(params)}"
        fact = row_fact(
            Argument(params[0], "row", index.spelled, index.array, index.prefix),
            what,
        )
        if fact is not None:
            facts.append(fact)
        read_facts(params[0], index.prefix, f"read for {what}")
    for argument in call.arguments:
        if argument.kind == "row":
            what = f"the row passed to {call.callee} as {argument.param}"
            fact = row_fact(argument, what)
            if fact is not None:
                facts.append(fact)
            read_facts(argument.param, argument.prefix, f"read for {what}")
            rows.setdefault(argument.array, []).append(argument)
        elif argument.kind == "gather":
            facts.append(_gather_fact(term, call, argument, types, sorts, layouts,
                                      owner, at, common, key))
        elif argument.kind == "scalar":
            fact = _argument_fact(term, call, argument, types, sorts, layouts,
                                  owner, at, common, key)
            if fact is not None:
                facts.append(fact)
            read_facts(
                argument.param,
                argument.value,
                f"read for the value passed to {call.callee} as {argument.param}",
            )
    for array, sharing in rows.items():
        for first_position, first in enumerate(sharing):
            for second in sharing[first_position + 1 :]:
                if not (first.written or second.written):
                    # two rows the callee only reads may be one row: reads
                    # do not race, and its contract lets them share storage
                    continue
                facts.append(
                    _distinct_fact(term, call, array, first, second, owner, at,
                                   common, key)
                )
    if call.post is not None:
        facts.append(
            Fact(
                id=fact_id(
                    "postcondition-in-scope",
                    owner,
                    detail=f"{call.label}:{call.definition}",
                    **key,
                ),
                kind="postcondition-in-scope",
                statement=(
                    f"after each call {_call_text(call)} at {call.where}: "
                    f"{postcondition_statement(term, call.post)}"
                ),
                term=RestatedPostcondition(call.callee, call.post),
                status=Status.DECIDED,
                decided_by="call",
                provenance={
                    **common,
                    "rule": (
                        f"every call of {call.callee} leaves its postcondition "
                        "true of what it was passed, so it holds after each "
                        f"call {owner} makes, at every point it makes it"
                    ),
                },
                where=call.where,
                owner=owner,
                rests_on=(call.postcondition,) if call.postcondition else (),
            )
        )
    return facts


def _reads_of(expr: Any, summed: bool = False) -> list[tuple[str, tuple, bool]]:
    """Every array read in ``expr``: the array, the indices, and whether in a sum."""
    out: list[tuple[str, tuple, bool]] = []
    aggregate = getattr(expr, "aggregate", None)
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(aggregate, VAR_TYPES):
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        out.append((aggregate.name, tuple(index), summed))
        for part in index:
            out.extend(_reads_of(part, summed))
    elif hasattr(expr, "binders") and isinstance(expr, EXPR_NODE_TYPES):
        out.extend(_reads_of(expr.body, True))
        out.extend(_reads_of(getattr(expr, "guard", None), True))
    elif isinstance(expr, EXPR_NODE_TYPES):
        for arg in init_args(expr):
            out.extend(_reads_of(arg, summed))
    elif isinstance(expr, tuple | list):
        for item in expr:
            out.extend(_reads_of(item, summed))
    return out


def _call_text(call: Any) -> str:
    """A call as the body wrote it, ``element(X[cell[c]], Y[cell[c]], M[c])``."""
    return f"{call.callee}({', '.join(a.spelled for a in call.arguments)})"


def _call_unnarrowed(call: Any) -> dict[str, Any]:
    """The provenance of a call's facts whose guard isl could not state whole."""
    if not call.unnarrowed:
        return {}
    return {
        "unnarrowed": [
            {"conjunct": conjunct, "why": why} for conjunct, why in call.unnarrowed
        ]
    }


def _gather_fact(
    term: Term,
    call: Any,
    argument: Any,
    types: dict[str, Any],
    sorts: Mapping[str, tuple[str, ...]],
    layouts: Mapping[str, tuple[str, ...]],
    owner: str,
    at: str,
    common: dict[str, Any],
    key: dict[str, Any],
) -> Fact:
    """The cells a gather picks are cells of its array: by the indices' type."""
    index = argument.index
    source = types.get(argument.array)
    shown = argument.spelled
    identifier = fact_id(
        "in-bounds", owner, detail=f"{call.label}:{argument.param}:{shown}", **key
    )
    passed = f"the cells {shown} picks, passed as {argument.param}, are in bounds"
    statement = f"{passed} {at}"
    index_type = types.get(index.array)
    sort = index_type.dtype if isinstance(index_type, ArrType) else None
    if (
        isinstance(source, ArrType)
        and isinstance(sort, FinType)
        and source.axes
        and not source.ragged[0]
        and structurally_equal(sort.bound, source.axes[0])
    ):
        reason = f"the entries of {index.array} : {sort}"
        return Fact(
            id=identifier,
            kind="in-bounds",
            statement=f"{passed} by type ({reason})",
            term=None,
            status=Status.DECIDED,
            decided_by="type",
            provenance={**common, "rule": "index type", "reason": reason},
            where=call.where,
            owner=owner,
            rests_on=(*sorts.get(index.array, ()), *layouts.get(index.array, ())),
        )
    return Fact(
        id=identifier,
        kind="in-bounds",
        statement=statement,
        term=None,
        status=Status.ASSUMED,
        provenance={
            **common,
            "reason": (
                f"the entries of {index.array} are {sort}, and not points of the "
                f"first axis of {argument.array}, so nothing bounds them"
            ),
        },
        where=call.where,
        owner=owner,
    )


def _argument_fact(
    term: Term,
    call: Any,
    argument: Any,
    types: dict[str, Any],
    sorts: Mapping[str, tuple[str, ...]],
    layouts: Mapping[str, tuple[str, ...]],
    owner: str,
    at: str,
    common: dict[str, Any],
    key: dict[str, Any],
) -> Fact | None:
    """A scalar of an integral sort is a point of it, wherever the call is made."""
    from lanky.prelude import Refined

    sort = argument.sort
    base = sort.base if isinstance(sort, Refined) else sort
    natural = getattr(base, "name", None) == "Nat"
    if not (isinstance(base, FinType) or natural):
        return None
    value = argument.value
    shown = render(value) if isinstance(value, EXPR_NODE_TYPES) else repr(value)
    identifier = fact_id(
        "argument", owner, detail=f"{call.label}:{argument.param}", **key
    )
    passed = (
        f"{shown}, passed to {call.callee} as {argument.param}, is a point of {base}"
    )
    statement = f"{passed} {at}"
    common = {**common, "param": argument.param, "value": shown, "sort": str(base)}

    def assumed(why: str | Mapping[str, str]) -> Fact:
        return Fact(
            id=identifier,
            kind="argument",
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            provenance={
                **common,
                **({"reason": why} if isinstance(why, str) else why),
            },
            where=call.where,
            owner=owner,
        )

    if argument.unfixed:
        return assumed(
            f"the sort names {', '.join(argument.unfixed)}, which nothing the "
            "call passes fixes"
        )
    if isinstance(base, FinType):
        virtual = ArrType(axes=(base.bound,), dtype=base, ragged=(False,))
        reason = _justified_by_type((value,), virtual, types)
        if reason is not None:
            return Fact(
                id=identifier,
                kind="argument",
                statement=f"{passed} by type ({reason})",
                term=None,
                status=Status.DECIDED,
                decided_by="type",
                provenance={**common, "rule": "index type", "reason": reason},
                where=call.where,
                owner=owner,
                rests_on=_by_type_rests_on([(value,)], types, sorts, layouts),
            )
    elif natural and isinstance(value, VAR_TYPES) and value.name in types:
        vsort = types[value.name]
        vbase = vsort.base if isinstance(vsort, Refined) else vsort
        if getattr(vbase, "name", None) == "Nat" or isinstance(vbase, FinType):
            reason = f"{value.name} has declared type {vbase}"
            return Fact(
                id=identifier,
                kind="argument",
                statement=f"{passed} by type ({reason})",
                term=None,
                status=Status.DECIDED,
                decided_by="type",
                provenance={**common, "rule": "index type", "reason": reason},
                where=call.where,
                owner=owner,
                rests_on=_by_type_rests_on([(value,)], types, sorts, layouts),
            )
    if call.unknown:
        return assumed(call.unknown)
    try:
        relation = flow.access_relation(call.inames, call.domain, (value,))
        if _is_widened(relation, (value,)):
            raise flow.NonAffine("widened")
        if isinstance(base, FinType):
            points = flow.cell_set(
                ArrType(axes=(base.bound,), dtype=base, ragged=(False,)),
                (value,),
                reflections=term.reflections,
            )
        else:
            points = isl.Set("{ [a0] : a0 >= 0 }")
        relation, points = _align_both(relation, points)
        outside = relation.intersect_range(points.complement()).domain()
        outside = flow.assume_sizes(outside, flow.size_names(term))
    except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
        return assumed(
            _unasked(
                exc,
                "the value is not quasi-affine and its type does not say it is a "
                f"point of {base}, so isl is not asked",
            )
        )
    return Fact(
        id=identifier,
        kind="argument",
        statement=statement,
        term=Empty(
            outside,
            description=(
                f"points at which {call.label} is given a {argument.param} outside "
                f"{base}"
            ),
            labels=tuple(call.inames),
            lean=Stated(partial(argument_obligation, term, call, value, base)),
        ),
        status=Status.ASSUMED,
        provenance=common,
        where=call.where,
        owner=owner,
    )


def _distinct_fact(
    term: Term,
    call: Any,
    array: str,
    first: Any,
    second: Any,
    owner: str,
    at: str,
    common: dict[str, Any],
    key: dict[str, Any],
) -> Fact:
    """Two rows of one array passed to one call, one of them written, share no cell."""
    shared = min(len(first.prefix), len(second.prefix))
    identifier = fact_id(
        "distinct-arguments",
        owner,
        detail=f"{call.label}:{first.param}:{second.param}",
        **key,
    )
    statement = (
        f"{first.spelled} and {second.spelled}, passed to {call.callee} as "
        f"{first.param} and {second.param}, share no cell of {array} {at}"
    )
    provenance = {**common, "array": array}
    if call.unknown:
        return Fact(
            id=identifier,
            kind="distinct-arguments",
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            provenance={**provenance, "reason": call.unknown},
            where=call.where,
            owner=owner,
        )
    pairs = list(zip(first.prefix[:shared], second.prefix[:shared], strict=True))
    try:
        left = flow.access_relation(call.inames, call.domain, [p for p, _ in pairs])
        right = flow.access_relation(call.inames, call.domain, [q for _, q in pairs])
        if _is_widened(left, pairs) or _is_widened(right, pairs):
            raise flow.NonAffine("widened")
        left, right = _align_both(left, right)
        agree = left.intersect(right).domain()
        agree = flow.assume_sizes(agree, flow.size_names(term))
    except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
        return Fact(
            id=identifier,
            kind="distinct-arguments",
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            provenance={
                **provenance,
                **_unasked(
                    exc,
                    "an index of the rows is not quasi-affine, so isl is not asked",
                ),
            },
            where=call.where,
            owner=owner,
        )
    return Fact(
        id=identifier,
        kind="distinct-arguments",
        statement=statement,
        term=Empty(
            agree,
            description=(
                f"points at which {first.spelled} and {second.spelled} are one row"
            ),
            labels=tuple(call.inames),
            lean=Stated(
                partial(distinct_arguments_obligation, term, call, tuple(pairs))
            ),
        ),
        status=Status.ASSUMED,
        provenance=provenance,
        where=call.where,
        owner=owner,
    )
