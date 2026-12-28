"""Sliding-window overwrite obligations and Lean proof entry points."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import islpy as isl
from lanky.terms import LogicalNot

from loopty.ir import flow
from loopty.ir.description import Unstatable, conjunction
from loopty.ir.term import Stmt, Term

from .access import lexicographically_before
from .casts import _access_at, _chain, _shared_access, _stage_time, _stages
from .claim import Claim, _cell, _described, _equal, _lanky_obligations, _renamed, _said
from .core import _counterexample, _declined, _obligation, _point
from .ordering import _footprint_place, _source_time


def _last_source_write(
    term: Term, producers: Sequence[Stmt], cell: Any, first: Stmt, reader: Stmt,
    w: Sequence[Any], r: Sequence[Any],
) -> list[Any]:
    """Name the sole candidate of every translated store at this source cell."""
    from loopty.verify.window import source_offsets

    offsets = source_offsets(producers)
    if offsets is None:
        raise Unstatable("last source writer needs a translated dense store")
    depth = flow.instance_space_depth(term)
    start = _source_time(first, depth, w)
    end = _source_time(reader, depth, r)
    selected = [lexicographically_before(start, end)]
    for writer, offset in zip(producers, offsets, strict=True):
        at = [cell - offset]
        domain = _described(writer.domain, f"the loops of {_said(term, writer.id)}")
        middle = _source_time(writer, depth, at)
        intervenes = conjunction([
            domain.predicate(at),
            lexicographically_before(start, middle),
            lexicographically_before(middle, end),
        ])
        selected.append(
            not intervenes if isinstance(intervenes, bool) else LogicalNot(intervenes)
        )
    return selected


def window_obligation(window: Any) -> Any:
    """The ``no-clobber`` fact of a :class:`loopty.schedule.Window`, for Lean."""
    from loopty.verify import window as win

    lanky = _lanky_obligations()
    origin = window.schedule
    steps = tuple(window.steps)
    term = origin._term
    producers = tuple(window.producers)
    placement = window.placement
    assumed = steps[-1].assumptions if steps else ()
    found = [
        access
        for access in win.accesses(term, window.array, window.readers)
        if access.kind == "read"
    ]
    parts = []
    sum_binders = {}
    try:
        for k, access in enumerate(found):
            for p, first in enumerate(producers):
                for q, second in enumerate(producers):
                    claim = Claim(term)
                    claim.hypotheses.extend(assumed)
                    chain_r = _chain(claim, origin, access.stmt, steps, "r")
                    chain_w = _chain(claim, origin, first, steps, "w")
                    chain_v = _chain(claim, origin, second, steps, "v")
                    at_r = _footprint_place(
                        claim,
                        access.stmt,
                        list(chain_r[0].values()),
                        access.inames,
                        access.domain,
                        "s",
                    )
                    read = [_renamed(i, access.inames, at_r) for i in access.indices]
                    stored = [
                        _renamed(i, first.inames, list(chain_w[0].values()))
                        for i in first.assignee.indices
                    ]
                    other = [
                        _renamed(i, second.inames, list(chain_v[0].values()))
                        for i in second.assignee.indices
                    ]
                    last = len(steps)
                    time_r = _stage_time(
                        origin, steps, last, access.stmt.id, chain_r[-1]
                    )
                    time_w = _stage_time(origin, steps, last, first.id, chain_w[-1])
                    time_v = _stage_time(origin, steps, last, second.id, chain_v[-1])
                    claim.hypotheses += [
                        _equal(read, stored),
                        _equal(placement.at(other), placement.at(stored)),
                    ]
                    wv = lexicographically_before(time_w, time_v)
                    vr = lexicographically_before(time_v, time_r)
                    if window.versioned:
                        claim.hypotheses += _last_source_write(
                            term, producers, read[0], first, access.stmt,
                            list(chain_w[0].values()), list(chain_r[0].values()),
                        )
                        overwritten = conjunction([wv, vr])
                    else:
                        claim.hypotheses += [LogicalNot(_equal(other, stored)), wv]
                        overwritten = vr
                    goal = (
                        not overwritten if isinstance(overwritten, bool)
                        else LogicalNot(overwritten)
                    )
                    if window.versioned:
                        goal = conjunction([
                            lexicographically_before(time_w, time_r), goal
                        ])
                    cell = _cell(term, access.stmt, window.array, access.indices)
                    label = (
                        f"{_said(term, access.stmt.id)} reads {cell} before "
                        "another cell is "
                        f"stored in its slot, {placement}"
                    )
                    name = f"read_{k}"
                    if len(producers) > 1:
                        name = f"read_{k}_{p}_{q}"
                        label += (
                            f", stored by {_said(term, first.id)}, then by "
                            f"{_said(term, second.id)}"
                        )
                    sum_binders[name] = tuple(
                        var.name for var in at_r[len(access.stmt.inames):]
                    )
                    parts.append(lanky.Part(name, label, claim.close(goal)))
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if window.refusal is not None:
        counterexample = _window_refusal(
            origin, steps, window, found, parts, sum_binders
        )
    return _obligation(parts, counterexample, refuted=window.refuted)


def _window_refusal(
    origin: Any,
    steps: Sequence[Any],
    window: Any,
    found: Sequence[Any],
    parts: Sequence[Any],
    sum_binders: Mapping[str, tuple[str, ...]],
) -> Any:
    """isl's triple of a refused window, as a counterexample to its read's part."""
    k, triple = window.refusal
    if not triple or not 0 <= k < len(found):
        return None
    access = found[k]
    (reader, at), (stored_by, stored), (written_by, other), params = triple
    producers = {producer.id: producer for producer in window.producers}
    if stored_by not in producers or written_by not in producers:
        return None
    name = f"read_{k}"
    if len(producers) > 1:
        ids = list(producers)
        name = f"read_{k}_{ids.index(stored_by)}_{ids.index(written_by)}"
    part = next((p for p in parts if p.name == name), None)
    if part is None:
        return None
    try:
        values = dict(params)
        for stmt, coords, tag in (
            (access.stmt, at, "r"),
            (producers[stored_by], stored, "w"),
            (producers[written_by], other, "v"),
        ):
            values |= _stages(origin, stmt, steps, coords, params, tag, part)
        if access.part == "sum":
            producer = producers[stored_by]
            read = _access_at(access.inames, access.domain, access.indices, at, params)
            write = _access_at(
                producer.inames, producer.domain, producer.assignee.indices,
                stored, params,
            )
            pair = _shared_access(read, write)
            if pair is None:
                return None
            values.update(_point(sum_binders[name], pair[0][len(access.stmt.inames):]))
    except (Unstatable, isl.Error, KeyError, ValueError):
        return None
    from loopty.ir.source import instances_text

    named = getattr(origin, "_named", None)
    instances = ((reader, at), (stored_by, stored), (written_by, other))
    if callable(named):
        said = named(*instances)
    else:
        said = instances_text(
            {stmt.id: stmt for stmt in origin._term.stmts}, *instances
        )
    sizes = ", ".join(f"{k}={v}" for k, v in params.items())
    text = f"{said[0]}, {said[1]} and {said[2]}" + (
        f", where {sizes}" if sizes else ""
    )
    return _counterexample(part, values, text)


def verdict_summary(facts: Sequence[Any]) -> str:
    """Group reported statuses by their decider, in ledger order."""
    counts: dict[tuple[str, str], int] = {}
    for fact in facts:
        key = (fact.status.value, fact.decided_by or "-")
        counts[key] = counts.get(key, 0) + 1
    if len(counts) == 1:
        ((status, by),) = counts
        return f"all {status} by {by}"
    return ", ".join(
        f"{count} {status} by {by}" for (status, by), count in counts.items()
    )


def prove(fact: Any) -> Any:
    """``fact`` as Lean leaves it, where a Lean oracle is registered and available."""
    from lanky.ledger import Status
    from lanky.plugins import oracle_availability, registry

    for oracle in registry.sorted_oracles():
        if oracle.trust_class() != "kernel":
            continue
        available, _ = oracle_availability(oracle)
        if not available:
            continue
        try:
            if not oracle.can_establish(fact):
                continue
            result = oracle.establish(fact)
        except Exception as exc:  # noqa: BLE001 - said, and the next one is asked
            from loopty.verify.decided import why_not

            said = f"{oracle.name}: {type(exc).__name__}: {exc}"
            before = fact.provenance.get("declined") or []
            before = [before] if isinstance(before, str) else list(before)
            extra = why_not(exc) if fact.status is Status.ASSUMED else {}
            fact = fact.with_status(fact.status, declined=[*before, said], **extra)
            continue
        if result is None:
            continue
        if result.status is Status.PROVED:
            return result.with_status(Status.PROVED, trust_class=oracle.trust_class())
        return result
    return fact
