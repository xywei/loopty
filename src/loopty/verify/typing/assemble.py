"""Top-level typing fact assembly, settling, and refutation rendering."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Sequence
from typing import Any

import islpy as isl
from lanky.ledger import Fact, Status, fact_id

from loopty.ir import flow
from loopty.ir.term import ArrType, Term
from loopty.verify.decided import Claim, DecidedFact, Outcome, require_decided
from loopty.verify.oracle import Empty, Subset, settle

from .bounds import in_bounds_facts
from .calls import call_facts
from .contracts import (
    definedness_facts,
    postcondition_facts,
    requirement_facts,
    scoped_in_bounds_facts,
)
from .disjoint import (
    _own_arrays,
    _private_arrays,
    kernel_definedness_facts,
    ordering_facts,
    reduction_facts,
    write_disjointness_facts,
)
from .layouts import layout_facts
from .sorts import _published_stores


def evaluation_bounds(
    term: Term, owner: str = "", *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """The reads Python made in discarded conditions, over their pre-branch paths."""
    if not term.evaluations:
        return []
    observed = dataclasses.replace(
        term, stmts=term.evaluations, evaluations=(),
        params=(*term.params, *term.temporaries), temporaries=(),
    )
    return in_bounds_facts(observed, owner or term.name, module=module, line=line)


def facts_for(
    term: Term,
    owner: str = "",
    where: str = "",
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[Claim]:
    """Every obligation ``term`` owes, in the order the rules generate them.

    Nothing is decided here: a :class:`~loopty.verify.decided.Claim` has no
    status. :func:`decided_facts` generates the same claims and has isl decide
    them.
    """
    if not isinstance(owner, str):
        raise TypeError(
            "facts_for(term, owner): owner is the name the facts are filed under, "
            f"got {type(owner).__name__}. facts_for decides nothing. "
            "To have isl decide the facts, call decided_facts(term)"
        )
    owner = owner or term.name
    key = {"module": module, "line": line}
    private = _private_arrays(term)
    if _own_arrays(term):
        # a kernel's scratch owes what an array of its own owes: its accesses
        # in bounds, its writes distinct or in order, and every read written before
        term = dataclasses.replace(
            term, params=(*term.params, *term.temporaries), temporaries=()
        )
    declared = dict.fromkeys(
        typ.layout
        for _, typ in (*term.params, *term.temporaries)
        if isinstance(typ, ArrType) and typ.layout is not None
    )
    rows = [
        *(fact for layout in declared for fact in layout.facts()
          if fact.kind in ("layout-in-bounds", "layout-one-for-one")),
        *in_bounds_facts(term, owner, include_temporaries=True, **key),
        *evaluation_bounds(term, owner, **key),
        *_published_stores(term, owner, **key),
        *layout_facts(term, owner, **key),
        *write_disjointness_facts(term, owner, private=private, **key),
        *kernel_definedness_facts(term, owner, **key),
        *ordering_facts(term, owner, where, **key),
        *reduction_facts(term, owner, **key),
        *postcondition_facts(term, owner, where, **key),
        *call_facts(term, owner, **key),
        *size_condition_facts(term, owner, where, **key),
    ]
    return [Claim(row) for row in rows]


def decided_facts(
    term: Term,
    owner: str = "",
    where: str = "",
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[DecidedFact]:
    """The claims of :func:`facts_for`, each decided by isl where isl can.

    One isl cannot answer is undecided and says why (``fact.undecided``). A
    refuted one carries its counterexample in its provenance (see
    :func:`refuted_text`).
    """
    from loopty.verify import typing as _typing

    return [
        settle(claim)
        for claim in _typing.facts_for(term, owner, where, module=module, line=line)
    ]


def build_facts(term: Term, assumed: Sequence[Any] = ()) -> list[DecidedFact]:
    """The decided facts code built from ``term`` alone can rest on.

    They are :func:`decided_facts`, with what a program owes for its calls and with
    the reads of the arrays a fusion or a program makes. A program's access is
    proved where its call's hypotheses prove it, so of two facts of one name the
    proved one is kept. ``assumed`` holds the conditions of the sizes a schedule
    takes as given, which its calls check.
    """
    owner = term.name
    rows: list[Fact] = []
    if term.scopes:
        rows += requirement_facts(term, owner)
        rows += scoped_in_bounds_facts(term, owner)
        rows += definedness_facts(term, owner)
    if term.scopes or not _own_arrays(term):
        # Between two calls definedness_facts asks, and here the reads of an array
        # that one call alone uses, which is the callee's own.
        asked = {row.provenance["array"] for row in rows if row.kind == "definedness"}
        flags = {flag for flag, _message in term.checks}
        made = frozenset(name for name, _typ in term.temporaries) - asked - flags
        if made:
            rows += [
                fact
                for fact in kernel_definedness_facts(term, owner, owed=made)
                if fact.provenance["array"] in made
            ]
    from loopty.verify import typing as _typing

    kept: dict[str, DecidedFact] = {}
    for fact in (*_typing.decided_facts(term), *(settle(Claim(row)) for row in rows)):
        if fact.id not in kept or fact.outcome is Outcome.PROVED:
            kept[fact.id] = fact
    if not assumed:
        return list(kept.values())
    return [_settled_where(fact, term, assumed) for fact in kept.values()]


def _settled_where(
    fact: DecidedFact, term: Term, assumed: Sequence[Any]
) -> DecidedFact:
    """``fact``, asked again at the sizes ``assumed`` allows where it is not proved."""
    from loopty.schedule.helpers import _assumption_text

    question = fact.term
    if fact.outcome is Outcome.PROVED or not isinstance(question, Empty | Subset):
        return fact
    sizes = {name for name, _typ in term.params} | set(term.sizes)
    text = " and ".join(
        f"({_assumption_text(expr, sizes, str(expr))})" for expr in assumed
    )
    names = sorted(sizes & flow.free_names(text))
    given = isl.Set(f"[{', '.join(names)}] -> {{ : {text} }}")

    def narrowed(obj: Any) -> Any:
        obj = obj.align_params(given.get_space())
        return obj.intersect_params(given.align_params(obj.get_space()))

    if isinstance(question, Empty):
        question = dataclasses.replace(question, obj=narrowed(question.obj))
    else:
        question = dataclasses.replace(question, small=narrowed(question.small))
    again = settle(
        Fact(
            id=fact.id, kind=fact.kind, statement=fact.statement, term=question,
            provenance=fact.provenance, where=fact.where, owner=fact.owner,
            rests_on=fact.rests_on,
        )
    )
    return again if again.outcome is Outcome.PROVED else fact


def refuted_text(facts: Collection[DecidedFact]) -> str:
    """The refuted ones among ``facts`` with their counterexamples, or ``""``."""
    said = []
    for fact in require_decided(facts):
        if fact.status is Status.REFUTED:
            reason = (fact.provenance or {}).get("reason")
            because = f" ({reason})" if reason else ""
            said.append(f"{fact.id}: {fact.statement}{because}")
    return "; ".join(said)


def size_condition_facts(
    term: Term, owner: str, where: str, **key: Any
) -> list[Fact]:
    """What the kernel requires of its sizes, which the facts above assume."""
    return [
        Fact(
            id=fact_id("assumption", owner, detail=f"require:{condition.text}", **key),
            kind="assumption",
            statement=f"{condition.text}, which {term.name} requires of its sizes",
            term=None,
            status=Status.ASSUMED,
            provenance={
                "condition": condition.text,
                "reason": "every call checks it against its sizes before it runs",
            },
            where=condition.where or where,
            owner=owner,
        )
        for condition in term.size_conditions
    ]
