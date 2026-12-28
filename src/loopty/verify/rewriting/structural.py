"""Structural rewrite proofs, hoisted facts, and kept facts."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from lanky.ledger import Fact, Status
from lanky.terms import Comparison, Forall, Var, init_args, render

from loopty.ir.expr import EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.term import Reduction, Term

from .equality import _data_conditions, _drawn_terms, _tables_at_hand
from .identities import KIND, IllegalRewrite, _conjunction, _int, _spelled_in
from .keep import _fold, into_term, keep_term
from .rewrite import (
    Rewritten,
    _domain_conditions,
    _listed,
    _over_words,
    _stated_statement,
)


def statement_claims(term: Term, arrays: Sequence[str]) -> list[Any]:
    """What ``term``'s statements store in ``arrays``, as claims about what it lea..."""
    out = []
    for stmt in term.stmts:
        if stmt.assignee.array not in arrays:
            continue
        binders = tuple((Var(iname), _int()) for iname in stmt.inames)
        from lanky.ir import Subscript

        cell = Subscript(Var(stmt.assignee.array), stmt.assignee.indices)
        body = Comparison(cell, "==", _stated_statement(stmt, term))
        guard = _conjunction(_domain_conditions(stmt))
        out.append(Forall(binders, body, None if guard is True else guard))
    return out


def structural_proof(
    rewritten: Rewritten,
    owner: str,
    identifier: Any,
) -> tuple[Any, tuple[Fact, ...], str]:
    """The claim of a structural rewrite for Lean, and the facts it rests on."""
    from loopty.verify.dataflow import _stored, program_stores
    from loopty.verify.unfolding import unfolded

    after = rewritten.after
    claims = statement_claims(rewritten.before, (rewritten.array,))
    post = _conjunction(claims)
    theorems = [step.identity.theorem for step in rewritten.steps]
    if rewritten.into is not None:
        theorems += [
            theorem
            for theorem in getattr(rewritten.into, "uses", ())
            if all(theorem is not seen for seen in theorems)
        ]
        stores = program_stores(after, owner)
    else:
        stores = _stored(after, owner)
    found = unfolded(dataclasses.replace(after, post=post), stores.equations, theorems)
    if isinstance(found, str):
        return None, (), found
    proof, used, words = found
    needed = {identifier_ for hypothesis in used for identifier_ in hypothesis.rests_on}
    stored = sorted(
        (fact for fact in stores.facts.values() if fact.id in needed),
        key=lambda fact: fact.id,
    )
    renamed = {
        fact.id: identifier(f"{fact.kind}:{fact.provenance.get('array', k)}")
        for k, fact in enumerate(stored)
    }
    facts = tuple(
        dataclasses.replace(fact, id=renamed[fact.id], owner=owner) for fact in stored
    )
    rests = tuple(renamed.get(fact, fact) for fact in proof.rests_on)
    return dataclasses.replace(proof, rests_on=rests), facts, words


def structural(
    rewritten: Rewritten,
    source: Any,
    *,
    keep: Any,
    into: Any,
    text: str,
    shown: str,
    at: str = "",
) -> Rewritten:
    """The rewrite with its nested sums stored (``keep=``), or into a program."""
    if keep is not None and into is not None:
        raise IllegalRewrite(
            f"{text}: keep= derives the passes and into= names them; give one"
        )
    stmt_ids = list(dict.fromkeys(match.stmt for match in rewritten.matches)) or [
        stmt.id
        for stmt in rewritten.before.stmts
        if stmt.assignee.array == rewritten.array
    ]
    for stmt_id in stmt_ids:
        stmt = rewritten.before.stmt(stmt_id)
        if stmt.guard is None:
            continue
        given, passes = (
            ("keep=", "the passes keep= derives run")
            if keep is not None
            else ("into=", "the program into= names runs")
        )
        raise IllegalRewrite(
            f"{text}: {stmt.text or stmt.id} runs only where "
            f"{render(_spelled_in(stmt.guard, stmt))}, and {passes} at every "
            "instance, computing what the guard keeps the statement from; rewrite "
            f"{shown} without {given}"
        )
    if into is not None:
        return into_term(rewritten, into, source, text)
    return keep_term(rewritten, keep, text, at)


def _structural_words(rewritten: Rewritten) -> str:
    """The structural row's statement: what the passes leave, and how it is shown."""
    owner = rewritten.before.name
    head = _short_text(rewritten)
    cited = ""
    if rewritten.cited:
        names = _listed([identity.name for identity in rewritten.cited])
        one = len(rewritten.cited) == 1
        which = "which rewrites" if one else "which rewrite"
        unchecked = "is" if one else "are"
        cited = (
            f"; it cites {names}, {which} no term of {rewritten.array} and "
            f"{unchecked} not checked against {rewritten.into.__name__}"
        )
    if not rewritten.steps:
        over = _over_words(rewritten.before, rewritten.cited[0])
        return (
            f"{head}: over {over}, {rewritten.into.__name__} leaves in "
            f"{rewritten.array} what {owner}'s statement says, unfolded through its "
            f"calls{cited}"
        )
    first = rewritten.steps[0]
    stmt = rewritten.before.stmt(first.matches[0].stmt)
    over = _over_words(rewritten.before, first.identity)
    if rewritten.into is not None:
        what = f"{rewritten.into.__name__} leaves"
        through = "its calls"
    else:
        what = "the passes leave"
        through = _listed([kept.name for kept in rewritten.kept])
    matches = first.matches
    sigma = [dict(match.sigma) for match in matches]
    shown: list[str] = []
    binder = None
    if len(matches) > 1:
        binder = next(
            (name for name, count in stmt.unrolled if count == len(matches)), None
        )
    for name in first.identity.functions:
        values = [found.get(name) for found in sigma]
        if any(value is None for value in values):
            continue
        value = values[0] if binder is None else _fold(values, binder)
        if value is None:
            continue
        shown.append(f"{name} := {render(_spelled_in(value, stmt))}")
    at = f"{first.identity.name} at {', '.join(sorted(shown))}" if shown else ""
    places = ""
    if binder is not None:
        places = f", for {binder} = " + _listed([str(k) for k in range(len(matches))])
    return (
        f"{head}: over {over}, {what} in {rewritten.array} what {owner}'s statement "
        f"says, unfolded through {through}" + (f"; {at}{places}" if at else "") + cited
    )


def _short_text(rewritten: Rewritten) -> str:
    """``rewrite(grad, by=sum_factorization, keep=(r_pass, s_pass))``."""
    theorems = [step.identity.name for step in rewritten.steps]
    theorems += [identity.name for identity in rewritten.cited]
    by = theorems[0] if len(theorems) == 1 else f"({', '.join(theorems)})"
    extra = ""
    if rewritten.kept:
        extra = f", keep=({', '.join(kept.name for kept in rewritten.kept)})"
    elif rewritten.into is not None:
        extra = f", into={rewritten.into.__name__}"
    return f"rewrite({rewritten.array}, by={by}{extra})"


def structural_facts(
    rewritten: Rewritten,
    owner: str,
    identifier: Any,
    where: str,
    condition_ids: Sequence[str],
    arguments: Mapping[str, Any] | None = None,
) -> list[Fact]:
    """The rows of a structural rewrite: what the passes leave, and their own facts."""
    proof, assignment, detail_words = structural_proof(rewritten, owner, identifier)
    # A claim cited into= a program rewrites no term of the statement, and nothing
    conditions = _data_conditions(match.conditions for match in rewritten.matches)
    agreed, detail = _drawn_terms(
        rewritten.before,
        rewritten.after,
        rewritten.array,
        _short_text(rewritten),
        conditions=conditions,
        tables=_tables_at_hand(conditions, rewritten.before, arguments),
    )
    status = (
        Status.TESTED
        if agreed
        else Status.REFUTED
        if agreed is False
        else Status.ASSUMED
    )
    provenance: dict[str, Any] = {
        "theorems": [step.identity.fact_id for step in rewritten.steps],
        "cited": [identity.fact_id for identity in rewritten.cited],
        "detail": detail,
        "proof": detail_words,
    }
    if agreed is False:
        provenance["reason"] = (
            f"{rewritten.text}: what the schedule compiles does not leave what the "
            f"kernel's statement says; {detail}"
        )
    elif agreed is None:
        provenance["reason"] = detail
    if proof is None:
        provenance["lean"] = f"not stated for Lean: {detail_words}"
    rests = tuple(
        dict.fromkeys(
            [
                *(step.identity.fact_id for step in rewritten.steps),
                *(getattr(proof, "rests_on", ()) or ()),
                *condition_ids,
            ]
        )
    )
    row = Fact(
        id=identifier(f"{KIND}:passes"),
        kind=KIND,
        statement=_structural_words(rewritten),
        term=proof,
        status=status,
        decided_by=None if status is Status.ASSUMED else "interpreter",
        provenance=provenance,
        where=where,
        owner=owner,
        rests_on=rests,
    )
    return [row, *assignment, *kept_facts(rewritten, owner, identifier)]


def hoisted_facts(
    rewritten: Rewritten, owner: str, identifier: Any, where: str
) -> list[Fact]:
    """The rows of sums of tables kept once: reading them changes nothing; their f..."""
    from loopty.verify.dataflow import _stored
    from loopty.verify.unfolding import unfolded

    before = rewritten.steps[-1].after if rewritten.steps else rewritten.before
    after = rewritten.after
    array = rewritten.array
    listed = _listed([kept.name for kept in rewritten.kept])
    several = len(rewritten.kept) > 1
    counts = []
    stmt_id = rewritten.matches[0].stmt
    for kept in rewritten.kept:
        reads = sum(
            1
            for node in _subscripts(after.stmt(stmt_id).expr)
            if node.aggregate.name == kept.name
        )
        counts.append(f"{kept.name} in {reads} place{'s' if reads != 1 else ''}")
    words = (
        f"keep=({', '.join(kept.name for kept in rewritten.kept)}): {listed} "
        f"{'are' if several else 'is'} computed once, before {array}, over the "
        f"indices {'each reads' if several else 'it reads'}, and {array} reads "
        f"{'them where their sums were' if several else 'it where its sum was'} "
        f"({_listed(counts)}): what {array} stores is unchanged"
    )
    stored = _stored(after, owner)
    post = _conjunction(statement_claims(before, (array,)))
    found = unfolded(dataclasses.replace(after, post=post), stored.equations, [])
    provenance: dict[str, Any] = {}
    proof = None
    assignment: tuple[Fact, ...] = ()
    if isinstance(found, str):
        provenance["lean"] = f"not stated for Lean: {found}"
    else:
        proof, used, provenance["proof"] = found
        needed = {name for hypothesis in used for name in hypothesis.rests_on}
        facts = sorted(
            (fact for fact in stored.facts.values() if fact.id in needed),
            key=lambda fact: fact.id,
        )
        renamed = {
            fact.id: identifier(f"{fact.kind}:{fact.provenance.get('array', k)}")
            for k, fact in enumerate(facts)
        }
        assignment = tuple(
            dataclasses.replace(fact, id=renamed[fact.id], owner=owner)
            for fact in facts
        )
        proof = dataclasses.replace(
            proof, rests_on=tuple(renamed.get(fact, fact) for fact in proof.rests_on)
        )
    agreed, detail = _drawn_terms(
        before, after, array, f"keep=({', '.join(k.name for k in rewritten.kept)})"
    )
    status = (
        Status.TESTED
        if agreed
        else Status.REFUTED
        if agreed is False
        else Status.ASSUMED
    )
    provenance["detail"] = detail
    if agreed is False:
        provenance["reason"] = (
            f"{rewritten.text}: reading the kept tables does not leave what the "
            f"statement stored; {detail}"
        )
    elif agreed is None:
        provenance["reason"] = detail
    row = Fact(
        id=identifier(f"{KIND}:kept"),
        kind=KIND,
        statement=words,
        term=proof,
        status=status,
        decided_by=None if status is Status.ASSUMED else "interpreter",
        provenance=provenance,
        where=where,
        owner=owner,
        rests_on=tuple(getattr(proof, "rests_on", ()) or ()),
    )
    return [row, *assignment, *kept_facts(rewritten, owner, identifier)]


def _subscripts(expr: Any) -> list[Any]:
    """Every array read in ``expr``, in loopty's sums too."""
    out: list[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, Reduction):
            visit(node.body)
        elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            out.append(node)
            visit(node.index)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    visit(expr)
    return out


def kept_facts(rewritten: Rewritten, owner: str, identifier: Any) -> list[Fact]:
    """The kept arrays' facts: in bounds, distinct writes, and stored before read."""
    if not rewritten.kept:
        return []
    from loopty.verify.oracle import settle
    from loopty.verify.typing import (
        in_bounds_facts,
        kernel_definedness_facts,
        write_disjointness_facts,
    )

    after = rewritten.after
    view = dataclasses.replace(
        after, params=(*after.params, *after.temporaries), temporaries=()
    )
    stmts = {kept.stmt for kept in rewritten.kept}
    arrays = {kept.name for kept in rewritten.kept}
    rewritten_stmts = {match.stmt for match in rewritten.matches}
    found: list[Fact] = []
    for fact in in_bounds_facts(view, owner):
        statement = fact.provenance.get("statement")
        access = str(fact.provenance.get("access", ""))
        if statement in stmts or (
            statement in rewritten_stmts and access.split("[", 1)[0] in arrays
        ):
            found.append(fact)
    for fact in write_disjointness_facts(view, owner):
        if fact.provenance.get("statement") in stmts:
            found.append(fact)
    for fact in kernel_definedness_facts(view, owner):
        if fact.provenance.get("array") in arrays:
            found.append(fact)
    return [
        settle(dataclasses.replace(fact, id=identifier(f"kept:{fact.kind}:{k}")))
        for k, fact in enumerate(found)
    ]
