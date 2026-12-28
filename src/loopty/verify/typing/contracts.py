"""Postcondition, requirement, program definedness, and scoped bounds facts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import islpy as isl
from lanky.ledger import Fact, Status, fact_id
from lanky.terms import render

from loopty.ir import flow
from loopty.ir.term import ArrType, Term
from loopty.verify.obligations import Stated
from loopty.verify.oracle import Subset

from .common import (
    _access_text,
    _in_cells,
    _integral,
    _is_widened,
    _justified_by_type,
    _names,
    definedness_id,
    postcondition_id,
    requirement_id,
)


@dataclass(frozen=True)
class AfterCall:
    """A kernel's postcondition as the term of a fact: a claim about a call."""

    kernel: str
    claim: Any

    def __str__(self) -> str:
        return render(self.claim)


class RestatedPostcondition(AfterCall):
    """The callee owns the proof of a postcondition restated at its call."""

    def lean_obligation(self) -> Any:
        from lanky.obligations import Obligation

        return Obligation(
            declined=(
                f"this row restates the postcondition of {self.kernel} at its call. "
                f"See the postcondition row of {self.kernel} for its proof status"
            )
        )


def postcondition_statement(term: Term, claim: Any) -> str:
    """A postcondition as the ledger says it, and the tolerance its reals are taken to.
    """
    from loopty.verify.reals import statement

    return statement(term, claim)


def postcondition_facts(
    term: Term,
    owner: str,
    where: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[Fact]:
    """The return annotation as a fact, ``assumed`` until a run tests it."""
    if term.post is None:
        return []
    return [
        Fact(
            id=postcondition_id(owner, module=module, line=line),
            kind="postcondition",
            statement=postcondition_statement(term, term.post),
            term=AfterCall(term.name, term.post),
            status=Status.ASSUMED,
            provenance={"kernel": term.name},
            where=where,
            owner=owner,
        )
    ]


def _rests_on(hypotheses: Sequence[Any]) -> tuple[str, ...]:
    """The facts a set of hypotheses rests on, each once, in order."""
    return tuple(
        dict.fromkeys(fact for hypothesis in hypotheses for fact in hypothesis.rests_on)
    )


def requirement_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """One fact per requirement of a program's term."""
    facts: list[Fact] = []
    for requirement in term.requirements:
        identifier = requirement_id(
            owner,
            requirement.call,
            requirement.kind,
            requirement.param,
            module=module,
            line=line,
        )
        provenance: dict[str, Any] = {
            "label": (
                f"{owner}.{requirement.call}: {requirement.kind} {requirement.param}"
            ),
            "call": requirement.call,
            "kernel": requirement.kernel,
            "param": requirement.param,
            "array": requirement.array,
            "requirement": requirement.kind,
            "writer": requirement.writer,
            "offered": [hypothesis.source for hypothesis in requirement.offered],
        }
        if requirement.flag is not None:
            provenance["runtime_check"] = True
            provenance["passed_runtime_checks"] = [identifier]
        if requirement.decided:
            provenance["used"] = [h.source for h in requirement.used]
            statement = requirement.statement
            if requirement.flag is not None:
                # Decided under a fact no run bore out: checked all the same.
                provenance["reason"] = requirement.reason
                provenance["checked"] = (
                    f"the compiled program checks {requirement.array} before "
                    f"{requirement.call} and stops there if a cell fails: "
                    f"{requirement.message}"
                )
                statement = f"{statement} (checked when it runs)"
            facts.append(
                Fact(
                    id=identifier,
                    kind="requirement",
                    statement=statement,
                    term=requirement.question,
                    status=Status.ASSUMED,
                    provenance=provenance,
                    where=requirement.where,
                    owner=owner,
                    rests_on=_rests_on(requirement.used),
                )
            )
            continue
        provenance["reason"] = requirement.reason
        provenance["checked"] = (
            f"the compiled program checks {requirement.array} before "
            f"{requirement.call} and stops there if a cell fails: "
            f"{requirement.message}"
        )
        facts.append(
            Fact(
                id=identifier,
                kind="requirement",
                statement=f"{requirement.statement} (checked when it runs)",
                term=None,
                status=Status.ASSUMED,
                provenance=provenance,
                where=requirement.where,
                owner=owner,
            )
        )
    return facts


def definedness_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """Whether each edge through an array a program makes carries what is read."""
    flags = dict(term.checks)
    facts: list[Fact] = []
    for array, _typ in term.temporaries:
        if array in flags:
            continue
        writers: list[Any] = []
        calls: list[str] = []
        for scope in term.scopes:
            stmts = [term.stmt(stmt_id) for stmt_id in scope.statements]
            reading = [
                stmt
                for stmt in stmts
                if any(
                    name == array and kind in ("read", "acc")
                    for name, _indices, kind, _inames, _domain in (
                        flow.statement_accesses(stmt, term)
                    )
                )
            ]
            wrote = [stmt for stmt in stmts if stmt.assignee.array == array]
            if reading and writers:
                facts.append(
                    _definedness_fact(
                        term, owner, array, scope, writers, calls, reading, wrote,
                        module=module, line=line,
                    )
                )
            if wrote:
                writers.extend(wrote)
                if scope.call not in calls:
                    calls.append(scope.call)
    return facts


def _definedness_fact(
    term: Term,
    owner: str,
    array: str,
    scope: Any,
    writers: Sequence[Any],
    calls: Sequence[str],
    reading: Sequence[Any],
    own: Sequence[Any],
    *,
    module: str | None,
    line: int | None,
) -> Fact:
    """One fact of :func:`definedness_facts`: one call reading one array."""
    zeros = [stmt for stmt in term.stmts if stmt.id == f"{array}.zeros"]
    verdict = flow.definedness(term, array, writers, reading, own, zeros)
    stored_by = " or ".join(calls)
    provenance: dict[str, Any] = {
        "array": array,
        "call": scope.call,
        "writers": list(calls),
        "detail": verdict.detail,
    }
    identifier = definedness_id(owner, array, scope.call, module=module, line=line)
    statement = (
        f"every cell of {array} that {scope.call} reads, {stored_by} stored before it"
    )
    if verdict.ok is True:
        dims = term.array_types[array].ndim
        description = (
            f"cells of {array} that {scope.call} reads are cells {stored_by} stored"
        )
        if verdict.zeros is not None:
            statement = (
                f"every cell of {array} that {scope.call} reads is one {stored_by} "
                f"stored before it or one of the zeros {array} was made with"
            )
            description += f" or zeros {array} was made with"
            provenance["reason"] = verdict.detail
        return Fact(
            id=identifier,
            kind="definedness",
            statement=statement,
            term=Subset(
                verdict.read,
                verdict.stored,
                description,
                tuple(f"a{k}" for k in range(dims)),
                lean=_program_definedness_statement(
                    term,
                    array,
                    writers,
                    reading,
                    zeros if verdict.zeros is not None else (),
                ),
            ),
            status=Status.ASSUMED,
            provenance=provenance,
            where=scope.where,
            owner=owner,
        )
    if verdict.ok is False:
        cell = ", ".join(str(value) for value in verdict.witness or ())
        at = ", ".join(f"{name}={value}" for name, value in verdict.parameters)
        provenance["witness"] = verdict.witness
        provenance["witness_text"] = f"{array}[{cell}]" + (f" at {at}" if at else "")
        provenance["witness_params"] = dict(verdict.parameters)
        provenance["reason"] = (
            f"{verdict.detail}, so the read is of a cell nothing stored before "
            f"it: have {stored_by} store every cell {scope.call} reads"
        )
        return Fact(
            id=identifier,
            kind="definedness",
            statement=statement,
            term=None,
            status=Status.REFUTED,
            decided_by="isl",
            provenance=provenance,
            where=scope.where,
            owner=owner,
        )
    provenance["reason"] = verdict.detail
    return Fact(
        id=identifier,
        kind="definedness",
        statement=statement,
        term=None,
        status=Status.ASSUMED,
        provenance=provenance,
        where=scope.where,
        owner=owner,
    )


def _program_definedness_statement(
    term: Term,
    array: str,
    writers: Sequence[Any],
    reading: Sequence[Any],
    zeros: Sequence[Any],
) -> Any:
    """How Lean states a program's definedness fact, or ``None`` where it cannot."""
    from loopty.verify.obligations import (
        defined_obligation,
        stated_writers,
        written_before,
    )

    places = [
        (stmt, tuple(indices), inames, domain)
        for stmt in reading
        for name, indices, kind, inames, domain in flow.statement_accesses(stmt, term)
        if name == array and kind in ("read", "acc")
    ]
    # a write isl cannot list counts for nothing, as flow.definedness counts it
    stores = tuple(stated_writers(term, (*zeros, *writers)))
    try:
        found = written_before(term, array, stores, places)
    except Exception:  # noqa: BLE001 - a question isl cannot be asked is isl's
        found = None
    if found is None:
        return None
    return Stated(
        partial(
            defined_obligation,
            term,
            array,
            tuple(stores),
            tuple(places),
            tuple(tuple(per) for per in found[1]),
        )
    )


def scoped_in_bounds_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """In-bounds facts of a program's calls that hold where the calls are made."""
    from loopty.verify.hypotheses import discharge

    types = dict(term.params)
    types.update(term.temporaries)
    by_id = {stmt.id: stmt for stmt in term.stmts}
    sizes = flow.size_names(term)
    reflected = dict(term.reflected)
    integral = {
        name
        for name, typ in types.items()
        if isinstance(typ, ArrType) and _integral(typ.dtype)
    }
    known = set(term.sizes) | {
        name
        for name, typ in term.params
        if not isinstance(typ, ArrType) and _integral(typ)
    }
    guarded = {
        requirement_id(owner, req.call, req.kind, req.param, module=module, line=line)
        for req in term.requirements
        if req.flag is not None
    }
    stmt_name = _names(term)
    facts: list[Fact] = []
    for scope in term.scopes:
        for stmt_id in scope.statements:
            stmt = by_id.get(stmt_id)
            if stmt is None:
                continue
            listed: dict[tuple[str, str, str], list[Any]] = {}
            for array, indices, kind, inames, domain in flow.statement_accesses(
                stmt, term
            ):
                arrtype = types.get(array)
                if not isinstance(arrtype, ArrType) or any(arrtype.ragged):
                    continue
                if arrtype.domain is not None:
                    continue
                text = _access_text(array, indices)
                listed.setdefault((array, kind, text), []).append(
                    (tuple(indices), inames, domain)
                )
            for (array, kind, text), places in listed.items():
                if len(places) != 1:
                    continue
                ((indices, inames, domain),) = places
                arrtype = types[array]
                if _justified_by_type(indices, arrtype, types) is not None:
                    continue
                try:
                    relation = flow.access_relation(inames, domain, indices)
                except Exception:  # noqa: BLE001 - not a question to ask, then
                    continue
                if not _is_widened(relation, indices):
                    continue
                goal = _in_cells(indices, arrtype)
                if goal is None:
                    continue
                params = set(domain.get_var_names(isl.dim_type.param))
                outcome = discharge(
                    domain,
                    goal,
                    scope.hypotheses,
                    integral=integral,
                    known=known,
                    nonneg=set(sizes),
                    reflected={k: v for k, v in reflected.items() if k in params},
                    description=(
                        f"instances of {stmt_name(stmt.id)} at which {text} leaves "
                        f"{array} where the hypotheses used hold"
                    ),
                )
                if not outcome.decided:
                    continue
                facts.append(
                    Fact(
                        id=fact_id(
                            "in-bounds",
                            owner,
                            module=module,
                            line=line,
                            detail=f"{stmt.id}:{kind}:{text}",
                        ),
                        kind="in-bounds",
                        statement=(
                            f"{_access_text(array, stmt_name.spelled(stmt, *indices))} "
                            "is "
                            f"in bounds for every instance of {stmt_name(stmt.id)}, "
                            f"where {scope.call} is called at {scope.where}"
                        ),
                        term=outcome.question,
                        status=Status.ASSUMED,
                        provenance={
                            "access": text,
                            "statement": stmt.id,
                            "call": scope.call,
                            "passed_runtime_checks": [
                                item for item in _rests_on(outcome.used)
                                if item in guarded
                            ],
                            "used": [h.source for h in outcome.used],
                        },
                        where=stmt.where,
                        owner=owner,
                        rests_on=_rests_on(outcome.used),
                    )
                )
    return facts
