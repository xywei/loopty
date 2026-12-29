"""Precompute and recompute verification facts, Lean rows, and compiled ULP checks."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from lanky.ledger import Fact, Status
from lanky.terms import Var, init_args

from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Reduction, Term
from loopty.verify.oracle import settle

from .rewrite import inline_term, same_statements, structural_check
from .selection import (
    Precomputed,
    Table,
    _key,
    _over_words,
    _shown,
)

#: The kind of the equality row: lanky's rewrite shape, as a math step's.
KIND = "rewrite"

#: The kind of the row about the compiled bits.
BITS = "precompute-bits"


def table_facts(
    after: Term,
    tables: Sequence[Table],
    owner: str,
    identifier: Any,
    where: str,
) -> list[Fact]:
    """The tables' facts: in bounds, filled once, filled before read, nothing writ..."""
    from loopty.verify.typing import in_bounds_facts

    names = {table.name for table in tables}
    fills = {table.stmt for table in tables}
    readers = {table.reader for table in tables}
    out: list[Fact] = []
    bounds: dict[str, list[str]] = {name: [] for name in names}
    try:
        found = in_bounds_facts(after, owner, include_temporaries=True)
    except Exception as exc:  # noqa: BLE001 - said as the reason
        found = []
        for table in tables:
            out.append(
                Fact(
                    id=identifier(f"in-bounds:{table.name}"),
                    kind="in-bounds",
                    statement=f"every read of {table.name} is a cell it has",
                    status=Status.ASSUMED,
                    provenance={"reason": f"in-bounds facts not stated: {exc}"},
                    where=where,
                    owner=owner,
                )
            )
            bounds[table.name].append(out[-1].id)
    for position, fact in enumerate(found):
        statement = fact.provenance.get("statement")
        access = str(fact.provenance.get("access", ""))
        array = access.split("[", 1)[0]
        if statement in fills or (statement in readers and array in names):
            fact = settle(
                dataclasses.replace(fact, id=identifier(f"in-bounds:{position}"))
            )
            out.append(fact)
            if array in names:
                bounds[array].append(fact.id)
    written = {stmt.assignee.array for stmt in after.stmts}

    def status_of(problem: str | None, unknown: str | None) -> Status:
        if problem is not None:
            return Status.REFUTED
        return Status.ASSUMED if unknown is not None else Status.DECIDED

    def why(problem: str | None, unknown: str | None) -> dict[str, str]:
        reason = problem if problem is not None else unknown
        return {} if reason is None else {"reason": reason}

    for table in tables:
        loops = ", ".join(table.spelled)
        single, defined, unknown = _fill_problems(after, table)
        status = status_of(single, None)
        out.append(
            Fact(
                id=identifier(f"single-assignment:{table.name}"),
                kind="single-assignment",
                statement=(
                    f"no cell of {table.name} is stored twice: its fill stores "
                    f"{table.name}[{loops}] once at every {loops}"
                ),
                status=status,
                decided_by="loopty",
                provenance={
                    "array": table.name,
                    "check": (
                        "the term read again: one statement stores the table, an "
                        "assignment whose loops are the table's, each once, and "
                        "whose subscript is those loops in order"
                    ),
                    "trust_class": "decision-procedure",
                    **why(single, None),
                },
                where=where,
                owner=owner,
            )
        )
        status = status_of(defined, unknown)
        out.append(
            Fact(
                id=identifier(f"definedness:{table.name}"),
                kind="definedness",
                statement=(
                    f"every cell of {table.name} a statement reads, its fill stored "
                    "before: the fill stores every cell of the table's box, in a "
                    "block before the statements that read it"
                ),
                status=status,
                decided_by=None if status is Status.ASSUMED else "loopty",
                provenance={
                    "array": table.name,
                    "check": (
                        "the term read again: the fill has no guard, its domain "
                        "holds the table's box (isl), and every statement that "
                        "reads the table is in a block after the fill's"
                    ),
                    "trust_class": "decision-procedure",
                    **why(defined, unknown),
                },
                where=where,
                owner=owner,
                rests_on=tuple(bounds[table.name]),
            )
        )
        reads = sorted({node.aggregate.name for node in _subscript_nodes(table.fill)})
        clobbered = sorted(set(reads) & written)
        out.append(
            Fact(
                id=identifier(f"monotone:{table.name}"),
                kind="monotone",
                statement=(
                    f"nothing writes what the fill of {table.name} reads"
                    + (f" ({', '.join(reads)})" if reads else "")
                    + " between the fill and a read of it"
                ),
                status=Status.REFUTED if clobbered else Status.DECIDED,
                decided_by="loopty",
                provenance={
                    "array": table.name,
                    "check": "the fill reads only arrays no statement writes",
                    "trust_class": "decision-procedure",
                    **(
                        {"reason": f"{', '.join(clobbered)} is written"}
                        if clobbered
                        else {}
                    ),
                },
                where=where,
                owner=owner,
            )
        )
    return out


def _fill_problems(
    after: Term, table: Table
) -> tuple[str | None, str | None, str | None]:
    """What the term after a precompute shows against a table's two facts."""
    from loopty.ir.flow import domain_set

    stores = [stmt for stmt in after.stmts if stmt.assignee.array == table.name]
    if len(stores) != 1 or stores[0].id != table.stmt:
        found = (
            f"{len(stores)} statements store {table.name}, where its fill "
            f"{table.stmt} is to be the one"
        )
        return found, found, None
    fill = stores[0]
    loops = tuple(table.loops)
    single = None
    if fill.kind != "assign":
        single = f"the fill of {table.name} accumulates"
    elif len(set(loops)) != len(loops) or tuple(fill.inames) != loops:
        single = (
            f"the fill of {table.name} runs over {', '.join(fill.inames)}, not "
            f"over {', '.join(loops)}, each once"
        )
    elif [_key(index) for index in fill.assignee.indices] != [
        _key(Var(loop)) for loop in loops
    ]:
        single = f"the fill's subscript of {table.name} is not its loops in order"
    defined = None
    unknown = None
    if fill.guard is not None:
        defined = f"the fill of {table.name} has a guard"
    else:
        try:
            box = domain_set(loops, table.shape, reflections=after.reflections)
            if not box.is_subset(fill.domain):
                defined = f"the fill of {table.name} does not run over its whole box"
        except Exception as exc:  # noqa: BLE001 - said as the reason
            unknown = f"isl did not compare the fill's domain with the box: {exc}"
    if defined is None:
        position = after.stmts.index(fill)
        first = fill.order[0] if fill.order else None
        for at, stmt in enumerate(after.stmts):
            if stmt is fill or not any(
                node.aggregate.name == table.name
                for node in _subscript_nodes((stmt.expr, stmt.guard))
            ):
                continue
            ahead = (
                stmt.order[0] > first
                if first is not None and stmt.order
                else at > position
            )
            if not ahead:
                defined = (
                    f"{stmt.text or stmt.id} reads {table.name} in a block not after "
                    "its fill's"
                )
                break
    return single, defined, unknown


def _subscript_nodes(expr: Any) -> list[Any]:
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


def _lean_term(before: Term, after: Term, array: str, owner: str, identifier: Any):
    """The equality for Lean, by unfolding the tables, and the facts it rests on."""
    from loopty.math import as_stated
    from loopty.verify.dataflow import _stored
    from loopty.verify.rewriting import _conjunction, statement_claims
    from loopty.verify.unfolding import unfolded

    try:
        stored = _stored(after, owner)
        post = _conjunction(statement_claims(before, (array,)))
        # what the statements store, in the theorems' spelling as the goal is
        equations = [
            dataclasses.replace(hypothesis, claim=as_stated(hypothesis.claim))
            for hypothesis in stored.equations
        ]
        found = unfolded(dataclasses.replace(after, post=post), equations, [])
    except Exception as exc:  # noqa: BLE001 - said as the reason
        return None, (), f"not stated for Lean: {exc}"
    if isinstance(found, str):
        return None, (), f"not stated for Lean: {found}"
    proof, used, words = found
    needed = {name for hypothesis in used for name in hypothesis.rests_on}
    facts = sorted(
        (fact for fact in stored.facts.values() if fact.id in needed),
        key=lambda fact: fact.id,
    )
    renamed = {
        fact.id: identifier(f"lean:{fact.kind}:{fact.provenance.get('array', k)}")
        for k, fact in enumerate(facts)
    }
    assignment = tuple(
        dataclasses.replace(fact, id=renamed[fact.id], owner=owner) for fact in facts
    )
    proof = dataclasses.replace(
        proof, rests_on=tuple(renamed.get(fact, fact) for fact in proof.rests_on)
    )
    return proof, assignment, words


def _equality_words(done: Precomputed) -> str:
    """``precompute(y, over=(cls, q, s)): G[c, q, s] holds ... : y is unchanged``."""
    parts = []
    reader = done.after.stmt(done.tables[0].reader) if done.tables else None
    for table in done.tables:
        loops = ", ".join(table.spelled)
        found = [
            node
            for node in _subscript_nodes(reader.expr if reader is not None else ())
            if node.aggregate.name == table.name
        ]
        cell = _shown(found[0]) if found else table.name
        parts.append(
            f"{table.name}[{loops}] holds {_shown(table.fill)} at every {loops}, and "
            f"{done.array} reads {cell} where it computed that"
            + (f" ({table.reads} places)" if table.reads > 1 else "")
        )
    over = _over_words([table.dtype for table in done.tables])
    return (
        f"{done.text}: "
        + "; ".join(parts)
        + f": what {done.array} stores is unchanged, over {over}"
    )


class PrecomputeRows:
    """The rows of one precompute, made when they are first asked for."""

    def __init__(
        self,
        done: Precomputed,
        before: Any,
        identifier: Any,
        where: str,
    ) -> None:
        self.done = done
        self.before = before
        self.identifier = identifier
        self.where = where
        self._rows: tuple[Fact, ...] | None = None
        self._bits: dict[str, Fact] = {}

    @property
    def tables(self) -> tuple[Table, ...]:
        return self.done.tables

    def facts(self, schedule: Any) -> tuple[Fact, ...]:
        if self._rows is None:
            self._rows = self._make()
        return (*self._rows, self.bits(schedule))

    def _make(self) -> tuple[Fact, ...]:
        done = self.done
        owner = done.before.name
        support = table_facts(
            done.after, done.tables, owner, self.identifier, self.where
        )
        proof, assignment, words = _lean_term(
            done.before, done.after, done.array, owner, self.identifier
        )
        difference = structural_check(done)
        provenance: dict[str, Any] = {
            "check": (
                "structural: every read of the tables replaced by what the fill "
                "stores there gives the statement as written, node for node"
            ),
            "trust_class": "decision-procedure",
            "tables": [table.name for table in done.tables],
        }
        if proof is None:
            provenance["lean"] = words
        else:
            provenance["proof"] = words
        if difference is not None:
            provenance["reason"] = (
                f"{done.text}: reading the tables does not give back the statement: "
                f"{difference}"
            )
        rests = (
            *(fact.id for fact in support),
            *(getattr(proof, "rests_on", ()) or ()),
        )
        row = Fact(
            id=self.identifier(f"{KIND}:tables"),
            kind=KIND,
            statement=_equality_words(done),
            term=proof,
            status=Status.REFUTED if difference is not None else Status.DECIDED,
            decided_by="loopty",
            provenance=provenance,
            where=self.where,
            owner=owner,
            rests_on=tuple(dict.fromkeys(rests)),
        )
        return (row, *support, *assignment)

    def bits(self, schedule: Any) -> Fact:
        """What the compiled code computes: the bits, or within roundoff."""
        key = schedule.key
        found = self._bits.get(key)
        if found is None:
            found = self._bits[key] = bits_fact(self, schedule)
        return found


def _stored_word(term: Term, array: str) -> str:
    """The IEEE name of the type the compiled code stores ``array`` in."""
    from loopty.ir.contract import compiled_storage

    typ = term.array_types.get(array)
    dtype = compiled_storage(typ.dtype) if typ is not None else None
    if dtype is None:
        return "stored"
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        return f"binary{8 * dtype.itemsize}"
    if dtype.kind == "c":
        return f"complex binary{4 * dtype.itemsize}"
    return dtype.name


def _ulps(got: np.ndarray, want: np.ndarray) -> float:
    """The largest difference of ``got`` from ``want``, in ``want``'s last places."""
    if not got.size or got.dtype.kind not in "fc":
        return 0.0
    difference = np.abs(got - want)
    real = np.abs(want).astype(np.finfo(want.dtype).dtype, copy=False)
    spacing = np.spacing(real)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(difference == 0, 0.0, difference / spacing)
    finite = ratio[np.isfinite(ratio)]
    return float(finite.max()) if finite.size else float("inf")


def bits_fact(rows: PrecomputeRows, schedule: Any) -> Fact:
    """The ``precompute-bits`` row of one schedule."""
    from loopty.backends.lower import allows_contraction

    done = rows.done
    owner = done.before.name
    names = ", ".join(table.name for table in done.tables)
    identifier = schedule._fact_id(BITS, schedule._steps, done.array, target=True)
    artifact = schedule.fact_id("compiled-artifact")
    stored = _stored_word(done.before, done.array)
    if not allows_contraction(schedule.term):
        return Fact(
            id=identifier,
            kind=BITS,
            statement=(
                f"the compiled {done.array} computes the {stored} values it computed "
                f"before {done.text}: each table stores its part in the type it is "
                f"computed in where it stands, a leading operand C computes first, "
                f"and the kernel is compiled without contraction"
            ),
            status=Status.DECIDED,
            decided_by="loopty",
            provenance={
                "tables": names,
                "trust_class": "decision-procedure",
                "check": "leading operands in their own type, contraction off",
            },
            where=rows.where,
            owner=owner,
            rests_on=(artifact,),
        )
    from loopty.verify.tolerance import ROUNDOFF, TOLERANCE_FLOOR

    # What is tested is what is said: the reassoc class's room at every
    statement = (
        f"the compiled {done.array} computes what it computed before {done.text} "
        f"to within roundoff on the example inputs: at every cell the two differ "
        f"by at most {ROUNDOFF:g} times the cell's magnitude plus "
        f"{TOLERANCE_FLOOR:g}, the room another rounding of the same arithmetic "
        f"needs (contraction is allowed, so a multiply-add at an edge of {names} "
        f"may round once where it rounded twice)"
    )
    from loopty.verify.rewriting import examples_of

    arguments = examples_of(schedule)
    if arguments is None:
        return Fact(
            id=identifier,
            kind=BITS,
            statement=statement,
            status=Status.ASSUMED,
            provenance={"reason": "no example inputs to compare the compiled runs on"},
            where=rows.where,
            owner=owner,
        )
    try:
        got = _compiled(schedule, arguments)[done.array]
        want = _compiled(rows.before, arguments)[done.array]
    except Exception as exc:  # noqa: BLE001 - said as the reason
        return Fact(
            id=identifier,
            kind=BITS,
            statement=statement,
            status=Status.ASSUMED,
            provenance={
                "reason": f"the compiled runs failed: {type(exc).__name__}: {exc}"
            },
            where=rows.where,
            owner=owner,
        )
    got, want = np.asarray(got), np.asarray(want)
    identical = (
        bool(
            got.shape == want.shape
            and np.array_equal(got.view(np.uint8), want.view(np.uint8))
        )
        if got.dtype == want.dtype
        else False
    )
    shapes = got.shape == want.shape
    difference = (
        float(np.max(np.abs(got - want))) if shapes and got.size else 0.0
    )
    ulps = _ulps(got, want) if shapes else float("inf")
    within = shapes and bool(
        np.all(np.abs(got - want) <= ROUNDOFF * (np.abs(want) + TOLERANCE_FLOOR))
    )
    detail = (
        "bit for bit on the example inputs"
        if identical
        else f"largest difference {difference:.3g}, {ulps:.3g} units in the last "
        "place, on the example inputs"
        if shapes
        else f"shapes {got.shape} and {want.shape} differ"
    )
    return Fact(
        id=identifier,
        kind=BITS,
        statement=statement,
        status=Status.TESTED if within else Status.REFUTED,
        decided_by="loopty-compiled",
        provenance={
            "detail": detail,
            "difference": difference,
            "max_ulps": ulps,
            "tolerance": f"{ROUNDOFF:g} * (|value| + {TOLERANCE_FLOOR:g})",
            "identical": identical,
            "cells": int(want.size),
            **({} if within else {"reason": f"{statement}: {detail}"}),
        },
        where=rows.where,
        owner=owner,
    )


def _compiled(schedule: Any, arguments: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """The arrays the compiled ``schedule`` writes, run on copies of ``arguments``."""
    from loopty.backends.executor import LoopyExecutor, _copy

    copies = {name: _copy(value) for name, value in arguments.items()}
    out = LoopyExecutor().run(schedule, **copies)
    return {name: np.array(value, copy=True) for name, value in out.items()}


class RecomputeRows:
    """The row of a recompute, ``substitute(fast.G)``: what was read is computed."""

    def __init__(
        self,
        before: Term,
        after: Term,
        tables: Sequence[Table],
        text: str,
        rests_on: Sequence[str],
        identifier: Any,
        where: str,
    ) -> None:
        self.before = before
        self.after = after
        self.tables = tuple(tables)
        self.text = text
        self.rests_on = tuple(rests_on)
        self.identifier = identifier
        self.where = where
        self._rows: tuple[Fact, ...] | None = None

    def facts(self, schedule: Any) -> tuple[Fact, ...]:
        if self._rows is None:
            self._rows = (self._row(),)
        return self._rows

    def _row(self) -> Fact:
        difference = same_statements(inline_term(self.before, self.tables), self.after)
        names = ", ".join(table.name for table in self.tables)
        reader = self.tables[0].reader if self.tables else "?"
        array = next(
            (stmt.assignee.array for stmt in self.after.stmts if stmt.id == reader),
            reader,
        )
        over = _over_words([table.dtype for table in self.tables])
        provenance: dict[str, Any] = {
            "check": (
                "structural: the term after the step is the term before it with "
                "every read of the tables replaced by what the fill stores there"
            ),
            "trust_class": "decision-procedure",
        }
        if difference is not None:
            provenance["reason"] = f"{self.text}: {difference}"
        return Fact(
            id=self.identifier(f"{KIND}:recompute"),
            kind=KIND,
            statement=(
                f"{self.text}: {array} computes {names}'s value where it read "
                f"{names}: what {array} stores is unchanged, over {over}"
            ),
            status=Status.REFUTED if difference is not None else Status.DECIDED,
            decided_by="loopty",
            provenance=provenance,
            where=self.where,
            owner=self.before.name,
            rests_on=self.rests_on,
        )
