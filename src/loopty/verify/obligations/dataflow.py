"""Last-write, single-assignment, and program-level discharged obligations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import islpy as isl
from lanky.terms import Forall, LogicalNot, LogicalOr, conjuncts, render

from loopty.ir import flow
from loopty.ir.description import Unstatable, conjunction, disjunction
from loopty.ir.expr import ADD_TYPES, EXPR_NODE_TYPES
from loopty.ir.term import Stmt, Term
from loopty.verify.hypotheses import substitute

from .access import lexicographically_before
from .claim import (
    Claim,
    _affine,
    _cell,
    _described,
    _equal,
    _lanky_obligations,
    _names,
    _renamed,
    _said,
)
from .core import _declined, _obligation
from .ordering import _source_time


def last_write_obligation(
    term: Term, writers: Sequence[Stmt], pieces: Sequence[Any], verdict: Any
) -> Any:
    """Check selection, physical cell, source time, and coverage from the source."""

    lanky = _lanky_obligations()
    depth = flow.instance_space_depth(term)
    parts = []
    by_id = {w.id: w for w in writers}
    try:
        for k, piece in enumerate(pieces):
            last = by_id[piece.writer]
            base = Claim(term)
            cell = base.coordinates([v.name for v in piece.cell], "cell")
            env = dict(zip((v.name for v in piece.cell), cell, strict=True))
            x = [substitute(value, env) for value in piece.instance]
            guard = substitute(piece.guard, env)
            base.hypotheses.append(guard)
            source = _described(last.domain, f"the loops of {_said(term, last.id)}")
            actual = [_renamed(i, last.inames, x) for i in last.assignee.indices]
            parts.append(
                lanky.Part(
                    f"bound_{k}",
                    f"the selected instance of {_said(term, last.id)} stores this cell",
                    base.close(
                        conjunction([source.predicate(x), _equal(cell, actual)])
                    ),
                )
            )
            for j, other in enumerate(writers):
                claim = Claim(term)
                cell = claim.coordinates([v.name for v in piece.cell], "cell")
                env = dict(zip((v.name for v in piece.cell), cell, strict=True))
                x = [substitute(value, env) for value in piece.instance]
                claim.hypotheses.append(substitute(piece.guard, env))
                y = claim.coordinates(other.inames, "other")
                domain = _described(
                    other.domain, f"the loops of {_said(term, other.id)}"
                )
                claim.hypotheses.append(domain.predicate(y))
                claim.hypotheses.append(
                    _equal(
                        cell,
                        [_renamed(i, other.inames, y) for i in other.assignee.indices],
                    )
                )
                if other is last:
                    claim.hypotheses.append(LogicalNot(_equal(x, y)) if x else False)
                goal = lexicographically_before(
                    _source_time(other, depth, y), _source_time(last, depth, x)
                )
                parts.append(
                    lanky.Part(
                        f"last_{k}_{j}",
                        f"{_said(term, last.id)} stores the final value "
                        f"after any other write by {_said(term, other.id)}",
                        claim.close(goal),
                    )
                )
        for j, writer in enumerate(writers):
            claim = Claim(term)
            at = claim.coordinates(writer.inames, "writer")
            domain = _described(writer.domain, f"the loops of {_said(term, writer.id)}")
            claim.hypotheses.append(domain.predicate(at))
            cell = [_renamed(i, writer.inames, at) for i in writer.assignee.indices]
            covered = [
                substitute(
                    p.guard, dict(zip((v.name for v in p.cell), cell, strict=True))
                )
                for p in pieces
            ]
            parts.append(
                lanky.Part(
                    f"covered_{j}",
                    f"each cell of {_said(term, writer.id)} has a final writer",
                    claim.close(disjunction(covered)),
                )
            )
    except (Unstatable, isl.Error, KeyError, ValueError) as exc:
        return _declined(str(exc))
    return _obligation(parts, refuted=verdict.ok is False)


def single_assignment_obligation(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    places: Sequence[tuple],
    verdict: Any,
) -> Any:
    """No cell of ``array`` is stored twice, or read before its store."""
    lanky = _lanky_obligations()
    depth = flow.instance_space_depth(term)
    parts = []
    try:
        for k, first in enumerate(writers):
            for second in writers[k:]:
                claim = Claim(term)
                x = claim.coordinates(first.inames, "a")
                y = claim.coordinates(second.inames, "b")
                for stmt, coords in ((first, x), (second, y)):
                    domain = _described(
                        stmt.domain, f"the loops of {_said(term, stmt.id)}"
                    )
                    claim.hypotheses.append(domain.predicate(coords))
                if second is first:
                    # a statement without loops runs once: no two of its
                    # instances differ, a hypothesis False as written
                    claim.hypotheses.append(LogicalNot(_equal(x, y)) if x else False)
                goal = LogicalNot(
                    _equal(
                        [_renamed(i, first.inames, x) for i in first.assignee.indices],
                        [
                            _renamed(i, second.inames, y)
                            for i in second.assignee.indices
                        ],
                    )
                )
                label = (
                    f"two instances of {_said(term, first.id)} storing into {array}"
                    if second is first
                    else f"{_said(term, first.id)} and {_said(term, second.id)} "
                    f"storing into {array}"
                )
                parts.append(
                    lanky.Part(f"stores_{len(parts)}", label, claim.close(goal))
                )
        for stmt, indices, inames, domain in places:
            for writer in writers:
                claim = Claim(term)
                x = claim.coordinates(inames, "r")
                inner = claim.coordinates(stmt.inames[len(inames) :], "i")
                y = claim.coordinates(writer.inames, "w")
                loops = ", ".join(inames)
                described = _described(
                    domain, f"the loops {loops} of {_said(term, stmt.id)}"
                )
                claim.hypotheses.append(described.predicate(x))
                written = _described(
                    writer.domain, f"the loops of {_said(term, writer.id)}"
                )
                claim.hypotheses.append(written.predicate(y))
                if all(_affine(index) for index in indices):
                    claim.hypotheses.append(
                        _equal(
                            [_renamed(i, inames, x) for i in indices],
                            [
                                _renamed(i, writer.inames, y)
                                for i in writer.assignee.indices
                            ],
                        )
                    )
                at = [*x, *inner][: len(stmt.inames)]
                # strictly before: the instance that reads a cell and stores
                # it reads it first, as isl's lex_le counts it
                # (loopty.verify.dataflow); the positions both times hold as numbers
                # may settle it
                goal = lexicographically_before(
                    _source_time(writer, depth, y), _source_time(stmt, depth, at)
                )
                cell = _cell(term, stmt, array, indices)
                parts.append(
                    lanky.Part(
                        f"read_{len(parts)}",
                        f"{_said(term, writer.id)} storing the {cell} "
                        f"{_said(term, stmt.id)} reads, before it",
                        claim.close(goal),
                    )
                )
    except Unstatable as exc:
        return _declined(str(exc))
    if not parts:
        return _declined(f"no statement stores into {array}")
    return _obligation(parts, refuted=verdict.ok is False)


def conjunct_obligations(
    questions: Sequence[Any], labels: Sequence[str], verdict: Any
) -> Any:
    """A conjunction, each conjunct decided on its own: their parts, together."""
    from dataclasses import replace

    parts = []
    rests: list[str] = []
    for k, (question, label) in enumerate(zip(questions, labels, strict=True)):
        obligation = question.lean_obligation()
        if obligation is None or getattr(obligation, "declined", ""):
            reason = getattr(obligation, "declined", "") or "it is not stated for Lean"
            return _declined(f"the conjunct {label}: {reason}")
        for part in obligation.parts:
            name = f"conjunct_{k}"
            if len(obligation.parts) > 1:
                name = f"{name}_{part.name}"
            parts.append(replace(part, name=name, label=label))
        rests.extend(obligation.rests_on)
    return _obligation(
        parts, rests_on=tuple(dict.fromkeys(rests)), refuted=verdict.ok is False
    )


#: The term classes core Lean has no form for: a sum, an absolute value, an
#: elementary function and true division are Mathlib's.
_UNPRINTABLE = ("Sum", "Abs", "Elementary", "Quotient")


def _statable(
    expr: Any, arrays: frozenset[str], names: frozenset[str], reals: bool = False
) -> bool:
    """Whether ``expr`` is integer arithmetic over ``names`` and cells of ``arrays``."""
    found: dict[str, int] = {}
    try:
        _names(expr, found)
    except Unstatable:
        return False
    for name, arity in found.items():
        if arity and name not in arrays:
            return False
        if not arity and name not in names:
            return False

    def plain(node: Any) -> bool:
        if reals:
            if isinstance(node, complex) or type(node).__name__ in ("Sum", "Reduction"):
                return False
        elif isinstance(node, float | complex) or (
            type(node).__name__ in _UNPRINTABLE and not isinstance(node, ADD_TYPES)
        ):
            return False
        if isinstance(node, tuple | list):
            return all(plain(item) for item in node)
        if isinstance(node, Forall) or type(node).__name__ == "Exists":
            return plain(node.body) and (node.guard is None or plain(node.guard))
        if isinstance(node, EXPR_NODE_TYPES):
            from lanky.terms import init_args

            return all(plain(child) for child in init_args(node))
        return True

    return plain(expr)


#: The most instances of the hypotheses isl took that a part is given: each
#: is a ``have`` line, and the order of the rows a write keeps, by induction
#: over the run, takes four universals at the cells around the one written.
_MOST_INSTANCES = 32


def discharged_obligation(
    domain: Any,
    goal: Any,
    record: Sequence[tuple],
    integral: frozenset[str],
    known: frozenset[str],
    nonneg: frozenset[str],
    verdict: Any,
    sorts: tuple[tuple[str, Any], ...] = (),
) -> Any:
    """A claim isl decided under hypotheses
    (:func:`loopty.verify.hypotheses.discharge`)."""
    lanky = _lanky_obligations()
    real = dict(sorts)
    reals = bool(real) and "mathlib" in getattr(lanky.Part, "__dataclass_fields__", {})
    try:
        described = _described(domain, "the claim's domain")
        dims = tuple(domain.get_var_names(isl.dim_type.set))
        claims = [entry[2] for entry in record if entry[0] == "claim"]
        names = frozenset(known) | frozenset(dims)
        arrays = frozenset(integral)
        if reals:
            names |= frozenset(name for name in real if name not in integral)
            arrays |= frozenset(real)
        if not _statable(goal, arrays, names, reals=reals):
            return _declined(
                "the claim reads what is not integer arithmetic over integer "
                "arrays, which is stated for isl only"
                if not real
                else "the claim reads what neither core Lean nor Mathlib's dialect "
                "states as loopty reads it, which is stated for isl only"
            )
        claim = Claim(
            None,
            sizes=frozenset(nonneg),
            taken=names,
            sorts=dict(real) if reals else None,
        )
        coords = claim.coordinates(dims)
        claim.hypotheses.append(described.predicate(coords))
        under, goal = _split_guard(goal)
        claim.hypotheses.extend(under)
        for hypothesis in claims:
            for part in conjuncts(hypothesis):
                if _statable(part, arrays, names, reals=reals):
                    claim.hypotheses.append(part)
        term = claim.close(goal)
    except Unstatable as exc:
        return _declined(str(exc))
    uses_reals = reals and _reads_any(term, frozenset(real))
    guard = (
        [render(part) for part in conjuncts(term.guard)]
        if term.guard is not None
        else []
    )
    instances = []
    seen: set[tuple[int, tuple[str, ...]]] = set()
    for entry in record:
        if entry[0] != "instance" or len(instances) >= _MOST_INSTANCES:
            continue
        _kind, conjunct, values = entry
        try:
            position = guard.index(render(conjunct))
        except ValueError:
            continue
        # by their text: a term's == builds a proposition
        key = (position, tuple(render(value) for value in values))
        if key not in seen:
            seen.add(key)
            instances.append(lanky.Instance(position, tuple(values)))
    hints = lanky.Hints(instances=tuple(instances))
    extra = {"mathlib": True} if uses_reals else {}
    label = "the claim where the hypotheses hold"
    part = lanky.Part("claim", label, term, hints, **extra)
    return _obligation([part], refuted=verdict.ok is False)


def _split_guard(goal: Any) -> tuple[list[Any], Any]:
    """``¬g ∨ b`` as ``([g], b)``: a guarded claim's guard among the hypotheses."""
    if (
        isinstance(goal, LogicalOr)
        and len(goal.children) == 2
        and isinstance(goal.children[0], LogicalNot)
    ):
        return list(conjuncts(goal.children[0].child)), goal.children[1]
    return [], goal


def _reads_any(term: Any, names: frozenset[str]) -> bool:
    """Whether ``term`` mentions one of ``names``, bound or free."""
    found: dict[str, int] = {}
    try:
        _names(term, found)
    except Unstatable:
        return True
    binders = {var.name for var, _ in getattr(term, "binders", ())}
    return bool((set(found) | binders) & names)
