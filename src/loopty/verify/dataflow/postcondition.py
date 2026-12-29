"""Postcondition decision under stored equations and cited theorems."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import islpy as isl
from lanky.ir import LogicalAnd as _lanky_LogicalAnd
from lanky.ledger import Fact
from lanky.prelude import FinType, Real, Refined, Sort
from lanky.terms import Forall, LogicalNot, LogicalOr, conjuncts, render

from loopty.ir import flow
from loopty.ir.description import Description, Disjunct, describe
from loopty.ir.expr import COMPARISON_TYPES
from loopty.ir.term import ArrType, Hypothesis, Term
from loopty.verify.oracle import Empty

from .theorems import _integral, _real, exact, real_names, theorem_instances

# {{{ the postcondition, decided under them


@dataclass(frozen=True)
class Decision:
    """A postcondition isl decided under what the statements store."""

    question: Empty
    used: tuple[Hypothesis, ...]

    @property
    def rests_on(self) -> tuple[str, ...]:
        """The facts the hypotheses it used rest on, each once, in order."""
        return tuple(
            dict.fromkeys(
                fact for hypothesis in self.used for fact in hypothesis.rests_on
            )
        )


def scoped_real_postcondition(
    term: Term, tested: Fact, decided: Fact, theorems: Sequence[Any]
) -> list[Fact]:
    """Keep an ordered or theorem-derived real claim distinct from the IEEE claim."""
    from dataclasses import replace

    from loopty.verify.hypotheses import _names
    from loopty.verify.reals import _walk

    reals = real_names(term)
    if not reals.intersection(_names(term.post)):
        return [decided]
    uses_theorem = any(
        getattr(t, "fact_id", None) in decided.rests_on for t in theorems
    )
    orders = any(
        isinstance(node, COMPARISON_TYPES)
        and node.operator not in {"==", "!="}
        and reals.intersection(_names(node))
        for node in _walk(term.post)
    )
    if not orders and not uses_theorem:
        return [decided]
    # No real number represents NaN or infinity. A proof that used the order
    # or a theorem of the reals does not settle this claim on such input.
    return [
        tested,
        replace(
            decided, id="over-reals:" + decided.id, kind="real-postcondition",
            statement="Over finite real values, " + render(term.post),
            provenance={**decided.provenance, "numeric_domain": "real numbers"},
        ),
    ]


def decide_postcondition(
    term: Term,
    hypotheses: Sequence[Hypothesis],
    *,
    theorems: Sequence[Any] = (),
    entry: Sequence[Hypothesis] = (),
) -> Decision | str:
    """The postcondition decided conjunct by conjunct, or why it is not."""
    from loopty.verify.hypotheses import discharge, structural_key
    from loopty.verify.obligations import Stated

    if term.post is None:
        return "the kernel claims nothing"
    parts = list(conjuncts(term.post))
    sizes = flow.size_names(term)
    types = dict(term.params)
    types.update(term.temporaries)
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
    # what is real, which Lean states in Mathlib's dialect
    sorts = {
        name: Real
        for name, typ in types.items()
        if _real(typ.dtype if isinstance(typ, ArrType) else typ)
    }
    decided: dict[int, Any] = {}
    reasons: dict[int, str] = {}
    pending = list(range(len(parts)))
    offered = list(hypotheses)
    instances: dict[Any, Hypothesis] = {}
    # A new instance may match another theorem even if it decides no
    # postcondition conjunct by itself. Cap expanding chains of instances.
    rounds = min(32, 1 + len(parts) + len(theorems))
    for _round in range(rounds):
        for index in list(pending):
            stated = _claim(parts[index], term)
            if isinstance(stated, str):
                reasons[index] = stated
                pending.remove(index)
                continue
            domain, goal, reflected = stated
            outcome = discharge(
                domain,
                goal,
                offered,
                integral=integral,
                known=known,
                nonneg=set(sizes),
                reflected=reflected,
                description=(
                    f"points at which {term.name} leaves {render(parts[index])} false, "
                    "where what its statements store holds"
                ),
                atoms=True,
                sorts=sorts,
            )
            if outcome.decided:
                decided[index] = outcome
                pending.remove(index)
            else:
                reasons[index] = outcome.reason
        if not pending or not theorems:
            break
        # the conjuncts decided so far are hypotheses of a cited theorem,
        # those about reals where they read the same as reals (exact)
        reals = real_names(term)
        available = [
            Hypothesis(
                parts[index],
                f"the postcondition of {term.name}, its conjunct "
                f"{render(parts[index])}",
                rests_on=tuple(
                    dict.fromkeys(f for h in decided[index].used for f in h.rests_on)
                ),
                mentions=frozenset(),
            )
            for index in sorted(decided)
            if exact(parts[index], reals)
        ]
        found = theorem_instances(
            term, theorems, [*available, *entry, *instances.values()], hypotheses
        )
        # a theorem's conclusion is about the reals, and decides a conjunct
        # the floats are claimed of only where the two readings agree
        previous = len(instances)
        for instance in found:
            if exact(instance.claim, reals):
                instances.setdefault(structural_key(instance.claim), instance)
        if len(instances) == previous:
            break
        offered = [*hypotheses, *instances.values()]
    if pending or len(decided) != len(parts):
        missing = [index for index in range(len(parts)) if index not in decided]
        shown = "; ".join(
            f"{render(parts[index])}: {reasons.get(index, 'not decided')}"
            for index in missing[:2]
        )
        return f"what the statements store does not decide {shown}"
    used: list[Hypothesis] = []
    pieces = None
    questions = []
    for index in range(len(parts)):
        outcome = decided[index]
        for hypothesis in outcome.used:
            if not any(hypothesis is seen for seen in used):
                used.append(hypothesis)
        questions.append(outcome.question)
        piece = isl.UnionSet.from_set(
            outcome.question.obj.set_tuple_name(f"post{index}")
        )
        pieces = piece if pieces is None else pieces.union(piece)
    assert pieces is not None
    from loopty.verify.obligations import conjunct_obligations

    question = Empty(
        pieces,
        description=f"points at which {term.name} leaves its postcondition false",
        lean=Stated(
            partial(
                conjunct_obligations,
                tuple(questions),
                tuple(render(part) for part in parts),
            )
        ),
    )
    return Decision(question, tuple(used))


def _claim(
    conjunct: Any, term: Term, path_constraints: Sequence[str] = ()
) -> tuple[Any, Any, dict[str, Any]] | str:
    """A conjunct as isl asks it: its binders' domain, the claim, the cells it reflects.
    """
    from loopty.ir.idx import Reflections

    if isinstance(conjunct, Forall):
        binders = list(conjunct.binders)
        claims = [conjunct.body]
        under = list(conjuncts(conjunct.guard))
    else:
        binders = []
        claims = [conjunct]
        under = []
    dims = [var.name for var, _ in binders]
    table = term.reflections
    if isinstance(table, Reflections):
        table.reserve(dims)
    reflected: dict[str, Any] = {}
    constraints: list[str] = list(path_constraints)
    bounded: set[str] = set()
    for var, sort in binders:
        # a refinement's propositions are left out: the claim is then asked
        # over more points, which is harder, never easier
        base = sort
        while isinstance(base, Refined):
            base = base.base
        if isinstance(base, FinType):
            try:
                text = flow.expr_text(base.bound, None, reflected, table)
            except Exception:  # noqa: BLE001 - a bound isl cannot read
                return f"isl cannot read the bound {render(base.bound)} of {var.name}"
            constraints.append(f"0 <= {var.name} < {text}")
            bounded.add(var.name)
        elif isinstance(base, Sort) and base.name == "Nat":
            constraints.append(f"{var.name} >= 0")
        elif isinstance(base, Sort) and base.name == "Int":
            continue
        else:
            return (
                f"the postcondition quantifies {var.name} over {sort}, which isl cannot"
            )
    sizes = flow.size_names(term)
    free: set[str] = set()
    for text in constraints:
        free |= flow.free_names(text)
    params = sorted(free - set(dims))
    nonneg = [name for name in params if name in sizes or name in reflected]
    domain = isl.Set(flow._assemble(dims, constraints, params, set(nonneg)))
    domain = describe(
        domain,
        Description(
            dims=tuple(dims),
            disjuncts=(Disjunct(tuple(constraints), tuple(nonneg)),),
            reflected=tuple(reflected.items()),
        ),
    )
    goal = claims[0]
    if under:
        guard = under[0] if len(under) == 1 else _lanky_LogicalAnd(tuple(under))
        goal = LogicalOr((LogicalNot(guard), goal))
    return domain, goal, reflected

