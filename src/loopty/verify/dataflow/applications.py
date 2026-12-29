"""Cited theorems applied to a kernel's postcondition and ledger facts."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import islpy as isl
from lanky.ir import LogicalAnd as _lanky_LogicalAnd
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import Real
from lanky.terms import (
    Comparison,
    Forall,
    LogicalNot,
    LogicalOr,
    Var,
    conjuncts,
    render,
)

from loopty.ir import flow
from loopty.ir.expr import COMPARISON_TYPES
from loopty.ir.term import ArrType, Term

from .theorems import (
    _codomain,
    _integral,
    _real,
    _real_value,
    applicable,
    exact,
    real_names,
    real_scalars,
)

# {{{ a cited theorem, applied to the postcondition

#: The kind of a fact a cited theorem gives a kernel, applied to its postcondition.
APPLIED = "by-theorem"

@dataclass(frozen=True)
class Application:
    """A cited theorem applied to a kernel's postcondition."""

    theorem: Any
    bindings: tuple[tuple[str, Any], ...]
    matched: tuple[tuple[int, int], ...]
    claim: Any
    conclusion: Any = None
    free: tuple[str, ...] = ()
    unmatched: tuple[str, ...] = ()
    reads: tuple[Any, ...] = ()


def theorem_applications(
    term: Term, theorems: Sequence[Any], given: Sequence[Any]
) -> list[Application]:
    """What each cited theorem gives the kernel, from its postcondition's conjuncts."""
    return [
        found
        for _theorem, found in theorem_outcomes(term, theorems, given)
        if isinstance(found, Application)
    ]


#: How far a match got before it was refused, for the nearest one's reason:
#: two families one array, a conclusion about no array the kernel writes, a
#: hypothesis about one that nothing matched, a binding nothing stands for, a
#: conclusion that rounds, one that cannot be stated, one that names more.
_STAGES = ("shared", "unwritten", "unmatched", "misfit", "rounds", "unstated", "names")


def _match_on_subdomain(term, matcher, hypothesis, given, bindings):
    """Infer family bindings, then check the universal instance on its domain."""
    from loopty.verify.hypotheses import (
        _apply,
        _bind,
        _names,
        discharge,
        free_in,
        substitute,
    )

    trial = dict(bindings)
    if matcher.match(hypothesis, given, trial, {}):
        bindings.update(trial)
        return True
    if not isinstance(hypothesis, Forall) or not isinstance(given, Forall):
        return False
    if any(
        len({v.name for v, _ in prop.binders}) != len(prop.binders)
        for prop in (hypothesis, given)
    ):
        return False
    if len(hypothesis.binders) != len(given.binders):
        return False
    trial = dict(bindings)
    bound = {}
    for (hvar, hsort), (gvar, gsort) in zip(
        hypothesis.binders, given.binders, strict=True
    ):
        # Even when the domains differ, a common extent may bind a theorem size.
        proposal = dict(trial)
        if matcher._match_sort(hsort, gsort, proposal, bound):
            trial = proposal
        bound[hvar.name] = gvar.name
    body_trial = dict(trial)
    same_body = matcher.match(hypothesis.body, given.body, body_trial, bound)
    if not same_body:
        if not isinstance(hypothesis.body, COMPARISON_TYPES) or not isinstance(
            given.body, COMPARISON_TYPES
        ):
            return False
        # Infer the operands first. The discharge below must establish the
        # actual comparison, including the direction and strictness.
        body_trial = dict(trial)
        template = Comparison(
            hypothesis.body.left, given.body.operator, hypothesis.body.right
        )
        if not matcher.match(template, given.body, body_trial, bound):
            return False
    trial = body_trial
    if (free_in(hypothesis) & (matcher.scalars | matcher.functions)) - trial.keys():
        return False
    wanted = _apply(hypothesis, trial, matcher.functions & trial.keys())
    names = _names(wanted) | _names(given) | set(flow.size_names(term))
    points = []
    for index in range(len(bound)):
        name = f"match_index_{index}"
        while name in names:
            name += "_"
        points.append(Var(name))
    sides = []
    bodies = []
    for prop in (wanted, given):
        instance = _bind(prop.binders, points)
        if instance is None:
            return False
        mapping, conditions = instance
        if prop.guard is not None:
            conditions.append(substitute(prop.guard, mapping))
        sides.append(_lanky_LogicalAnd(tuple(conditions)))
        bodies.append(substitute(prop.body, mapping))
    domain = isl.Set("{ [" + ", ".join(p.name for p in points) + "] }")
    sizes = set(flow.size_names(term))
    known = sizes | {
        name
        for name, typ in term.params
        if not isinstance(typ, ArrType) and _integral(typ)
    }
    inclusion = LogicalOr((LogicalNot(sides[0]), sides[1]))
    if not discharge(
        domain, inclusion, [], integral=(), known=known, nonneg=sizes
    ).decided:
        return False
    if not same_body:
        integral = {
            name
            for name, typ in term.params
            if isinstance(typ, ArrType) and _integral(typ.dtype)
        }
        implication = LogicalOr(
            (LogicalNot(sides[0]), LogicalNot(bodies[1]), bodies[0])
        )
        if not discharge(
            domain, implication, [], integral=integral, known=known, nonneg=sizes
        ).decided:
            return False
    bindings.update(trial)
    return True


def theorem_outcomes(
    term: Term, theorems: Sequence[Any], given: Sequence[Any]
) -> list[tuple[Any, Application | str]]:
    """Each cited theorem with what it gives the kernel, or why it gives nothing."""
    from lanky.prelude import FnType

    from loopty.verify.hypotheses import (
        _apply,
        _Matcher,
        _names,
        free_in,
        linear,
        structural_key,
    )

    sizes = set(flow.size_names(term))
    written = {stmt.assignee.array for stmt in term.stmts}
    given = list(given)
    reals = real_names(term)
    usable = [exact(part, reals) for part in given]
    have = {structural_key(part) for part in given}
    known = (
        {name for name, _ in term.params}
        | sizes
        | {name for name, _ in term.reflected}
        | (free_in(term.post) if term.post is not None else set())
    )
    from loopty.verify.claim_bounds import checked_reads

    checked = {}
    out: list[tuple[Any, Application | str]] = []
    for theorem in theorems:
        variables = dict(getattr(theorem, "variables", ()))
        functions = {
            name for name, sort in variables.items() if isinstance(sort, FnType)
        }
        matcher = _Matcher(functions, set(variables) - functions)
        named = list(getattr(theorem, "hypotheses", ()))
        hypotheses = [prop for _name, prop in named]
        goal = getattr(theorem, "goal", None)
        if goal is None or not hypotheses:
            out.append(
                (
                    theorem,
                    "it has no hypothesis for a conjunct of the postcondition to be",
                )
            )
            continue
        families = [_names(prop) & functions for prop in hypotheses]
        concluded = _names(goal) & functions
        reals_too = reals | {
            name for name, sort in variables.items() if _real(_codomain(sort))
        }
        best: list[Any] = [None]
        nearest: list[Any] = [None]

        def refused(sigma: dict[str, Any], matched: tuple) -> Any:
            """``None`` for a match that applies, else its stage and its words."""
            arrays = [sigma[name] for name in functions if name in sigma]
            # two families of a theorem are two arrays: one array standing
            # for both makes a claim about the array and itself
            if len(set(arrays)) != len(arrays):
                shared = next(a for a in arrays if arrays.count(a) > 1)
                both = [f for f in sorted(functions) if sigma.get(f) == shared]
                return 0, lambda: (
                    f"its {' and '.join(both)} would both be {shared}, and two of "
                    "its families are two arrays"
                )
            outputs = {name for name in functions if sigma.get(name) in written}
            if not outputs or not (concluded & outputs):
                return 1, lambda: (
                    f"its conclusion would be about no array {term.name} writes"
                )
            used = {k for k, _ in matched}
            missing = [
                k
                for k in range(len(hypotheses))
                if k not in used and families[k] & outputs
            ]
            if missing:
                return 2, partial(
                    _unmatched_words,
                    term,
                    named,
                    missing,
                    sigma,
                    functions,
                    given,
                    {position for _k, position in matched},
                )
            misfit = _misfit(term, written, sizes, variables, sigma, linear)
            if misfit is not None:
                return 3, lambda: misfit
            # the conclusion is about the reals, and says what the floats
            # hold only where the two readings agree
            free = functions - set(sigma)
            bound_reals = {
                sigma[name] for name in functions
                if name in sigma and _real(_codomain(variables[name]))
            }
            conclusion = _apply(goal, sigma, set(sigma) & functions)
            if not exact(conclusion, reals_too | bound_reals, free):
                return 4, lambda: (
                    f"its conclusion there, {render(conclusion)}, holds of the "
                    f"reals and not of the floats {term.name} computes, which round"
                )
            made = _applied_claim(
                term, theorem, variables, sigma, matched, set(sigma) & functions
            )
            if made is None:
                return 5, lambda: (
                    "its conclusion cannot be stated there: the sorts of the "
                    "variables nothing binds name one another"
                )
            claim, _conclusion, names = made
            extra = free_in(claim) - set(names) - known
            if extra:
                return 6, lambda: (
                    f"its conclusion there would name {', '.join(sorted(extra))}, "
                    f"which {term.name} does not"
                )
            key = structural_key(claim)
            if key not in checked:
                checked[key] = checked_reads(term, claim)
            if isinstance(reason := checked[key], str):
                return 7, lambda: reason
            return None

        def search(
            k: int, sigma: dict[str, Any], matched: tuple[tuple[int, int], ...]
        ) -> None:
            if best[0] is not None and len(matched) + len(hypotheses) - k <= len(
                best[0][1]
            ):
                return
            if k == len(hypotheses):
                if not matched or (
                    best[0] is not None and len(matched) <= len(best[0][1])
                ):
                    return
                why = refused(sigma, matched)
                if why is None:
                    best[0] = (dict(sigma), matched)
                    return
                rank = (why[0], len(matched))
                if nearest[0] is None or rank > nearest[0][0]:
                    nearest[0] = (rank, why[1])
                return
            seen = set()
            for position, conjunct in enumerate(given):
                if not usable[position]:
                    continue
                trial = dict(sigma)
                if _match_on_subdomain(term, matcher, hypotheses[k], conjunct, trial):
                    key = tuple(
                        (name, structural_key(value))
                        for name, value in sorted(trial.items())
                    )
                    if key not in seen:
                        seen.add(key)
                        search(k + 1, trial, (*matched, (k, position)))
            search(k + 1, sigma, matched)

        search(0, {}, ())
        if best[0] is None:
            if nearest[0] is not None:
                out.append((theorem, nearest[0][1]()))
                continue
            out.append(
                (
                    theorem,
                    _nothing_matched(named, given, usable, matcher),
                )
            )
            continue
        sigma, matched = best[0]
        bound = {name for name in functions if name in sigma}
        made = _applied_claim(term, theorem, variables, sigma, matched, bound)
        assert made is not None
        claim, conclusion, free = made
        if structural_key(claim) in have:
            out.append(
                (
                    theorem,
                    f"its conclusion, {render(claim)}, is a conjunct of the "
                    "postcondition already",
                )
            )
            continue
        used = {k for k, _ in matched}
        out.append(
            (
                theorem,
                Application(
                    theorem,
                    tuple((name, sigma[name]) for name in variables if name in sigma),
                    matched,
                    claim,
                    conclusion,
                    free,
                    tuple(name for k, (name, _) in enumerate(named) if k not in used),
                    checked[structural_key(claim)],
                ),
            )
        )
    return out


def _unmatched_words(
    term: Term,
    named: Sequence[tuple[str, Any]],
    missing: Sequence[int],
    sigma: Mapping[str, Any],
    functions: Collection[str],
    given: Sequence[Any],
    taken: Collection[int],
) -> str:
    """``no conjunct of the postcondition is its hypothesis recurrence, ...``."""
    from loopty.verify.hypotheses import _apply, _names

    k = missing[0]
    name, prop = named[k]
    wanted = _apply(prop, sigma, set(sigma) & set(functions))
    arrays = {sigma[f] for f in _names(prop) & set(functions) if f in sigma}
    about = [
        position
        for position, conjunct in enumerate(given)
        if arrays & _names(conjunct)
    ]
    others = [position for position in about if position not in taken]
    words = (
        f"no conjunct of the postcondition of {term.name} is its hypothesis "
        f"{name}, {render(wanted)}"
    )
    if others or about:
        words += f"; the nearest is {render(given[(others or about)[0]])}"
    rest = [named[j][0] for j in missing[1:]]
    if rest:
        words += f"; nor is any its {' or '.join(rest)}"
    return words


def _nothing_matched(
    named: Sequence[tuple[str, Any]],
    given: Sequence[Any],
    usable: Sequence[bool],
    matcher: Any,
) -> str:
    """Why no hypothesis of a theorem matched a conjunct of the postcondition."""
    for name, prop in named:
        for position, conjunct in enumerate(given):
            if usable[position]:
                continue
            if matcher.match(prop, conjunct, {}, {}):
                return (
                    f"the conjunct {render(conjunct)} would be its hypothesis "
                    f"{name}, and it is about reals and rounds in floating point, "
                    "so a claim about the reals is not given it"
                )
    if len(named) == 1:
        ((name, prop),) = named
        return (
            f"no conjunct of the postcondition is its hypothesis {name}, "
            f"{render(prop)}"
        )
    names = ", ".join(name for name, _ in named)
    return f"no conjunct of the postcondition is any of its hypotheses, {names}"


def _misfit(
    term: Term,
    written: set[str],
    sizes: set[str],
    variables: Mapping[str, Any],
    sigma: Mapping[str, Any],
    linear: Any,
) -> str | None:
    """Why a binding is not one the theorem may be taken at, or ``None``."""
    from lanky.prelude import FnType

    reals = real_scalars(term)
    types = dict(term.params)
    integral = set(sizes) | {
        name
        for name, typ in term.params
        if not isinstance(typ, ArrType) and _integral(typ)
    }
    for name, sort in variables.items():
        if name not in sigma:
            continue
        value = sigma[name]
        shown = value if isinstance(value, str) else render(value)
        if isinstance(sort, FnType):
            rank, codomain = 0, sort
            while isinstance(codomain, FnType):
                rank += 1
                codomain = codomain.codomain
            typ = types.get(value)
            if not isinstance(typ, ArrType):
                return (
                    f"its {name} would be {shown}, which is no array of {term.name}'s"
                )
            if typ.ndim != rank:
                return (
                    f"its {name} takes {rank} arguments, and {shown}, which it "
                    f"would be, has {typ.ndim} axes"
                )
            why = applicable(term, written, value, codomain)
            if why is not None:
                return f"its {name} would be {shown}, but {why}"
        elif getattr(sort, "name", None) == "Nat":
            form = linear(value)
            if form is None or form[1] < 0 or any(
                c < 0 or n not in sizes for n, c in form[0].items()
            ):
                return (
                    f"its natural {name} would be {shown}, which is no sum of "
                    f"{term.name}'s sizes that is never negative"
                )
        elif getattr(sort, "name", None) == "Int":
            form = linear(value)
            if form is None or any(n not in integral for n in form[0]):
                return (
                    f"its integer {name} would be {shown}, which is no integer "
                    f"of {term.name}'s"
                )
        elif getattr(sort, "name", None) == "Real":
            if not _real_value(value, reals):
                return (
                    f"its real {name} would be {shown}, which is neither a real "
                    f"of {term.name}'s nor a number that reads as a real as its "
                    "float does"
                )
        else:
            return f"its {name} is of {sort}, which nothing of {term.name}'s stands for"
    return None


def _applied_claim(
    term: Term,
    theorem: Any,
    variables: Mapping[str, Any],
    sigma: Mapping[str, Any],
    matched: Sequence[tuple[int, int]],
    bound: set[str],
) -> tuple[Any, Any, tuple[str, ...]] | None:
    """The theorem's conclusion at the kernel's arrays, under what nothing matched."""
    from loopty.verify.hypotheses import (
        _apply,
        _apply_sort,
        _fresh,
        _names,
        _sort_terms,
    )

    taken = {name for name, _ in term.params} | set(term.sizes)
    for stmt in term.stmts:
        taken |= set(stmt.inames)
    left = [name for name in variables if name not in sigma]
    order: list[str] = []
    while left:
        ready = next(
            (
                name
                for name in left
                if not (_names(_sort_terms(variables[name])) - {name}) & set(left)
            ),
            None,
        )
        if ready is None:
            return None
        order.append(ready)
        left.remove(ready)
    renames: dict[str, Any] = {}
    binders = []
    for name in order:
        sort = variables[name]
        fresh = name if name not in taken else _fresh(name, taken)
        taken.add(fresh)
        if fresh != name:
            renames[name] = Var(fresh)
        binders.append((Var(fresh), sort))
    # a variable nothing bound is renamed, and a family bound is the array
    full = {**sigma, **renames}
    used = {k for k, _ in matched}
    hypotheses = [prop for _name, prop in getattr(theorem, "hypotheses", ())]
    rest = [
        _apply(prop, full, bound) for k, prop in enumerate(hypotheses) if k not in used
    ]
    goal = _apply(theorem.goal, full, bound)
    binders = [(var, _apply_sort(sort, full, bound)) for var, sort in binders]
    names = tuple(var.name for var, _ in binders)
    if not binders and not rest:
        return goal, goal, names
    guard = None
    if rest:
        guard = rest[0] if len(rest) == 1 else _lanky_LogicalAnd(tuple(rest))
    return Forall(tuple(binders), goal, guard), goal, names


@dataclass(frozen=True)
class Applied:
    """The claim a cited theorem gives a kernel, as the term of its fact, for Lean."""

    term: Term
    application: Application
    given: tuple[Any, ...]
    owner: str

    def lean_obligation(self) -> Any:
        """The part, stated from the theorem's term and the kernel's postcondition."""
        from loopty.verify.obligations import (
            Claim,
            _declined,
            _lanky_obligations,
            _obligation,
            cited,
        )

        lanky = _lanky_obligations()
        if not hasattr(lanky, "Application"):
            return _declined(
                "this lanky's Lean oracle applies no claim a hypothesis of a part "
                "is; lanky 0.3 does"
            )
        from lanky.prelude import FnType

        application = self.application
        sorts = {
            name: Real
            for name, typ in self.term.params
            if _real(typ.dtype if isinstance(typ, ArrType) else typ)
        }
        reals = bool(sorts) and "mathlib" in getattr(
            lanky.Part, "__dataclass_fields__", {}
        )
        if sorts and not reals:
            return _declined(
                "the claim is about real numbers, and this lanky states no part "
                "of Mathlib's"
            )
        # an array a family stands for has the family's values, which
        # applicable() checked its cells are: cnt of Nat is Int -> Nat, as the
        # theorem's family prints, so that Lean can apply the theorem to it
        variables = dict(getattr(application.theorem, "variables", ()))
        for name, value in application.bindings:
            sort = variables.get(name)
            if isinstance(sort, FnType) and isinstance(value, str):
                while isinstance(sort, FnType):
                    sort = sort.codomain
                sorts[value] = sort
        theorem_term = getattr(application.theorem, "term", None)
        if theorem_term is None:
            return _declined("the claim has no statement to apply")
        claim = Claim(self.term, sorts=sorts)
        claim.hypotheses.append(theorem_term)
        for _k, position in application.matched:
            claim.hypotheses.append(self.given[position])
        closed = claim.close(application.claim)
        guards = [render(part) for part in conjuncts(closed.guard)]
        try:
            index = guards.index(render(theorem_term))
        except ValueError:
            return _declined("the claim is no hypothesis of its own part")
        values = tuple(
            (name, Var(value) if isinstance(value, str) else value)
            for name, value in application.bindings
        )
        hints = lanky.Hints(applications=(lanky.Application(index, values),))
        name = getattr(application.theorem, "__name__", "theorem")
        extra = {"mathlib": True} if reals else {}
        part = lanky.Part(
            "applied",
            f"{name} applied to the postcondition of {self.term.name}",
            closed,
            hints,
            **extra,
            **cited(guards, (application.theorem,)),
        )
        parts = [part]
        for position, read in enumerate(application.reads, start=1):
            bound = read.obligation(self.term, position)
            if not isinstance(bound, lanky.Part):
                return bound
            parts.append(bound)
        return _obligation(
            parts,
            rests_on=(getattr(application.theorem, "fact_id", ""),),
        )

    def __str__(self) -> str:
        return render(self.application.claim)


def applied_statement(name: str, application: Application) -> str:
    """The ledger's words for an application: the theorem, for what, its conclusion."""
    from loopty.verify.hypotheses import held_under

    conclusion = application.conclusion
    if conclusion is None:
        conclusion = application.claim
    under, given = held_under(application.theorem)
    unmatched = [name for name in application.unmatched if name not in given]
    words = f"by {name} {under}" if under else f"by {name}"
    if application.free:
        words += f", for every {', '.join(application.free)}"
        if unmatched:
            words += f" with {' and '.join(unmatched)}"
    elif unmatched:
        words += f", given {' and '.join(unmatched)}"
    return f"{words}: {render(conclusion)}"


def application_facts(
    term: Term,
    theorems: Sequence[Any],
    post: Fact,
    owner: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[Fact]:
    """One fact per claim a cited theorem gives (:func:`theorem_applications`)."""
    from loopty.verify.hypotheses import free_in

    if term.post is None:
        return []
    given = list(conjuncts(term.post))
    out = []
    for application in theorem_applications(term, theorems, given):
        theorem = application.theorem
        name = getattr(theorem, "__name__", "theorem")
        identifier = getattr(theorem, "fact_id", name)
        bindings = ", ".join(
            f"{var} = {value if isinstance(value, str) else render(value)}"
            for var, value in application.bindings
        )
        numeric = (
            {"numeric_domain": "real numbers"}
            if real_names(term).intersection(free_in(application.claim)) else {}
        )
        out.append(
            Fact(
                id=fact_id(APPLIED, owner, module=module, line=line, detail=identifier),
                kind=APPLIED,
                statement=applied_statement(name, application),
                term=Applied(term, application, tuple(given), owner),
                status=Status.DECIDED,
                decided_by="claim",
                provenance={
                    "theorem": identifier,
                    **numeric,
                    "bindings": bindings,
                    "matched": [
                        render(given[position]) for _k, position in application.matched
                    ],
                    "rule": (
                        f"the hypotheses of {name} it matched are conjuncts of the "
                        f"postcondition of {term.name}, so its conclusion holds at "
                        f"{bindings}"
                    ),
                },
                where=post.where,
                owner=owner,
                rests_on=(identifier, post.id),
            )
        )
    return out


def unapplied_facts(
    term: Term,
    theorems: Sequence[Any],
    post: Fact | None,
    owner: str,
    *,
    raised: Mapping[int, str] | None = None,
    module: str | None = None,
    line: int | None = None,
    where: str = "",
) -> list[Fact]:
    """A row for each cited theorem that gives the kernel nothing, with why (#234)."""
    from loopty.verify.summands import _identity, _series_theorem

    raised = dict(raised or {})
    outcomes: dict[int, Any] = {}
    if post is not None and post.status is not Status.REFUTED and term.post is not None:
        pending = [theorem for theorem in theorems if id(theorem) not in raised]
        try:
            given = list(conjuncts(term.post))
            for theorem, found in theorem_outcomes(term, pending, given):
                outcomes[id(theorem)] = found
        except Exception as exc:  # noqa: BLE001 - said as the exception
            for theorem in pending:
                raised[id(theorem)] = (
                    f"matching its hypotheses raised {type(exc).__name__}: {exc}"
                )
    out = []
    for theorem in theorems:
        name = getattr(theorem, "__name__", "theorem")
        identifier = getattr(theorem, "fact_id", name)
        series = _series_theorem(theorem)
        reasons = []
        if id(theorem) in raised:
            reasons.append(raised[id(theorem)])
        elif _identity(theorem) is not None:
            reasons.append(
                "it is an identity, which puts a series claim's terms in the "
                f"kernel's spelling, and no series {term.name} adds is read with it"
            )
        else:
            if series is not None:
                reasons.append(
                    f"no sum of {term.name} adds the terms of its series "
                    f"{series.family}({series.binder.name})"
                )
            if post is None or term.post is None:
                if series is None:
                    reasons.append(
                        f"{term.name} has no postcondition whose conjuncts would be "
                        "its hypotheses"
                    )
            elif post.status is Status.REFUTED:
                reasons.append(
                    f"the postcondition of {term.name} is refuted, and a claim is "
                    "applied to one that holds"
                )
            else:
                found = outcomes.get(id(theorem))
                if isinstance(found, str):
                    reasons.append(found)
        if not reasons:
            continue
        why = "; and ".join(reasons)
        out.append(
            Fact(
                id=fact_id(APPLIED, owner, module=module, line=line, detail=identifier),
                kind=APPLIED,
                statement=f"{name}, which {term.name} cites, applies to it",
                term=None,
                status=Status.ASSUMED,
                provenance={
                    "theorem": identifier,
                    "unapplied": why,
                    "declined": f"{name} gives {term.name} nothing: {why}",
                },
                where=post.where if post is not None else where,
                owner=owner,
            )
        )
    return out


# }}}
