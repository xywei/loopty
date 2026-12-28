"""Rewrite equality fact generation and data-condition checking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from lanky.ledger import Fact, Status
from lanky.terms import render

from loopty.ir.term import Term

from .conditions import failing_point
from .identities import KIND, Condition, _respelled
from .rewrite import MathRewrite, Rewritten, Step, _listed, _over_words


def _drawn_equal(
    rewritten: Rewritten,
    step: Step,
    seed: int = 0,
    arguments: Mapping[str, Any] | None = None,
) -> tuple[bool | None, str]:
    """``T == T'`` at drawn inputs, on the interpreter: agreed, differed or unknown."""
    conditions = _data_conditions(match.conditions for match in step.matches)
    return _drawn_terms(
        step.before,
        step.after,
        rewritten.array,
        f"{step.identity.name}",
        seed,
        conditions,
        _tables_at_hand(conditions, step.before, arguments),
    )


def _tables_at_hand(
    conditions: Sequence[Condition], term: Term, arguments: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The arrays the conditions on tables read, as the example inputs give them."""
    from loopty.verify.unfolding import _read

    constant = {name for name, _ in term.tables}
    names = {
        name
        for condition in conditions
        if condition.kind == "table"
        for name in _read(condition.claim)
        if name not in constant
    }
    if not names or arguments is None:
        return None
    return {name: arguments[name] for name in sorted(names) if name in arguments}


def _data_conditions(groups: Any) -> tuple[Condition, ...]:
    """The conditions on data among ``groups``, each once: what a draw has to meet."""
    from loopty.verify.hypotheses import structural_key

    out: dict[Any, Condition] = {}
    for conditions in groups:
        for condition in conditions:
            if condition.kind == "index":
                continue
            key = (
                condition.stmt,
                structural_key(condition.claim),
                structural_key(condition.over),
            )
            out.setdefault(key, condition)
    return tuple(out.values())


def _meets(conditions: Sequence[Condition], term: Term, arguments: Any) -> bool:
    """Whether a draw meets every condition at every point it is over."""
    given = {**dict(arguments), **dict(term.tables)}
    for condition in conditions:
        try:
            held, _detail = failing_point(condition, term, given)
        except Exception:  # noqa: BLE001 - a draw that cannot be shown to meet it
            return False
        if not held:
            return False
    return True


def _drawn_terms(
    before: Term,
    after: Term,
    array: str,
    what: str,
    seed: int = 0,
    conditions: Sequence[Condition] = (),
    tables: Mapping[str, Any] | None = None,
) -> tuple[bool | None, str]:
    """``before`` and ``after`` at drawn inputs agree in ``array``, on the interpr..."""
    from loopty.ir.interpret import InterpretError, interpret
    from loopty.verify.faithful import _NoSample, sample_arguments
    from loopty.verify.tolerance import disagreement, output_class

    exactness = output_class(before, array)
    if exactness == "exact":
        exactness = "approx"
    compared = 0
    outside = 0
    for draw in range(3):
        try:
            arguments, _sizes = sample_arguments(before, seed=seed + draw, given=tables)
        except _NoSample as exc:
            return None, f"no input could be drawn: {exc}"
        if conditions and not _meets(conditions, before, arguments):
            outside += 1
            continue
        try:
            first = interpret(before, _copied(arguments), limit=2_000_000)
            second = interpret(after, _copied(arguments), limit=2_000_000)
        except (InterpretError, ArithmeticError, ValueError, KeyError) as exc:
            return None, f"the terms could not be interpreted: {exc}"
        want, got = first.get(array), second.get(array)
        if want is None or got is None:
            continue
        want, got = np.asarray(want), np.asarray(got)
        with np.errstate(all="ignore"):
            # a cell where one side is finite and the other is not is a
            either = np.isfinite(want) | np.isfinite(got)
            differs = np.asarray(disagreement(got, want, exactness)) & either
        if differs.any():
            cell = tuple(int(k) for k in np.argwhere(differs)[0])
            return False, (
                f"at the inputs drawn with seed {seed + draw}, {array}{list(cell)} is "
                f"{want[cell]} before {what} and {got[cell]} after"
            )
        if either.any():
            # a draw where both sides left the float range everywhere compared
            # nothing, and is no evidence (Codex, #341)
            compared += 1
    if not compared:
        if outside:
            return None, (
                f"no drawn input was compared: {outside} broke a condition the "
                f"claims need, {_listed([c.shown for c in conditions])}"
            )
        return None, "no drawn input was compared"
    return True, f"{compared} drawn inputs agree at {exactness}"


def _copied(arguments: Mapping[str, Any]) -> dict[str, Any]:
    from loopty.verify.faithful import _copy

    return {name: _copy(value) for name, value in arguments.items()}


def _shortened(text: str, most: int = 72) -> str:
    return text if len(text) <= most else text[: most - 3] + "..."


def equality_facts(
    rewritten: Rewritten,
    owner: str,
    identifier: Any,
    where: str,
    condition_ids: Sequence[tuple[str, Condition]],
    arguments: Mapping[str, Any] | None = None,
) -> list[Fact]:
    """One row per theorem: over ℝ or ℂ, what the array stores is unchanged."""
    from loopty.verify.hypotheses import structural_key

    out = []
    for position, step in enumerate(rewritten.steps):
        identity = step.identity
        words = _equality_words(rewritten, step)
        term = MathRewrite(
            source=tuple(match.old for match in step.matches),
            target=tuple(match.new for match in step.matches),
            obligation="equal",
            step=step,
            owner=owner,
            label=words,
        )
        agreed, detail = _drawn_equal(rewritten, step, arguments=arguments)
        status = (
            Status.TESTED
            if agreed
            else Status.REFUTED
            if agreed is False
            else Status.ASSUMED
        )
        provenance: dict[str, Any] = {
            "theorem": identity.fact_id,
            "matches": len(step.matches),
            "detail": detail,
            "bindings": [
                ", ".join(f"{name} = {render(value)}" for name, value in match.sigma)
                for match in step.matches
            ],
        }
        if agreed is False:
            provenance["reason"] = (
                f"{rewritten.text}: the match of {identity.name} does not compute "
                f"what the kernel computes; {detail}"
            )
        if agreed is None:
            provenance["reason"] = detail
        keys = {
            structural_key(condition.claim)
            for match in step.matches
            for condition in match.conditions
        }
        rests = [
            identifier_
            for identifier_, condition in condition_ids
            if structural_key(condition.claim) in keys
            or (
                condition.read_equality
                and any(
                    m.stmt == condition.stmt
                    and any(c.read_equality for c in m.conditions)
                    for m in step.matches
                )
            )
        ]
        out.append(
            Fact(
                id=identifier(f"{KIND}:{position}:{identity.name}"),
                kind=KIND,
                statement=words,
                term=term,
                status=status,
                decided_by=None if status is Status.ASSUMED else "interpreter",
                provenance=provenance,
                where=where,
                owner=owner,
                rests_on=(identity.fact_id, *rests),
            )
        )
    return out


def _equality_words(rewritten: Rewritten, step: Step) -> str:
    """The row's statement, in the ledger's words."""
    from loopty.verify.hypotheses import held_under, structural_key

    identity = step.identity
    first = step.matches[0]
    kinds: dict[Any, Any] = {}
    for match in step.matches:
        kinds.setdefault(structural_key(match.stated), match)
    conditions = []
    seen: set[Any] = set()
    for match in step.matches:
        for condition in match.conditions:
            key = structural_key(condition.claim)
            if key not in seen and condition.kind != "index":
                seen.add(key)
                conditions.append(condition.shown)
    count = len(step.matches)
    places = "in 1 place" if count == 1 else f"in {count} places"
    phrase = identity.name.replace("_", " ")
    olds = []
    for match in kinds.values():
        stmt = step.before.stmt(match.stmt)
        spelled = tuple(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))
        olds.append(_shortened(render(_respelled(match.stated, spelled)), 48))
    if len(olds) == 1:
        from loopty.math import as_traced

        # As the kernel spells it: exp2(y), which a theorem states as
        # exp(y * log(2)) (loopty.math.as_stated).
        new = render(as_traced(first.replaced))
        becomes = f"becomes {new if len(new) <= 60 else f'its {phrase}'}"
        said = olds[0]
    else:
        becomes = (
            f"each become its {phrase}"
            if phrase.endswith("s")
            else f"become their {phrase}s"
        )
        said = _listed(olds[:2] + ([f"{len(olds) - 2} more"] if len(olds) > 2 else []))
    wherever = f" wherever {' and '.join(conditions)}" if conditions else ""
    cited = f"rewrite({rewritten.array}, by={identity.name})"
    under, _given = held_under(identity.theorem)
    if under:
        cited += f", {under}"
    return (
        f"{cited}: over "
        f"{_over_words(step.before, identity)}, what {rewritten.array} stores is "
        f"unchanged{wherever}: {said} {becomes}, {places}"
    )
