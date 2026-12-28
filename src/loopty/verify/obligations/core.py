"""Stated obligations, citations, ISL-only markers, and counterexamples."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from lanky.prelude import FnType, Int
from lanky.terms import Comparison, LogicalNot, render

from loopty.ir.term import Term

from .claim import _lanky_obligations, _renamed
from .hints import shadow_hints


@dataclass(frozen=True)
class Stated:
    """How a fact is stated for Lean: a function of isl's verdict, kept on its question.
    """

    state: Callable[[Any], Any]
    rests_on: tuple[str, ...] = field(default=())

    def __call__(self, verdict: Any) -> Any:
        return self.state(verdict)


def _declined(reason: str) -> Any:
    """An obligation that says why there is nothing for Lean to check."""
    return _lanky_obligations().Obligation(declined=reason)


def cited(guards: Sequence[str], theorems: Sequence[Any]) -> dict[str, Any]:
    """The citations of a part that states ``theorems`` as hypotheses, as keywords."""
    lanky = _lanky_obligations()
    if "citations" not in getattr(lanky.Part, "__dataclass_fields__", {}):
        return {}
    make = _citation_maker(lanky)
    if make is None:
        return {}
    citations = []
    seen: set[int] = set()
    for theorem in theorems:
        identifier = getattr(theorem, "fact_id", "")
        statement = getattr(theorem, "term", None)
        if not identifier or statement is None:
            continue
        try:
            position = list(guards).index(render(statement))
        except ValueError:
            continue
        if position in seen:
            continue
        seen.add(position)
        citations.append(make(theorem, position, identifier))
    return {"citations": tuple(citations)} if citations else {}


def _citation_maker(lanky: Any) -> Any:
    """How this lanky names a part's hypothesis that restates a theorem, or ``None``."""
    try:
        from lanky.citations import Citation
    except ImportError:
        Citation = None  # noqa: N806 - the class, if this lanky has it
    fields = getattr(Citation, "__dataclass_fields__", {})
    if Citation is not None and "hypothesis" in fields:
        return lambda theorem, position, identifier: Citation(
            theorem, hypothesis=position
        )
    older = getattr(lanky, "Citation", None)
    if older is None:
        return None
    return lambda theorem, position, identifier: older(
        position, identifier, getattr(theorem, "__name__", "") or identifier
    )


#: Why a fact loopty states for isl only is not stated for Lean.
ISL_ONLY = (
    "loopty states this kind of fact for isl only, from sets isl computed, and "
    "not yet from its own description of the kernel"
)


@dataclass(frozen=True)
class IslOnly:
    """The claim of a fact isl decided from sets it computed, which Lean is not asked.
    """

    reason: str = ISL_ONLY

    def lean_obligation(self) -> Any:
        """Nothing for Lean to check, and why (see :mod:`lanky.obligations`)."""
        return _declined(self.reason)

    def __str__(self) -> str:
        return f"stated for isl only: {self.reason}"


#: Why a fact isl refuted, with no counterexample Lean can check, is not
#: offered to Lean as a claim.
REFUTED_UNSTATED = (
    "isl refuted it, and no counterexample to a part of it could be stated for "
    "Lean, so Lean is not asked to prove it"
)


def _obligation(
    parts: Sequence[Any],
    counterexample: Any = None,
    rests_on: Sequence[str] = (),
    refuted: bool = False,
    decider: str = "isl",
) -> Any:
    """The obligation of ``parts``; a refuted one is checked at its counterexample."""
    if refuted and counterexample is None:
        return _declined(REFUTED_UNSTATED)
    lanky = _lanky_obligations()
    if "fallback" in getattr(lanky.Part, "__dataclass_fields__", {}):
        # what isl finds only when Lean asks: the case splits of shadow_hints
        from dataclasses import replace

        parts = [
            part
            if part.fallback is not None
            else replace(part, fallback=partial(shadow_hints, part.term))
            for part in parts
        ]
    extra = {}
    if "stated_by" in getattr(lanky.Obligation, "__dataclass_fields__", {}):
        # who stated the parts, for the ledger's LEAN line
        extra["stated_by"] = "loopty"
    return lanky.Obligation(
        parts=tuple(parts),
        counterexample=counterexample,
        rests_on=tuple(rests_on),
        decider=decider,
        **extra,
    )


def _point(names: Sequence[str], values: Sequence[int]) -> dict[str, int]:
    return {name: int(value) for name, value in zip(names, values, strict=True)}


def _reflected_cells(
    term: Term, parameters: Mapping[str, int],
    inames: Sequence[str], coords: Sequence[Any],
) -> list[Any]:
    """The values isl used for reflected subscript expressions at a witness."""
    return [
        Comparison(_renamed(expr, inames, coords), "==", parameters[symbol])
        for symbol, expr in term.reflections.items() if symbol in parameters
    ]


def _counterexample(
    part: Any, point: Mapping[str, int], text: str, conditions: Sequence[Any] = ()
) -> Any:
    """A counterexample to ``part``, with a value for each of its variables."""
    counter = _lanky_obligations().Counterexample
    if any(isinstance(sort, FnType) for _, sort in part.term.binders):
        if "tables" not in counter.__dataclass_fields__:
            return None
        from loopty.verify.array_witness import sample_tables

        fixed = [
            Comparison(var, "==", point[var.name])
            for var, sort in part.term.binders if sort is Int and var.name in point
        ]
        found = sample_tables(part, (*fixed, *conditions, LogicalNot(part.term.body)))
        if found is None:
            return None
        scalars, tables = found
        return counter(part.name, scalars, text, tables=tables)
    values: dict[str, int] = {}
    for var, sort in part.term.binders:
        if sort is Int:
            values[var.name] = int(point.get(var.name, 0))
    return counter(part.name, values, text)
