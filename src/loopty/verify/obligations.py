"""loopty's facts stated for Lean: isl decides, Lean checks."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import islpy as isl
from lanky.ir import Add as _lanky_Add
from lanky.ir import FloorDiv as _lanky_FloorDiv
from lanky.ir import Product as _lanky_Product
from lanky.ir import Remainder as _lanky_Remainder
from lanky.ir import Var as _lanky_Var
from lanky.prelude import FinType, FnType, Int
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    Var,
    conjuncts,
    render,
)
from lanky.terms import Sum as LankySum

from loopty.ir import flow
from loopty.ir.description import (
    Description,
    Unstatable,
    conjunction,
    description_of,
    disjunction,
)
from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.source import as_spelled, is_check, is_zeros
from loopty.ir.term import Stmt, Term
from loopty.verify.hypotheses import _sort_terms, substitute

__all__ = [
    "ISL_ONLY",
    "Claim",
    "IslOnly",
    "Stated",
    "argument_obligation",
    "defined_obligation",
    "conjunct_obligations",
    "discharged_obligation",
    "disjoint_writes_obligation",
    "distinct_arguments_obligation",
    "element_sort_obligation",
    "in_bounds_obligation",
    "mixed_in_bounds_obligation",
    "offset_in_bounds_obligation",
    "cast_obligation",
    "layout_bounds_obligation",
    "layout_injective_obligation",
    "layout_onto_obligation",
    "layout_same_obligation",
    "lexicographically_before",
    "merged_obligation",
    "row_starts_obligation",
    "window_obligation",
    "ordering_obligation",
    "prove",
    "shadow_hints",
    "single_assignment_obligation",
    "stated_writers",
    "written_before",
]


def _lanky_obligations() -> Any:
    """lanky's obligation types, imported when Lean asks, never with loopty."""
    import lanky.obligations

    return lanky.obligations


# {{{ a closed claim: its variables, hypotheses and goal


def _names(expr: Any, out: dict[str, int], bound: frozenset[str] = frozenset()) -> None:
    """Collect the free names of ``expr``: a variable's arity is 0, an array's its rank.
    """

    def note(name: str, arity: int) -> None:
        if name in bound:
            return
        if out.get(name, arity) != arity:
            raise Unstatable(f"{name} is read both as a number and as an array")
        out[name] = arity

    if isinstance(expr, tuple | list):
        for item in expr:
            _names(item, out, bound)
        return
    if isinstance(expr, Forall | LankySum) or type(expr).__name__ == "Exists":
        # a binder's sort may name what is free, a size in Fin[n + 1] or in
        # Fn[Fin[n], Real], read with the binders before it bound; a sum
        # binds as a quantifier does
        inner = set(bound)
        for var, sort in expr.binders:
            _names(_sort_terms(sort), out, frozenset(inner))
            inner.add(var.name)
        _names(expr.body, out, frozenset(inner))
        if expr.guard is not None:
            _names(expr.guard, out, frozenset(inner))
        return
    if isinstance(expr, SUBSCRIPT_TYPES):
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        if isinstance(expr.aggregate, VAR_TYPES):
            note(expr.aggregate.name, len(index))
        else:
            _names(expr.aggregate, out, bound)
        _names(index, out, bound)
        return
    if isinstance(expr, CALL_TYPES):
        if isinstance(expr.function, VAR_TYPES):
            note(expr.function.name, len(expr.parameters))
        else:
            _names(expr.function, out, bound)
        _names(tuple(expr.parameters), out, bound)
        return
    if isinstance(expr, VAR_TYPES):
        note(expr.name, 0)
        return
    if isinstance(expr, EXPR_NODE_TYPES):
        from lanky.terms import init_args

        for child in init_args(expr):
            _names(child, out, bound)


def _array_sort(rank: int, element: Any = Int) -> Any:
    """``Int → Int → Int`` for a rank-two array: a cell is an integer atom."""
    sort: Any = element
    for _ in range(rank):
        sort = FnType(Int, sort)
    return sort


class Claim:
    """One part's term, built up: its coordinates, hypotheses, and goal."""

    def __init__(
        self,
        term: Term | None,
        sizes: frozenset[str] | None = None,
        taken: frozenset[str] = frozenset(),
        sorts: Mapping[str, Any] | None = None,
    ) -> None:
        self.term = term
        #: The sort of a name that is not an integer: a scalar's, or the
        #: cells' of an array, ``Real``; every other name is an ``Int``.
        self.sorts = dict(sorts or {})
        self.taken: set[str] = set(taken)
        if term is not None:
            self.sizes = flow.size_names(term) if sizes is None else sizes
            self.taken |= {name for name, _ in (*term.params, *term.temporaries)}
            self.taken |= set(term.sizes) | {name for name, _ in term.reflected}
            for stmt in term.stmts:
                self.taken |= set(stmt.inames)
        else:
            self.sizes = frozenset() if sizes is None else sizes
        self.coords: list[Var] = []
        self.hypotheses: list[Any] = []

    def fresh(self, stem: str) -> Var:
        """A variable named like ``stem`` and like nothing else the claim names."""
        name = stem
        while name in self.taken:
            name += "_"
        self.taken.add(name)
        return Var(name)

    def coordinates(self, inames: Sequence[str], tag: str = "") -> list[Var]:
        """Variables for one instance's loops: the loops' own names, or tagged."""
        out = []
        for iname in inames:
            if tag:
                var = self.fresh(f"{iname}_{tag}")
            else:
                var = Var(iname)
                self.taken.add(iname)
            out.append(var)
        self.coords.extend(out)
        return out

    def fresh_all(self, names: Sequence[str], tag: str) -> dict[str, Var]:
        """Fresh variables for the loops ``names``, which the goal binds."""
        return {name: self.fresh(f"{name}_{tag}") for name in names}

    def close(self, goal: Any) -> Forall:
        """The closed term: every variable, the hypotheses, the goal."""
        names: dict[str, int] = {}
        _names(self.hypotheses, names)
        _names(goal, names)
        own = [var.name for var in self.coords]
        others = sorted(name for name in names if name not in own)
        scalars = [name for name in others if names[name] == 0]
        arrays = [name for name in others if names[name] > 0]
        binders = [(Var(name), self.sorts.get(name, Int)) for name in scalars]
        binders += [
            (Var(name), _array_sort(names[name], self.sorts.get(name, Int)))
            for name in arrays
        ]
        binders += [(var, Int) for var in self.coords]
        sized = [
            Comparison(Var(name), ">=", 0) for name in scalars if name in self.sizes
        ]
        # each hypothesis once, conjunct by conjunct, ``x >= 0`` and ``0 <= x``
        # as one, and a size's non-negativity left out of the goal, where a
        # cell set repeats it
        seen: dict[str, Any] = {}
        for hypothesis in (*sized, *self.hypotheses):
            for part in conjuncts(hypothesis):
                if part is not True:
                    seen.setdefault(_oriented(part), part)
        if isinstance(goal, LogicalAnd):
            said = {_oriented(part) for part in sized}
            kept = [part for part in conjuncts(goal) if _oriented(part) not in said]
            goal = conjunction(kept)
        guard = conjunction(list(seen.values()))
        return Forall(tuple(binders), goal, None if guard is True else guard)


#: A comparison read the other way round: ``a >= b`` is ``b <= a``.
_FLIPPED = {">=": "<=", ">": "<"}


def _oriented(part: Any) -> str:
    """A conjunct's text, a comparison turned to ``<`` or ``<=``, to find it twice."""
    if isinstance(part, Comparison) and part.operator in _FLIPPED:
        part = Comparison(part.right, _FLIPPED[part.operator], part.left)
    return render(part)


def _equal(left: Sequence[Any], right: Sequence[Any]) -> Any:
    """``l0 = r0 ∧ l1 = r1 ∧ ...``."""
    pairs = zip(left, right, strict=True)
    return conjunction([Comparison(a, "==", b) for a, b in pairs])


def _described(domain: Any, what: str) -> Description:
    """The description loopty kept on ``domain``, or why there is none."""
    found = description_of(domain)
    if found is None:
        raise Unstatable(
            f"{what} is a set isl computed, which has no description of loopty's to "
            "state it from"
        )
    return found


def _said(term: Term, stmt_id: str) -> str:
    """A statement of ``term`` as a message names it: ``y[r] = ... (f.py:3)``."""
    from loopty.ir.handles import statement_names

    return statement_names(term)(stmt_id)


def _added(stmt: Stmt) -> bool:
    """Whether loopty added ``stmt``: the zeros a program makes an array with,
    or a check it puts before a call, whose loops no line of the source names."""
    return not stmt.text and (is_zeros(stmt.id) or is_check(stmt.id))


def _cell(term: Term, stmt: Stmt, array: str, indices: Sequence[Any]) -> str:
    """``R[box, a, b]``: a cell ``stmt`` reaches, with the loops the source names."""
    if _added(stmt):
        return f"a cell of {array}"
    spelled = as_spelled(stmt, *indices, binders=term.binders)
    return f"{array}[{', '.join(render(i) for i in spelled)}]"


def _renamed(expr: Any, inames: Sequence[str], coords: Sequence[Any]) -> Any:
    """``expr`` over the loops ``inames``, at the coordinates ``coords``."""
    mapping = {name: coord for name, coord in zip(inames, coords, strict=True)}
    return substitute(expr, mapping) if mapping else expr


def _affine(expr: Any) -> bool:
    """Whether isl reads ``expr`` exactly: no array read, no product of unknowns."""
    try:
        flow.expr_text(expr, None, None)
    except (flow.NonAffine, ValueError):
        return False
    return True


# }}}


# {{{ what a fact's question carries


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


# }}}


# {{{ in bounds


def in_bounds_obligation(
    term: Term,
    places: Sequence[tuple[tuple[Any, ...], tuple[str, ...], Any]],
    cells: Any,
    array: str,
    text: str,
    verdict: Any,
) -> Any:
    """The in-bounds fact of one access, one part per place it is made over."""
    try:
        cell_set = _described(cells, f"the cells of {array}")
        parts = []
        for k, (indices, inames, domain) in enumerate(places):
            claim = Claim(term)
            coords = claim.coordinates(inames)
            described = _described(domain, f"the loops {', '.join(inames)} of {text}")
            claim.hypotheses.append(described.predicate(coords))
            at = [_renamed(index, inames, coords) for index in indices]
            goal = cell_set.predicate(at, others=dict(zip(inames, coords, strict=True)))
            name = "in_bounds" if len(places) == 1 else f"in_bounds_{k}"
            label = f"{text} over the loops {', '.join(inames)}"
            parts.append(_lanky_obligations().Part(name, label, claim.close(goal)))
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok:
        counterexample = _reaching(term, places, verdict, parts, text)
    return _obligation(parts, counterexample, refuted=verdict.ok is False)


def _reaching(
    term: Term,
    places: Sequence[tuple[tuple[Any, ...], tuple[str, ...], Any]],
    verdict: Any,
    parts: Sequence[Any],
    text: str,
) -> Any:
    """The instance that reaches isl's cell outside the array, as a counterexample."""
    cell = verdict.witness
    parameters = dict(verdict.parameters or {})
    if cell is None:
        return None
    for (indices, inames, domain), part in zip(places, parts, strict=True):
        try:
            relation = flow.access_relation(inames, domain, indices)
            names = relation.get_var_names(isl.dim_type.param)
            for name, value in parameters.items():
                if name in names:
                    relation = relation.fix_val(
                        isl.dim_type.param,
                        names.index(name),
                        isl.Val.int_from_si(relation.get_ctx(), int(value)),
                    )
            for position, value in enumerate(cell):
                relation = relation.fix_val(
                    isl.dim_type.out,
                    position,
                    isl.Val.int_from_si(relation.get_ctx(), int(value)),
                )
            reached = relation.domain()
            if reached.is_empty():
                continue
            point = reached.sample_point()
            coords = [
                point.get_coordinate_val(isl.dim_type.set, k).to_python()
                for k in range(len(inames))
            ]
        except Exception:  # noqa: BLE001 - a hint that cannot be had is no hint
            continue
        values = {**parameters, **_point(inames, coords)}
        shown = ", ".join(f"{name}={value}" for name, value in values.items())
        constraints = _reflected_cells(term, parameters, inames, coords)
        return _counterexample(part, values, shown, constraints)
    return None


# }}}


def mixed_in_bounds_obligation(
    term: Term,
    place: tuple[tuple[Any, ...], tuple[str, ...], Any],
    typed: Sequence[tuple[int, Any]],
    cells: Any,
    text: str,
    verdict: Any,
) -> Any:
    """An access with mixed subscripts in bounds, every axis of it."""
    indices, inames, domain = place
    try:
        cell_set = _described(cells, f"the cells of {text}")
        claim = Claim(term)
        coords = claim.coordinates(inames)
        described = _described(domain, f"the loops {', '.join(inames)} of {text}")
        claim.hypotheses.append(described.predicate(coords))
        at = [_renamed(index, inames, coords) for index in indices]
        for axis, bound in typed:
            claim.hypotheses.append(Comparison(0, "<=", at[axis]))
            claim.hypotheses.append(
                Comparison(at[axis], "<", _renamed(bound, inames, coords))
            )
        goal = cell_set.predicate(at, others=dict(zip(inames, coords, strict=True)))
        loops = ", ".join(inames)
        label = f"{text} over the loops {loops}, its typed indices in their sorts"
        part = _lanky_obligations().Part("in_bounds", label, claim.close(goal))
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if verdict.ok is False and verdict.witness is not None:
        typed_axes = {axis for axis, _ in typed}
        affine = [value for axis, value in enumerate(at) if axis not in typed_axes]
        if len(affine) == len(verdict.witness):
            reached = [
                Comparison(value, "==", coordinate)
                for value, coordinate in zip(affine, verdict.witness, strict=True)
            ]
            parameters = verdict.parameters or {}
            reached.extend(_reflected_cells(term, parameters, inames, coords))
            counterexample = _counterexample(part, parameters, "", reached)
    return _obligation([part], counterexample, refuted=verdict.ok is False)


def offset_in_bounds_obligation(
    term: Term,
    place: tuple[tuple[Any, ...], tuple[str, ...], Any],
    cells_read: Sequence[tuple[Any, Any, Any]],
    cells: Any,
    text: str,
    verdict: Any,
) -> Any:
    """An access whose subscripts do arithmetic on cells of index arrays, in bounds."""
    indices, inames, domain = place
    try:
        cell_set = _described(cells, f"the cells of {text}")
        claim = Claim(term)
        coords = claim.coordinates(inames)
        described = _described(domain, f"the loops {', '.join(inames)} of {text}")
        claim.hypotheses.append(described.predicate(coords))
        for cell, low, high in cells_read:
            at_cell = _renamed(cell, inames, coords)
            claim.hypotheses.append(
                Comparison(_renamed(low, inames, coords), "<=", at_cell)
            )
            claim.hypotheses.append(
                Comparison(at_cell, "<", _renamed(high, inames, coords))
            )
        at = [_renamed(index, inames, coords) for index in indices]
        goal = cell_set.predicate(at, others=dict(zip(inames, coords, strict=True)))
        loops = ", ".join(inames)
        label = f"{text} over the loops {loops}, the cells it reads in their sorts"
        part = _lanky_obligations().Part("in_bounds", label, claim.close(goal))
    except Unstatable as exc:
        return _declined(str(exc))
    return _obligation([part], None, refuted=verdict.ok is False)


# {{{ distinct instances write distinct cells


def disjoint_writes_obligation(
    term: Term, stmt: Stmt, array: str, indices: Sequence[Any], verdict: Any
) -> Any:
    """Distinct instances of ``stmt`` write distinct cells of ``array``."""
    if not all(_affine(index) for index in indices):
        return _declined(
            f"the write {array}[...] has an index isl does not read exactly, so isl "
            "decided the question for every cell of the array, which is not this claim"
        )
    try:
        domain = _described(stmt.domain, f"the loops of {_said(term, stmt.id)}")
        claim = Claim(term)
        first = claim.coordinates(stmt.inames, "a")
        second = claim.coordinates(stmt.inames, "b")
        claim.hypotheses += [domain.predicate(first), domain.predicate(second)]
        if stmt.inames:
            claim.hypotheses.append(LogicalNot(_equal(first, second)))
            scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
            logical = (*scope_vars, *indices) if scope_vars else indices
            goal = LogicalNot(
                _equal(
                    [_renamed(i, stmt.inames, first) for i in logical],
                    [_renamed(i, stmt.inames, second) for i in logical],
                )
            )
        else:
            goal = True
        label = f"two instances of {_said(term, stmt.id)} writing {array}"
        part = _lanky_obligations().Part("disjoint", label, claim.close(goal))
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok and verdict.witness:
        (source, sink) = verdict.witness
        values = dict(verdict.parameters or {})
        values |= _point([v.name for v in first], source[1 : 1 + len(first)])
        values |= _point([v.name for v in second], sink[1 : 1 + len(second)])
        counterexample = _counterexample(
            part, values, ", ".join(f"{k}={v}" for k, v in values.items())
        )
    return _obligation([part], counterexample, refuted=verdict.ok is False)


# }}}


# {{{ the value written is a point of the element sort


def element_sort_obligation(
    term: Term, stmt: Stmt, cells: Any, sort: Any, verdict: Any
) -> Any:
    """The value ``stmt`` writes is a point of ``sort``, at every instance."""
    try:
        domain = _described(stmt.domain, f"the loops of {_said(term, stmt.id)}")
        points = _described(cells, f"the points of {sort}")
        claim = Claim(term)
        coords = claim.coordinates(stmt.inames)
        claim.hypotheses.append(domain.predicate(coords))
        value = _renamed(stmt.expr, stmt.inames, coords)
        others = dict(zip(stmt.inames, coords, strict=True))
        goal = points.predicate([value], others=others)
        label = f"the value {_said(term, stmt.id)} writes"
        part = _lanky_obligations().Part("element_sort", label, claim.close(goal))
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok and verdict.witness is not None:
        values = dict(verdict.parameters or {})
        values |= _point(stmt.inames, verdict.witness)
        counterexample = _counterexample(
            part, values, ", ".join(f"{k}={v}" for k, v in values.items())
        )
    return _obligation([part], counterexample, refuted=verdict.ok is False)


# }}}


# {{{ what a call of another kernel owes


def argument_obligation(
    term: Term, call: Any, value: Any, sort: Any, verdict: Any
) -> Any:
    """A scalar a call passes is a point of its sort, at every point of the call."""
    try:
        domain = _described(call.domain, f"the points of the call {call.label}")
        claim = Claim(term, taken=frozenset(call.inames))
        coords = claim.coordinates(call.inames)
        claim.hypotheses.append(domain.predicate(coords))
        at = _renamed(value, call.inames, coords)
        parts = [Comparison(0, "<=", at)]
        if isinstance(sort, FinType):
            parts.append(Comparison(at, "<", _renamed(sort.bound, call.inames, coords)))
        label = f"the value {call.label} is given"
        part = _lanky_obligations().Part(
            "argument", label, claim.close(conjunction(parts))
        )
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok and verdict.witness is not None:
        values = dict(verdict.parameters or {})
        values |= _point(call.inames, verdict.witness)
        counterexample = _counterexample(
            part, values, ", ".join(f"{k}={v}" for k, v in values.items())
        )
    return _obligation([part], counterexample, refuted=verdict.ok is False)


def distinct_arguments_obligation(
    term: Term, call: Any, pairs: Sequence[tuple[Any, Any]], verdict: Any
) -> Any:
    """Two rows of one array a call passes are two rows, at every point of it."""
    try:
        domain = _described(call.domain, f"the points of the call {call.label}")
        claim = Claim(term, taken=frozenset(call.inames))
        coords = claim.coordinates(call.inames)
        claim.hypotheses.append(domain.predicate(coords))
        first = [_renamed(p, call.inames, coords) for p, _ in pairs]
        second = [_renamed(q, call.inames, coords) for _, q in pairs]
        goal = LogicalNot(_equal(first, second))
        label = f"the rows {call.label} is given"
        part = _lanky_obligations().Part("distinct", label, claim.close(goal))
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok and verdict.witness is not None:
        values = dict(verdict.parameters or {})
        values |= _point(call.inames, verdict.witness)
        counterexample = _counterexample(
            part, values, ", ".join(f"{k}={v}" for k, v in values.items())
        )
    return _obligation([part], counterexample, refuted=verdict.ok is False)


# }}}


# {{{ the order of instances


def lexicographically_before(first: Sequence[Any], second: Sequence[Any]) -> Any:
    """``first`` before ``second`` in lexicographic order, as a lanky proposition."""
    out: Any = False
    for a, b in reversed(list(zip(first, second, strict=True))):
        if isinstance(a, int) and isinstance(b, int):
            if a < b:
                out = True
            elif a > b:
                out = False
            continue
        earlier = Comparison(a, "<", b)
        if out is False:
            out = earlier
        elif out is True:
            out = LogicalOr((earlier, Comparison(a, "==", b)))
        else:
            out = LogicalOr((earlier, LogicalAnd((Comparison(a, "==", b), out))))
    return out


# }}}



# {{{ the source order runs every dependence forward


def _source_time(stmt: Stmt, depth: int, coords: Sequence[Any]) -> list[Any]:
    """A statement's 2d+1 time vector, as :func:`loopty.ir.flow.schedule_of` writes it.
    """
    order = stmt.order or (0,) * (len(stmt.inames) + 1)
    out: list[Any] = []
    for k in range(depth):
        out.append(order[k] if k < len(order) else 0)
        out.append(coords[k] if k < len(stmt.inames) else 0)
    out.append(order[depth] if depth < len(order) else 0)
    return out


def _footprint_place(
    claim: Claim,
    stmt: Stmt,
    coords: Sequence[Any],
    inames: Sequence[str],
    domain: Any,
    tag: str,
) -> list[Any]:
    """The loops one access of ``stmt`` is made in, at an instance ``coords``."""
    own = len(stmt.inames)
    if len(inames) > own:
        extra = claim.coordinates(inames[own:], tag)
        place = [*coords, *extra]
    else:
        place = list(coords[: len(inames)])
    described = _described(
        domain, f"the loops {', '.join(inames)} of {_said(claim.term, stmt.id)}"
    )
    claim.hypotheses.append(described.predicate(place))
    return place


def _access_label(
    term: Term, a: Stmt, first: tuple, b: Stmt, second: tuple
) -> str:
    """``u[t + 1, i] = ... (f.py:3) writes u[t + 1, i] before the same statement
    reads u[t, i - 1]``: one pair of accesses, each statement named as a
    message names it."""
    verbs = {"write": "writes", "read": "reads", "acc": "updates"}

    def said(stmt: Stmt, access: tuple, name: str) -> str:
        cell = _cell(term, stmt, access[0], access[1])
        return f"{name} {verbs.get(access[2], access[2])} {cell}"

    other = "the same statement" if a.id == b.id else _said(term, b.id)
    return f"{said(a, first, _said(term, a.id))} before {said(b, second, other)}"


def ordering_obligation(term: Term, verdict: Any) -> Any:
    """The source order runs every dependence forward, one part per pair of accesses."""
    lanky = _lanky_obligations()
    depth = flow.instance_space_depth(term)
    try:
        accesses = [
            (stmt, access)
            for stmt in term.stmts
            for access in flow.statement_accesses(stmt, term)
        ]
        parts = []
        for n, ((a, first), (b, second)) in enumerate(
            (one, other) for one in accesses for other in accesses
        ):
            if first[0] != second[0]:
                continue
            if first[2] not in ("write", "acc") and second[2] not in ("write", "acc"):
                continue
            if len(first[1]) != len(second[1]):
                continue
            claim = Claim(term)
            x = claim.coordinates(a.inames, "a")
            y = claim.coordinates(b.inames, "b")
            for stmt, coords in ((a, x), (b, y)):
                domain = _described(
                    stmt.domain, f"the loops of {_said(term, stmt.id)}"
                )
                claim.hypotheses.append(domain.predicate(coords))
            at_a = _footprint_place(claim, a, x, first[3], first[4], "c")
            at_b = _footprint_place(claim, b, y, second[3], second[4], "d")
            if all(_affine(index) for index in (*first[1], *second[1])):
                claim.hypotheses.append(
                    _equal(
                        [_renamed(i, first[3], at_a) for i in first[1]],
                        [_renamed(i, second[3], at_b) for i in second[1]],
                    )
                )
            before = lexicographically_before(
                _source_time(a, depth, x), _source_time(b, depth, y)
            )
            claim.hypotheses.append(before)
            parts.append(
                lanky.Part(
                    f"dependence_{n}",
                    _access_label(term, a, first, b, second),
                    claim.close(before),
                )
            )
    except Unstatable as exc:
        return _declined(str(exc))
    if not parts:
        return _declined("the term has no two accesses a dependence could join")
    return _obligation(parts, refuted=verdict.ok is False)


# }}}


# {{{ inside one kernel, every read of an array sees an earlier write


def _both(first: Any, second: Any) -> tuple[Any, Any]:
    """Two isl objects with one list of parameters, so that isl combines them."""
    second = second.align_params(first.get_space())
    first = first.align_params(second.get_space())
    return first, second


def _time_map(stmt: Stmt, inames: Sequence[str], depth: int) -> Any:
    """``{ [loops] -> [time] }``: the 2d+1 vector of :func:`loopty.ir.flow.schedule_of`.
    """
    order = stmt.order or (0,) * (len(stmt.inames) + 1)
    time: list[str] = []
    for k in range(depth):
        time.append(str(order[k]) if k < len(order) else "0")
        time.append(stmt.inames[k] if k < len(stmt.inames) else "0")
    time.append(str(order[depth]) if depth < len(order) else "0")
    return isl.Map(f"{{ [{', '.join(inames)}] -> [{', '.join(time)}] }}")


def stated_writers(term: Term, writers: Sequence[Stmt]) -> list[Stmt]:
    """Writers whose domain is where they store: none under a guard isl cannot state."""
    from lanky.terms import Subscript

    flags = {
        render(Comparison(Subscript(Var(flag), 0), "==", 0)) for flag, _ in term.checks
    }
    return [
        writer
        for writer in writers
        if all(conjunct in flags for conjunct, _why in writer.unnarrowed)
        and not flow.fiber_parameters(term, writer.domain)
    ]


def written_before(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    places: Sequence[tuple],
    owed: bool = False,
) -> tuple[Any, list[list[Any]]] | None:
    """Whether every read of ``array`` sees a cell an earlier instance wrote."""
    depth = flow.instance_space_depth(term)
    sizes = flow.size_names(term)
    if not writers or len(stated_writers(term, writers)) != len(writers):
        # an instance of a writer whose domain is wider than where it
        # stores witnesses nothing; the callers leave such writers out
        return None
    if not all(_affine(index) for w in writers for index in w.assignee.indices):
        return None
    scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
    question = None
    relations: list[list[Any]] = []
    for k, (stmt, indices, inames, domain) in enumerate(places):
        if len(inames) < len(stmt.inames) or not all(_affine(i) for i in indices):
            return None
        read_indices = (*scope_vars, *indices) if scope_vars else indices
        reads = flow.access_relation(inames, domain, read_indices)
        reading = _time_map(stmt, inames, depth)
        per_writer = []
        covered = None
        for writer in writers:
            write_indices = (
                (*scope_vars, *writer.assignee.indices)
                if scope_vars
                else writer.assignee.indices
            )
            writes = flow.access_relation(writer.inames, writer.domain, write_indices)
            first, second = _both(reads, writes.reverse())
            same = first.apply_range(second)
            later = reading.apply_range(isl.Map.lex_gt(reading.get_space().range()))
            later = later.apply_range(_time_map(writer, writer.inames, depth).reverse())
            same, later = _both(same, later)
            pairs = same.intersect(later)
            per_writer.append(pairs)
            found = pairs.domain()
            if covered is None:
                covered = found
            else:
                covered, found = _both(covered, found)
                covered = covered.union(found)
        read_points = reads.domain()
        if covered is not None:
            read_points, covered = _both(read_points, covered)
            missing = read_points.subtract(covered)
        else:
            missing = read_points
        missing = flow.assume_sizes(missing, sizes)
        if not missing.is_empty() and not owed:
            # a read of what the array held when the kernel was called; a
            # scratch holds nothing then, and its fact is ``owed``: the reads
            # no earlier write precedes are the question, which refutes it
            return None
        relations.append(per_writer)
        piece = isl.UnionSet.from_set(missing.set_tuple_name(f"read{k}"))
        question = piece if question is None else question.union(piece)
    if question is None:
        return None
    return question, relations


def surely_written(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    places: Sequence[tuple],
) -> Any | None:
    """The reads of ``array`` that no earlier write is shown to precede, or ``None``.

    This asks less than :func:`written_before`, for where that has no question. An
    empty answer proves the fact, and a point of a set that is not empty refutes
    nothing:

    * A write under a guard isl cannot state counts for a read under the same
      guard, at the loop values the guard names, where nothing writes what the
      guard reads between the two. A read the guard itself makes is not under it.
    * A write through a subscript isl cannot follow counts for nothing.
    * A read through one is a read of any cell the array has.
    """
    from loopty.ir.trace.reductions import accesses_in

    arrtype = term.array_types[array]
    if any(arrtype.ragged):
        return None
    depth = flow.instance_space_depth(term)
    scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
    question = None
    for k, (stmt, indices, inames, domain) in enumerate(places):
        if len(inames) < len(stmt.inames) or flow.fiber_parameters(term, domain):
            return None
        reads = flow.access_relation(inames, domain, (*scope_vars, *indices))
        if not all(_affine(index) for index in indices):
            cells = flow.cell_set(arrtype, indices, reflections=term.reflections)
            cells = cells.insert_dims(isl.dim_type.set, 0, len(scope_vars))
            reads, cells = _both(reads, cells)
            reads = reads.intersect_range(cells)
        missing = reads
        in_guard = any(
            access.array == array and tuple(access.indices) == tuple(indices)
            for condition, _domain in stmt.path
            for access in accesses_in(condition)
        )
        reading = _time_map(stmt, inames, depth)
        for writer in writers:
            if not all(map(_affine, writer.assignee.indices)):
                continue
            if flow.fiber_parameters(term, writer.domain):
                continue
            if in_guard and not stated_writers(term, [writer]):
                continue
            before = _under_one_guard(term, writer, stmt, inames)
            if before is None:
                continue
            writes = flow.access_relation(
                writer.inames, writer.domain, (*scope_vars, *writer.assignee.indices)
            )
            later = reading.apply_range(
                isl.Map.lex_gt(reading.get_space().range())
            ).apply_range(_time_map(writer, writer.inames, depth).reverse())
            later, before = _both(later, before)
            later, writes = _both(later.intersect(before), writes)
            missing, covered = _both(missing, later.apply_range(writes))
            missing = missing.subtract(covered)
        unshown = flow.assume_sizes(missing.domain(), flow.size_names(term))
        piece = isl.UnionSet.from_set(unshown.set_tuple_name(f"read{k}"))
        question = piece if question is None else question.union(piece)
    return question


def _under_one_guard(
    term: Term, writer: Stmt, reader: Stmt, inames: Sequence[str]
) -> Any | None:
    """``{ read -> write }``: the pairs whose guards isl cannot state agree.

    ``None`` where a guard of ``writer`` is not one of ``reader``, or reads an array
    that is written where isl cannot follow.
    """
    depth = flow.instance_space_depth(term)
    universe = _time_map(reader, inames, depth).domain()
    pairs = isl.Map.from_domain_and_range(
        universe, _time_map(writer, writer.inames, depth).domain()
    )
    if stated_writers(term, [writer]):
        return pairs
    from loopty.ir.trace.reductions import accesses_in
    from loopty.verify.typing import _conjuncts_of

    def unstated(stmt: Stmt) -> dict[str, tuple[Any, str, tuple[str, ...]]]:
        """Each guard isl cannot state, its text with loops numbered, and the loops."""
        found: dict[str, Any] = {name: None for name, _why in stmt.unnarrowed}
        for condition, _domain in stmt.path:
            for part in _conjuncts_of(condition):
                text = render(part)
                if text in found:
                    found[text] = (part, *_loops_numbered(text, stmt.inames))
        return found

    held = [guard for guard in unstated(reader).values() if guard is not None]
    for guard in unstated(writer).values():
        if guard is None:
            return None
        condition, shape, loops = guard
        agreeing = None
        for _condition, other, others in held:
            if other != shape:
                continue
            same = pairs
            for loop, matching in zip(loops, others, strict=True):
                same = same.equate(
                    isl.dim_type.in_, list(inames).index(matching),
                    isl.dim_type.out, writer.inames.index(loop),
                )
            agreeing = same if agreeing is None else agreeing.union(same)
        if agreeing is None:
            return None
        pairs = agreeing
        for access in accesses_in(condition):
            changed = _changed_between(term, writer, reader, inames, access)
            if changed is None:
                return None
            pairs, changed = _both(pairs, changed)
            pairs = pairs.subtract(changed)
    return pairs


def _loops_numbered(text: str, inames: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """``c[i_0] == 0`` as ``c[<0>] == 0`` with ``i_0``, so that two loops compare."""
    loops: list[str] = []

    def numbered(name: re.Match[str]) -> str:
        if name[0] not in inames:
            return name[0]
        if name[0] not in loops:
            loops.append(name[0])
        return f"<{loops.index(name[0])}>"

    return re.sub(r"[^\W\d]\w*", numbered, text), tuple(loops)


def _changed_between(
    term: Term, writer: Stmt, reader: Stmt, inames: Sequence[str], access: Any
) -> Any | None:
    """``{ read -> write }``: the pairs between which the cell of ``access`` is written.

    The cell is the one ``access`` reads at the write's loop values.
    """
    depth = flow.instance_space_depth(term)
    reading = _time_map(reader, inames, depth)
    writing = _time_map(writer, writer.inames, depth)
    after = isl.Map.lex_gt(reading.get_space().range())
    changed = isl.Map.from_domain_and_range(reading.domain(), writing.domain())
    changed = changed.subtract(changed)
    for stmt in term.stmts:
        if stmt.assignee.array != access.array:
            continue
        if not all(map(_affine, (*access.indices, *stmt.assignee.indices))):
            return None
        time = _time_map(stmt, stmt.inames, depth)
        cell = flow.access_relation(writer.inames, writer.domain, access.indices)
        stored = flow.access_relation(stmt.inames, stmt.domain, stmt.assignee.indices)
        stored, cell = _both(stored, cell)
        since = time.apply_range(after).apply_range(writing.reverse())
        since, same = _both(since, stored.apply_range(cell.reverse()))
        until = reading.apply_range(after).apply_range(time.reverse())
        until, since = _both(until, since.intersect(same))
        changed, between = _both(changed, until.apply_range(since))
        changed = changed.union(between)
    return changed


def defined_obligation(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    places: Sequence[tuple],
    relations: Sequence[Sequence[Any]],
    verdict: Any,
) -> Any:
    """Every read of ``array`` sees a cell an earlier instance wrote: a ∀∃, witnessed.
    """
    lanky = _lanky_obligations()
    depth = flow.instance_space_depth(term)
    reflected = dict(term.reflected)
    parts = []
    try:
        for k, ((stmt, indices, inames, domain), per_writer) in enumerate(
            zip(places, relations, strict=True)
        ):
            claim = Claim(term)
            coords = claim.coordinates(inames)
            at = dict(zip(inames, coords, strict=True))
            loops = ", ".join(inames)
            described = _described(
                domain, f"the loops {loops} of {_said(term, stmt.id)}"
            )
            claim.hypotheses.append(described.predicate(coords))
            scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
            read_indices = (*scope_vars, *indices) if scope_vars else indices
            read = [_renamed(index, inames, coords) for index in read_indices]
            now = _source_time(stmt, depth, coords[: len(stmt.inames)])
            options = []
            for writer in writers:
                ys = claim.fresh_all(writer.inames, "w")
                values = [ys[name] for name in writer.inames]
                written = _described(
                    writer.domain, f"the loops of {_said(term, writer.id)}"
                )
                write_indices = (
                    (*scope_vars, *writer.assignee.indices)
                    if scope_vars
                    else writer.assignee.indices
                )
                body = conjunction(
                    [
                        written.predicate(values),
                        _equal(
                            [
                                _renamed(i, writer.inames, values)
                                for i in write_indices
                            ],
                            read,
                        ),
                        lexicographically_before(
                            _source_time(writer, depth, values), now
                        ),
                    ]
                )
                if values:
                    from lanky.terms import Exists

                    binders = tuple((ys[name], Int) for name in writer.inames)
                    body = Exists(binders, body)
                options.append(body)
            goal = disjunction(options) if len(options) > 1 else options[0]
            pieces = _writer_pieces(
                per_writer, coords, at, reflected, multiple=len(options) > 1
            )
            hints = lanky.Hints(witness=tuple(pieces)) if pieces else lanky.Hints()
            label = f"{_said(term, stmt.id)} reads {_cell(term, stmt, array, indices)}"
            parts.append(lanky.Part(f"read_{k}", label, claim.close(goal), hints))
    except Unstatable as exc:
        return _declined(str(exc))
    return _obligation(parts, refuted=verdict.ok is False)


def _writer_pieces(
    per_writer: Sequence[Any],
    coords: Sequence[Any],
    at: Mapping[str, Any],
    reflected: Mapping[str, Any],
    multiple: bool,
) -> list[Any]:
    """isl's witness of who wrote each cell read: ``lexmax``, writer after writer."""
    lanky = _lanky_obligations()
    pieces = []
    taken = None
    try:
        for index, pairs in enumerate(per_writer):
            region = pairs.domain()
            if taken is not None:
                region, earlier = _both(region, taken)
                region = region.subtract(earlier)
            if region.is_empty():
                continue
            params = {
                name: (
                    substitute(reflected[name], dict(at))
                    if name in reflected
                    else Var(name)
                )
                for name in pairs.get_var_names(isl.dim_type.param)
            }
            best = isl.PwMultiAff.from_map(pairs.intersect_domain(region).lexmax())
            found: list[tuple[Any, Any]] = []
            best.foreach_piece(lambda where, value: found.append((where, value)))
            for where, value in found:
                condition = _set_term(where, list(coords), params)
                values = tuple(
                    _aff_term(value.get_at(k), list(coords), params)
                    for k in range(value.dim(isl.dim_type.out))
                )
                pieces.append(
                    lanky.Piece(values, condition, index if multiple else None)
                )
            if taken is None:
                taken = pairs.domain()
            else:
                taken, more = _both(taken, pairs.domain())
                taken = taken.union(more)
    except (Unstatable, isl.Error, KeyError, ValueError):
        return []
    if pieces:
        last = pieces[-1]
        pieces[-1] = lanky.Piece(last.values, None, last.disjunct)
    return pieces


# }}}


# {{{ inside one kernel, a cell stored once, and read after its store


def last_write_obligation(
    term: Term, writers: Sequence[Stmt], pieces: Sequence[Any], verdict: Any
) -> Any:
    """Check selection, physical cell, source time, and coverage from the source."""
    from loopty.verify.hypotheses import substitute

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


# }}}


# {{{ a program's facts, under what held where a call is made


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


# }}}


# {{{ isl's case splits, for a part omega did not close


#: How fine the rational relaxation is read: a rational point with this
#: denominator is an integer point of the set scaled by it.
_SCALE = 64

#: The most values a variable may take for a split on it to be offered.
_SPLIT_VALUES = 4


def shadow_hints(term: Any) -> Any:
    """isl's case splits for a part ``omega`` did not close: a fallback hint."""
    lanky = _lanky_obligations()
    if not isinstance(term, Forall) or term.guard is None:
        return lanky.Hints()
    try:
        atoms: dict[str, Any] = {}
        names = [var.name for var, sort in term.binders if sort is Int]
        linear: list[str] = []
        disjunctive: list[Any] = []
        for hypothesis in conjuncts(term.guard):
            if isinstance(hypothesis, LogicalOr):
                disjunctive.append(hypothesis)
                continue
            text = _linear_text(hypothesis, names, atoms)
            if text is not None:
                linear.append(text)
    except (Unstatable, isl.Error, ValueError):
        return lanky.Hints()
    variables = [*names, *atoms]
    splits: list[Any] = []
    try:
        bound = _bounded_variable(linear, variables, names)
    except (Unstatable, isl.Error, ValueError):
        bound = None
    if bound is not None:
        name, values = bound
        splits.append(
            disjunction([Comparison(Var(name), "==", value) for value in values])
        )
    for hypothesis in disjunctive[:1]:
        possible = []
        try:
            for option in hypothesis.children:
                text = _linear_text(option, names, atoms)
                if text is None or _satisfiable([*linear, text], [*names, *atoms]):
                    possible.append(option)
        except (Unstatable, isl.Error, ValueError):
            continue
        if possible and len(possible) < len(hypothesis.children):
            splits.append(disjunction(possible))
    return lanky.Hints(splits=tuple(splits))


def _linear_text(prop: Any, names: Sequence[str], atoms: dict[str, Any]) -> str | None:
    """Linear comparisons, conjoined, as isl text over ``v0, v1, ...``; else ``None``.
    """
    from loopty.verify.hypotheses import linear

    if isinstance(prop, LogicalAnd):
        parts = [_linear_text(child, names, atoms) for child in prop.children]
        return None if None in parts else " and ".join(f"({p})" for p in parts)
    if not isinstance(prop, COMPARISON_TYPES) or prop.operator == "!=":
        return None
    difference = _lanky_Add((prop.left, _lanky_Product((-1, prop.right))))
    difference = _atomized(difference, atoms)
    form = linear(difference)
    if form is None:
        return None
    coefficients, constant = form
    order = [*names, *atoms]
    terms = []
    for name, value in coefficients.items():
        if name not in order:
            return None
        terms.append(f"{value} * v{order.index(name)}")
    expression = " + ".join([*terms, str(constant)]) or "0"
    relation = {"==": "=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}[prop.operator]
    return f"{expression} {relation} 0"


def _atomized(expr: Any, atoms: dict[str, Any]) -> Any:
    """``expr`` with each array cell a variable named after its text."""
    if isinstance(expr, SUBSCRIPT_TYPES | CALL_TYPES):
        key = f"__cell_{len(atoms)}"
        for name, cell in atoms.items():
            if render(cell) == render(expr):
                return Var(name)
        atoms[key] = expr
        return Var(key)
    if isinstance(expr, EXPR_NODE_TYPES):
        from lanky.terms import init_args

        return type(expr)(*(_atomized(arg, atoms) for arg in init_args(expr)))
    if isinstance(expr, tuple):
        return tuple(_atomized(item, atoms) for item in expr)
    return expr


def _satisfiable(constraints: Sequence[str], variables: Sequence[str]) -> bool:
    """Whether the constraints, over ``v0, v1, ...``, have an integer point."""
    dims = ", ".join(f"v{k}" for k in range(len(variables)))
    body = " and ".join(f"({c})" for c in constraints) or "1 = 1"
    return not isl.Set(f"{{ [{dims}] : {body} }}").is_empty()


def _bounded_variable(
    constraints: Sequence[str], variables: Sequence[str], names: Sequence[str]
) -> tuple[str, list[int]] | None:
    """The variable the rational relaxation confines to the fewest integers."""
    if not constraints:
        return None
    dims = ", ".join(f"v{k}" for k in range(len(variables)))
    scaled = [_scaled(text) for text in constraints]
    points = isl.Set(f"{{ [{dims}] : {' and '.join(scaled)} }}")
    if points.is_empty():
        return None
    best: tuple[str, list[int]] | None = None
    for position, name in enumerate(variables):
        if name not in names:
            continue
        try:
            low = _extreme(points.dim_min(position))
            high = _extreme(points.dim_max(position))
        except (isl.Error, ValueError):
            continue
        if low is None or high is None:
            continue
        values = list(range(low // _SCALE, -(-high // _SCALE) + 1))
        fewer = best is None or len(values) < len(best[1])
        if len(values) <= _SPLIT_VALUES and fewer:
            best = (name, values)
    return best


def _scaled(text: str) -> str:
    """``a * v + c rel 0`` as ``a * v + c * D rel 0``, the constraint at ``v / D``."""
    expression, relation = text.rsplit(" ", 2)[0], text.rsplit(" ", 2)[1]
    *terms, constant = expression.split(" + ")
    return " + ".join([*terms, str(int(constant) * _SCALE)]) + f" {relation} 0"


def _extreme(value: Any) -> int | None:
    """The constant a bound isl gives is, or ``None`` for one that is not."""
    pieces = value.get_pieces()
    if len(pieces) != 1:
        return None
    aff = pieces[0][1]
    if any(
        not aff.get_coefficient_val(isl.dim_type.in_, k).is_zero()
        for k in range(aff.dim(isl.dim_type.in_))
    ):
        return None
    found = aff.get_constant_val()
    if not found.is_int():
        return None
    return int(found.to_python())


# }}}


# {{{ isl's functions, as terms: the hints


def _rational(value: Any) -> Any:
    """An isl value as a Python ``Fraction``."""
    from fractions import Fraction

    return Fraction(str(value))


def _aff_term(aff: Any, inputs: Sequence[Any], params: Mapping[str, Any]) -> Any:
    """An isl quasi-affine function as a lanky term over ``inputs``."""
    parts: list[tuple[Any, Any]] = []
    for k, value in enumerate(inputs):
        parts.append((_rational(aff.get_coefficient_val(isl.dim_type.in_, k)), value))
    names = aff.get_var_names(isl.dim_type.param)
    for k, name in enumerate(names):
        parts.append(
            (_rational(aff.get_coefficient_val(isl.dim_type.param, k)), params[name])
        )
    for k in range(aff.dim(isl.dim_type.div)):
        floor = _floor_term(aff.get_div(k), inputs, params)
        parts.append((_rational(aff.get_coefficient_val(isl.dim_type.div, k)), floor))
    return _linear(parts, _rational(aff.get_constant_val()))


def _floor_term(argument: Any, inputs: Sequence[Any], params: Mapping[str, Any]) -> Any:
    """``floor(argument)`` for an isl aff with rational coefficients, as ``e // m``."""
    from math import lcm

    names = argument.get_var_names(isl.dim_type.param)
    coefficients = [
        _rational(argument.get_coefficient_val(isl.dim_type.in_, j))
        for j in range(len(inputs))
    ]
    coefficients += [
        _rational(argument.get_coefficient_val(isl.dim_type.param, j))
        for j in range(len(names))
    ]
    constant = _rational(argument.get_constant_val())
    if any(
        not argument.get_coefficient_val(isl.dim_type.div, j).is_zero()
        for j in range(argument.dim(isl.dim_type.div))
    ):
        raise Unstatable("a floor of a floor in isl's function")
    scale = lcm(*(c.denominator for c in (*coefficients, constant)))
    values = (*inputs, *(params[n] for n in names))
    numerator = _linear(
        [(c * scale, v) for c, v in zip(coefficients, values, strict=True)],
        constant * scale,
    )
    return _lanky_FloorDiv(numerator, scale) if scale != 1 else numerator


def _set_term(obj: Any, inputs: Sequence[Any], params: Mapping[str, Any]) -> Any:
    """An isl set over ``inputs`` as a lanky proposition: a piece's condition."""
    out = []
    for basic in obj.get_basic_sets():
        local = basic.get_local_space()
        floors = [
            _floor_term(local.get_div(k), inputs, params)
            for k in range(basic.dim(isl.dim_type.div))
        ]
        names = basic.get_var_names(isl.dim_type.param)
        parts = []
        for constraint in basic.get_constraints():
            terms = [
                (_rational(constraint.get_coefficient_val(isl.dim_type.set, k)), value)
                for k, value in enumerate(inputs)
            ]
            terms += [
                (
                    _rational(constraint.get_coefficient_val(isl.dim_type.param, k)),
                    params[n],
                )
                for k, n in enumerate(names)
            ]
            terms += [
                (_rational(constraint.get_coefficient_val(isl.dim_type.div, k)), floor)
                for k, floor in enumerate(floors)
            ]
            value = _linear(terms, _rational(constraint.get_constant_val()))
            relation = "==" if constraint.is_equality() else ">="
            parts.append(Comparison(value, relation, 0))
        out.append(conjunction(parts))
    return disjunction(out)


def _linear(parts: Sequence[tuple[Any, Any]], constant: Any) -> Any:
    """``c0 * x0 + ... + constant`` from integer coefficients, with zeros left out."""
    terms: list[Any] = []
    for coefficient, value in parts:
        if coefficient.denominator != 1:
            raise Unstatable(f"a rational coefficient {coefficient} in isl's function")
        coefficient = int(coefficient)
        if coefficient == 0:
            continue
        terms.append(
            value if coefficient == 1 else _lanky_Product((coefficient, value))
        )
    if constant.denominator != 1:
        raise Unstatable(f"a rational constant {constant} in isl's function")
    if int(constant) or not terms:
        terms.append(int(constant))
    return terms[0] if len(terms) == 1 else _lanky_Add(tuple(terms))


def _functional_form(
    mapping: Any, inputs: Sequence[Any], params: Mapping[str, Any]
) -> list[tuple[Any, list[Any]]] | None:
    """isl's functional form of a step's map, piece by piece: the witness."""
    try:
        function = isl.PwMultiAff.from_map(mapping)
        pieces: list[tuple[Any, Any]] = []
        function.foreach_piece(lambda where, value: pieces.append((where, value)))
        if not pieces:
            return None
        out = []
        for k, (where, value) in enumerate(pieces):
            condition = (
                None if k == len(pieces) - 1 else _set_term(where, inputs, params)
            )
            values = [
                _aff_term(value.get_at(j), inputs, params)
                for j in range(value.dim(isl.dim_type.out))
            ]
            out.append((condition, values))
        return out
    except (Unstatable, isl.Error, KeyError, ValueError):
        return None


# }}}


# {{{ a schedule's casts


def _schedule_module() -> Any:
    """:mod:`loopty.schedule`, imported when a cast is stated (it imports this one)."""
    from loopty import schedule

    return schedule


def _time(
    coords: Mapping[str, tuple[str, ...]],
    order: Sequence[str],
    tags: Mapping[str, str],
    stmt_id: str,
    values: Mapping[str, Any],
    unordered: frozenset[str] = frozenset(),
) -> list[Any]:
    """A statement's time vector at ``values``, as :func:`loopty.schedule._time_map`."""
    schedule = _schedule_module()
    layout = schedule._Layout(stmt_ids=tuple(coords), coords=dict(coords))
    nests = schedule._nests(layout, order, dict(tags), unordered)
    coefficients = schedule._coefficients(layout.stmt_ids, nests)
    depth = max((len(nest) for nest in nests.values()), default=0)
    nest = nests[stmt_id]
    out: list[Any] = []
    for level, iname in enumerate(nest):
        out.append(coefficients[stmt_id][level])
        out.append(values[iname])
    out.append(coefficients[stmt_id][len(nest)])
    return out + [0] * (2 * depth + 1 - len(out))


def _relation(
    step: Any,
    stmt_id: str,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    term: Term | None = None,
) -> Any:
    """One step's map of one statement, as a proposition between its coordinates."""
    parts: list[Any] = []
    inputs: tuple[str, ...] = ()
    if stmt_id in step.isl_maps:
        written = step.maps.get(stmt_id)
        if written is None:
            said = stmt_id if term is None else _said(term, stmt_id)
            raise Unstatable(
                f"{step.text} moves {said} by the part of its map over the loops "
                "it runs in, which isl computed"
            )
        inputs = written.inputs
        parts.append(written.relation(before, after))
    for name in step.old[stmt_id]:
        if name not in inputs:
            parts.append(Comparison(after[name], "==", before[name]))
    return conjunction(parts)


def _chain(
    claim: Claim,
    origin: Any,
    stmt: Stmt,
    steps: Sequence[Any],
    tag: str,
) -> list[dict[str, Any]]:
    """One instance of ``stmt`` through ``steps``: its coordinates at every stage."""
    names = origin._origin_layout.coords[stmt.id]
    coords = claim.coordinates(names, tag)
    domain = _described(stmt.domain, f"the loops of {_said(origin._term, stmt.id)}")
    claim.hypotheses.append(domain.predicate(coords))
    stages = [dict(zip(names, coords, strict=True))]
    for k, step in enumerate(steps, start=1):
        after = dict(
            zip(
                step.new[stmt.id],
                claim.coordinates(step.new[stmt.id], f"{tag}{k}"),
                strict=True,
            )
        )
        relation = _relation(step, stmt.id, stages[-1], after, origin._term)
        after, relation = _kept(claim, after, relation)
        claim.hypotheses.append(relation)
        stages.append(after)
    return stages


def _kept(
    claim: Claim, after: dict[str, Any], relation: Any
) -> tuple[dict[str, Any], Any]:
    """A stage's loops its step's map equates with a name before it, as that name."""
    fresh = {var.name for var in after.values()}
    table: dict[str, Any] = {}
    rest = []
    for part in conjuncts(relation):
        copy = _copy(part, fresh, table)
        if copy is None:
            rest.append(part)
        else:
            table[copy[0]] = copy[1]
    if not table:
        return after, relation
    claim.coords = [var for var in claim.coords if var.name not in table]
    kept = {loop: table.get(var.name, var) for loop, var in after.items()}
    return kept, conjunction([substitute(part, table) for part in rest])


def _copy(
    part: Any, fresh: set[str], table: Mapping[str, Any]
) -> tuple[str, Any] | None:
    """``(name, value)`` for a conjunct ``new == old``: ``new`` fresh, ``old`` not."""
    if not (isinstance(part, Comparison) and part.operator == "=="):
        return None
    for new, old in ((part.left, part.right), (part.right, part.left)):
        if (
            isinstance(new, VAR_TYPES)
            and new.name in fresh
            and new.name not in table
            and isinstance(old, VAR_TYPES)
            and old.name not in fresh
        ):
            return new.name, old
    return None


def _classes(origin: Any) -> list[tuple[Stmt, Stmt, tuple, tuple]]:
    """Every pair of accesses a dependence can join, as the checker lists them."""
    schedule = _schedule_module()
    term = origin._term
    updating = {(dep.source, dep.sink) for dep in origin._updates}
    out = []
    for a in term.stmts:
        for b in term.stmts:
            for first in schedule._accesses(a, term):
                for second in schedule._accesses(b, term):
                    if first[1] != second[1] or len(first[2]) != len(second[2]):
                        continue
                    if first[0] == "read" and second[0] == "read":
                        continue
                    if (a.id, b.id) in updating and schedule._updating(
                        a, b, first[1], term
                    ):
                        continue
                    out.append((a, b, first, second))
    return out


def _same_cell(
    origin: Any,
    a: Stmt,
    b: Stmt,
    first: Sequence[Any],
    second: Sequence[Any],
    at_a: Mapping[str, Any],
    at_b: Mapping[str, Any],
    array: str | None = None,
) -> Any:
    """The two accesses touch one cell, axis by axis, as the checker reads it."""
    schedule = _schedule_module()
    scope_vars = (
        tuple(Var(iname) for iname in origin._term.scope_of(array))
        if array is not None
        else ()
    )
    if scope_vars:
        first = (*scope_vars, *first)
        second = (*scope_vars, *second)
    if not all(_affine(index) for index in (*first, *second)):
        return True
    params = set(origin._params) | set(origin._term.sizes)
    names_a = origin._origin_layout.coords[a.id]
    names_b = origin._origin_layout.coords[b.id]
    renaming_a = {name: _lanky_Var(f"x{k}'") for k, name in enumerate(names_a)}
    renaming_b = {name: _lanky_Var(f"y{k}'") for k, name in enumerate(names_b)}
    allowed_a = {f"x{k}'" for k in range(len(names_a))} | params
    allowed_b = {f"y{k}'" for k in range(len(names_b))} | params
    parts = []
    for left, right in zip(first, second, strict=True):
        if (
            schedule._index_text(left, renaming_a, allowed_a) is None
            or schedule._index_text(right, renaming_b, allowed_b) is None
        ):
            continue
        parts.append(
            Comparison(
                substitute(plain(left), dict(at_a)),
                "==",
                substitute(plain(right), dict(at_b)),
            )
        )
    return conjunction(parts)


def _concurrent_update_obligation(
    origin: Any, steps: Sequence[Any], array: str, witness: tuple
) -> Any:
    """Distinct updates to the same cell must run at different ordered times on the same
    work item."""
    from loopty.ir.term import commuting_op

    term = origin._term
    gone = set(origin._gone).union(*(s.gone for s in steps))
    writers = [
        (stmt, op)
        for stmt in term.stmts
        if stmt.id not in gone
        and stmt.assignee.array == array
        and (op := commuting_op(stmt, term)) is not None
    ]
    if any(_schedule_module()._unread(stmt.assignee.indices) for stmt, _ in writers):
        raise Unstatable(
            f"an update of {array} has an index isl cannot read exactly"
        )
    step = steps[-1]
    (source_id, source), (sink_id, sink), params = witness
    parts = []
    counterexample = None
    for a, op_a in writers:
        for b, op_b in writers:
            if op_a != op_b:
                continue
            claim = Claim(term)
            claim.hypotheses.extend(step.assumptions)
            first = _chain(claim, origin, a, steps, "a")
            second = _chain(claim, origin, b, steps, "b")
            claim.hypotheses.append(
                lexicographically_before(
                    _stage_time(origin, steps, 0, a.id, first[0]),
                    _stage_time(origin, steps, 0, b.id, second[0]),
                )
            )
            scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
            a_indices = (
                (*scope_vars, *a.assignee.indices) if scope_vars else a.assignee.indices
            )
            b_indices = (
                (*scope_vars, *b.assignee.indices) if scope_vars else b.assignee.indices
            )
            claim.hypotheses.append(
                _equal(
                    [substitute(plain(i), first[0]) for i in a_indices],
                    [substitute(plain(i), second[0]) for i in b_indices],
                )
            )
            times = _equal(
                _stage_time(origin, steps, len(steps), a.id, first[-1]),
                _stage_time(origin, steps, len(steps), b.id, second[-1]),
            )
            goals = [LogicalNot(times)]
            if step.work is not None:
                goals.append(
                    _work_item_goal(
                        claim, step.work, (a.id, "", first[-1]), (b.id, "", second[-1])
                    )
                )
            label = f"updates of {array} by {_said(term, a.id)} and {_said(term, b.id)}"
            part = _lanky_obligations().Part(
                f"updates_{len(parts)}", label, claim.close(conjunction(goals))
            )
            parts.append(part)
            if (a.id, b.id) == (source_id, sink_id):
                try:
                    values = dict(params)
                    values |= _stages(origin, a, steps, source, params, "a", part)
                    values |= _stages(origin, b, steps, sink, params, "b", part)
                except (Unstatable, isl.Error, KeyError, ValueError):
                    continue
                text = _pair_text(origin, (source_id, source), (sink_id, sink), params)
                counterexample = _counterexample(part, values, text)
    return _obligation(parts, counterexample, refuted=True)


def _class_label(term: Term, a: Stmt, b: Stmt, first: tuple, second: tuple) -> str:
    """``u[t, i - 1] read by ..."""
    second_cell = _cell(term, b, second[1], second[2])
    first_cell = (
        "the same cell" if _added(a) else _cell(term, a, first[1], first[2])
    )
    verb = {
        ("write", "read"): ("read", "written"),
        ("read", "write"): ("overwritten", "read"),
        ("write", "write"): ("written again", "written"),
    }[first[0], second[0]]
    return (
        f"{second_cell} {verb[0]} by {_said(term, b.id)} after {first_cell} is "
        f"{verb[1]} by "
        + ("the same statement" if a.id == b.id else _said(term, a.id))
    )


@dataclass
class _RefusalBindings:
    """Actual fresh variables and access sites in the independently stated parts."""

    work: dict[str, dict[str, str]] = field(default_factory=dict)
    body_values: dict[str, dict[str, int]] = field(default_factory=dict)
    within: dict[str, tuple] = field(default_factory=dict)
    extra: dict[str, tuple[tuple[str, ...], ...]] = field(default_factory=dict)


def cast_obligation(cast: Any) -> Any:
    """A cast fact of a schedule, stated for Lean (:class:`loopty.schedule.Cast`)."""
    origin = cast.schedule
    steps = tuple(cast.steps)
    # Logical parameters can have different fresh names in isl and Lean.
    # Record them as the independent part is stated, for concrete replay.
    bindings = _RefusalBindings()
    try:
        if cast.kind == "disjoint-writes":
            return _concurrent_update_obligation(origin, steps, *cast.refusal)
        if cast.kind == "bijective":
            parts = _bijective_parts(origin, steps)
        else:
            parts = _monotone_parts(origin, steps, bindings)
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if cast.refusal is not None:
        counterexample = _refusal(origin, steps, cast.refusal, parts, bindings)
    return _obligation(parts, counterexample, refuted=cast.refuted)


def _monotone_parts(
    origin: Any, steps: Sequence[Any], bindings: _RefusalBindings,
) -> list[Any]:
    lanky = _lanky_obligations()
    term = origin._term
    parts = []
    assumed = steps[-1].assumptions if steps else ()
    work = steps[-1].work if steps else None
    private = {
        step.window.array
        for step in steps
        if step.window is not None and step.window.private
    }
    scratch = {
        step.window.array
        for step in steps
        if step.window is not None and step.window.scratchpad
    }
    for found in _cast_classes(origin, steps):
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        a, b = found.a, found.b
        chain_a = _chain(claim, origin, a, steps, "a")
        chain_b = _chain(claim, origin, b, steps, "b")
        if found.kind == "window":
            first, second = found.accesses
            at_a = _footprint_place(
                claim, a, list(chain_a[0].values()), first.inames, first.domain, "c"
            )
            at_b = _footprint_place(
                claim, b, list(chain_b[0].values()), second.inames, second.domain, "d"
            )
            bindings.extra[found.name] = (
                tuple(var.name for var in at_a[len(a.inames):]),
                tuple(var.name for var in at_b[len(b.inames):]),
            )
            placement = found.window.placement
            claim.hypotheses.append(
                _equal(
                    placement.at(
                        [_renamed(i, first.inames, at_a) for i in first.indices]
                    ),
                    placement.at(
                        [_renamed(i, second.inames, at_b) for i in second.indices]
                    ),
                )
            )
            stage = len(found.window.steps)
            claim.hypotheses.append(
                lexicographically_before(
                    _stage_time(origin, steps, stage, a.id, chain_a[stage]),
                    _stage_time(origin, steps, stage, b.id, chain_b[stage]),
                )
            )
        elif found.kind == "carried":
            producer, at, stored_first = found.through
            p = claim.coordinates(producer.inames, "p")
            bindings.extra[found.name] = (tuple(var.name for var in p),)
            domain = _described(
                producer.domain, f"the loops of {_said(term, producer.id)}"
            )
            claim.hypotheses.append(domain.predicate(p))
            at_p = dict(zip(producer.inames, p, strict=True))
            reader, chain_r = (a, chain_a) if stored_first else (b, chain_b)
            # the producer's instance stored the cell the reader reads
            claim.hypotheses.append(
                _equal(
                    [
                        _renamed(i, producer.inames, p)
                        for i in producer.assignee.indices
                    ],
                    [substitute(plain(i), dict(chain_r[0])) for i in at],
                )
            )
            claim.hypotheses.append(
                _same_cell(
                    origin,
                    a,
                    b,
                    found.first[2],
                    found.second[2],
                    chain_a[0],
                    chain_b[0],
                    found.first[1],
                )
            )
            source = origin._origin_layout.coords
            writer, chain_x = (b, chain_b) if stored_first else (a, chain_a)
            then = _time(source, origin._origin_order, {}, producer.id, at_p)
            other = _time(source, origin._origin_order, {}, writer.id, chain_x[0])
            claim.hypotheses.append(
                lexicographically_before(then, other)
                if stored_first
                else lexicographically_before(other, then)
            )
            if a.id == b.id:
                names = list(chain_a[0])
                claim.hypotheses.append(
                    LogicalNot(
                        _equal(
                            [chain_a[0][name] for name in names],
                            [chain_b[0][name] for name in names],
                        )
                    )
                )
        else:
            claim.hypotheses.append(
                _same_cell(
                    origin,
                    a,
                    b,
                    found.first[2],
                    found.second[2],
                    chain_a[0],
                    chain_b[0],
                    found.first[1],
                )
            )
            source = origin._origin_layout.coords
            claim.hypotheses.append(
                lexicographically_before(
                    _time(source, origin._origin_order, {}, a.id, chain_a[0]),
                    _time(source, origin._origin_order, {}, b.id, chain_b[0]),
                )
            )
        goal = lexicographically_before(
            _stage_time(origin, steps, len(steps), a.id, chain_a[-1]),
            _stage_time(origin, steps, len(steps), b.id, chain_b[-1]),
        )
        # Private instances on different owners do not share a slot. RAW
        # value flow still requires the reader to run on its producer's owner;
        # only storage conflicts (including WAR/WAW of the original cells)
        # are conditional on sharing. Match Schedule._per_work_item without
        # importing its computed relations into the independently stated claim.
        storage_conflict = (
            found.kind == "window"
            or not (found.first[0] == "write" and found.second[0] == "read")
        )
        cells = (found.first, found.second) if found.kind == "source" else None
        private_conflict = found.first[1] in private and storage_conflict
        group_conflict = found.first[1] in scratch and storage_conflict
        if work is not None and (private_conflict or group_conflict):
            claim.hypotheses.append(
                _work_item_goal(
                    claim,
                    work,
                    (a.id, found.first[3], chain_a[-1]),
                    (b.id, found.second[3], chain_b[-1]),
                    may_share=True,
                    groups_only=group_conflict,
                    cells=cells,
                )
            )
        parts.append(lanky.Part(found.name, found.label, claim.close(goal)))
        if work is not None and not private_conflict:
            name = f"{found.name}_work_item"
            bindings.work[name] = {}
            # A separate local-barriers prerequisite checks the launch.
            exchanged = steps[-1].exchange
            if isinstance(exchanged, str):
                exchanged = (exchanged,)
            exchange = (
                bool(exchanged)
                and found.first[1] in exchanged
                and a.id != b.id
            )
            together = _work_item_goal(
                claim,
                work,
                (a.id, found.first[3], chain_a[-1]),
                (b.id, found.second[3], chain_b[-1]),
                groups_only=exchange,
                bound_parameters=bindings.work[name],
                cells=cells,
                body_values=bindings.body_values.setdefault(name, {}),
            )
            parts.append(
                lanky.Part(
                    name,
                    f"{found.label}, on one work group" if exchange
                    else f"{found.label}, on one work item",
                    claim.close(together),
                )
            )
    if work is not None:
        parts += _within_parts(origin, steps, work, bindings)
    if not parts:
        # no two accesses a dependence can join: there is nothing to reverse
        parts.append(
            lanky.Part(
                "no_dependence",
                f"{term.name} has no two accesses a dependence can join",
                Claim(term).close(True),
            )
        )
    return parts


def _work_item_goal(
    claim: Claim,
    work: Any,
    one: tuple[str, str, Mapping[str, Any]],
    other: tuple[str, str, Mapping[str, Any]],
    *,
    may_share: bool = False,
    groups_only: bool = False,
    bound_parameters: dict[str, str] | None = None,
    cells: tuple[tuple, tuple] | None = None,
    body_values: dict[str, int] | None = None,
) -> Any:
    """Two instances run on one work item of every hardware axis, as a proposition."""
    starts: dict[str, Any] = {}
    results: dict[str, Any] = {}

    def start(loop: str) -> Any:
        if loop not in starts:
            known = work.starts.get(loop)
            if known is None:
                starts[loop] = claim.fresh(f"start_{loop}")
                if bound_parameters is not None:
                    bound_parameters[starts[loop].name] = work.start_parameters[loop]
            else:
                starts[loop] = plain(known)
        return starts[loop]

    def at(end: tuple[str, str, Mapping[str, Any]], axis: str, side: int) -> Any:
        stmt_id, part, values = end
        loop = work.loops[stmt_id].get(axis)
        if loop is not None:
            begins = start(loop)
            if isinstance(begins, int) and not isinstance(begins, bool) and not begins:
                # loopy counts the work items from 0, as it mostly does
                return values[loop]
            return values[loop] - begins
        if part == "sum" and cells is not None:
            read, write = cells[side], cells[1 - side]
            if write[0] == "write" and write[3] == "" and read[1] == write[1]:
                item = work.body_item(
                    axis, read[1], stmt_id, read[2], (other, one)[side][0], write[2]
                )
                if item is not None:
                    binding = work.endpoints.body_axes[stmt_id, read[1], axis]
                    k = claim.fresh(f"{binding.loop}_read")
                    # The source read and write select the same cell. Retain
                    # that *source* index equation in the theorem over k.
                    index = plain(read[2][binding.component])
                    at_read = substitute(index, {binding.loop: k})
                    at_write = plain(write[2][binding.component])
                    claim.hypotheses.append(Comparison(at_read, "==", at_write))
                    if body_values is not None:
                        body_values[k.name] = int(at_write)
                    return k - binding.base
                return None
        if part == "" and axis in work.summed[stmt_id]:
            if (stmt_id, axis) in work.result_items:
                return work.result_items[stmt_id, axis]
            if axis not in results:
                name = "".join(c if c.isalnum() else "_" for c in axis)
                results[axis] = claim.fresh(f"result_{name}")
                if bound_parameters is not None:
                    bound_parameters[results[axis].name] = work.result_parameters[axis]
            return results[axis]
        return None

    equal = []
    for axis in work.axes:
        if groups_only and not axis.startswith("g."):
            continue
        first, second = at(one, axis, 0), at(other, axis, 1)
        if first is None or second is None:
            if may_share:
                # An access on every item intersects the other access's
                # owners. It does not, however, establish RAW owner equality.
                continue
            return False
        equal.append(Comparison(first, "==", second))
    return conjunction(equal)


def _within_parts(
    origin: Any, steps: Sequence[Any], work: Any, bindings: _RefusalBindings
) -> list[Any]:
    """A statement's sum reading a cell its own instruction writes, apart."""
    lanky = _lanky_obligations()
    schedule = _schedule_module()
    term = origin._term
    # the zeros no read sees are gone before any step (Schedule._gone)
    gone: set[str] = set(origin._gone)
    for step in steps:
        gone |= set(step.gone)
    # (statement, the cell its sum reads, its instruction's write)
    pairs: list[tuple[Stmt, tuple, tuple]] = []
    for stmt in term.stmts:
        if stmt.id in gone:
            continue
        accesses = schedule._accesses(stmt, term)
        for read in accesses:
            if read[0] != "read" or read[3] != "sum":
                continue
            for write in accesses:
                if write[0] == "write" and write[3] == "" and write[1] == read[1]:
                    pairs.append((stmt, tuple(read[2]), write))
    for step in steps:
        if step.substituted is None:
            continue
        array, producer, readers = step.substituted
        stored = producer.assignee.indices
        reads = [
            (name, indices)
            for kind, name, indices, _part in schedule._accesses(producer, term)
            if kind == "read"
        ]
        for reader in readers:
            if reader.id in gone:
                continue
            accesses = schedule._accesses(reader, term)
            for kind, name, at, part in accesses:
                if kind != "read" or name != array or part != "sum":
                    continue
                renaming = {
                    index.name: plain(value)
                    for index, value in zip(stored, at, strict=True)
                }
                for read, indices in reads:
                    moved = tuple(substitute(plain(i), renaming) for i in indices)
                    for write in accesses:
                        if write[0] == "write" and write[3] == "" and write[1] == read:
                            pairs.append((reader, moved, write))
    assumed = steps[-1].assumptions
    parts = []
    for count, (stmt, cell, write) in enumerate(
        pair for pair in pairs if len(pair[1]) == len(pair[2][2])
    ):
        loops = work.loops[stmt.id]
        apart = [axis for axis in work.axes if loops.get(axis) is None]
        if not apart:
            continue
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        chain = _chain(claim, origin, stmt, steps, "a")
        same = _same_cell(
            origin, stmt, stmt, cell, write[2], chain[0], chain[0], write[1]
        )
        claim.hypotheses.append(same)
        written = _cell(term, stmt, write[1], write[2])
        name = f"within_{count}"
        bindings.within[name] = (stmt, cell, write)
        goal = _work_item_goal(
            claim, work, (stmt.id, "sum", chain[-1]), (stmt.id, "", chain[-1]),
            cells=(("read", write[1], cell, "sum"), write),
            body_values=bindings.body_values.setdefault(name, {}),
        )
        parts.append(
            lanky.Part(
                f"within_{count}",
                f"the sum of {_said(term, stmt.id)} reads {written}, which its "
                "instruction "
                f"writes, on another work item of {', '.join(apart)}",
                claim.close(goal),
            )
        )
    return parts


def plain(expr: Any) -> Any:
    """``expr`` with the casts of the trace taken off, as native Lanky TermIR."""
    from loopty.ir.expr import loopty_from_pymbolic

    return loopty_from_pymbolic(_schedule_module()._plain(expr))


def _stage_time(
    origin: Any, steps: Sequence[Any], stage: int, stmt_id: str, values: Any
) -> list[Any]:
    """A statement's time vector after the first ``stage`` steps."""
    if stage == 0:
        return _time(
            origin._origin_layout.coords, origin._origin_order, {}, stmt_id, values
        )
    step = steps[stage - 1]
    return _time(step.new, step.order, step.tags, stmt_id, values, step.unordered)


@dataclass(frozen=True)
class _Class:
    """One dependence class of a cast, as the steps before it leave the term."""

    name: str
    label: str
    a: Stmt
    b: Stmt
    first: tuple
    second: tuple
    kind: str = "source"
    window: Any = None
    accesses: tuple = ()
    through: Any = None


def _cast_classes(origin: Any, steps: Sequence[Any]) -> list[_Class]:
    """Every dependence class a cast after ``steps`` is checked on."""
    from loopty.verify import window as win

    schedule = _schedule_module()
    term = origin._term
    # the zeros no read sees are gone before any step (Schedule._gone)
    gone: set[str] = set(origin._gone)
    for step in steps:
        gone |= set(step.gone)
    out: list[_Class] = []
    for n, (a, b, first, second) in enumerate(_classes(origin)):
        if a.id in gone or b.id in gone:
            continue
        out.append(
            _Class(
                f"dependence_{n}",
                _class_label(origin._term, a, b, first, second),
                a,
                b,
                first,
                second,
            )
        )
    count = 0
    for step in steps:
        if step.substituted is None:
            continue
        array, producer, readers = step.substituted
        stored = producer.assignee.indices
        # each read once: u[j] * u[j] reads one cell
        reads = list(
            {
                (access[1], tuple(render(i) for i in access[2])): access
                for access in schedule._accesses(producer, term)
                if access[0] == "read"
            }.values()
        )
        writes = [
            (stmt, access)
            for stmt in term.stmts
            if stmt.id not in gone
            for access in schedule._accesses(stmt, term)
            if access[0] == "write"
        ]
        for reader in readers:
            if reader.id in gone:
                continue
            for kind, name, at, part in schedule._accesses(reader, term):
                if kind != "read" or name != array:
                    continue
                renaming = {
                    index.name: plain(value)
                    for index, value in zip(stored, at, strict=True)
                }
                for _kind, read, indices, _part in reads:
                    moved = tuple(substitute(plain(i), renaming) for i in indices)
                    mine = ("read", read, moved, part)
                    for writer, access in writes:
                        if access[1] != read or len(access[2]) != len(moved):
                            continue
                        for stored_first in (True, False):
                            pair = (
                                (reader, writer, mine, access)
                                if stored_first
                                else (writer, reader, access, mine)
                            )
                            a, b, first, second = pair
                            out.append(
                                _Class(
                                    f"carried_{count}",
                                    _class_label(origin._term, a, b, first, second)
                                    + f", through {_said(origin._term, producer.id)}",
                                    a,
                                    b,
                                    first,
                                    second,
                                    kind="carried",
                                    through=(producer, tuple(at), stored_first),
                                )
                            )
                            count += 1
    count = 0
    for step in steps:
        window = step.window
        if window is None:
            continue
        found = win.window_accesses(term, window)
        for one in found:
            for other in found:
                if one.kind == "read" and other.kind == "read":
                    continue
                first = (one.kind, window.array, one.indices, one.part)
                second = (other.kind, window.array, other.indices, other.part)
                out.append(
                    _Class(
                        f"window_{count}",
                        _class_label(origin._term, one.stmt, other.stmt, first, second)
                        + f", one slot of {window.placement}",
                        one.stmt,
                        other.stmt,
                        first,
                        second,
                        kind="window",
                        window=window,
                        accesses=(one, other),
                    )
                )
                count += 1
    return out


def _bijective_parts(origin: Any, steps: Sequence[Any]) -> list[Any]:
    lanky = _lanky_obligations()
    term = origin._term
    step = steps[-1]
    earlier = steps[:-1]
    assumed = step.assumptions
    gone: set[str] = set(origin._gone)
    for earlier_step in steps:
        gone |= set(earlier_step.gone)
    parts = []
    for stmt in term.stmts:
        if stmt.id not in step.isl_maps or stmt.id in gone:
            continue
        old = step.old[stmt.id]
        new = step.new[stmt.id]
        mapping = step.isl_maps[stmt.id]
        inputs = tuple(mapping.get_var_names(isl.dim_type.in_))

        # every instance has an image, isl's functional form the witness
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        before = _chain(claim, origin, stmt, earlier, "a")[-1]
        images = claim.fresh_all(new, "image")
        relation = _relation(step, stmt.id, before, images, term)
        params = {name: Var(name) for name in mapping.get_var_names(isl.dim_type.param)}
        form = _functional_form(mapping, [before[name] for name in inputs], params)
        witness = []
        if form is not None:
            names = mapping.get_var_names(isl.dim_type.out)
            for condition, found in form:
                outputs = dict(zip(names, found, strict=True))
                values = tuple(outputs.get(name, before.get(name)) for name in new)
                witness.append(lanky.Piece(values, condition))
        from lanky.terms import Exists

        goal = Exists(tuple((images[name], Int) for name in new), relation)
        hints = lanky.Hints(witness=tuple(witness)) if witness else lanky.Hints()
        parts.append(
            lanky.Part(
                f"{stmt.id}_total",
                f"every instance of {_said(term, stmt.id)} has an image",
                claim.close(goal),
                hints,
            )
        )

        # one image only
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        before = _chain(claim, origin, stmt, earlier, "a")[-1]
        first = dict(zip(new, claim.coordinates(new, "c"), strict=True))
        second = dict(zip(new, claim.coordinates(new, "d"), strict=True))
        claim.hypotheses.append(_relation(step, stmt.id, before, first, term))
        claim.hypotheses.append(_relation(step, stmt.id, before, second, term))
        goal = _equal([first[n] for n in new], [second[n] for n in new])
        parts.append(
            lanky.Part(
                f"{stmt.id}_single_valued",
                f"no instance of {_said(term, stmt.id)} has two images",
                claim.close(goal),
            )
        )

        # no two instances share an image
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        one = _chain(claim, origin, stmt, earlier, "a")[-1]
        other = _chain(claim, origin, stmt, earlier, "b")[-1]
        image = dict(zip(new, claim.coordinates(new, "c"), strict=True))
        claim.hypotheses.append(_relation(step, stmt.id, one, image, term))
        claim.hypotheses.append(_relation(step, stmt.id, other, image, term))
        goal = _equal([one[n] for n in old], [other[n] for n in old])
        parts.append(
            lanky.Part(
                f"{stmt.id}_injective",
                f"no two instances of {_said(term, stmt.id)} share an image",
                claim.close(goal),
            )
        )
    if not parts:
        # a step that moves no statement renames nothing, which is one for one
        claim = Claim(term)
        parts.append(
            lanky.Part(
                "identity",
                f"{step.text} moves no instance",
                claim.close(True),
            )
        )
    return parts


def _access_at(
    inames: Sequence[str], domain: isl.Set, indices: Sequence[Any],
    coords: Mapping[str, int], params: Mapping[str, int],
) -> isl.Map:
    """The exact access at the supplied loops, with sum binders still free."""
    from loopty.verify.window import affine_indices

    if not affine_indices(indices):
        raise Unstatable("an indirect access has no exact witness map")
    relation = flow.access_relation(inames, domain, indices)
    relation = _schedule_module()._at_sizes(relation, params)
    for i, name in enumerate(inames):
        if name in coords:
            relation = relation.fix_val(isl.dim_type.in_, i, int(coords[name]))
    return relation


def _shared_access(
    first: isl.Map, second: isl.Map, placement: Any = None,
) -> Any:
    """Concrete loops reaching the same cell, or the same slot when requested."""
    from loopty.verify.oracle import sample_pair
    from loopty.verify.window import _aligned

    if placement is not None:
        slot = placement.isl_map()
        first = first.apply_range(slot)
        second = second.apply_range(slot)
    first, second = _aligned(first, second)
    return sample_pair(first.apply_range(second.reverse()))


def _carried_point(
    origin: Any, found: _Class, source: Mapping[str, int], sink: Mapping[str, int],
    params: Mapping[str, int], binders: Sequence[str],
) -> dict[str, int] | None:
    """A producer that supplied the read and has the dependence's original order."""
    from lanky.terms import structurally_equal

    from loopty.verify.window import accesses, lift

    producer, requested, stored_first = found.through
    reader, read_at = (found.a, source) if stored_first else (found.b, sink)
    writer, wrote_at = (found.b, sink) if stored_first else (found.a, source)
    layout = origin._origin_layout
    ordered = origin._before if stored_first else origin._before.reverse()
    ordered = _schedule_module()._at_sizes(ordered, params)
    ordered = ordered.fix_val(isl.dim_type.out, 0, layout.index(writer.id))
    for k, name in enumerate(writer.inames, start=1):
        ordered = ordered.fix_val(isl.dim_type.out, k, wrote_at[name])
    allowed = ordered.domain().apply(
        lift(producer, layout.index(producer.id), layout.width)
    )
    writing = _access_at(
        producer.inames, producer.domain, producer.assignee.indices, {}, params
    )
    writing = writing.intersect_domain(allowed)
    for access in accesses(origin._term, producer.assignee.array, (reader,)):
        if access.kind != "read" or not structurally_equal(access.indices, requested):
            continue
        reading = _access_at(access.inames, access.domain, requested, read_at, params)
        pair = _shared_access(reading, writing)
        if pair is not None:
            taken, stored = pair
            values = _point(binders, stored)
            # The original read spelling in the carried premise retains its
            # enclosing sum binders. The statement's own loops have stage names.
            own = len(reader.inames)
            values.update(_point(access.inames[own:], taken[own:]))
            return values
    return None


def _window_pair_point(
    found: _Class, source: Mapping[str, int], sink: Mapping[str, int],
    params: Mapping[str, int], names: tuple[tuple[str, ...], ...],
) -> dict[str, int] | None:
    """Reduction coordinates on each end of a cast that reordered one slot."""
    a, b = found.accesses
    left = _access_at(a.inames, a.domain, a.indices, source, params)
    right = _access_at(b.inames, b.domain, b.indices, sink, params)
    pair = _shared_access(left, right, found.window.placement)
    if pair is None:
        return None
    x, y = pair
    return {
        **_point(names[0], x[len(a.stmt.inames):]),
        **_point(names[1], y[len(b.stmt.inames):]),
    }


def _refusal(
    origin: Any, steps: Sequence[Any], refusal: Any, parts: Sequence[Any],
    bindings: _RefusalBindings,
) -> Any:
    """The refused class and isl's pair, as a counterexample to its part."""
    from lanky.terms import structurally_equal

    crossing = isinstance(refusal, _schedule_module()._WorkItemRefusal)
    dep, witness = (refusal.dependence, refusal.witness) if crossing else refusal
    if not witness:
        return None
    (source_id, source), (sink_id, sink), params = witness
    kinds = {
        "raw": ("write", "read"),
        "war": ("read", "write"),
        "waw": ("write", "write"),
    }
    wanted = kinds.get(dep.kind)
    text = _pair_text(origin, (source_id, source), (sink_id, sink), params)
    if crossing:
        one, other = refusal.items
        text += f", on work items {one} and {other} of {refusal.axis}"
    if crossing and dep.within_read is not None:
        for name, (stmt, cell, write) in bindings.within.items():
            if (
                stmt.id != source_id or stmt.id != sink_id or source != sink
                or write[1] != dep.array
                or not structurally_equal(cell, dep.within_read)
                or not structurally_equal(write[2], dep.sink_indices)
            ):
                continue
            part = next(p for p in parts if p.name == name)
            try:
                values = dict(params)
                values.update(_stages(origin, stmt, steps, source, params, "a", part))
            except (Unstatable, isl.Error, KeyError, ValueError):
                return None
            values.update(bindings.body_values.get(name, {}))
            return _counterexample(part, values, text)
        return None
    for found in _cast_classes(origin, steps):
        a, b, first, second = found.a, found.b, found.first, found.second
        if (found.kind == "window") != (getattr(dep, "window", None) is not None):
            continue
        if (found.kind == "carried") != bool(dep.through):
            continue
        if found.kind == "carried" and found.through[0].assignee.array != dep.through:
            continue
        if (a.id, b.id) != (dep.source, dep.sink) or (first[0], second[0]) != wanted:
            continue
        if crossing and (first[3], second[3]) != (dep.source_part, dep.sink_part):
            continue
        from loopty.ir.expr import loopty_from_pymbolic

        if (
            first[1] != dep.array
            or not structurally_equal(
                tuple(loopty_from_pymbolic(e) for e in first[2]),
                tuple(loopty_from_pymbolic(e) for e in dep.source_indices),
            )
            or not structurally_equal(
                tuple(loopty_from_pymbolic(e) for e in second[2]),
                tuple(loopty_from_pymbolic(e) for e in dep.sink_indices),
            )
        ):
            continue
        name = f"{found.name}_work_item" if crossing else found.name
        part = next((p for p in parts if p.name == name), None)
        if part is None:
            return None
        try:
            values = dict(params)
            for stmt, coords, tag in ((a, source, "a"), (b, sink, "b")):
                values |= _stages(origin, stmt, steps, coords, params, tag, part)
            extra = {}
            if found.kind == "carried":
                extra = _carried_point(
                    origin, found, source, sink, params, bindings.extra[found.name][0]
                )
            elif found.kind == "window" and "sum" in (first[3], second[3]):
                extra = _window_pair_point(
                    found, source, sink, params, bindings.extra[found.name]
                )
            if extra is None:
                continue
            values.update(extra)
        except (Unstatable, isl.Error, KeyError, ValueError):
            return None
        if crossing:
            values.update(bindings.body_values.get(name, {}))
            values |= {
                binder: refusal.hidden[parameter]
                for binder, parameter in bindings.work[name].items()
                if parameter in refusal.hidden
            }
        return _counterexample(part, values, text)
    return None


def _pair_text(
    origin: Any,
    source: tuple[str, Mapping[str, int]],
    sink: tuple[str, Mapping[str, int]],
    params: Mapping[str, int],
) -> str:
    """``u[t + 1, i] = ... (f.py:3) at t=0, i=8 and the same statement at t=1,
    i=7, where nt=16``: a refused pair, as the refusal names it."""
    from loopty.ir.source import instances_text

    named = getattr(origin, "_named", None)
    if callable(named):
        first, second = named(source, sink)
    else:
        first, second = instances_text(
            {stmt.id: stmt for stmt in origin._term.stmts}, source, sink
        )
    sizes = ", ".join(f"{k}={v}" for k, v in params.items())
    return f"{first} and {second}" + (f", where {sizes}" if sizes else "")


def _stages(
    origin: Any,
    stmt: Stmt,
    steps: Sequence[Any],
    coords: Mapping[str, int],
    params: Mapping[str, int],
    tag: str,
    part: Any,
) -> dict[str, int]:
    """Every coordinate of one instance at every stage, by its name in ``part``."""
    binders = {var.name for var, _ in part.term.binders}

    def named(loop: str, suffix: str) -> str:
        name = f"{loop}_{suffix}"
        while name not in binders and name + "_" in binders:
            name += "_"
        return name

    out: dict[str, int] = {}
    current = dict(coords)
    for loop, value in current.items():
        out[named(loop, tag)] = int(value)
    for k, step in enumerate(steps, start=1):
        after: dict[str, int] = {}
        mapping = step.isl_maps.get(stmt.id)
        if mapping is not None:
            inputs = mapping.get_var_names(isl.dim_type.in_)
            outputs = mapping.get_var_names(isl.dim_type.out)
            fixed = mapping
            names = fixed.get_var_names(isl.dim_type.param)
            for name, value in params.items():
                if name in names:
                    fixed = fixed.fix_val(
                        isl.dim_type.param,
                        names.index(name),
                        isl.Val.int_from_si(fixed.get_ctx(), int(value)),
                    )
            for position, name in enumerate(inputs):
                fixed = fixed.fix_val(
                    isl.dim_type.in_,
                    position,
                    isl.Val.int_from_si(fixed.get_ctx(), int(current[name])),
                )
            point = fixed.range().sample_point()
            for position, name in enumerate(outputs):
                value = point.get_coordinate_val(isl.dim_type.set, position)
                after[name] = value.to_python()
        for name in step.old[stmt.id]:
            if name not in after and name in current:
                after[name] = current[name]
        current = {name: after[name] for name in step.new[stmt.id]}
        for loop, value in current.items():
            out[named(loop, f"{tag}{k}")] = int(value)
    return out


# }}}


# {{{ a layout a kernel rewrites, kept by every write


def _lean_name(text: str) -> str:
    """``scan_flat_2_S0``: an id as a part's name, which Lean reads."""
    import re

    return re.sub(r"\W", "_", text)


def row_starts_obligation(
    term: Term,
    offsets: str,
    counts: str,
    rows: Any,
    stmts: Sequence[Stmt],
    verdict: Any,
) -> Any:
    """A layout fact decided by the row starts, stated for Lean: the induction step."""
    from lanky.terms import Subscript

    lanky = _lanky_obligations()
    parts = []
    try:
        for stmt in stmts:
            claim = Claim(term)
            coords = claim.coordinates(stmt.inames)
            domain = _described(stmt.domain, f"the loops of {_said(term, stmt.id)}")
            claim.hypotheses.append(domain.predicate(coords))
            q = claim.fresh("q")
            off, cnt = Var(offsets), Var(counts)
            start = Comparison(Subscript(off, 0), "==", 0)
            step = Forall(
                ((q, Int),),
                Comparison(
                    Subscript(off, q),
                    "==",
                    Subscript(off, q - 1) + Subscript(cnt, q - 1),
                ),
                LogicalAnd((Comparison(1, "<=", q), Comparison(q, "<=", rows))),
            )
            claim.hypotheses += [start, step]
            (cell,) = stmt.assignee.indices
            at = _renamed(plain(cell), stmt.inames, coords)
            value = _renamed(plain(stmt.expr), stmt.inames, coords)
            goal = Comparison(value, "==", Subscript(off, at))
            closed = claim.close(goal)
            guard = [render(part) for part in conjuncts(closed.guard)]
            hints = lanky.Hints(
                instances=(lanky.Instance(guard.index(render(step)), (at,)),)
            )
            label = (
                f"{_said(term, stmt.id)} stores into {offsets}[{render(cell)}] the "
                "value it "
                f"holds, where {offsets} starts at 0 and steps by {counts}"
            )
            parts.append(
                lanky.Part(f"{_lean_name(stmt.id)}_keeps", label, closed, hints)
            )
    except (Unstatable, ValueError) as exc:
        return _declined(str(exc))
    return _obligation(parts, refuted=verdict.ok is False)


def merged_obligation(questions: Sequence[tuple[str, Any]], verdict: Any) -> Any:
    """One obligation of several questions' parts, each named by its statement."""
    lanky = _lanky_obligations()
    parts = []
    for name, question in questions:
        obligation = question.lean_obligation()
        if obligation.declined:
            return _declined(f"{name}: {obligation.declined}")
        for part in obligation.parts:
            parts.append(
                lanky.Part(
                    f"{_lean_name(name)}_{part.name}",
                    f"{name}: {part.label}",
                    part.term,
                    part.hints,
                )
            )
    return _obligation(parts, refuted=verdict.ok is False)


# }}}


# {{{ a declared layout: in bounds, one for one, onto, the same as another


def _layout_claim(layout: Any, *others: Any) -> Claim:
    """A claim over a layout's cells: its sizes are not negative."""
    sizes: set[str] = set()
    for one in (layout, *others):
        sizes |= set(one.size_names())
    return Claim(None, sizes=frozenset(sizes))


def _piece_place(claim: Claim, piece: Any, tag: str = "") -> list[Any]:
    """Coordinates for a cell of ``piece``, in its cells: a hypothesis."""
    coords = claim.coordinates(piece.names, tag)
    cells = _described(piece.cells, f"the cells of {piece.label}")
    claim.hypotheses.append(cells.predicate(coords))
    return coords


def _address(piece: Any, coords: Sequence[Any], written: bool = False) -> Any:
    """The address ``piece`` stores the cell ``coords`` at."""
    from loopty.ir.layout import components

    address = piece.address
    if written and getattr(piece, "written", None) is not None:
        address = piece.written

    return tuple(_renamed(plain(a), piece.names, coords) for a in components(address))


def _in_buffer(layout: Any, address: Any) -> Any:
    """``0 <= address < k``: an address of the layout's buffer, ``Fin[k]``."""
    if not layout.polynomial:
        buffer = _described(layout.addresses(), "the addresses of the buffer")
        return buffer.predicate(address)
    from loopty.ir.layout import components

    return conjunction([
        part for a, extent in zip(address, components(layout.buffer), strict=True)
        for part in (Comparison(0, "<=", a), Comparison(a, "<", plain(extent)))
    ])


# {{{ a layout at every size: the steps omega lacks

# A layout whose address multiplies an index by a size, ``n**3 * e + (i + n * j
# + n**2 * k)``, is one omega reads with each product an atom it knows nothing
# of. Where it is a mixed radix (:meth:`loopty.ir.layout.Layout.radix`), each digit
# times the product of the extents nested inside it, the facts follow by a few
# steps on the digits, which Lean is given (:mod:`lanky.obligations`):
#
# - every stride and every digit's term is not negative, and a digit's term is
#   at most the next stride less its own, ``n * (n - 1 - j)``: in bounds;
# - two cells at one address agree on the first digit, from the outermost, on
#   which they would differ, since a larger digit there outweighs every digit
#   inside it: one for one, by a case split from the outermost digit;
# - an address's digits are its remainders by the extents, from the innermost,
#   ``c % n``, ``c // n % n``: onto, with each quotient's equation multiplied
#   by its stride, and the case of an extent that is zero, where the buffer is
#   empty.
#
# The arithmetic is multiplied out before ``omega`` reads it, so that each
# product of unknowns is one atom however it is written.


def _is_one(term: Any) -> bool:
    return isinstance(term, int) and not isinstance(term, bool) and term == 1


def _multiplies() -> bool:
    """Whether lanky takes the hints of arithmetic where unknowns multiply."""
    lanky = _lanky_obligations()
    fields = getattr(lanky.Hints, "__dataclass_fields__", {})
    return hasattr(lanky, "Product") and "ring" in fields


def _ring() -> Any:
    """The hint that multiplies the arithmetic out, where lanky takes it."""
    lanky = _lanky_obligations()
    return lanky.Hints(ring=True) if _multiplies() else lanky.Hints()


def _product_of(factors: Sequence[Any]) -> Any:
    """``a * b * c``, nested from the left, as a stride is."""
    out = factors[0]
    for factor in factors[1:]:
        out = _lanky_Product((out, factor))
    return out


def _stride_products(levels: Sequence[Any]) -> list[Any]:
    """Every stride that is a product of extents is not negative: ``0 ≤ n * n``."""
    lanky = _lanky_obligations()
    out = []
    for before, level in zip(levels, levels[1:]):
        if not _is_one(before.stride):
            out.append(lanky.Product(before.stride, before.extent))
    return out


def _digit_products(levels: Sequence[Any], cell: Mapping[str, Any]) -> list[Any]:
    """Each digit's term between ``0`` and the next stride less its own."""
    lanky = _lanky_obligations()
    out = []
    for level in levels:
        if _is_one(level.stride):
            continue
        digit = cell[level.name]
        out.append(lanky.Product(level.stride, digit))
        out.append(lanky.Product(level.stride, level.extent - 1 - digit))
    return out


def _radix_bounds_hints(layout: Any, coords: Sequence[Any]) -> Any:
    """The steps of a mixed radix's in-bounds part (see above)."""
    lanky = _lanky_obligations()
    levels = layout.radix()
    if levels is None or not _multiplies():
        return _ring()
    cell = dict(zip(layout.pieces[0].names, coords, strict=True))
    return lanky.Hints(
        products=(*_stride_products(levels), *_digit_products(levels, cell)),
        ring=True,
    )


def _radix_injective_hints(
    layout: Any, one: Sequence[Any], other: Sequence[Any]
) -> Any:
    """The steps of a mixed radix's one-for-one part, split from the outermost digit."""
    lanky = _lanky_obligations()
    levels = layout.radix()
    if levels is None or not _multiplies():
        return _ring()
    names = layout.pieces[0].names
    c = dict(zip(names, one, strict=True))
    d = dict(zip(names, other, strict=True))
    products = [
        *_stride_products(levels),
        *_digit_products(levels, c),
        *_digit_products(levels, d),
    ]
    cases: list[Any] = []
    equal: list[Any] = []
    for level in reversed(levels[1:]):
        x, y = c[level.name], d[level.name]
        cases.append(conjunction([*equal, Comparison(x, "<", y)]))
        cases.append(conjunction([*equal, Comparison(y, "<", x)]))
        equal.append(Comparison(x, "==", y))
        stride = level.stride
        products += [
            lanky.Product(stride, y - x - 1, in_cases=True),
            lanky.Product(stride, x - y - 1, in_cases=True),
            lanky.Product(stride, x - y, in_cases=True),
            lanky.Product(stride, y - x, in_cases=True),
        ]
    splits = ()
    if cases:
        cases.append(conjunction(equal))
        splits = (disjunction(cases),)
    return lanky.Hints(products=tuple(products), splits=splits, ring=True)


def _radix_onto_hints(layout: Any, address: Any) -> Any:
    """The steps of a mixed radix's onto part: the digits by division, the witness."""
    lanky = _lanky_obligations()
    levels = layout.radix()
    if levels is None or not _multiplies():
        return _ring()
    quotients: list[Any] = [address]
    for level in levels[:-1]:
        quotients.append(_lanky_FloorDiv(quotients[-1], level.extent))
    digits = {
        level.name: _lanky_Remainder(quotients[d], level.extent)
        for d, level in enumerate(levels[:-1])
    }
    top = levels[-1]
    digits[top.name] = quotients[-1]
    witness = tuple(digits[name] for name in layout.pieces[0].names)

    def literal(term: Any) -> bool:
        return isinstance(term, int) and not isinstance(term, bool) and term > 0

    divisors: list[Any] = []
    for level in levels[:-1]:
        if not literal(level.extent) and all(
            render(level.extent) != render(other) for other in divisors
        ):
            divisors.append(level.extent)
    extents = [level.extent for level in levels]
    everywhere = list(_stride_products(levels))
    in_cases = []
    splits = [
        LogicalOr((Comparison(divisor, "<=", 0), Comparison(divisor, ">", 0)))
        for divisor in divisors
    ]
    for divisor in divisors:
        # an extent of zero leaves the buffer empty: its product is not positive
        rest = list(extents)
        rest.pop(next(k for k, e in enumerate(rest) if render(e) == render(divisor)))
        if rest:
            for k in range(1, len(rest)):
                everywhere.append(lanky.Product(_product_of(rest[:k]), rest[k]))
            in_cases.append(
                lanky.Product(0 - divisor, _product_of(rest), in_cases=True)
            )
    splits.append(
        LogicalOr(
            (
                Comparison(quotients[-1], "<", top.extent),
                Comparison(top.extent, "<=", quotients[-1]),
            )
        )
    )
    for d, level in enumerate(levels[:-1]):
        if d == 0:
            continue
        stride = level.stride
        q, nxt = quotients[d], quotients[d + 1]
        written = _lanky_Remainder(q, level.extent) + nxt * level.extent
        in_cases += [
            lanky.Product(stride, q - written, in_cases=True),
            lanky.Product(stride, written - q, in_cases=True),
            lanky.Product(stride, digits[level.name], in_cases=True),
        ]
    if not _is_one(top.stride):
        in_cases += [
            lanky.Product(top.stride, quotients[-1], in_cases=True),
            lanky.Product(top.stride, quotients[-1] - top.extent, in_cases=True),
        ]
    return lanky.Hints(
        witness=(lanky.Piece(witness),),
        splits=tuple(splits),
        products=(*everywhere, *in_cases),
        quotients=tuple(
            lanky.Quotient(quotients[d], level.extent)
            for d, level in enumerate(levels[:-1])
        ),
        ring=True,
    )


# }}}


def layout_bounds_obligation(layout: Any, verdict: Any) -> Any:
    """Every cell of a layout is at an address of its buffer: a part per piece."""
    from loopty.ir.layout import _cell_at, _explained, _fixed

    lanky = _lanky_obligations()
    parts = []
    counterexample = None
    try:
        for k, piece in enumerate(layout.pieces):
            claim = _layout_claim(layout)
            coords = _piece_place(claim, piece)
            goal = _in_buffer(layout, _address(piece, coords))
            hints = (
                _radix_bounds_hints(layout, coords)
                if layout.polynomial
                else lanky.Hints()
            )
            parts.append(
                lanky.Part(
                    f"in_bounds_{k}",
                    f"the address of a cell of {piece.label}",
                    claim.close(goal),
                    hints,
                )
            )
            if (
                not verdict.ok and verdict.witness and counterexample is None
                and not layout.polynomial
            ):
                # The failed subset is of addresses. The part quantifies over
                # one piece's cells; read an actual preimage in that piece.
                params = dict(verdict.parameters or {})
                address = tuple(verdict.witness)
                cell = _cell_at(layout, address, params)
                if cell is not None:
                    relation = _fixed(piece.relation(), params)
                    for axis, value in enumerate(address):
                        relation = relation.fix_val(isl.dim_type.out, axis, value)
                    for i, value in enumerate(cell):
                        relation = relation.fix_val(isl.dim_type.in_, i, value)
                    if not relation.is_empty():
                        values = {**params, **_point([v.name for v in coords], cell)}
                        text = _explained(layout, "in-bounds", verdict)
                        counterexample = _counterexample(
                            parts[-1], values, text or str(cell)
                        )
    except (Unstatable, isl.Error) as exc:
        return _declined(str(exc))
    return _obligation(parts, counterexample, refuted=verdict.ok is False)


def layout_injective_obligation(layout: Any, verdict: Any) -> Any:
    """No two cells of a layout at one address: a part per pair of pieces."""
    lanky = _lanky_obligations()
    parts = []
    try:
        pieces = layout.pieces
        for i, first in enumerate(pieces):
            for j in range(i, len(pieces)):
                second = pieces[j]
                claim = _layout_claim(layout)
                one = _piece_place(claim, first, "c")
                other = _piece_place(claim, second, "d")
                claim.hypotheses.append(
                    _equal(_address(first, one), _address(second, other))
                )
                hints = (
                    _radix_injective_hints(layout, one, other)
                    if layout.polynomial
                    else lanky.Hints()
                )
                parts.append(
                    lanky.Part(
                        f"one_for_one_{i}_{j}",
                        f"a cell of {first.label} and one of {second.label} at one "
                        "address",
                        claim.close(_equal(one, other)),
                        hints,
                    )
                )
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok and verdict.witness and len(layout.pieces) == 1:
        rank = layout.rank
        part = parts[0]
        names = [var.name for var, _ in part.term.binders]
        coords = [name for name in names if name.endswith(("_c", "_d"))]
        values = dict(verdict.parameters or {})
        values |= _point(coords, list(verdict.witness[: 2 * rank]))
        counterexample = _counterexample(
            part, values, ", ".join(f"{k}={v}" for k, v in values.items())
        )
    return _obligation(parts, counterexample, refuted=verdict.ok is False)


def layout_onto_obligation(layout: Any, verdict: Any) -> Any:
    """Every address of a layout's buffer stores a cell: a ∀∃, witnessed."""
    from lanky.terms import Exists

    lanky = _lanky_obligations()
    try:
        from loopty.ir.layout import _buffer_text

        claim = _layout_claim(layout)
        x = claim.coordinates(layout.address_names)
        claim.hypotheses.append(_in_buffer(layout, x))
        options = []
        for piece in layout.pieces:
            ys = claim.fresh_all(piece.names, "cell")
            values = [ys[name] for name in piece.names]
            cells = _described(piece.cells, f"the cells of {piece.label}")
            body = conjunction(
                [
                    cells.predicate(values),
                    _equal(_address(piece, values), x),
                ]
            )
            options.append(
                Exists(tuple((ys[name], Int) for name in piece.names), body)
            )
        goal = disjunction(options) if len(options) > 1 else options[0]
        if layout.polynomial:
            hints = _radix_onto_hints(layout, x[0]) if len(x) == 1 else lanky.Hints()
        else:
            hints = _isl_inverse(layout, x)
        part = lanky.Part(
            "onto",
            f"a cell at every address of {_buffer_text(layout.buffer)}",
            claim.close(goal),
            hints,
        )
    except (Unstatable, isl.Error) as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok and verdict.witness:
        from loopty.ir.layout import _explained

        address = tuple(verdict.witness)
        params = dict(verdict.parameters or {})
        counterexample = _counterexample(
            part, {**params, **_point([v.name for v in x], address)},
            _explained(layout, "onto", verdict) or f"address {address}",
        )
    return _obligation([part], counterexample, refuted=verdict.ok is False)


def _isl_inverse(layout: Any, x: Any) -> Any:
    """isl's inverse of a layout, piece by piece, as the witness of its onto part."""
    lanky = _lanky_obligations()
    buffer = layout.addresses()
    pieces: list[Any] = []
    taken = None
    multiple = len(layout.pieces) > 1
    for index, piece in enumerate(layout.pieces):
        inverse = piece.relation().reverse()
        inverse, space = inverse.align_params(buffer.get_space()), buffer
        space = space.align_params(inverse.get_space())
        inverse = inverse.intersect_domain(space)
        region = inverse.domain()
        if taken is not None:
            region, earlier = _both(region, taken)
            region = region.subtract(earlier)
        if region.is_empty():
            continue
        params = {
            name: Var(name) for name in inverse.get_var_names(isl.dim_type.param)
        }
        best = isl.PwMultiAff.from_map(inverse.intersect_domain(region).lexmin())
        found: list[tuple[Any, Any]] = []
        best.foreach_piece(lambda where, value: found.append((where, value)))
        for where, value in found:
            pieces.append(
                lanky.Piece(
                    tuple(
                        _aff_term(value.get_at(k), x, params)
                        for k in range(value.dim(isl.dim_type.out))
                    ),
                    _set_term(where, x, params),
                    index if multiple else None,
                )
            )
        taken = region if taken is None else _both(taken, region)[0].union(
            _both(region, taken)[0]
        )
    if pieces:
        last = pieces[-1]
        pieces[-1] = lanky.Piece(last.values, None, last.disjunct)
    return lanky.Hints(witness=tuple(pieces)) if pieces else lanky.Hints()


def layout_same_obligation(first: Any, second: Any, verdict: Any) -> Any:
    """Two layouts store every cell at one address: a part per pair of pieces."""
    lanky = _lanky_obligations()
    parts = []
    ring = _ring() if first.polynomial or second.polynomial else None
    try:
        for i, one in enumerate(first.pieces):
            for j, other in enumerate(second.pieces):
                claim = _layout_claim(first, second)
                coords = _piece_place(claim, one)
                cells = _described(other.cells, f"the cells of {other.label}")
                claim.hypotheses.append(cells.predicate(coords))
                goal = _equal(
                    _address(one, coords, written=True),
                    _address(other, coords, written=True),
                )
                parts.append(
                    lanky.Part(
                        f"same_{i}_{j}",
                        f"a cell of {one.label} and of {other.label}",
                        claim.close(goal),
                        ring or lanky.Hints(),
                    )
                )
        for mine, theirs, which in ((first, second, "a"), (second, first, "b")):
            for k, piece in enumerate(mine.pieces):
                if all(p.cells is piece.cells for p in theirs.pieces):
                    continue
                claim = _layout_claim(first, second)
                coords = _piece_place(claim, piece)
                goal = disjunction(
                    [
                        _described(p.cells, f"the cells of {p.label}").predicate(coords)
                        for p in theirs.pieces
                    ]
                )
                parts.append(
                    lanky.Part(
                        f"cells_{which}_{k}",
                        f"a cell of {piece.label} is a cell of {theirs.name}",
                        claim.close(goal),
                    )
                )
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if (
        not verdict.ok
        and verdict.witness
        and len(first.pieces) == 1
        and len(second.pieces) == 1
    ):
        part = parts[0]
        values = dict(verdict.parameters or {})
        values |= _point(first.pieces[0].names, list(verdict.witness[: first.rank]))
        counterexample = _counterexample(
            part, values, ", ".join(f"{k}={v}" for k, v in values.items())
        )
    return _obligation(parts, counterexample, refuted=verdict.ok is False)


# }}}


# {{{ a window: no read sees its slot overwritten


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


# }}}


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
