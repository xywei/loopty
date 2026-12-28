"""In-bounds, write-disjointness, element-sort, and call-argument obligations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import islpy as isl
from lanky.prelude import FinType
from lanky.terms import Comparison, LogicalAnd, LogicalNot, LogicalOr, Var

from loopty.ir import flow
from loopty.ir.description import Unstatable, conjunction
from loopty.ir.term import Stmt, Term

from .claim import (
    Claim,
    _affine,
    _described,
    _equal,
    _lanky_obligations,
    _renamed,
    _said,
)
from .core import _counterexample, _declined, _obligation, _point, _reflected_cells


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
