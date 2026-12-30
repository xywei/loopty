"""Closed verification claims: variables, hypotheses, goals, and helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from lanky.prelude import FnType, Int
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    Var,
    conjuncts,
    render,
)
from lanky.terms import (
    Sum as LankySum,
)

from loopty.ir import flow
from loopty.ir.description import Description, Unstatable, conjunction, description_of
from loopty.ir.expr import CALL_TYPES, EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.source import as_spelled, is_check, is_zeros
from loopty.ir.term import Stmt, Term
from loopty.verify.hypotheses import _sort_terms, substitute


def _lanky_obligations() -> Any:
    """lanky's obligation types, imported when Lean asks, never with loopty."""
    import lanky.obligations

    return lanky.obligations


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
        if self.term is not None:
            scalar_set = frozenset(scalars)
            for ext_expr, _ext_text, fnames in flow.extent_constraints(self.term):
                if fnames <= scalar_set:
                    sized.append(Comparison(ext_expr, ">=", 0))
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
