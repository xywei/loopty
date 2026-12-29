"""ISL encoding, universal instantiation, and hypothesis discharge."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import product
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.prelude import FinType, Refined
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    Subscript,
    Var,
    conjuncts,
    init_args,
    render,
)

from loopty.ir.expr import (
    ADD_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.flow import assume_sizes, free_names
from loopty.ir.term import Hypothesis
from loopty.verify.hypotheses.terms import (
    _FLIPPED,
    MAX_INSTANCES,
    ROUNDS,
    _atom_key,
    _cell,
    _fresh,
    _indices,
    _names,
    _sort_terms,
    _substitute_sort,
    cells_in,
    free_in,
    linear,
    linear_expr,
    structural_key,
    substitute,
)
from loopty.verify.oracle import Empty, sample_parameters, sample_point


def _atoms_of(prop: Any, cells: _Cells, known: Collection[str]) -> set[Any]:
    """The keys of the equations in ``prop`` that are atoms (:meth:`_Cells.atom`)."""
    out: set[Any] = set()
    if isinstance(prop, LOGICAL_NOT_TYPES):
        return _atoms_of(prop.child, cells, known)
    if isinstance(prop, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        for child in prop.children:
            out |= _atoms_of(child, cells, known)
        return out
    if isinstance(prop, COMPARISON_TYPES) and prop.operator in ("==", "!="):
        left = _text(prop.left, cells, known)
        if left is None or _text(prop.right, cells, known) is None:
            out.add(_atom_key(prop))
    return out


def _foreign(
    instance: Any, wanted: set[Any], cells: _Cells, known: Collection[str]
) -> bool:
    """Whether an instance says only what an atom the claim does not have says."""
    consequent = instance
    if (
        isinstance(instance, LOGICAL_OR_TYPES)
        and len(instance.children) == 2
        and isinstance(instance.children[0], LOGICAL_NOT_TYPES)
    ):
        consequent = instance.children[1]
    found = _atoms_of(consequent, cells, known)
    if not found or not isinstance(consequent, COMPARISON_TYPES):
        return False
    return not (found & wanted)


# {{{ cells as parameters


class _Cells:
    """The isl parameter each cell stands for, keyed by the cell as written."""

    def __init__(
        self, reserved: Collection[str], integral: Collection[str], atoms: bool = False
    ) -> None:
        self.taken = set(reserved)
        self.integral = set(integral)
        self.by_key: dict[Any, str] = {}
        #: Each parameter's cell, in its canonical spelling.
        self.cells: dict[str, Subscript] = {}
        #: Whether an equation isl cannot state is an atom (see :meth:`atom`).
        self.atoms = atoms
        #: Each atom's parameter, by the equation's key, and its equation.
        self.atom_keys: dict[Any, str] = {}
        self.equations: dict[str, Any] = {}
        #: The cells of arrays of no integers a claim reads, with atoms on:
        #: no parameter of isl's, and still cells a universal hypothesis is
        #: instantiated at, so that an equation about them can be one.
        self.others: dict[Any, Subscript] = {}

    def adopt(self, name: str, cell: prim.Subscript) -> None:
        canonical = _cell(cell.aggregate.name, _indices(cell))
        self.by_key[structural_key(canonical)] = name
        self.cells[name] = canonical
        self.taken.add(name)

    def param(self, cell: prim.Subscript) -> str | None:
        """The parameter of ``cell``, or ``None`` for an array of no integers."""
        array = cell.aggregate.name
        if array not in self.integral:
            if self.atoms:
                canonical = _cell(array, _indices(cell))
                self.others.setdefault(structural_key(canonical), canonical)
            return None
        canonical = _cell(array, _indices(cell))
        key = structural_key(canonical)
        found = self.by_key.get(key)
        if found is not None:
            return found
        stem = re.sub(r"\W+", "_", render(canonical)).strip("_") or array
        name = stem
        suffix = 2
        while name in self.taken:
            name = f"{stem}_{suffix}"
            suffix += 1
        self.adopt(name, canonical)
        return name

    def known(self) -> list[Subscript]:
        return [*self.cells.values(), *self.others.values()]

    def atom(self, prop: prim.Comparison) -> str | bool:
        """The parameter of the equation ``prop``; its truth where its sides agree."""
        key = _atom_key(prop)
        if key is True:
            return True
        found = self.atom_keys.get(key)
        if found is not None:
            return found
        name = "eq"
        suffix = 0
        while f"{name}{suffix}" in self.taken:
            suffix += 1
        name = f"{name}{suffix}"
        self.taken.add(name)
        self.atom_keys[key] = name
        self.equations[name] = prop
        return name


# }}}


# {{{ propositions as isl text


def _text(expr: Any, cells: _Cells, known: Collection[str]) -> str | None:
    """``expr`` as isl's affine syntax, or ``None`` where isl cannot state it."""
    if isinstance(expr, bool | np.bool_):
        return None
    if isinstance(expr, int | np.integer):
        return str(int(expr))
    if isinstance(expr, VAR_TYPES):
        return expr.name if expr.name in known else None
    if isinstance(expr, SUBSCRIPT_TYPES):
        if not isinstance(expr.aggregate, VAR_TYPES):
            return None
        return cells.param(expr)
    if isinstance(expr, ADD_TYPES):
        parts = [_text(child, cells, known) for child in expr.children]
        if any(part is None for part in parts):
            return None
        return "(" + " + ".join(parts) + ")"  # type: ignore[arg-type]
    if isinstance(expr, PRODUCT_TYPES):
        constants = [
            int(c)
            for c in expr.children
            if isinstance(c, int | np.integer) and not isinstance(c, bool | np.bool_)
        ]
        others = [
            c
            for c in expr.children
            if not (
                isinstance(c, int | np.integer) and not isinstance(c, bool | np.bool_)
            )
        ]
        if len(others) > 1:
            return None
        factor = 1
        for c in constants:
            factor *= c
        if not others:
            return str(factor)
        inner = _text(others[0], cells, known)
        return None if inner is None else f"({factor} * {inner})"
    if isinstance(expr, FLOORDIV_TYPES | REMAINDER_TYPES):
        denominator = expr.denominator
        if not (
            isinstance(denominator, int | np.integer)
            and not isinstance(denominator, bool | np.bool_)
            and int(denominator) > 0
        ):
            return None
        numerator = _text(expr.numerator, cells, known)
        if numerator is None:
            return None
        if isinstance(expr, FLOORDIV_TYPES):
            return f"floord({numerator}, {int(denominator)})"
        return f"(({numerator}) mod {int(denominator)})"
    return None


def _encode(
    prop: Any,
    cells: _Cells,
    known: Collection[str],
    negate: bool = False,
    dropped: list[Any] | None = None,
) -> str:
    """``prop``, or its negation, in negation normal form as isl text."""
    if isinstance(prop, bool | np.bool_):
        return "1 = 1" if bool(prop) != negate else "1 = 0"
    if isinstance(prop, LOGICAL_NOT_TYPES):
        return _encode(prop.child, cells, known, not negate, dropped)
    if isinstance(prop, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        conjunction = isinstance(prop, LOGICAL_AND_TYPES) != negate
        parts = [
            _encode(child, cells, known, negate, dropped) for child in prop.children
        ]
        if not parts:
            return "1 = 1" if conjunction else "1 = 0"
        joiner = " and " if conjunction else " or "
        return "(" + joiner.join(parts) + ")"
    if isinstance(prop, COMPARISON_TYPES):
        operator = _FLIPPED[prop.operator] if negate else prop.operator
        left = _text(prop.left, cells, known)
        right = _text(prop.right, cells, known)
        if (left is None or right is None) and cells.atoms and operator in ("==", "!="):
            # an equation of values isl cannot read, read as an atom
            atom = cells.atom(prop)
            holds = operator == "=="
            if isinstance(atom, bool):
                return "1 = 1" if holds else "1 = 0"
            return f"({atom} = {1 if holds else 0})"
        if left is None or right is None or operator not in _FLIPPED:
            if dropped is not None:
                dropped.append(prop)
            return "1 = 1"
        if operator == "==":
            return f"({left} = {right})"
        if operator == "!=":
            return f"({left} < {right} or {left} > {right})"
        return f"({left} {operator} {right})"
    if dropped is not None:
        dropped.append(prop)
    return "1 = 1"


# }}}


# {{{ instantiating a universal hypothesis


def _domain_condition(var: Var, sort: Any, value: Any) -> list[Any] | None:
    """What ``value`` has to satisfy to be a point of ``sort``, or ``None``."""
    if isinstance(sort, FinType):
        return [Comparison(0, "<=", value), Comparison(value, "<", sort.bound)]
    if isinstance(sort, Refined):
        base = _domain_condition(var, sort.base, value)
        if base is None:
            return None
        return [*base, *(substitute(prop, {var.name: value}) for prop in sort.props)]
    name = getattr(sort, "name", None)
    if name == "Nat":
        return [Comparison(value, ">=", 0)]
    if name == "Int":
        return []
    return None


def _candidates(
    universal: Forall, cells: Sequence[Subscript]
) -> dict[str, list[Any]] | None:
    """The values each binder of ``universal`` is instantiated at."""
    binders = [var.name for var, _ in universal.binders]
    patterns = cells_in_pattern(universal, set(binders))
    by_array: dict[str, list[Subscript]] = {}
    for cell in cells:
        by_array.setdefault(cell.aggregate.name, []).append(cell)
    out: dict[str, list[Any]] = {name: [] for name in binders}
    seen: dict[str, set[Any]] = {name: set() for name in binders}
    for pattern in patterns:
        indices = _indices(pattern)
        for position, index in enumerate(indices):
            form = linear(index)
            if form is None:
                continue
            names, constant = form
            mine = [name for name in names if name in binders]
            if len(mine) != 1 or names[mine[0]] != 1:
                continue
            binder = mine[0]
            offset = {name: c for name, c in names.items() if name != binder}
            for cell in by_array.get(pattern.aggregate.name, ()):
                target = _indices(cell)
                if len(target) != len(indices):
                    continue
                found = linear(target[position])
                if found is None:
                    if offset or constant:
                        continue
                    value = target[position]
                else:
                    values = dict(found[0])
                    for name, c in offset.items():
                        values[name] = values.get(name, 0) - c
                    value = linear_expr(values, found[1] - constant)
                if _names(value) & set(binders):
                    continue
                key = structural_key(value)
                if key not in seen[binder]:
                    seen[binder].add(key)
                    out[binder].append(value)
    if any(not values for values in out.values()):
        return None
    return out


def cells_in_pattern(universal: Forall, binders: set[str]) -> list[prim.Subscript]:
    """The cells a quantifier's body and guard read that name its binders."""
    out: list[prim.Subscript] = []

    def visit(node: Any) -> None:
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            if _names(node.index) & binders:
                out.append(node)
            visit(node.index)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    visit(universal.body)
    visit(universal.guard)
    for _var, domain in universal.binders:
        for term in _sort_terms(domain):
            visit(term)
    return out


def _instances(
    claim: Any, cells: Sequence[Subscript], record: list | None = None
) -> Iterator[Any]:
    """Ground instances of ``claim`` at ``cells``: its conjuncts, instantiated."""
    for conjunct in conjuncts(claim):
        if not isinstance(conjunct, Forall) or not conjunct.binders:
            if isinstance(conjunct, Forall):
                # No binders: a sequent, its guard the antecedent.
                if conjunct.guard is None:
                    yield conjunct.body
                else:
                    yield LogicalOr((LogicalNot(conjunct.guard), conjunct.body))
                continue
            yield conjunct
            continue
        values = _candidates(conjunct, cells)
        if values is None:
            continue
        names = [var.name for var, _ in conjunct.binders]
        for count, choice in enumerate(
            product(*(values[name] for name in names))
        ):
            if count >= MAX_INSTANCES:
                break
            bound = _bind(conjunct.binders, choice)
            if bound is None:
                # A binder of a sort no instance can be taken in, at any value.
                break
            mapping, conditions = bound
            if record is not None:
                record.append((conjunct, tuple(choice)))
            if conjunct.guard is not None:
                conditions.append(substitute(conjunct.guard, mapping))
            body = substitute(conjunct.body, mapping)
            if not conditions:
                yield body
                continue
            antecedent = (
                conditions[0] if len(conditions) == 1 else LogicalAnd(tuple(conditions))
            )
            yield LogicalOr((LogicalNot(antecedent), body))


def _bind(
    binders: Sequence[tuple[Var, Any]], choice: Sequence[Any]
) -> tuple[dict[str, Any], list[Any]] | None:
    """The values of ``binders`` at ``choice``, with what makes them points."""
    mapping: dict[str, Any] = {}
    conditions: list[Any] = []
    for (var, sort), value in zip(binders, choice, strict=True):
        condition = _domain_condition(var, _substitute_sort(sort, mapping), value)
        if condition is None:
            return None
        conditions.extend(condition)
        mapping[var.name] = value
    return mapping, conditions


# }}}


@dataclass(frozen=True)
class Discharge:
    """What :func:`discharge` found."""

    decided: bool
    question: Empty | None
    used: tuple[Hypothesis, ...]
    reason: str
    contradicting: tuple[Hypothesis, ...] = ()
    unstated: tuple[str, ...] = ()


def _align(first: Any, second: Any) -> tuple[Any, Any]:
    second = second.align_params(first.get_space())
    first = first.align_params(second.get_space())
    return first, second


def _formula_set(text: str, dims: Sequence[str]) -> isl.Set:
    """``{ [dims] : text }`` with every other name in ``text`` a parameter."""
    params = sorted(free_names(text) - set(dims))
    head = f"[{', '.join(params)}] -> " if params else ""
    return isl.Set(f"{head}{{ [{', '.join(dims)}] : {text} }}")


def _intersect(found: isl.Set, text: str, dims: Sequence[str]) -> isl.Set:
    if text == "1 = 1":
        return found
    piece = _formula_set(text, dims)
    found, piece = _align(found, piece)
    return found.intersect(piece).coalesce()


def _assume(
    found: isl.Set,
    prop: Any,
    cells: _Cells,
    known: Collection[str],
    dims: Sequence[str],
    dropped: list[Any] | None = None,
) -> isl.Set:
    """``found`` where ``prop`` holds, or a set that contains it."""
    if (
        isinstance(prop, LOGICAL_OR_TYPES)
        and len(prop.children) == 2
        and isinstance(prop.children[0], LOGICAL_NOT_TYPES)
    ):
        antecedent = prop.children[0].child
        consequent = prop.children[1]
        outside = _encode(antecedent, cells, known, negate=True, dropped=dropped)
        if outside == "1 = 1":
            return found
        escaped = _formula_set(outside, dims)
        found, escaped = _align(found, escaped)
        escaped = found.intersect(escaped)
        if escaped.is_equal(found):
            return found
        held = _intersect(
            found, _encode(consequent, cells, known, dropped=dropped), dims
        )
        if escaped.is_empty():
            return held
        escaped, held = _align(escaped, held)
        return escaped.union(held).coalesce()
    return _intersect(found, _encode(prop, cells, known, dropped=dropped), dims)


def _run(
    domain: isl.Set,
    goal: Any,
    hypotheses: Sequence[Hypothesis],
    integral: Collection[str],
    known: Collection[str],
    nonneg: Collection[str],
    reflected: Mapping[str, Any],
    *,
    negated: bool = True,
    unstated: list[str] | None = None,
    record: list | None = None,
    atoms: bool = False,
) -> tuple[isl.Set, _Cells]:
    """The bad set of ``goal`` over ``domain`` under ``hypotheses``."""
    dims = list(domain.get_var_names(isl.dim_type.set))
    params = list(domain.get_var_names(isl.dim_type.param))
    reserved = set(dims) | set(params) | set(known) | _names(goal)
    for hypothesis in hypotheses:
        reserved |= _names(hypothesis.claim)
    # A hypothesis is about the program, never about the claim's binders: a
    # name of one that it leaves free is another thing that happens to be
    # spelled so, and is renamed apart rather than read as the binder.
    claims = []
    for hypothesis in hypotheses:
        clash = free_in(hypothesis.claim) & set(dims)
        apart = {}
        for name in sorted(clash):
            fresh = _fresh(name, reserved)
            reserved.add(fresh)
            apart[name] = Var(fresh)
        claim = substitute(hypothesis.claim, apart)
        # and a binder named like a name of the claim, which an instance
        # taken at that name could not be told apart from (_candidates)
        claims.append(_bound_apart(claim, set(dims) | _names(goal), reserved))
        if record is not None:
            record.append(("claim", hypothesis, claims[-1]))
    cells = _Cells(reserved, integral, atoms)
    for name, expr in reflected.items():
        if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(
            expr.aggregate, VAR_TYPES
        ):
            cells.adopt(name, expr)
    names = set(dims) | set(known) | set(params)
    for cell in cells_in(goal):
        cells.param(cell)

    def note(dropped: list[Any], where: str) -> None:
        if unstated is None:
            return
        for part in dropped:
            said = f"{render(part)} ({where})"
            if said not in unstated:
                unstated.append(said)

    found = domain
    if negated:
        dropped: list[Any] = []
        found = _intersect(
            found, _encode(goal, cells, names, negate=True, dropped=dropped), dims
        )
        note(dropped, "of the claim")
    found = assume_sizes(found, set(nonneg) | set(reflected))
    seen: set[Any] = set()
    pending = list(zip(hypotheses, claims, strict=True))
    # with atoms, the equations of the claim an instance has to be about
    wanted = _atoms_of(goal, cells, names) if atoms else None
    for _round in range(ROUNDS):
        known_cells = cells.known()
        grew = False
        for hypothesis, claim in pending:
            chosen: list = []
            for instance in _instances(claim, known_cells, chosen):
                taken = chosen.pop() if chosen else None
                if wanted is not None and _foreign(instance, wanted, cells, names):
                    continue
                if record is not None and taken is not None:
                    record.append(("instance", *taken))
                key = structural_key(instance)
                if key in seen:
                    continue
                seen.add(key)
                grew = True
                for cell in cells_in(instance):
                    cells.param(cell)
                dropped = []
                found = _assume(found, instance, cells, names, dims, dropped)
                note(dropped, f"of {hypothesis.source}")
                if found.is_empty():
                    return found, cells
        if not grew:
            break
    return found, cells


def _bound_apart(claim: Any, avoid: Collection[str], taken: set[str]) -> Any:
    """``claim`` with each universal conjunct's binders named apart from ``avoid``."""
    parts = list(conjuncts(claim))
    changed = False
    for position, conjunct in enumerate(parts):
        if not isinstance(conjunct, Forall) or not any(
            var.name in avoid for var, _ in conjunct.binders
        ):
            continue
        renames: dict[str, Any] = {}
        binders = []
        for var, sort in conjunct.binders:
            sort = _substitute_sort(sort, renames)
            if var.name in avoid:
                fresh = _fresh(var.name, taken | set(avoid))
                taken.add(fresh)
                renames[var.name] = Var(fresh)
                binders.append((Var(fresh), sort))
            else:
                binders.append((var, sort))
        body = substitute(conjunct.body, renames)
        guard = None if conjunct.guard is None else substitute(conjunct.guard, renames)
        parts[position] = Forall(tuple(binders), body, guard)
        changed = True
    if not changed:
        return claim
    return parts[0] if len(parts) == 1 else LogicalAnd(tuple(parts))


def discharge(
    domain: isl.Set,
    goal: Any,
    hypotheses: Sequence[Hypothesis],
    *,
    integral: Collection[str],
    known: Collection[str] = (),
    nonneg: Collection[str] = (),
    reflected: Mapping[str, Any] | None = None,
    description: str = "",
    atoms: bool = False,
    sorts: Mapping[str, Any] | None = None,
) -> Discharge:
    """Ask isl whether ``goal`` holds at every point of ``domain`` under ``hypotheses``.
    """
    reflected = dict(reflected or {})
    unstated: list[str] = []
    found, cells = _run(
        domain,
        goal,
        hypotheses,
        integral,
        known,
        nonneg,
        reflected,
        unstated=unstated,
        atoms=atoms,
    )
    dims = tuple(domain.get_var_names(isl.dim_type.set))
    if not found.is_empty():
        return Discharge(
            False,
            None,
            (),
            _room(found, cells, dims, goal, domain),
            unstated=tuple(unstated),
        )
    used = list(hypotheses)
    # Last first: what a call derives from others (a theorem's instance, the
    # requirement a call is checked for) goes before what it derives from,
    # so that a fact rests on the postcondition rather than on a restatement
    # of it whenever either would do.
    for hypothesis in reversed(list(hypotheses)):
        trial = [kept for kept in used if kept is not hypothesis]
        found_without, _ = _run(
            domain, goal, trial, integral, known, nonneg, reflected, atoms=atoms
        )
        if found_without.is_empty():
            used = trial
    if used:
        # Hypotheses that leave no point of the domain at all contradict each
        # other there, and decide every claim about it: vacuously, which is
        # no decision. A domain empty without them is a claim about nothing,
        # and is decided as such.
        held, _ = _run(
            domain, goal, used, integral, known, nonneg, reflected, negated=False,
            atoms=atoms,
        )
        if held.is_empty():
            alone, _ = _run(
                domain, goal, (), integral, known, nonneg, reflected, negated=False,
                atoms=atoms,
            )
            if not alone.is_empty():
                sources = "; ".join(hypothesis.source for hypothesis in used)
                said = (
                    f"no cells satisfy {sources} at any point of the claim's "
                    "domain, so it is false wherever the claim has a point"
                    if len(used) == 1
                    else f"no cells satisfy all of {sources} at any point of the "
                    "claim's domain, so they contradict each other there and one "
                    "of them is false"
                )
                return Discharge(
                    False,
                    None,
                    (),
                    f"{said}; a claim decided under that would be decided vacuously",
                    contradicting=tuple(used),
                    unstated=tuple(unstated),
                )
    record: list = []
    final, _ = _run(
        domain, goal, used, integral, known, nonneg, reflected, record=record,
        atoms=atoms,
    )
    from loopty.verify.obligations import Stated, discharged_obligation

    question = Empty(
        final,
        description=description,
        labels=dims,
        # Lean's statement of what isl decided: the claim at every point of
        # the domain under the hypotheses used, with the instances isl took
        # of the universal ones as hints (loopty.verify.obligations)
        lean=Stated(
            partial(
                discharged_obligation,
                domain,
                goal,
                tuple(record),
                frozenset(integral),
                frozenset(known),
                frozenset(nonneg),
                sorts=tuple(sorted((sorts or {}).items())),
            )
        ),
    )
    return Discharge(True, question, tuple(used), "")


def _room(
    found: isl.Set, cells: _Cells, dims: Sequence[str], goal: Any, domain: isl.Set
) -> str:
    """The point the hypotheses leave room for, with its cells, in words."""
    point = sample_point(found)
    parameters = sample_parameters(found)
    parts = []
    if point is not None and dims:
        parts.append(
            "[" + ", ".join(f"{d}={v}" for d, v in zip(dims, point, strict=True)) + "]"
        )
    read = {cells.param(cell) for cell in cells_in(goal)}
    read |= set(domain.get_var_names(isl.dim_type.param))
    values = []
    for name, value in parameters.items():
        cell = cells.cells.get(name)
        if cell is not None and name not in read:
            continue
        values.append(f"{render(cell) if cell is not None else name} = {value}")
    where = " ".join(parts)
    if values:
        where = f"{where} with {', '.join(values)}".strip()
    return where or "a point"
