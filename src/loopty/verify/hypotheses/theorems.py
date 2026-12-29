"""Theorem matching and instantiation against program hypotheses."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky.prelude import FinType, FnType, Refined, SumType
from lanky.terms import (
    Subscript,
    Var,
    conjuncts,
    init_args,
    render,
    structurally_equal,
)

from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Hypothesis
from loopty.verify.hypotheses.terms import (
    _BINDING,
    _MIRRORED,
    MAX_INSTANCES,
    _fresh,
    _indices,
    _map_sort,
    _names,
    _sort_terms,
    _substitute_sort,
    linear,
    structural_key,
    substitute,
)

try:  # the higher-order rule is lanky's, from the lanky that has lanky.matching
    from lanky.matching import FamilyValue, higher_order_value
except ImportError:  # an older lanky: _Matcher(higher_order=True) binds no function
    FamilyValue = ()  # type: ignore[assignment,misc] - no value is an instance of it
    higher_order_value = None


def held_under(theorem: Any) -> tuple[str, frozenset[str]]:
    """What a row citing ``theorem`` says it holds under, and the names that gives."""
    under = getattr(theorem, "cited_under", "")
    if not isinstance(under, str) or not under:
        return "", frozenset()
    bound = getattr(theorem, "bound", ())
    return under, frozenset(name for name in bound if isinstance(name, str))


class _Matcher:
    """Matches a theorem's proposition against a program's, binding its variables."""

    def __init__(
        self,
        functions: Collection[str],
        scalars: Collection[str],
        higher_order: bool = False,
    ) -> None:
        self.functions = set(functions)
        self.scalars = set(scalars)
        self.higher_order = higher_order

    def match(
        self, pattern: Any, target: Any, sigma: dict[str, Any], bound: dict[str, str]
    ) -> bool:
        if isinstance(pattern, bool | np.bool_) or isinstance(target, bool | np.bool_):
            return isinstance(target, bool | np.bool_) and isinstance(
                pattern, bool | np.bool_
            ) and bool(pattern) == bool(target)
        if isinstance(pattern, int | np.integer):
            return (
                isinstance(target, int | np.integer)
                and not isinstance(target, bool | np.bool_)
                and int(target) == int(pattern)
            )
        if isinstance(pattern, VAR_TYPES):
            name = pattern.name
            if name in bound:
                return isinstance(target, VAR_TYPES) and target.name == bound[name]
            if name in self.scalars:
                if name in sigma:
                    return _same(sigma[name], target)
                if _names(target) & set(bound.values()):
                    return False
                sigma[name] = target
                return True
            if name in self.functions:
                if not isinstance(target, VAR_TYPES):
                    return False
                if name in sigma:
                    return sigma[name] == target.name
                sigma[name] = target.name
                return True
            return isinstance(target, VAR_TYPES) and target.name == name
        if isinstance(pattern, CALL_TYPES | SUBSCRIPT_TYPES):
            # a family applied, off(r) or off[r], matches a cell of an array
            spine = _call_spine(pattern)
            if spine is None or spine[0] not in self.functions:
                return self._match_parts(pattern, target, sigma, bound)
            function, parameters = spine
            bound_value = sigma.get(function)
            if self.higher_order and isinstance(bound_value, FamilyValue):
                # bound to a function already: the program's term is its value here
                arguments = [_rename_bound(p, bound) for p in parameters]
                return _same(bound_value.apply(arguments), target)
            if not (
                isinstance(target, SUBSCRIPT_TYPES)
                and isinstance(target.aggregate, VAR_TYPES)
            ):
                return self._bind_function(function, parameters, target, sigma, bound)
            array = target.aggregate.name
            if sigma.get(function, array) != array:
                return False
            indices = _indices(target)
            if len(indices) != len(parameters):
                return self._bind_function(function, parameters, target, sigma, bound)
            trial = {**sigma, function: array}
            if all(
                self.match(p, t, trial, bound)
                for p, t in zip(parameters, indices, strict=True)
            ):
                sigma.update(trial)
                return True
            return self._bind_function(function, parameters, target, sigma, bound)
        if isinstance(pattern, COMPARISON_TYPES):
            if not isinstance(target, COMPARISON_TYPES):
                return False
            if pattern.operator == target.operator:
                trial = dict(sigma)
                if self.match(pattern.left, target.left, trial, bound) and self.match(
                    pattern.right, target.right, trial, bound
                ):
                    sigma.update(trial)
                    return True
            if _MIRRORED.get(pattern.operator) == target.operator:
                trial = dict(sigma)
                if self.match(pattern.left, target.right, trial, bound) and self.match(
                    pattern.right, target.left, trial, bound
                ):
                    sigma.update(trial)
                    return True
            return False
        if isinstance(pattern, _BINDING):
            if type(pattern) is not type(target) or len(pattern.binders) != len(
                target.binders
            ):
                return False
            inner = dict(bound)
            for (pvar, psort), (tvar, tsort) in zip(
                pattern.binders, target.binders, strict=True
            ):
                # a refinement is about the binder it refines, the target's here
                if not self._match_sort(
                    psort, tsort, sigma, inner, {**inner, pvar.name: tvar.name}
                ):
                    return False
                inner[pvar.name] = tvar.name
            if (pattern.guard is None) != (target.guard is None):
                return False
            if pattern.guard is not None and not self.match(
                pattern.guard, target.guard, sigma, inner
            ):
                return False
            return self.match(pattern.body, target.body, sigma, inner)
        if isinstance(
            pattern, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
        ):
            base = _base_of(pattern)
            if not isinstance(target, base):
                return False
            children = pattern.children
            targets = target.children
            if len(children) != len(targets):
                def _flat(node: Any) -> tuple[Any, ...]:
                    if isinstance(node, base):
                        return tuple(item for ch in node.children for item in _flat(ch))
                    return (node,)

                children = _flat(pattern)
                targets = _flat(target)
                if len(children) != len(targets):
                    return False
            orders = [targets]
            if len(targets) == 2 and isinstance(pattern, ADD_TYPES | PRODUCT_TYPES):
                orders.append((targets[1], targets[0]))
            for order in orders:
                trial = dict(sigma)
                if all(
                    self.match(p, t, trial, bound)
                    for p, t in zip(children, order, strict=True)
                ):
                    sigma.update(trial)
                    return True
            return False
        if isinstance(pattern, LOGICAL_NOT_TYPES):
            return isinstance(target, LOGICAL_NOT_TYPES) and self.match(
                pattern.child, target.child, sigma, bound
            )
        return self._match_parts(pattern, target, sigma, bound)

    def _bind_function(
        self,
        function: str,
        parameters: Sequence[Any],
        target: Any,
        sigma: dict[str, Any],
        bound: dict[str, str],
    ) -> bool:
        """The higher-order rule, where it is on and the family is still unbound."""
        if not self.higher_order or function in sigma or higher_order_value is None:
            return False
        value = higher_order_value(parameters, target, bound)
        if value is None:
            return False
        sigma[function] = value
        return True

    def _match_parts(
        self, pattern: Any, target: Any, sigma: dict[str, Any], bound: dict[str, str]
    ) -> bool:
        """Any other node: one of the same kind, its parts matched in order."""
        if isinstance(pattern, EXPR_NODE_TYPES):
            from loopty.ir.expr import node_kind

            if (
                not isinstance(target, EXPR_NODE_TYPES)
                or node_kind(pattern) != node_kind(target)
            ):
                return False
            pattern, target = init_args(pattern), init_args(target)
        if isinstance(pattern, tuple):
            return (
                isinstance(target, tuple)
                and len(pattern) == len(target)
                and all(
                    self.match(p, t, sigma, bound)
                    for p, t in zip(pattern, target, strict=True)
                )
            )
        return structurally_equal(pattern, target)

    def _match_sort(
        self,
        pattern: Any,
        target: Any,
        sigma: dict[str, Any],
        bound: dict[str, str],
        refined: dict[str, str] | None = None,
    ) -> bool:
        """A binder's sort against the program's, every term in it matched."""
        if isinstance(pattern, FinType):
            return isinstance(target, FinType) and self.match(
                pattern.bound, target.bound, sigma, bound
            )
        if isinstance(pattern, Refined):
            return (
                isinstance(target, Refined)
                and len(pattern.props) == len(target.props)
                and self._match_sort(pattern.base, target.base, sigma, bound)
                and all(
                    self.match(p, t, sigma, bound if refined is None else refined)
                    for p, t in zip(pattern.props, target.props, strict=True)
                )
            )
        if isinstance(pattern, FnType):
            return (
                isinstance(target, FnType)
                and self._match_sort(pattern.domain, target.domain, sigma, bound)
                and self._match_sort(pattern.codomain, target.codomain, sigma, bound)
            )
        if isinstance(pattern, SumType):
            return (
                isinstance(target, SumType)
                and len(pattern.pieces) == len(target.pieces)
                and all(
                    self._match_sort(p, t, sigma, bound)
                    for p, t in zip(pattern.pieces, target.pieces, strict=True)
                )
            )
        if _sort_terms(pattern) or _sort_terms(target):
            return False
        return str(pattern) == str(target)


def _call_spine(expr: Any) -> tuple[str, tuple[Any, ...]] | None:
    """A family applied an argument at a time: ``R(a)(b)`` is ``R`` at ``(a, b)``."""
    arguments: tuple[Any, ...] = ()
    while isinstance(expr, CALL_TYPES | SUBSCRIPT_TYPES):
        if isinstance(expr, CALL_TYPES):
            arguments = (*expr.parameters, *arguments)
            expr = expr.function
        else:
            arguments = (*_indices(expr), *arguments)
            expr = expr.aggregate
    if isinstance(expr, VAR_TYPES):
        return expr.name, arguments
    return None


def _base_of(node: Any) -> type:
    """The pymbolic class a lanky node subclasses, to compare kinds of node."""
    for kind in (prim.Sum, prim.Product, prim.LogicalAnd, prim.LogicalOr):
        if isinstance(node, kind):
            return kind
    return type(node)


def _rename_bound(expr: Any, bound: Mapping[str, str]) -> Any:
    """A theorem's term with the variables its binders bind named as the program's."""
    if not bound:
        return expr
    return substitute(expr, {name: Var(target) for name, target in bound.items()})


def _same(left: Any, right: Any) -> bool:
    """Two expressions that are equal as terms, or as linear forms."""
    if structurally_equal(left, right):
        return True
    first, second = linear(left), linear(right)
    return first is not None and second is not None and first == second


def _apply(expr: Any, sigma: Mapping[str, Any], functions: Collection[str]) -> Any:
    """A theorem's proposition with its variables replaced by what they matched."""
    if isinstance(expr, CALL_TYPES | SUBSCRIPT_TYPES):
        spine = _call_spine(expr)
        if spine is not None and spine[0] in functions:
            name, parameters = spine
            args = tuple(_apply(arg, sigma, functions) for arg in parameters)
            value = sigma[name]
            if isinstance(value, FamilyValue):
                # the higher-order rule bound it to a function: its value here
                return value.apply(args)
            return Subscript(Var(value), args[0] if len(args) == 1 else args)
    if isinstance(expr, VAR_TYPES):
        if expr.name in sigma and expr.name not in functions:
            return sigma[expr.name]
        return expr
    if isinstance(expr, _BINDING):
        captured: set[str] = set()
        for name, value in sigma.items():
            # A family becomes the array it matched, whose name a binder of
            # the same spelling would capture as surely as a size's; or the
            # function the higher-order rule bound it to, whose names too.
            if isinstance(value, FamilyValue):
                parameters = {var.name for var in value.parameters}
                captured |= _names(value.body) - parameters
            else:
                captured |= {value} if name in functions else _names(value)
        taken = captured | _names(expr) | set(sigma)
        inner = dict(sigma)
        renames: dict[str, Any] = {}
        binders = []
        for var, sort in expr.binders:
            sort = _apply_sort(_substitute_sort(sort, renames), inner, functions)
            inner.pop(var.name, None)
            if var.name in captured:
                fresh = _fresh(var.name, taken)
                taken.add(fresh)
                renames[var.name] = Var(fresh)
                binders.append((Var(fresh), sort))
            else:
                binders.append((var, sort))
        body = _apply(substitute(expr.body, renames), inner, functions)
        guard = (
            None
            if expr.guard is None
            else _apply(substitute(expr.guard, renames), inner, functions)
        )
        return type(expr)(tuple(binders), body, guard)
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new = tuple(_apply(arg, sigma, functions) for arg in args)
        if all(old is changed for old, changed in zip(args, new, strict=True)):
            return expr
        return type(expr)(*new)
    if isinstance(expr, tuple):
        return tuple(_apply(item, sigma, functions) for item in expr)
    return expr


def _apply_sort(sort: Any, sigma: Mapping[str, Any], functions: Collection[str]) -> Any:
    """A theorem's sort in the program's names: every size it mentions, at any depth."""
    return _map_sort(sort, lambda term: _apply(term, sigma, functions))


def theorem_instances(
    theorem: Any,
    available: Sequence[Hypothesis],
    applicable: Callable[[str, tuple[Any, ...], Any], str | Hypothesis | None],
    nonnegative: Callable[[Any], bool],
    integer: Callable[[Any], bool] | None = None,
    real: Callable[[Any], bool] | None = None,
) -> tuple[list[Hypothesis], list[str]]:
    """The instances of ``theorem`` that ``available`` hypotheses establish."""
    variables = dict(getattr(theorem, "variables", ()))
    functions = {name for name, sort in variables.items() if isinstance(sort, FnType)}
    scalars = set(variables) - functions
    matcher = _Matcher(functions, scalars)
    wanted = [prop for _name, prop in getattr(theorem, "hypotheses", ())]
    goal = getattr(theorem, "goal", None)
    name = getattr(theorem, "__name__", None) or getattr(theorem, "qualname", "theorem")
    if goal is None or not wanted:
        return [], [f"{name} has no hypotheses for a program's facts to establish"]
    pool = [
        (index, conjunct)
        for index, hypothesis in enumerate(available)
        for conjunct in conjuncts(hypothesis.claim)
    ]
    matches: list[tuple[dict[str, Any], tuple[int, ...]]] = []

    def search(k: int, sigma: dict[str, Any], used: tuple[int, ...]) -> None:
        if len(matches) >= MAX_INSTANCES:
            return
        if k == len(wanted):
            matches.append((dict(sigma), used))
            return
        for index, conjunct in pool:
            trial = dict(sigma)
            if matcher.match(wanted[k], conjunct, trial, {}):
                search(k + 1, trial, (*used, index))

    search(0, {}, ())
    out: list[Hypothesis] = []
    reasons: list[str] = []
    seen: set[Any] = set()
    for sigma, used in matches:
        missing = [var for var in variables if var not in sigma]
        if missing:
            reasons.append(
                f"{name} leaves {', '.join(missing)} unbound by the hypotheses it "
                "matched"
            )
            continue
        why = None
        type_evidence: list[Hypothesis] = []
        for var, sort in variables.items():
            if var in functions:
                # Both sorts in the program's names: a codomain Fin[m] is
                # about the m the theorem's hypotheses bound, which the
                # program may spell otherwise, or spell m and mean another.
                family = _apply_sort(sort, sigma, functions)
                domains = []
                while isinstance(family, FnType):
                    domains.append(family.domain)
                    family = family.codomain
                result = applicable(sigma[var], tuple(domains), family)
                if isinstance(result, Hypothesis):
                    type_evidence.append(result)
                else:
                    why = result
            elif getattr(sort, "name", None) == "Nat":
                if not nonnegative(sigma[var]):
                    why = (
                        f"{var} of {name} is a Nat, and {render(sigma[var])}, "
                        "which it matched, may be negative"
                    )
            elif getattr(sort, "name", None) == "Int":
                if integer is not None and not integer(sigma[var]):
                    why = (
                        f"{var} of {name} is an Int, and {render(sigma[var])}, "
                        "which it matched, is not an integer"
                    )
            elif getattr(sort, "name", None) == "Real" and real is not None:
                if not real(sigma[var]):
                    why = (
                        f"{var} of {name} is a Real, and {render(sigma[var])}, "
                        "which it matched, is neither a real scalar nor a number"
                    )
            else:
                why = (
                    f"{var} of {name} is of the sort {sort}, which no binding "
                    "is checked against"
                )
            if why is not None:
                break
        if why is not None:
            reasons.append(why)
            continue
        claim = _apply(goal, sigma, functions)
        key = structural_key(claim)
        if key in seen:
            continue
        seen.add(key)
        rests_on: list[str] = []
        mentions: set[str] = set()
        supports = [*(available[index] for index in used), *type_evidence]
        for hypothesis in supports:
            for fact in hypothesis.rests_on:
                if fact not in rests_on:
                    rests_on.append(fact)
            mentions |= hypothesis.mentions
        theorem_id = getattr(theorem, "fact_id", None)
        bindings = ", ".join(
            f"{var} = {sigma[var] if var in functions else render(sigma[var])}"
            for var in variables
        )
        mentions |= {sigma[var] for var in functions}
        out.append(
            Hypothesis(
                claim=claim,
                source=f"{name} at {bindings}",
                rests_on=tuple(
                    [*([theorem_id] if isinstance(theorem_id, str) else []), *rests_on]
                ),
                mentions=frozenset(mentions),
                stored_arrays=tuple(
                    sorted({array for h in supports for array in h.stored_arrays})
                ),
            )
        )
    if not matches:
        reasons.append(
            f"no hypothesis that held matches every hypothesis of {name}"
        )
    return out, reasons
