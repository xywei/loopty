"""The physical array reads of an instantiated mathematical claim."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import islpy as isl
from lanky.prelude import FinType, FnType, Refined
from lanky.terms import (
    Exists,
    Forall,
    LogicalNot,
    Sum,
    free_variables,
    init_args,
    render,
)

from loopty.ir import flow
from loopty.ir.contract import integral_sort
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import ArrType, Term
from loopty.verify.obligations import in_bounds_obligation
from loopty.verify.oracle import Subset, decide


@dataclass(frozen=True)
class CheckedRead:
    array: str
    indices: tuple
    names: tuple[str, ...]
    domain: Any
    cells: Any
    verdict: Any

    def obligation(self, term: Term, position: int) -> Any:
        text = f"{self.array}[{', '.join(render(i) for i in self.indices)}]"
        obligation = in_bounds_obligation(
            term,
            ((self.indices, self.names, self.domain),),
            self.cells,
            self.array,
            text,
            self.verdict,
        )
        if not getattr(obligation, "parts", ()):
            return obligation
        return replace(obligation.parts[0], name=f"applied_bounds_{position}")


def checked_reads(term: Term, claim: Any) -> tuple[CheckedRead, ...] | str:
    """Prove that each actual array cell in the claim exists on its path."""
    from loopty.ir.trace import constraints_of
    from loopty.verify.dataflow import _claim

    types = dict(term.params)
    arrays = {name for name, typ in types.items() if isinstance(typ, ArrType)}
    integers = set(flow.size_names(term)) | {
        name
        for name, typ in types.items()
        if not isinstance(typ, ArrType) and integral_sort(typ)
    }
    visits = {}
    for array, indices, binders, guards in _reads(claim, arrays, (), ()):
        names = tuple(v.name for v, _ in binders)
        if len(set(names)) != len(names) or set(names) & set(types):
            return f"a binder of a read of {array} shadows a binder or kernel parameter"
        known = integers | set(names)
        text = f"{array}[{', '.join(render(i) for i in indices)}]"
        if len(indices) != types[array].ndim:
            return (
                f"{text} has {len(indices)} indices, "
                f"and {array} has {types[array].ndim} axes"
            )
        if not set(free_variables(indices)) <= known:
            return f"{text} needs an index given by integer binders, sizes or scalars"
        constraints = tuple(
            piece
            for guard in guards
            for piece in constraints_of(guard)
            if flow.free_names(piece) <= known
        )
        key = (
            text,
            tuple(
                (n, render(sort)) for n, (_, sort) in zip(names, binders, strict=True)
            ),
            constraints,
        )
        if key in visits:
            continue
        try:
            stated = _claim(Forall(binders, True), term, constraints)
            if isinstance(stated, str):
                return f"the domain of {text} cannot be checked: {stated}"
            domain, _, _ = stated
            relation = flow.access_relation(names, domain, indices)
            cells = flow.cell_set(types[array], indices, reflections=term.reflections)
            reached = flow.assume_extents(
                flow.assume_sizes(relation.range(), flow.size_names(term)), term
            )
            valid = flow.assume_extents(
                flow.assume_sizes(cells, flow.size_names(term)), term
            )
            result = decide(Subset(reached, valid, f"{text} is in bounds"))
            if not result.ok:
                if not relation.is_single_valued():
                    return f"the indices of {text} have no exact affine image"
                at = ", ".join(str(v) for v in result.witness)
                sizes = ", ".join(
                    f"{k} = {v}" for k, v in sorted((result.parameters or {}).items())
                )
                return f"{text} reaches {array}[{at}] outside its declared domain" + (
                    f" at {sizes}" if sizes else ""
                )
        except (TypeError, ValueError, isl.Error) as exc:
            return f"the domain of {text} cannot be checked: {exc}"
        visits[key] = CheckedRead(array, indices, names, domain, cells, result)
    return tuple(visits.values())


def _reads(expr, arrays, binders, guards):
    if isinstance(expr, Forall | Exists | Sum):
        for variable, sort in expr.binders:
            # Function binders denote mathematical families, independently of
            # the physical arrays already substituted into the claim.
            base = sort
            while isinstance(base, Refined):
                base = base.base
            if isinstance(base, FinType):
                yield from _reads(base.bound, arrays, binders, guards)
            if not isinstance(base, FnType):
                binders = (*binders, (variable, base))
            if isinstance(sort, Refined):
                for prop in sort.props:
                    yield from _reads(prop, arrays, binders, guards)
                guards = (*guards, *sort.props)
        if expr.guard is not None:
            yield from _reads(expr.guard, arrays, binders, guards)
            guards = (*guards, expr.guard)
        yield from _reads(expr.body, arrays, binders, guards)
    elif isinstance(expr, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        for item in expr.children:
            yield from _reads(item, arrays, binders, guards)
            guards = (
                *guards,
                item if isinstance(expr, LOGICAL_AND_TYPES) else LogicalNot(item),
            )
    elif isinstance(expr, IF_TYPES):
        yield from _reads(expr.condition, arrays, binders, guards)
        yield from _reads(expr.then, arrays, binders, (*guards, expr.condition))
        yield from _reads(
            expr.else_, arrays, binders, (*guards, LogicalNot(expr.condition))
        )
    elif isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        indices = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        if expr.aggregate.name in arrays:
            yield expr.aggregate.name, indices, binders, guards
        yield from _reads(indices, arrays, binders, guards)
    elif isinstance(expr, EXPR_NODE_TYPES):
        yield from _reads(init_args(expr), arrays, binders, guards)
    elif isinstance(expr, tuple | list):
        for child in expr:
            yield from _reads(child, arrays, binders, guards)
