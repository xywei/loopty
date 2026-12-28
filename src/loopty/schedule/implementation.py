"""Implement a scalar expression by a declared target function."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from lanky.ledger import Fact, Status
from lanky.prelude import Real

from loopty.ir.handles import Expression
from loopty.ir.library import LibraryFunction, registered
from loopty.ir.term import Access, Reduction
from loopty.ir.trace import _nodes
from loopty.schedule.rewrites import rescheduled
from loopty.verify.hypotheses import structural_key
from loopty.verify.tolerance import TOLERANCE, element_class

if TYPE_CHECKING:
    from loopty.schedule import Schedule
from loopty.ir.expr import (
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    SUBSCRIPT_TYPES,
)


class IllegalImplementation(ValueError):
    """The selected implementation does not apply to this expression."""


@dataclass(frozen=True)
class ImplementationRows:
    match: Fact
    contract: Fact
    context: Fact | None = None

    def facts(self, schedule: Schedule) -> tuple[Fact, ...]:
        if self.context is None:
            return self.match, self.contract
        return self.match, self.contract, self.context


def _read(node: Any) -> str | None:
    if isinstance(node, SUBSCRIPT_TYPES):
        return getattr(node.aggregate, "name", None)
    if isinstance(node, Access):
        return node.array
    return None


def implement(
    schedule: Schedule, where: Any, using: LibraryFunction, inputs: tuple[Any, ...]
) -> Schedule:
    from loopty.schedule import _call_text
    from loopty.verify.rewriting import _replaced_identity
    from loopty.verify.selection import SelectionError, resolve

    if not isinstance(using, LibraryFunction) or registered(using.name) is not using:
        raise TypeError("implement: using= must name a registered @library function")
    if not isinstance(inputs, tuple) or not inputs or len(inputs) != len(using.kinds):
        raise TypeError(
            f"implement: inputs= needs a tuple of {len(using.kinds)} arrays"
        )
    recipe = ("implement", (where,), {"using": using, "inputs": inputs})
    text = _call_text(recipe)
    schedule._term_step_refused(text, text)
    output = schedule._part_array(where, text)
    names = tuple(schedule._array(handle, text) for handle in inputs)
    term = schedule.term
    symbol = using.symbol(schedule.target)
    if not symbol:
        raise IllegalImplementation(
            f"{text}: no double precision symbol for {schedule.target}"
        )
    writers = [stmt for stmt in term.stmts if stmt.assignee.array == output]
    if len(writers) != 1 or writers[0].kind != "assign":
        raise IllegalImplementation(f"{text}: select an array with one assignment")
    stmt = writers[0]
    if element_class(term.array_types[output].dtype) != "approx":
        raise IllegalImplementation(
            f"{text}: the output must allow approximate agreement"
        )
    if "integer" in using.kinds or any(
        term.array_types[name].dtype != Real for name in (*names, output)
    ):
        raise TypeError(
            f"{text}: scalar substitution requires Real arrays and parameters"
        )
    for other in term.stmts:
        for node in _nodes((other.expr, other.guard, other.assignee.indices)):
            if _read(node) == output:
                raise IllegalImplementation(
                    f"{text}: {output} is read again, choose a final output"
                )

    if any(
        isinstance(node, (Reduction, IF_TYPES, LOGICAL_AND_TYPES, LOGICAL_OR_TYPES))
        for node in _nodes(stmt.expr)
    ):
        raise IllegalImplementation(
            f"{text}: the target call needs unconditional scalar reads"
        )

    selected = stmt.expr
    if isinstance(where, Expression):
        try:
            targets = resolve(where, stmt, text)
        except SelectionError as exc:
            raise IllegalImplementation(str(exc)) from exc
        if len(targets) != 1:
            raise IllegalImplementation(f"{text}: select one scalar expression")
        selected = targets[0]
        # Library agreement permits rounding. Never let it affect an address.
        for node in _nodes(stmt.expr):
            if isinstance(node, (SUBSCRIPT_TYPES, Access)):
                indices = (
                    node.index if isinstance(node, SUBSCRIPT_TYPES) else node.indices
                )
                if any(item is selected for item in _nodes(indices)):
                    raise IllegalImplementation(f"{text}: cannot implement an index")

    # Use only reads inside the region, including their indices. A name with two
    # distinct accesses is ambiguous even when the array type is known.
    args = []
    for name in names:
        reads = {
            structural_key(node): node
            for node in _nodes(selected)
            if isinstance(node, SUBSCRIPT_TYPES) and _read(node) == name
        }
        if len(reads) != 1:
            raise IllegalImplementation(
                f"{text}: expected one distinct read of {name} in {selected}"
            )
        args.append(next(iter(reads.values())))
    try:
        reference = using.reference(*args)
    except Exception as exc:
        raise IllegalImplementation(
            f"{text}: cannot trace the @library reference: {exc}"
        ) from exc
    if structural_key(reference) != structural_key(selected):
        raise IllegalImplementation(
            f"{text}: reference {reference} does not match {selected}"
        )
    expr = _replaced_identity(stmt.expr, selected, using(*args))
    if expr is stmt.expr:
        raise IllegalImplementation(
            f"{text}: could not isolate the selected expression"
        )
    changed = replace(stmt, expr=expr)
    after = replace(term, stmts=tuple(changed if s is stmt else s for s in term.stmts))
    schedule._checked_step(
        after, text, recipe, by=f"the contract of {using.identity}, assumed"
    )
    out = rescheduled(schedule, after, text, recipe)
    match = Fact(
        id=out._fact_id(
            "implementation-match", out._steps, str(selected), target=False
        ),
        kind="implementation-match",
        statement=f"{using.name} on {', '.join(map(str, args))} expands to {selected}",
        status=Status.DECIDED,
        decided_by="structural equality",
        owner=term.name,
        where=out.where,
    )
    indices = ", ".join(map(str, stmt.assignee.indices))
    nested = selected is not stmt.expr
    site = f"{output}[{indices}]"
    region = f"{selected} in {site}" if nested else f"{site} = {selected}"
    contract = Fact(
        id=out._fact_id(
            "implementation", out._steps, f"{using.identity}:{using.within!r}"
        ),
        kind="implementation",
        statement=(
            f"{out.target} {symbol} agrees with {using.name} within {using.within!r} "
            f"on {region}"
        ),
        status=Status.ASSUMED,
        provenance={"reason": "external @library contract", "target": out.target},
        rests_on=(match.id,),
        owner=term.name,
        where=out.where,
    )
    context = None
    if nested:
        # Scaling or cancellation outside a call can magnify local error.
        # Require agreement with the original kernel even after several steps.
        context = Fact(
            id=out._fact_id("implementation-output", out._steps, contract.id),
            kind="implementation-output",
            statement=(
                f"{out.target} {site} = {expr} agrees with the original kernel "
                f"within {TOLERANCE['approx']!r} per output element"
            ),
            status=Status.ASSUMED,
            provenance={"reason": "agreement after enclosing operations"},
            rests_on=(contract.id,),
            owner=term.name,
            where=out.where,
        )
    rows = ImplementationRows(match, contract, context)
    out._implementations = (*out._implementations, rows)
    return out
