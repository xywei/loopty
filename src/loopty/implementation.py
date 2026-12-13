"""Implement a scalar expression by a declared target function.

Only the structural match is decidable here. The target's agreement with
the reference stays visible as an assumption, even after a successful run.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim
from lanky.ledger import Fact, Status
from lanky.prelude import Real

from loopty.hypotheses import structural_key
from loopty.library import LibraryFunction, registered
from loopty.term import Access, Reduction
from loopty.tolerance import element_class
from loopty.trace import _nodes

if TYPE_CHECKING:
    from loopty.schedule import Schedule


class IllegalImplementation(ValueError):
    """The selected implementation does not apply to this expression."""


@dataclass(frozen=True)
class ImplementationRows:
    match: Fact
    contract: Fact

    def facts(self, schedule: Schedule) -> tuple[Fact, Fact]:
        return self.match, self.contract


def _read(node: Any) -> str | None:
    if isinstance(node, prim.Subscript):
        return getattr(node.aggregate, "name", None)
    if isinstance(node, Access):
        return node.array
    return None


def implement(
    schedule: Schedule, where: Any, using: LibraryFunction, inputs: tuple[Any, ...]
) -> Schedule:
    from loopty.schedule import _call_text

    if not isinstance(using, LibraryFunction) or registered(using.name) is not using:
        raise TypeError("implement: using= must name a registered @library function")
    if not isinstance(inputs, tuple) or not inputs or len(inputs) != len(using.kinds):
        raise TypeError(
            f"implement: inputs= needs a tuple of {len(using.kinds)} arrays"
        )
    recipe = ("implement", (where,), {"using": using, "inputs": inputs})
    text = _call_text(recipe)
    schedule._term_step_refused(text, text)
    output = schedule._array(where, text)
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
        isinstance(node, (Reduction, prim.If, prim.LogicalAnd, prim.LogicalOr))
        for node in _nodes(stmt.expr)
    ):
        raise IllegalImplementation(
            f"{text}: the target call needs unconditional scalar reads"
        )

    # Use the actual reads, including their indices. A name with two
    # distinct accesses is ambiguous even when the array type is known.
    args = []
    for name in names:
        reads = {
            structural_key(node): node
            for node in _nodes(stmt.expr)
            if isinstance(node, prim.Subscript) and _read(node) == name
        }
        if len(reads) != 1:
            raise IllegalImplementation(
                f"{text}: expected one distinct read of {name} in {stmt.expr}"
            )
        args.append(next(iter(reads.values())))
    try:
        reference = using.reference(*args)
    except Exception as exc:
        raise IllegalImplementation(
            f"{text}: cannot trace the @library reference: {exc}"
        ) from exc
    if structural_key(reference) != structural_key(stmt.expr):
        raise IllegalImplementation(
            f"{text}: reference {reference} does not match {stmt.expr}"
        )
    changed = replace(stmt, expr=using(*args))
    after = replace(term, stmts=tuple(changed if s is stmt else s for s in term.stmts))
    out = schedule._from_term(after, text, recipe)
    match = Fact(
        id=out._fact_id(
            "implementation-match", out._steps, str(stmt.expr), target=False
        ),
        kind="implementation-match",
        statement=f"{using.name} on {', '.join(map(str, args))} expands to {stmt.expr}",
        status=Status.DECIDED,
        decided_by="structural equality",
        owner=term.name,
        where=out.where,
    )
    indices = ", ".join(map(str, stmt.assignee.indices))
    contract = Fact(
        id=out._fact_id(
            "implementation", out._steps, f"{using.identity}:{using.within!r}"
        ),
        kind="implementation",
        statement=(
            f"{out.target} {symbol} agrees with {using.name} within {using.within!r} "
            f"on {output}[{indices}] = {stmt.expr}"
        ),
        status=Status.ASSUMED,
        provenance={"reason": "external @library contract", "target": out.target},
        rests_on=(match.id,),
        owner=term.name,
        where=out.where,
    )
    out._implementations = (*out._implementations, ImplementationRows(match, contract))
    return out
