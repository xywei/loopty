"""Resolve expression handles against a statement before checking a transform."""

from __future__ import annotations

from typing import Any

from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.handles import Expression, _Arithmetic
from loopty.ir.term import Difference, Stmt
from loopty.verify.hypotheses import structural_key


class SelectionError(ValueError):
    """A selector does not identify a unique expression in this writer."""


def _operands(op: str | None, node: Any) -> tuple[Any, Any] | None:
    """Return the two operands if the traced operator matches exactly."""
    from loopty.ir.promotion import _subtrahend

    if isinstance(node, ADD_TYPES) and len(node.children) == 2:
        a, b = node.children
        if op == "+" and not isinstance(node, Difference):
            return a, b
        if op == "-" and isinstance(node, Difference):
            rhs = _subtrahend(b)
            if rhs is not None:
                return a, rhs
    if op == "*" and isinstance(node, PRODUCT_TYPES) and len(node.children) == 2:
        if _subtrahend(node) is None:
            return node.children
    if op == "/" and isinstance(node, QUOTIENT_TYPES):
        return node.numerator, node.denominator
    if op == "**" and isinstance(node, POWER_TYPES):
        return node.base, node.exponent
    return None


def resolve(selector: Expression, stmt: Stmt, text: str) -> tuple[Any, ...]:
    """Resolve one subtree or distinct load before checking whether it can move."""
    from loopty.backends.lower import walk

    if selector.array.name != stmt.assignee.array or len(selector.array.writes) != 1:
        raise SelectionError(f"{text}: expected one writer in {selector.array}'s scope")

    def matches(pattern: Any, node: Any) -> bool:
        if isinstance(pattern, _Arithmetic):
            args = _operands(pattern.function, node)
            return args is not None and all(
                matches(p, arg) for p, arg in zip(pattern.operands, args, strict=True)
            )
        if not isinstance(pattern, Expression):
            return type(pattern) is type(node) and repr(pattern) == repr(node)

        def reads_source(item: Any) -> bool:
            return (
                isinstance(item, SUBSCRIPT_TYPES)
                and isinstance(item.aggregate, VAR_TYPES)
                and pattern.reading is not None
                and item.aggregate.name == pattern.reading.name
            )

        if pattern.function is None:
            return reads_source(node)
        return (
            isinstance(node, CALL_TYPES)
            and isinstance(node.function, VAR_TYPES)
            and node.function.name == pattern.function
            and (pattern.reading is None or any(map(reads_source, walk(node))))
        )

    found = tuple(node for node in walk(stmt.expr) if matches(selector, node))
    if selector.function is None and found:
        # A shared load supplies all occurrences of exactly the same cell.
        first = structural_key(found[0])
        if all(structural_key(item) == first for item in found):
            return found
    if len(found) != 1:
        hint = ""
        if (
            len(found) > 1
            and selector.reading is None
            and not isinstance(selector, _Arithmetic)
        ):
            hint = ", narrow the call with reading="
        raise SelectionError(
            f"{text}: expected one occurrence in {stmt.text or stmt.id}, "
            f"found {len(found)}{hint}"
        )
    return found
