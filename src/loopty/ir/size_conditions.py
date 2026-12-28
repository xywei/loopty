"""What a kernel needs of its sizes: ``require(n >= 1)`` at the top of its body.

The condition is stated once. Tracing narrows every statement's points by it,
so the kernel's facts and its schedules hold where it does, and each call
checks it against the sizes of that call before anything runs.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

__all__ = ["SizeCondition", "check_size_conditions", "require"]

#: The sizes of the native call being run, found when they are asked for.
_CALL_SIZES: ContextVar[Callable[[], Mapping[str, int]] | None] = ContextVar(
    "loopty_call_sizes", default=None
)


@dataclass(frozen=True, eq=False)
class SizeCondition:
    """One comparison of sizes a kernel needs, and the line that states it."""

    #: The comparison as a term over the size names.
    expr: Any
    where: str = ""

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SizeCondition):
            return NotImplemented
        from loopty.ir.expr import structural_value_key

        return (
            structural_value_key(self.expr) == structural_value_key(other.expr)
            and self.where == other.where
        )

    def __hash__(self) -> int:
        from loopty.ir.expr import structural_value_key

        return hash((structural_value_key(self.expr), self.where))

    @classmethod
    def of(cls, expr: Any, where: str = "") -> SizeCondition:
        """``expr`` over plain names, so that a size is the same name whether it
        came from ``dims(...)``, from an annotation or from ``x.dom.size``."""
        from pymbolic import parse

        from loopty.ir.expr import loopty_from_pymbolic

        return cls(loopty_from_pymbolic(parse(_text(expr))), where)

    @property
    def text(self) -> str:
        """The comparison as Python writes it, ``n >= 1``."""
        return _text(self.expr)

    @property
    def names(self) -> frozenset[str]:
        """The sizes it compares."""
        from loopty.ir.visitor import expr_vars

        return expr_vars(self.expr)

    def constraint(self) -> str:
        """The comparison as isl text."""
        from loopty.ir.trace import constraints_of

        (text,) = constraints_of(self.expr)
        return text


def require(*conditions: Any) -> None:
    """State what a kernel needs of its sizes, at the top of its body.

    ::

        @kernel
        def rows(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
            require(n >= 1)
            ...

    Give several conditions as several arguments: ``require(n >= 1, m >= n)``.
    A call whose sizes break one is refused with the size and its value.
    """
    if not conditions:
        raise TypeError("require() needs a condition of the sizes, such as n >= 1")
    from loopty.ir.compose import current_recorder
    from loopty.ir.trace import current_tracer

    frame = sys._getframe(1)
    if current_recorder() is not None:
        raise TypeError(
            "require() belongs in the body of a @kernel. A @program needs what "
            "the kernels it calls need, so state it in those"
        )
    tracer = current_tracer()
    if tracer is not None:
        if not tracer.inlining:  # an inlined call was checked where it is made
            _state(tracer, conditions, frame)
        return
    find = _CALL_SIZES.get()
    for position, condition in enumerate(conditions):
        if _is_truth(condition):
            if not condition:
                shown = _written(frame, position, len(conditions))
                raise ValueError(_broken(frame.f_code.co_name, shown, "", {}))
            continue
        if find is None:
            raise TypeError(
                "require() belongs in the body of a @kernel, where a call gives "
                f"the sizes; here nothing says what the sizes of {condition} are"
            )
        made = tuple(SizeCondition(part) for part in _comparisons(condition))
        check_size_conditions(frame.f_code.co_name, made, find())


def _is_truth(condition: Any) -> bool:
    import numpy as np

    return isinstance(condition, bool | np.bool_)


def _state(tracer: Any, conditions: tuple[Any, ...], frame: Any) -> None:
    """Record what the kernel being traced needs of its sizes."""
    from loopty.ir.trace import TraceError, _location, _unstated

    where = _location(frame)
    if tracer.stmts or tracer.loops or tracer.path():
        raise TraceError(
            f"require() at {where} comes after a loop, a statement or an if. "
            "Write it at the top of the kernel, before the first of them. Give "
            "two conditions as two arguments, require(1 <= n, n <= 4): Python "
            "reads 1 <= n <= 4 and 'and' as an if"
        )
    for condition in conditions:
        if _is_truth(condition):
            if not condition:
                raise TraceError(
                    f"{tracer.name}: the condition of require() at {where} is "
                    "false for the constants this kernel is made with"
                )
            continue
        for part in _comparisons(condition):
            stated = SizeCondition(part, where)
            unstated = _unstated(part, tracer)
            if unstated or not stated.names <= tracer.integers | _sizes(tracer):
                raise TraceError(
                    f"require({stated.text}) at {where} is not a condition of "
                    "the sizes that can be checked before the kernel runs. "
                    "Compare sizes and integer parameters with ==, <, <=, > or "
                    ">=, using +, -, and *, // or % by a number, such as "
                    "require(n >= 1) or require(n % 4 == 0)"
                )
            if stated not in tracer.size_conditions:
                tracer.size_conditions.append(stated)


def _sizes(tracer: Any) -> set[str]:
    from loopty.ir.trace import _free_size_names

    out: set[str] = set()
    for typ in tracer.array_types.values():
        out |= _free_size_names(typ.shape_terms)
    return out


def _comparisons(condition: Any) -> list[Any]:
    """The comparisons ``condition`` joins, over plain names."""
    from loopty.ir.expr import BITWISE_AND_TYPES, LOGICAL_AND_TYPES

    if isinstance(condition, LOGICAL_AND_TYPES | BITWISE_AND_TYPES):
        return [part for child in condition.children for part in _comparisons(child)]
    try:
        return [SizeCondition.of(condition).expr]
    except Exception:  # noqa: BLE001 - refused with what a condition may say
        return [condition]


def _text(expr: Any) -> str:
    from loopty.ir.expr import render_expr

    return render_expr(expr)


def _written(frame: Any, position: int, count: int) -> str:
    """The condition at ``position`` as the source spells it."""
    import ast

    from loopty.ir.source import statement_text

    text = statement_text(frame.f_code.co_filename, frame.f_lineno)
    try:
        call = ast.parse(text.strip()).body[0].value  # type: ignore[attr-defined]
        if isinstance(call, ast.Call) and len(call.args) == count:
            return ast.unparse(call.args[position])
    except Exception:  # noqa: BLE001 - source that cannot be read is not quoted
        pass
    return "a condition of its sizes that does not hold"


def _broken(name: str, text: str, where: str, sizes: Mapping[str, int]) -> str:
    at = f" ({where})" if where else ""
    given = ", ".join(f"{size} = {value}" for size, value in sorted(sizes.items()))
    here = f", and this call has {given}" if given else ""
    return f"{name} needs {text}{at}{here}"


def check_size_conditions(
    name: str, conditions: Iterable[SizeCondition], sizes: Mapping[str, int]
) -> None:
    """Refuse a call of ``name`` whose ``sizes`` break one of ``conditions``."""
    from loopty.ir.expr import eval_expr

    for condition in conditions:
        names = condition.names
        missing = sorted(names - set(sizes))
        if missing:
            raise ValueError(
                f"{name} needs {condition.text}, and the arguments do not say what "
                f"{', '.join(missing)} is, so it cannot be checked"
            )
        given = {size: int(sizes[size]) for size in names}
        if not eval_expr(condition.expr, given):
            raise ValueError(_broken(name, condition.text, condition.where, given))


@contextmanager
def sizes_of_call(find: Callable[[], Mapping[str, int]]) -> Any:
    """Let ``require`` read the sizes of the native call running inside."""
    token = _CALL_SIZES.set(find)
    try:
        yield
    finally:
        _CALL_SIZES.reset(token)


def assumed(term: Any, others: Iterable[Any] = ()) -> tuple[SizeCondition, ...]:
    """What a call has to satisfy: the term's conditions and a schedule's."""
    stated = tuple(term.size_conditions)
    known = {condition.text for condition in stated}
    return (
        *stated,
        *(c for c in map(SizeCondition, others) if c.text not in known),
    )
