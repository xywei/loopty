"""Loop, size, coordinate expression, and condition handle types."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from loopty.ir.handles.index import Handle, SumsKey, _Index, _IndexArithmetic

if TYPE_CHECKING:
    from loopty.ir.term import Binder


class Loop(Handle, _IndexArithmetic):
    """A loop of the source, or a loop a step made of one."""

    def __init__(
        self,
        index: _Index,
        binder: Binder | None,
        part: tuple[str, ...] = (),
        made: str | None = None,
        via: str | None = None,
    ) -> None:
        super().__init__(index)
        self._binder = binder
        self._part = part
        self._made = made
        #: The path of the array the loop was reached through, ``f.s`` for
        #: ``f.s.h``, which it is printed by; it names the same loop.
        self._via = via

    def _key(self) -> tuple:
        return (self._binder, self._made, self._part)

    def _binary(self, other: Any, build: Any) -> Any:
        return LoopExpression.from_loop(self)._binary(other, build)

    @property
    def binder(self) -> Binder | None:
        """The loop of the source the handle starts from, or ``None``."""
        return self._binder

    @property
    def part(self) -> tuple[str, ...]:
        """The children of splits from :attr:`binder`, outermost first."""
        return self._part

    @property
    def made(self) -> str | None:
        """The name an affine map gave a loop it made, or ``None``."""
        return self._made

    @property
    def outer(self) -> Loop:
        """The outer of the two loops a split of this one makes."""
        return Loop(
            self._index, self._binder, (*self._part, "outer"), self._made, self._via
        )

    @property
    def inner(self) -> Loop:
        """The inner of the two loops a split of this one makes."""
        return Loop(
            self._index, self._binder, (*self._part, "inner"), self._made, self._via
        )

    @property
    def path(self) -> str:
        if isinstance(self._binder, SumsKey):
            key = self._binder
            array = self._index.array_path(key.labels, key.array)
            head = f"{array}.{'sums.' * key.binder.startswith('_')}{key.binder}"
        elif self._via is not None and self._binder is not None:
            name = self._binder.binder
            head = f"{self._via}.{'loops.' * name.startswith('_')}{name}"
        elif self._binder is not None:
            head = self._index.binder_path(self._binder)
        else:
            head = f"{self._index.name}.loops.{self._made}"
        return ".".join([head, *self._part])

    @property
    def where(self) -> str:
        return "" if self._binder is None else self._binder.where

    @property
    def sums(self) -> bool:
        """Whether the handle names an array's sums, ``f.o.j``, and not one loop."""
        return isinstance(self._binder, SumsKey)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(
            f"{self.path} has no {name}: the loops a loop's handle reaches are "
            f"the two a split of it makes, {self.path}.outer and {self.path}.inner"
        )


class SizeExpression(_IndexArithmetic):
    """An expression of sizes: ``2 * n + 1``, written with size handles."""

    def __init__(self, index: _Index, expression: Any) -> None:
        self._index = index
        self._expression = expression

    @property
    def expression(self) -> Any:
        """The expression, a pymbolic one over the term's sizes."""
        return self._expression

    def _other(self, other: Any) -> Any:
        if isinstance(other, SizeExpression):
            if other._index.root is not self._index.root:
                raise ValueError(
                    f"{self!r} and {other!r} are sizes of {self._index.name} and "
                    f"{other._index.name}; a condition is of one kernel's sizes"
                )
            return other._expression
        if isinstance(other, int) and not isinstance(other, bool):
            return other
        return NotImplemented

    def _binary(self, other: Any, build: Any) -> Any:
        if isinstance(other, Loop | LoopExpression):
            return other._binary(self, lambda lhs, rhs: build(rhs, lhs))
        value = self._other(other)
        if value is NotImplemented:
            return NotImplemented
        return SizeExpression(self._index, build(self._expression, value))

    def _compare(self, other: Any, operator: str) -> Any:
        value = self._other(other)
        if value is NotImplemented:
            return NotImplemented
        from lanky.ir import Comparison

        return Condition(
            self._index, (Comparison(self._expression, operator, value),)
        )

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        return self._compare(other, "==")

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        return self._compare(other, "!=")

    def __lt__(self, other: Any) -> Any:
        return self._compare(other, "<")

    def __le__(self, other: Any) -> Any:
        return self._compare(other, "<=")

    def __gt__(self, other: Any) -> Any:
        return self._compare(other, ">")

    def __ge__(self, other: Any) -> Any:
        return self._compare(other, ">=")

    __hash__ = object.__hash__

    def __bool__(self) -> bool:
        raise TypeError(
            f"{self!r} is an expression of sizes, which has no truth value until "
            "a run gives the sizes; compare it, as in assume(n % 4 == 0)"
        )

    def __repr__(self) -> str:
        return _shown(self._expression, self._index)

    __str__ = __repr__


class LoopExpression(_IndexArithmetic):
    """A coordinate expression retaining each loop's handle until scheduling."""

    def __init__(self, index: _Index, expression: Any, loops: Mapping[str, Loop]):
        self._index = index
        self._expression = expression
        self._loops = MappingProxyType(dict(loops))

    @property
    def expression(self) -> Any:
        return self._expression

    @property
    def loops(self) -> Mapping[str, Loop]:
        return self._loops

    @classmethod
    def from_loop(cls, loop: Loop) -> LoopExpression:
        from lanky.ir import Var

        return cls(loop._index, Var(loop.path), {loop.path: loop})

    def _binary(self, other: Any, build: Any) -> Any:
        if isinstance(other, Loop):
            other = self.from_loop(other)
        if isinstance(other, LoopExpression | SizeExpression):
            if self._index.root is not other._index.root:
                raise ValueError(f"{self!r} and {other!r} belong to different kernels")
            more = other._loops if isinstance(other, LoopExpression) else {}
            return LoopExpression(
                self._index,
                build(self.expression, other.expression),
                self._loops | more,
            )
        if isinstance(other, int) and not isinstance(other, bool):
            return LoopExpression(
                self._index, build(self.expression, other), self.loops
            )
        return NotImplemented

    def __bool__(self) -> bool:
        raise TypeError("a loop coordinate depends on the current iteration")

    def __repr__(self) -> str:
        from lanky.ir import Var

        from loopty.ir.visitor import substitute_expr

        sizes = {
            name: Var(self._index.size_path(name))
            for name in self._index.term.sizes
        }
        return _python(substitute_expr(self.expression, sizes))


class Size(SizeExpression, Handle):
    """A size of a kernel or a program: ``mass_action.nc``."""

    def __init__(self, index: _Index, name: str) -> None:
        from lanky.ir import Var

        SizeExpression.__init__(self, index, Var(name))
        self._name = name

    def _key(self) -> tuple:
        return (self._name,)

    @property
    def name(self) -> str:
        """The term's name for the size."""
        return self._name

    @property
    def path(self) -> str:
        return self._index.size_path(self._name)

    @property
    def where(self) -> str:
        return getattr(self._index.root, "where", "") or self._index.term.where

    __hash__ = object.__hash__

    def __repr__(self) -> str:
        return self.path

    __str__ = __repr__


class Condition:
    """A condition of sizes: comparisons joined by ``&``, ``nc % 4 == 0``."""

    def __init__(self, index: _Index, parts: tuple[Any, ...]) -> None:
        self._index = index
        self._parts = parts

    @property
    def root(self) -> Any:
        """The kernel or the program whose sizes these are."""
        return self._index.root

    @property
    def text(self) -> str:
        """The condition in the term's names, ``nc % 4 == 0 and nc >= 1``."""
        return " and ".join(_python(part) for part in self._parts)

    def __and__(self, other: Any) -> Condition:
        if not isinstance(other, Condition):
            return NotImplemented
        if other._index.root is not self._index.root:
            raise ValueError(
                f"{self!r} and {other!r} are conditions of {self._index.name} and "
                f"{other._index.name}; a condition is of one kernel's sizes"
            )
        return Condition(self._index, (*self._parts, *other._parts))

    def __bool__(self) -> bool:
        raise TypeError(
            f"{self!r} is a condition of sizes, which has no truth value until a "
            "run gives the sizes. Join two with &, not and: (1 <= n) & (n <= 4), "
            "since Python reads 1 <= n <= 4 as (1 <= n) and (n <= 4)"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Condition):
            return NotImplemented
        return self._index.root is other._index.root and self.text == other.text

    def __hash__(self) -> int:
        return hash((id(self._index.root), self.text))

    def __repr__(self) -> str:
        return " & ".join(
            _shown(part, self._index, len(self._parts) > 1) for part in self._parts
        )

    __str__ = __repr__


def _python(expression: Any, bracketed: bool = False) -> str:
    """An expression of sizes as Python, in the term's names."""
    from loopty.ir.expr import render_expr

    text = render_expr(expression)
    return f"({text})" if bracketed else text


def _shown(expression: Any, index: _Index, bracketed: bool = False) -> str:
    """An expression of sizes as Python, each size by its path."""
    from lanky.ir import Var

    from loopty.ir.visitor import substitute_expr

    paths = {
        name: Var(index.size_path(name))
        for name in {var.name for var in _variables(expression)}
    }
    return _python(substitute_expr(expression, paths), bracketed)


def _variables(expression: Any) -> list[Any]:
    """The variables of a symbolic size expression."""
    from lanky.ir import Var

    from loopty.ir.visitor import expr_vars

    return [Var(name) for name in sorted(expr_vars(expression))]
