"""An exported Lean program, run in Python on fractions.

:func:`read` reads the text that :mod:`loopty.ir.lean_program` writes, and
:func:`run` does with it what ``verified/Value.lean`` and ``verified/Rounding.lean``
say. With a :class:`Rounding` it also does what ``verified/Within.lean`` does for steps that
round. The numbers found here are what Lean is asked to prove. Without Lean they are
all there is, so the tests compare the two.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from loopty.ir.lean_program import LeanProgram

__all__ = [
    "Around",
    "Cell",
    "Rounding",
    "Tally",
    "TooManySteps",
    "Undefined",
    "Value",
    "read",
    "run",
]

#: One element of one array: its name and its subscript.
Cell = tuple[str, tuple[int, ...]]


class TooManySteps(ValueError):
    """The program runs more operations than allowed."""


@dataclass(frozen=True)
class Undefined:
    """A value that is not a fraction, or not known, with the reason."""

    reason: str


@dataclass(frozen=True)
class Tally:
    """A sum of products, measured as ``Tally`` in ``verified/Judge.lean`` does.

    ``value`` and ``size`` count steps of ``2 ** grid``. ``size`` is the sum of the
    sizes of the terms. No regrouping has a step with a grid below ``low`` or above
    ``high``.
    """

    value: int
    size: int
    grid: int
    low: int
    high: int

    @classmethod
    def number(cls, n: int, e: int) -> Tally:
        return cls(n, abs(n), e, min(e, 0), max(e, 0))

    def __neg__(self) -> Tally:
        return Tally(-self.value, self.size, self.grid, self.low, self.high)

    def __add__(self, other: Tally) -> Tally:
        grid = min(self.grid, other.grid)
        a, b = 2 ** (self.grid - grid), 2 ** (other.grid - grid)
        return Tally(
            self.value * a + other.value * b, self.size * a + other.size * b, grid,
            min(self.low, other.low), max(self.high, other.high),
        )

    def __mul__(self, other: Tally) -> Tally:
        return Tally(
            self.value * other.value, self.size * other.size, self.grid + other.grid,
            self.low + other.low, self.high + other.high,
        )


@dataclass(frozen=True)
class Around:
    """A center and a shape, as ``Around`` in ``verified/Within.lean``.

    ``kind`` is ``"zero"``, ``"one"``, ``"leaf"``, ``"sum"`` or ``"prod"``. Every run,
    in any order, returns a number at most :attr:`radius` away from ``center``, if each
    step returns the nearest number with ``digits`` binary digits.
    """

    digits: int
    center: Fraction
    kind: str
    size: Fraction
    steps: int
    reach: Fraction

    @property
    def total(self) -> Fraction:
        unit = 2**self.digits
        return self.reach * Fraction((unit + 1) ** self.steps, unit**self.steps)

    @property
    def radius(self) -> Fraction:
        return self.total - self.size

    @property
    def unit(self) -> Fraction:
        return Fraction(1, 2**self.digits)

    def _leaf(self, center: Fraction, radius: Fraction) -> Around:
        size = abs(center)
        return Around(self.digits, center, "leaf", size, 0, size + radius)

    @classmethod
    def number(cls, digits: int, n: int, e: int) -> Around:
        value = Fraction(n) * Fraction(2) ** e
        kind = "zero" if n == 0 else "one" if (n, e) == (1, 0) else "leaf"
        extra = max(abs(n).bit_length() - digits, 0)
        held = abs(n) % 2**extra == 0
        size = abs(value)
        reach = size if held else size + size / 2**digits
        return cls(digits, value, kind, size, 0, reach)

    def _as(self, kind: str) -> tuple[int, Fraction]:
        return (self.steps, self.reach) if self.kind == kind else (0, self.total)

    def __neg__(self) -> Around:
        return Around(
            self.digits, -self.center, self.kind, self.size, self.steps, self.reach
        )

    def _with(self, other: Around, kind: str, center: Fraction) -> Around:
        nothing = "zero" if kind == "sum" else "one"
        if nothing in (self.kind, other.kind):
            kept = other if self.kind == nothing else self
            return Around(
                self.digits, center, kept.kind, kept.size, kept.steps, kept.reach
            )
        (n, a), (m, b) = self._as(kind), other._as(kind)
        sizes = self.size, other.size
        size, reach = (
            (sum(sizes), a + b) if kind == "sum" else (math.prod(sizes), a * b)
        )
        return Around(self.digits, center, kind, size, n + m + 1, reach)

    def __add__(self, other: Around) -> Around:
        return self._with(other, "sum", self.center + other.center)

    def __mul__(self, other: Around) -> Around:
        return self._with(other, "prod", self.center * other.center)

    def __truediv__(self, other: Around) -> Around | Undefined:
        size = abs(other.center)
        least = size - other.radius
        if least <= 0:
            return Undefined("it divides by a number that may be zero")
        center = self.center / other.center
        error = (self.radius * size + abs(self.center) * other.radius) / (least * size)
        return self._leaf(center, error + self.unit * (abs(center) + error))

    def sqrt(self) -> Around | Undefined:
        low, high = self.center - self.radius, self.center + self.radius
        if low < 0:
            return Undefined("it takes the square root of a number that may be negative")
        log = max(high.numerator.bit_length() - 1, 0) - (
            high.denominator.bit_length() - 1
        )
        k = self.digits + 8 - log // 2
        scale = Fraction(4) ** k
        below = math.isqrt(math.floor(low * scale)) / Fraction(2) ** k
        above = (math.isqrt(math.floor(high * scale)) + 1) / Fraction(2) ** k
        return self._leaf((below + above) / 2, (above - below) / 2 + self.unit * above)


@dataclass(frozen=True)
class Value:
    """The exact value of a cell, its tally where it is a sum of products, and what
    rounding may make of it where that was asked."""

    exact: Fraction | Undefined
    tally: Tally | Undefined
    around: Around | Undefined

    @classmethod
    def undefined(cls, reason: str) -> Value:
        return cls(Undefined(reason), Undefined(reason), Undefined(reason))

    @classmethod
    def number(cls, n: int, e: int, digits: int | None) -> Value:
        return cls(
            Fraction(n) * Fraction(2) ** e, Tally.number(n, e),
            _NOT_ASKED if digits is None else Around.number(digits, n, e),
        )


@dataclass(frozen=True)
class Rounding:
    """A floating-point format: its binary digits, its smallest normal number and a
    bound on its largest one."""

    digits: int
    least: Fraction
    most: Fraction


_NOT_ASKED = Undefined("nobody asked how it rounds")


# {{{ reading

_TOKEN = re.compile(
    r'\s*(?:(\.?[A-Za-z_]\w*)|(-?\d+)|("(?:[^"\\]|\\.)*")|(.))', re.DOTALL
)
_CLOSED = {"(": ")", "[": "]", "⟨": "⟩"}


def read(program: LeanProgram) -> Any:
    """The code of ``program`` as nested tuples and lists."""
    text = program.text
    text = text[text.index("code :=") + len("code :="):].rstrip().removesuffix("}")
    tokens = iter(_TOKEN.findall(text.rstrip()))

    def node(token: tuple[str, str, str, str]) -> Any:
        word, number, string, mark = token
        if word:
            return word
        if number:
            return int(number)
        if string:
            return json.loads(string)
        end, parts = _CLOSED[mark], []
        for inner in tokens:
            if inner[3] == end:
                break
            if inner[3] != ",":
                parts.append(node(inner))
        if mark == "(" and len(parts) == 1:
            return parts[0]
        return parts if mark == "[" else tuple(parts)

    return node(next(tokens))


# }}}


# {{{ running

_COMPARED: dict[str, Callable[[Fraction, Fraction], bool]] = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def _exact(op: str, *args: Fraction) -> Fraction | Undefined:
    if len(args) == 1:
        (a,) = args
        if op in ("-", "abs"):
            return -a if op == "-" else abs(a)
        return Undefined(f"{op} is not computed with fractions")
    a, b = args
    if op in _COMPARED:
        return Fraction(_COMPARED[op](a, b))
    if op in ("+", "-", "*"):
        return {"+": a + b, "-": a - b, "*": a * b}[op]
    if op in ("min", "fmin", "max", "fmax"):
        return min(a, b) if op.endswith("min") else max(a, b)
    if op == "/":
        return a / b if b else Undefined("it divides by zero")
    if op == "**":
        if b.denominator == 1 and 0 <= b <= 64:
            return a ** int(b)
        return Undefined("it takes a power that is not one of 0, 1, ..., 64")
    return Undefined(f"{op} is not computed with fractions")


def _tally(op: str, *args: Any) -> Any:
    if len(args) == 1:
        return -args[0] if op == "-" else Undefined(f"it uses {op}")
    a, b = args
    if op in ("+", "*"):
        return a + b if op == "+" else a * b
    return a + -b if op == "-" else Undefined(f"it uses {_NAMED.get(op, op)}")


def _around(op: str, *args: Around) -> Around | Undefined:
    if op == "sqrt":
        return args[0].sqrt()
    if op == "/":
        return args[0] / args[1]
    return _tally(op, *args)


_NAMED = {
    "/": "a division", "**": "a power", "min": "a minimum", "max": "a maximum",
    "fmin": "a minimum", "fmax": "a maximum",
}


class _Run:
    def __init__(
        self, memory: Mapping[Cell, tuple[int, int]],
        literals: Mapping[str, tuple[int, int] | None], limit: int,
        rounding: Rounding | None,
    ) -> None:
        digits = rounding.digits if rounding else None
        self.memory = {
            cell: Value.number(*number, digits) for cell, number in memory.items()
        }
        self.rounding = rounding
        self.digits = digits
        self.literals = literals
        self.limit = limit
        self.steps = 0
        self.written: dict[Cell, None] = {}
        self.read: dict[str, None] = {}

    def ix(self, node: Any, env: tuple[int, ...]) -> int:
        word, *rest = node
        if word == ".var":
            return env[rest[0]]
        if word == ".const":
            return rest[0]
        if word == ".mul":
            return rest[0] * self.ix(rest[1], env)
        if word == ".div":
            return self.ix(rest[0], env) // rest[1]
        if word == ".mod":
            return self.ix(rest[0], env) % rest[1]
        a, b = (self.ix(part, env) for part in rest)
        return {".add": a + b, ".min": min(a, b), ".max": max(a, b)}[word]

    def holds(self, node: Any, env: tuple[int, ...]) -> bool:
        word, *rest = node
        if word == ".not":
            return not self.holds(rest[0], env)
        if word in (".and", ".or"):
            a, b = (self.holds(part, env) for part in rest)
            return a and b if word == ".and" else a or b
        a, b = (self.ix(part, env) for part in rest)
        return a <= b if word == ".le" else a == b

    def cell(self, node: Any, env: tuple[int, ...]) -> Cell:
        return node[0], tuple(self.ix(part, env) for part in node[1])

    def value(self, node: Any, env: tuple[int, ...]) -> Value:
        word, *rest = node
        if word == ".read":
            cell = self.cell(rest[0], env)
            if cell not in self.written:
                self.read[cell[0]] = None
            if cell not in self.memory:
                said = _said(cell)
                return Value.undefined(f"it reads {said}, which has no value yet")
            return self.memory[cell]
        if word == ".index":
            return Value.number(self.ix(rest[0], env), 0, self.digits)
        if word == ".lit":
            number = self.literals.get(rest[0])
            if number is None:
                return Value.undefined(f"it uses {rest[0]}, which is not a fraction")
            return Value.number(*number, self.digits)
        op, *args = rest
        values = [self.value(arg, env) for arg in args]
        if op == "cast":
            return values[0]
        self.steps += 1
        if self.steps > self.limit:
            raise TooManySteps(f"more than {self.limit} operations")
        if word == ".tern":
            chosen = values[0].exact
            if op != "?:" or isinstance(chosen, Undefined):
                return Value.undefined(
                    chosen.reason if op == "?:" else f"{op} is not computed"
                )
            exact = values[1 if chosen else 2].exact
            chooses = Undefined("it chooses between two values")
            return Value(exact, chooses, chooses)
        return Value(
            _of(_exact, op, [value.exact for value in values]),
            _of(_tally, op, [value.tally for value in values]),
            self.around(op, [value.around for value in values]),
        )

    def around(self, op: str, args: list[Any]) -> Around | Undefined:
        """The interval of one more step, where the step stays inside the format."""
        found = _of(_around, op, args)
        if self.rounding is None or isinstance(found, Undefined):
            return found
        if op in ("*", "/") and 0 < abs(found.center) < self.rounding.least:
            return Undefined("a product or quotient may be too small")
        if found.total >= self.rounding.most:
            return Undefined("a step may overflow")
        return found

    def code(self, node: Any, env: tuple[int, ...]) -> None:
        if node == ".skip":
            return
        word, *rest = node
        if word == ".seq":
            while node[0] == ".seq":
                self.code(node[1], env)
                node = node[2]
            self.code(node, env)
        elif word == ".loop":
            _, low, high, body = rest
            for i in range(self.ix(low, env), self.ix(high, env)):
                self.code(body, (*env, i))
        elif word == ".guard":
            if self.holds(rest[0], env):
                self.code(rest[1], env)
        else:
            _, _, value, target = rest[0]
            found = self.value(value, env)
            cell = self.cell(target, env)
            self.memory[cell] = found
            self.written[cell] = None


def _of(compute: Callable[..., Any], op: str, args: list[Any]) -> Any:
    for arg in args:
        if isinstance(arg, Undefined):
            return arg
    return compute(op, *args)


def _said(cell: Cell) -> str:
    name, index = cell
    return f"{name}[{', '.join(map(str, index))}]" if index else name


@dataclass(frozen=True)
class Ran:
    """What a run left: the cells it wrote, with their values.

    ``read`` has the arrays it read before it wrote them, and ``steps`` counts its
    arithmetic operations.
    """

    cells: dict[Cell, Value]
    read: tuple[str, ...]
    steps: int


def run(
    program: LeanProgram,
    sizes: Mapping[str, int],
    memory: Mapping[Cell, tuple[int, int]],
    literals: Mapping[str, tuple[int, int] | None],
    limit: int = 200_000,
    rounding: Rounding | None = None,
) -> Ran:
    """Run ``program`` from ``memory``, whose numbers ``(n, e)`` are ``n * 2**e``.

    With ``rounding``, each value also gets the interval that rounding leaves it, in
    any order of the sums.
    """
    this = _Run(memory, literals, limit, rounding)
    this.code(read(program), tuple(sizes[name] for name in program.sizes))
    kept = {
        cell: this.memory[cell] for cell in this.written
        if cell[0] not in program.scratch
    }
    return Ran(kept, tuple(this.read), this.steps)


# }}}
