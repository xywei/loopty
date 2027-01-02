"""How far rounding can move what a kernel computes, over a range of inputs.

:func:`walk` goes through a term once. For each value it keeps an interval that
holds the real number and a bound on the distance of the computed number to it. The
arithmetic is on fractions, so nothing rounds here. The bounds hold for every order
of a sum and for products fused into sums. They do not hold under fast math.

A value with no bound stops the walk with :class:`NoBound`, which says why.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isqrt
from re import findall
from typing import Any

import numpy as np
from lanky.terms import Abs, Extremum, init_args, render

from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    Cast,
    structural_value_key,
)
from loopty.ir.term import ArrType, Reduction, Term

__all__ = ["Choice", "Format", "Moved", "NoBound", "Walked", "format_of", "walk"]

ZERO = Fraction(0)

#: A library power is within this many units in the last place. OpenCL allows 16.
_POWER_ULPS = 16
#: OpenCL allows 3 units for a ``float32`` square root, and 2.5 for a quotient.
_OPENCL_ULPS = 3


class NoBound(ValueError):
    """No bound on the rounding is known, with the reason."""


@dataclass(frozen=True)
class Format:
    """A number format: ``u`` is the largest relative error of one rounding.

    A step between two formats may run in either one and be stored in the other.
    ``finest`` is then the ``u`` of the finer one.
    """

    name: str
    u: Fraction
    largest: Fraction
    smallest: Fraction
    finest: Fraction

    @property
    def step(self) -> Fraction:
        """What one step is charged: a rounding in each format it may go through."""
        if self.finest == self.u:
            return self.u
        return self.u + self.finest + self.u * self.finest

    def narrower(self, other: Format | None) -> Format:
        """What both hold: each step is charged at the coarser of its operands."""
        if other is None or other == self:
            return self
        coarse = self if self.u >= other.u else other
        return replace(
            coarse,
            largest=min(self.largest, other.largest),
            smallest=max(self.smallest, other.smallest),
            finest=min(self.finest, other.finest),
        )

    def holds(self, value: Fraction) -> bool:
        """Whether ``value`` is a number of the format."""
        if not value:
            return True
        top, bottom = abs(value.numerator), value.denominator
        if bottom & (bottom - 1) or not self.smallest <= abs(value) <= self.largest:
            return False
        digits = (1 / self.u).numerator.bit_length() - 1
        return top.bit_length() - ((top & -top).bit_length() - 1) <= digits


def format_of(spec: Any) -> Format:
    """The format of a precision name or dtype, such as ``"fp32"``."""
    from loopty.verify.precision import get_precision_spec

    found = get_precision_spec(spec)
    if found.name not in ("fp64", "fp32", "fp16_fp32acc", "bf16_fp32acc"):
        raise NoBound(f"no rounding bound is known for {found.name}")
    return Format(
        {"fp64": "float64", "fp32": "float32", "fp16": "float16"}.get(
            found.storage_fmt, found.storage_fmt
        ),
        found.exact_unit_roundoff,
        found.exact_max_finite,
        found.exact_min_normal,
        found.exact_unit_roundoff,
    )


@dataclass(frozen=True)
class Moved:
    """A computed number: the real one is in ``[low, high]``, and it is ``off`` at most.

    ``size`` bounds the value with every minus sign made a plus. ``format`` is
    ``None`` for a number without a type of its own: a literal or an integer.
    ``signless`` says that the computed number is never below zero.
    """

    low: Fraction
    high: Fraction
    off: Fraction
    size: Fraction
    format: Format | None = None
    signless: bool = False

    @property
    def most(self) -> Fraction:
        return max(abs(self.low), abs(self.high))


#: A number in other storage once it is read, and the name of its scale.
Stored = tuple[Moved, str | None]


@dataclass(frozen=True)
class Choice:
    """A comparison or an ``argmin``: rounding can turn it where the sides are ``off``
    apart or less."""

    text: str
    off: Fraction


@dataclass(frozen=True)
class Walked:
    """What :func:`walk` found: each output with its bound, and the choices."""

    outputs: Mapping[str, Moved]
    choices: tuple[Choice, ...]


# {{{ fractions with few digits


def _up(value: Fraction) -> Fraction:
    """A number at least ``value >= 0``, close to it, with a short numerator."""
    if value.numerator.bit_length() <= 64 and value.denominator.bit_length() <= 64:
        return value
    log = value.numerator.bit_length() - value.denominator.bit_length()
    step = Fraction(2) ** (log - 40)
    return -(-value // step) * step


def _down(value: Fraction) -> Fraction:
    """A number at most ``value >= 0``, close to it, with a short numerator."""
    if value.numerator.bit_length() <= 64 and value.denominator.bit_length() <= 64:
        return value
    log = value.numerator.bit_length() - value.denominator.bit_length()
    step = Fraction(2) ** (log - 40)
    return value // step * step


def _outwards(low: Fraction, high: Fraction) -> tuple[Fraction, Fraction]:
    return (
        -_up(-low) if low < 0 else _down(low),
        _up(high) if high > 0 else -_down(-high),
    )


def _root(value: Fraction, *, up: bool) -> Fraction:
    """A square root, rounded up or down."""
    top, bottom = value.numerator, value.denominator
    shift = 64 + max(0, bottom.bit_length() - top.bit_length())
    whole = isqrt(top * bottom << 2 * shift)
    return Fraction(whole + up, bottom << shift)


def _growth(steps: int, u: Fraction) -> Fraction:
    """A bound on ``(1 + u)**steps - 1``."""
    from loopty.verify.precision.higham import gamma_n

    if steps * u >= Fraction(1, 2):
        raise NoBound(f"{steps} roundings in a row leave no digit")
    return gamma_n(steps, u)


# }}}


def walk(
    term: Term,
    bounds: Mapping[str, tuple[Fraction, Fraction]],
    *,
    written_as: Mapping[str, Format | None],
    stored_as: Mapping[str, Format] | None = None,
    stored: Mapping[str, Stored] | None = None,
    sizes: Sequence[str] = (),
    target: str = "c",
) -> Walked:
    """Bound the rounding of every output of ``term`` for inputs in ``bounds``.

    ``written_as`` has the formats of the kernel as it was written. An input is
    charged for its storage where the term, or ``stored_as``, keeps it in fewer
    digits. ``stored`` has the numbers in storage of another kind, by the name of the
    array that holds them, each with the name of its scale or ``None``. ``sizes`` are
    conditions of the sizes, as isl text.
    """
    return _Walk(
        term, bounds, written_as, stored_as or {}, stored or {}, sizes, target
    ).run()


class _Walk:
    def __init__(
        self,
        term: Term,
        bounds: Mapping[str, tuple[Fraction, Fraction]],
        written_as: Mapping[str, Format | None],
        stored_as: Mapping[str, Format],
        stored: Mapping[str, Stored],
        sizes: Sequence[str],
        target: str,
    ) -> None:
        self.term = term
        self.bounds = bounds
        self.written_as = written_as
        self.stored_as = stored_as
        self.stored = stored
        self.sizes = tuple(sizes)
        self.target = target
        self.params = dict(term.params)
        self.types = {**self.params, **term.array_types}
        self.tables = dict(term.tables)
        self.writers: dict[str, list[Any]] = {}
        for stmt in term.stmts:
            self.writers.setdefault(stmt.assignee.array, []).append(stmt)
        self.values: dict[str, Moved | None] = {}
        self.open: set[str] = set()
        #: The array being computed, which a message names a choice by.
        self.writing = ""
        self.choices: dict[Any, Choice] = {}
        formats = [self.format(name) for name in self.types]
        floats = [found for found in formats if found is not None]
        #: What a step between literals is charged at.
        self.coarsest = max(floats, key=lambda each: each.u) if floats else None

    # {{{ the formats

    def dtype(self, name: str) -> np.dtype:
        from loopty.ir.contract import native_storage

        typ = self.types.get(name)
        found = native_storage(typ.dtype if isinstance(typ, ArrType) else typ)
        if found is None or found.kind not in "fiub":
            raise NoBound(f"{name} holds {found or 'no number'}, which is not covered")
        return found

    def format(self, name: str) -> Format | None:
        """The format of an array or a scalar, or ``None`` for integers."""
        if name in self.tables:
            dtype = np.asarray(self.tables[name]).dtype
        elif name in self.stored:
            return self.stored[name][0].format
        else:
            dtype = self.dtype(name)
        return format_of(dtype) if dtype.kind == "f" else None

    def typed(self, value: Moved, at: Format | None) -> Moved:
        """``value`` as an operand of a step in ``at``, where a literal is rounded."""
        if value.format is not None or at is None:
            return value
        if value.low == value.high and not value.off and at.holds(value.low):
            return replace(value, format=at)
        return self.rounded(value, at)

    def rounded(self, value: Moved, at: Format, roundings: int = 1) -> Moved:
        """``value`` after ``roundings`` of a result no larger than itself."""
        reach = value.most + value.off
        grown = at.step if roundings == 1 else _growth(roundings, at.step)
        # the last term covers numbers below the normal ones, and flushing them
        off = _up(value.off + grown * reach + roundings * at.smallest)
        if value.most + off > at.largest:
            raise NoBound(
                f"a number as large as {_short(value.most)} may overflow {at.name}"
            )
        low, high = _outwards(value.low, value.high)
        return Moved(low, high, off, _up(value.size), at, value.signless)

    # }}}

    def run(self) -> Walked:
        for name in self.writers:
            self.array(name)
        outputs = {
            name: value for name in self.params
            if name in self.writers and (value := self.values[name]) is not None
        }
        return Walked(outputs, tuple(self.choices.values()))

    # {{{ arrays

    def array(self, name: str) -> Moved | None:
        """Every cell of an array the term writes, or ``None`` for whole numbers."""
        if name in self.values:
            return self.values[name]
        if name in self.open:
            raise NoBound(
                f"{name} is computed from its own earlier values, and the rounding of "
                "a recurrence is not bounded here"
            )
        self.open.add(name)
        outer, self.writing = self.writing, name
        for stmt in self.writers[name]:
            self.numbers(stmt.assignee.indices)
            for condition in (stmt.guard, *(asked for asked, _on in stmt.path)):
                if condition is not None:
                    self.condition(condition)
        at = self.format(name)
        if at is None:
            for stmt in self.writers[name]:
                self.numbers(stmt.expr)
            self.values[name] = None
        else:
            self.values[name] = self.cells(name, at)
        self.open.discard(name)
        self.writing = outer
        return self.values[name]

    def cells(self, name: str, at: Format) -> Moved:
        found: list[Moved] = []
        added: list[tuple[int, list[Any]]] = []
        for stmt in self.writers[name]:
            terms = self.added_terms(stmt)
            if terms is None:
                found.append(self.kept(self.value(stmt.expr), at))
                continue
            inside = {
                index.name for index in stmt.assignee.indices
                if isinstance(index, VAR_TYPES)
            }
            loops = [loop for loop in stmt.inames if loop not in inside]
            count = self.count(stmt.domain, loops, f"the updates of {name}")
            added.append((count, terms))
        if added and not found:
            if name in self.params:
                found.append(self.input(name))
            else:
                found.append(Moved(ZERO, ZERO, ZERO, ZERO, at, True))
        value = _either(found)
        if added:
            parts, steps = [value], 0
            for count, terms in added:
                steps += count * len(terms)
                parts += [
                    _times(self.typed(self.value(each), at), count) for each in terms
                ]
            value = self.summed(parts, steps, self.shared(parts).narrower(at))
        value = self.kept(value, at)
        narrow = self.stored_as.get(name)
        return value if narrow is None else self.kept(value, narrow)

    def added_terms(self, stmt: Any) -> list[Any] | None:
        """What ``stmt`` adds to its cell, or ``None`` where it does not add to it."""
        cell = structural_value_key(
            (stmt.assignee.array, tuple(stmt.assignee.indices))
        )

        def is_cell(node: Any) -> bool:
            return isinstance(node, SUBSCRIPT_TYPES) and cell == structural_value_key(
                (getattr(node.aggregate, "name", None), _indices(node))
            )

        if not isinstance(stmt.expr, ADD_TYPES):
            return None
        terms, waiting = [], [stmt.expr]
        while waiting:
            node = waiting.pop()
            if isinstance(node, ADD_TYPES):
                waiting += node.children
            else:
                terms.append(node)
        kept = [node for node in terms if not is_cell(node)]
        return kept if len(kept) == len(terms) - 1 else None

    def kept(self, value: Moved, at: Format) -> Moved:
        """``value`` stored in ``at``."""
        if value.format is None:
            return self.typed(value, at)
        if value.format.finest >= at.u and value.most + value.off <= at.largest:
            return replace(value, format=at)
        return self.rounded(value, at)

    def input(self, name: str) -> Moved:
        """A number that the caller passes."""
        at = self.format(name)
        if name in self.stored:
            value, scale = self.stored[name]
            if scale is not None:
                raise NoBound(f"{name} is read without its scale {scale}")
            return value
        if name in self.tables:
            numbers = np.asarray(self.tables[name])
            if not np.isfinite(numbers).all():
                raise NoBound(f"the table {name} holds an infinity or NaN")
            low, high = (Fraction(each.item()) for each in (
                numbers.min(initial=0), numbers.max(initial=0)
            ))
        elif name in self.bounds:
            low, high = self.bounds[name]
        else:
            raise NoBound(
                f"nothing says how large {name} can be. Say it once, in "
                f"@kernel(bounds={{{name!r}: (low, high)}})"
            )
        most = max(abs(low), abs(high))
        value = Moved(low, high, ZERO, most, at, low >= 0)
        if at is None:
            return value
        if most > at.largest:
            raise NoBound(f"{name} can be larger than {at.name} holds")
        source = self.written_as.get(name)
        holder = at.narrower(self.stored_as.get(name))
        if source is not None and holder.u > source.u:
            value = replace(self.rounded(value, holder), format=at)
        return value

    # }}}

    # {{{ values

    def value(self, node: Any) -> Moved:
        """The bound of one expression."""
        if isinstance(node, bool | np.bool_):
            raise NoBound("a truth value is used as a number")
        if isinstance(node, int | float | np.integer | np.floating):
            if not np.isfinite(node):
                raise NoBound(f"it computes with {node}")
            exact = Fraction(node.item() if isinstance(node, np.generic) else node)
            at = (
                format_of(node.dtype) if isinstance(node, np.floating)
                and node.dtype != np.float64 else None
            )
            return Moved(exact, exact, ZERO, abs(exact), at, exact >= 0)
        if isinstance(node, SUBSCRIPT_TYPES):
            return self.cell(node)
        if isinstance(node, VAR_TYPES):
            if node.name not in self.params:
                raise NoBound(
                    f"{node.name} is a loop variable or a size, used as a number"
                )
            return self.input(node.name)
        if isinstance(node, ADD_TYPES):
            return self.sum(node.children)
        if isinstance(node, PRODUCT_TYPES):
            return self.product(node.children)
        if isinstance(node, QUOTIENT_TYPES):
            return self.quotient(node)
        if isinstance(node, POWER_TYPES):
            return self.power(node.base, node.exponent, node)
        if isinstance(node, IF_TYPES):
            self.condition(node.condition)
            return _either([self.value(node.then), self.value(node.else_)])
        if isinstance(node, Reduction):
            return self.reduction(node)
        if isinstance(node, Abs):
            return _size(self.value(node.operand))
        if isinstance(node, Extremum):
            return _extreme(
                node.function, [self.value(each) for each in node.arguments]
            )
        if isinstance(node, Cast):
            return self.cast(node.operand, np.dtype(node.dtype))
        if isinstance(node, CALL_TYPES):
            return self.call(node)
        raise NoBound(f"no rounding bound is known for {_said(node)}")

    def cell(self, node: Any) -> Moved:
        name = getattr(node.aggregate, "name", None)
        if name is None:
            raise NoBound(f"no rounding bound is known for {_said(node)}")
        self.numbers(_indices(node))
        if name not in self.writers:
            return self.input(name)
        value = self.array(name)
        if value is None:
            raise NoBound(f"{name} holds whole numbers that the kernel computes")
        # A cell may be read where nothing was written yet.
        if name in self.params:
            return _either([value, self.input(name)])
        if name not in self.term.scratch:
            return _either([value, Moved(ZERO, ZERO, ZERO, ZERO, value.format, True)])
        return value

    def sum(self, children: Sequence[Any]) -> Moved:
        parts = [self.value(each) for each in children]
        # adding an exact zero does not round
        parts = [each for each in parts if each.most or each.off] or parts[:1]
        if len(parts) == 1:
            return parts[0]
        at = self.shared(parts)
        return self.summed([self.typed(each, at) for each in parts], len(parts) - 1, at)

    def shared(self, parts: Sequence[Moved]) -> Format:
        """The format a step on ``parts`` is charged at."""
        found = None
        for each in parts:
            if each.format is not None:
                found = each.format.narrower(found)
        found = found or self.coarsest
        if found is None:
            raise NoBound("it computes a number that no array or scalar gives a type")
        return found

    def summed(self, parts: Sequence[Moved], steps: int, at: Format) -> Moved:
        """A sum of ``parts``, in any order, that takes ``steps`` additions."""
        reach = sum(each.most + each.off for each in parts)
        off = sum(each.off for each in parts)
        if steps:
            off += _growth(steps, at.step) * reach + steps * at.smallest
        if reach + off > at.largest:
            raise NoBound(f"a sum as large as {_short(reach)} may overflow {at.name}")
        low, high = _outwards(
            sum(each.low for each in parts), sum(each.high for each in parts)
        )
        return Moved(
            low, high, _up(Fraction(off)), _up(Fraction(sum(p.size for p in parts))),
            at, all(each.signless for each in parts),
        )

    def product(self, children: Sequence[Any]) -> Moved:
        scaled, children = self.scaled(children)
        negative = False
        factors = []
        for each in children:
            if isinstance(each, int | float) and each in (-1, 1):
                negative ^= each < 0
            else:
                factors.append(each)
        found = [*scaled, *map(self.value, factors)]
        if not found:
            return self.value(-1 if negative else 1)
        # a factor is the same number as another one where it is written the same
        keys = [*(object() for _ in scaled), *map(structural_value_key, factors)]
        value, seen = found[0], keys[:1]
        for other, key in zip(found[1:], keys[1:], strict=True):
            at = self.shared([value, other])
            value = self.rounded(
                _multiplied(
                    self.typed(value, at), self.typed(other, at), same=seen == [key]
                ),
                at,
            )
            seen.append(key)
        if not negative:
            return value
        return replace(value, low=-value.high, high=-value.low, signless=False)

    def scaled(self, children: Sequence[Any]) -> tuple[list[Moved], list[Any]]:
        """The pairs ``kept[i, j] * scale[i]`` among factors, and the other factors."""
        found, left = [], list(children)
        for each in children:
            value, scale = self.stored.get(_array(each), (None, None))
            if value is None or scale is None:
                continue
            by = next((other for other in left if _array(other) == scale), None)
            if by is None:
                raise NoBound(f"{_said(each)} is read without its scale {scale}")
            for used in (each, by):
                left.pop(next(k for k, other in enumerate(left) if other is used))
            assert value.format is not None
            found.append(self.rounded(value, value.format))
        return found, left

    def quotient(self, node: Any) -> Moved:
        above, below = self.value(node.numerator), self.value(node.denominator)
        if above.format is None and below.format is None:
            raise NoBound(f"{_said(node)} divides whole numbers")
        at = self.shared([above, below])
        above, below = self.typed(above, at), self.typed(below, at)
        if below.low <= 0 <= below.high:
            raise NoBound(
                f"{_said(node.denominator)} divides and may be 0 within the bounds"
            )
        least = min(abs(below.low), abs(below.high))
        if least <= below.off:
            raise NoBound(f"{_said(node.denominator)} divides and may round to 0")
        ends = [
            one / other for one in (above.low, above.high)
            for other in (below.low, below.high)
        ]
        most = max(map(abs, ends))
        exact = Moved(
            min(ends), max(ends), (above.off + most * below.off) / (least - below.off),
            above.size / least, at,
            above.signless and below.low > 0,
        )
        return self.rounded(exact, at, self.roundings(at))

    def roundings(self, at: Format) -> int:
        """How many roundings a quotient or a square root counts for."""
        if self.target.startswith("opencl") and at.u >= Fraction(1, 2**24):
            return 2 * _OPENCL_ULPS
        return 1

    def power(self, base: Any, exponent: Any, node: Any) -> Moved:
        if not isinstance(exponent, int | np.integer) or not 0 <= exponent <= 64:
            raise NoBound(
                f"no rounding bound is known for {_said(node)}: the power is not a "
                "whole number from 0 to 64"
            )
        count = int(exponent)
        value = self.value(base)
        if count == 0:
            return self.value(1)
        if count == 1:
            return value
        at = self.shared([value])
        value = self.typed(value, at)
        out = value
        for _ in range(count - 1):
            out = _multiplied(out, value, same=False)
        if count % 2 == 0:
            least = ZERO if value.low <= 0 <= value.high else min(
                abs(value.low), abs(value.high)
            )
            out = replace(out, low=least**count, signless=True)
        # written as a product up to 2, and as a library call above it
        steps = 1 if count == 2 else max(2 * _POWER_ULPS, 2 * count)
        return self.rounded(out, at, steps)

    def root(self, operand: Any) -> Moved:
        value = self.value(operand)
        at = self.shared([value])
        value = self.typed(value, at)
        if value.low < 0 or not (value.signless or value.low >= value.off):
            raise NoBound(
                f"the argument of sqrt, {_said(operand)}, may be below 0. Where it "
                "is 0 or more in exact arithmetic, take the root of fmax(..., 0.0)"
            )
        off = ZERO
        if value.off:
            off = _root(value.off, up=True)
            if value.low:
                off = min(off, value.off / _root(value.low, up=False))
        exact = Moved(
            _root(value.low, up=False) if value.low else ZERO,
            _root(value.high, up=True) if value.high else ZERO,
            off, _root(value.size, up=True) if value.size else ZERO, at, True,
        )
        return self.rounded(exact, at, self.roundings(at))

    def cast(self, operand: Any, dtype: np.dtype) -> Moved:
        if dtype.kind != "f":
            raise NoBound(f"{_said(operand)} is cut to {dtype}")
        return self.kept(self.value(operand), format_of(dtype))

    def call(self, node: Any) -> Moved:
        from loopty.ir.contract import CONVERSIONS

        name = getattr(node.function, "name", "")
        given = node.parameters
        if name == "from_bf16" and _array(given[0]) in self.stored:
            return self.value(given[0])
        if name == "cast":
            return self.cast(given[0], np.dtype(given[1].dtype))
        if name in CONVERSIONS:
            return self.cast(given[0], CONVERSIONS[name])
        if name == "sqrt":
            return self.root(given[0])
        if name in ("fabs", "abs"):
            return _size(self.value(given[0]))
        if name in ("fmin", "fmax"):
            return _extreme(name[1:], [self.value(each) for each in given])
        if name in ("pow", "ipow"):
            return self.power(given[0], given[1], node)
        raise NoBound(f"no rounding bound is known for {name}()")

    def reduction(self, node: Reduction) -> Moved:
        if node.op in ("argmin", "argmax"):
            raise NoBound(f"{_said(node)} is used as a number")
        self.clause(node)
        value = self.value(node.body)
        if node.op in ("max", "min"):
            return value
        at = self.shared([value])
        if node.dtype is not None:
            from loopty.ir.contract import compiled_storage

            at = format_of(compiled_storage(node.dtype))
        value = self.kept(self.typed(value, at), at)
        loops = tuple(node.inames)
        count = self.count(
            node.domain, loops, f"the sum over {', '.join(loops)}"
        )
        return self.summed([_times(value, count)], count, at)

    # }}}

    # {{{ choices

    def clause(self, node: Reduction) -> None:
        if node.clause is not None:
            self.condition(node.clause)

    def condition(self, node: Any) -> None:
        """Note the comparisons of a condition that rounding can turn."""
        if isinstance(node, bool | np.bool_):
            return
        if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
            for each in node.children:
                self.condition(each)
        elif isinstance(node, LOGICAL_NOT_TYPES):
            self.condition(node.child)
        elif isinstance(node, COMPARISON_TYPES):
            if self.whole(node.left) and self.whole(node.right):
                self.numbers((node.left, node.right))
                return
            left, right = self.value(node.left), self.value(node.right)
            at = self.shared([left, right])
            off = self.typed(left, at).off + self.typed(right, at).off
            self.choose(node, _said(node), off)
        else:
            raise NoBound(f"no rounding bound is known for the condition {_said(node)}")

    def choose(self, node: Any, text: str, off: Fraction) -> None:
        if off:
            key = (self.writing, structural_value_key(node))
            self.choices.setdefault(key, Choice(f"{text} in {self.writing}", off))

    def whole(self, node: Any) -> bool:
        """Whether an expression is computed in integers alone."""
        if isinstance(node, int | np.integer):
            return True
        if isinstance(node, VAR_TYPES):
            return node.name not in self.params or self.format(node.name) is None
        if isinstance(node, SUBSCRIPT_TYPES):
            name = getattr(node.aggregate, "name", "")
            return name in self.types and self.format(name) is None
        if isinstance(node, Reduction):
            return node.op in ("argmin", "argmax") or self.whole(node.body)
        if isinstance(node, QUOTIENT_TYPES | CALL_TYPES | IF_TYPES | Cast):
            return False
        return isinstance(node, EXPR_NODE_TYPES) and all(
            self.whole(each) for each in init_args(node)
            if not isinstance(each, str)
        )

    def numbers(self, node: Any) -> None:
        """Note the choices in an expression of integers, which does not round."""
        if isinstance(node, tuple | list):
            for each in node:
                self.numbers(each)
        elif isinstance(node, Reduction):
            self.clause(node)
            if node.op not in ("argmin", "argmax") or self.whole(node.body):
                self.numbers(node.body)
                return
            value = self.value(node.body)
            value = self.typed(value, self.shared([value]))
            # each of two terms may be off, in opposite directions
            text = f"the {node.op} over {', '.join(node.inames)}"
            self.choose(node, text, 2 * value.off)
        elif isinstance(node, IF_TYPES):
            self.condition(node.condition)
            self.numbers((node.then, node.else_))
        elif isinstance(node, COMPARISON_TYPES):
            self.condition(node)
        elif isinstance(node, SUBSCRIPT_TYPES):
            name = getattr(node.aggregate, "name", "")
            if not self.whole(node):
                raise NoBound(f"{_said(node)} is a real number, used as an index")
            self.numbers(_indices(node))
            if name in self.writers:
                self.array(name)
        elif isinstance(node, float | np.floating):
            if node != int(node):
                raise NoBound(f"{node} is stored as a whole number")
        elif isinstance(node, VAR_TYPES | int | np.integer | str) or node is None:
            if isinstance(node, VAR_TYPES) and not self.whole(node):
                raise NoBound(f"{node.name} is a real number, used as a whole one")
        elif isinstance(node, QUOTIENT_TYPES | CALL_TYPES | Cast):
            raise NoBound(f"{_said(node)} is cut to a whole number")
        else:
            self.numbers(tuple(init_args(node)))

    # }}}

    def count(self, domain: Any, loops: Sequence[str], what: str) -> int:
        """The most points ``domain`` has over ``loops``, at any size allowed."""
        import islpy as isl

        from loopty.verify.isl_bridge import as_isl_set

        found = as_isl_set(domain)
        names = list(found.get_var_names(isl.dim_type.set))
        for condition in self.sizes:
            params = [
                name for name in self.term.sizes if name in findall(r"\w+", condition)
            ]
            context = isl.Set(f"[{', '.join(params)}] -> {{ : {condition} }}")
            context = context.align_params(found.get_space())
            found = found.align_params(context.get_space()).intersect_params(
                context.params()
            )
        total = 1
        for loop in loops:
            at = names.index(loop)
            line = found.project_out(isl.dim_type.set, at + 1, len(names) - at - 1)
            line = line.project_out(isl.dim_type.set, 0, at)
            if line.is_empty():
                return 0
            span = line.dim_max(0).sub(line.dim_min(0)).max_val()
            if not span.is_int():
                size = next(iter(self.term.sizes), "n")
                raise NoBound(
                    f"{what} has no largest length. Say how long it can be, with "
                    f"require({size} <= 1000) in the body or assume() on the schedule"
                )
            total *= int(span.to_python()) + 1
        return total


# {{{ steps without a rounding


def _times(value: Moved, count: int) -> Moved:
    """``count`` terms like ``value``, or fewer, added exactly."""
    return replace(
        value, low=min(ZERO, count * value.low), high=max(ZERO, count * value.high),
        off=count * value.off, size=count * value.size,
    )


def _either(values: Sequence[Moved]) -> Moved:
    """One of ``values``, whichever."""
    found: Format | None = None
    for each in values:
        if each.format is not None:
            found = each.format.narrower(found)
    return Moved(
        min(each.low for each in values), max(each.high for each in values),
        max(each.off for each in values), max(each.size for each in values),
        found, all(each.signless for each in values),
    )


def _size(value: Moved) -> Moved:
    least = ZERO if value.low <= 0 <= value.high else min(
        abs(value.low), abs(value.high)
    )
    return replace(value, low=least, high=value.most, signless=True)


def _extreme(function: str, values: Sequence[Moved]) -> Moved:
    pick: Callable[..., Fraction] = min if function == "min" else max
    signless = all if function == "min" else any
    return replace(
        _either(values), low=pick(each.low for each in values),
        high=pick(each.high for each in values),
        signless=signless(each.signless for each in values),
    )


def _multiplied(one: Moved, other: Moved, *, same: bool) -> Moved:
    ends = [a * b for a in (one.low, one.high) for b in (other.low, other.high)]
    low, high = min(ends), max(ends)
    if same:
        low = ZERO if one.low <= 0 <= one.high else min(one.low**2, one.high**2)
    return Moved(
        low, high,
        one.most * other.off + other.most * one.off + one.off * other.off,
        one.size * other.size, one.format,
        same or (one.signless and other.signless),
    )


# }}}


def _indices(node: Any) -> tuple[Any, ...]:
    return node.index if isinstance(node.index, tuple) else (node.index,)


def _array(node: Any) -> str | None:
    """The array or scalar a factor reads, under the conversions around the read."""
    while True:
        if isinstance(node, Cast):
            node = node.operand
        elif isinstance(node, CALL_TYPES) and node.parameters:
            node = node.parameters[0]
        else:
            return getattr(getattr(node, "aggregate", node), "name", None)


def _said(node: Any) -> str:
    """An expression in a message, cut where it is long."""
    text = render(node) if isinstance(node, EXPR_NODE_TYPES) else str(node)
    return text if len(text) <= 80 else f"{text[:77]}..."


def _short(value: Fraction) -> str:
    try:
        return f"{float(value):.3g}"
    except OverflowError:
        return "a number beyond float64"
