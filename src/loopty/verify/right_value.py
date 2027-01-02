"""The right value of a small kernel, proved by Lean, to judge compiled results by.

::

    right = Schedule(dot).prove_value(x=x, w=w)
    print(right)
    print(right.judge({"y": y}, by="clang 21.1.8 at -O3 -ffast-math"))

    Proved: dot(x, w) = 272, exactly, in any order of the sum.
    clang 21.1.8 at -O3 -ffast-math returned 326. That is wrong: it has to be 272.

:func:`right_value` runs the kernel on fractions, so nothing rounds. For a kernel
made of ``+``, ``-`` and ``*`` it also finds out whether rounding can change the
result at all. It cannot when all terms are whole multiples of one power of two,
and the sum of their sizes is a number of such steps that the format holds. Then
every order of the sums, every fused multiply-add and every direction of rounding
give the same result, and a program that returns another one is wrong, also under
``-ffast-math``. :func:`must_be_exact` answers this question alone, without Lean.

Where steps may round, :func:`right_value` gives an interval instead, for ``+``, ``-``,
``*``, ``/`` and square roots of one floating-point type. Every result of a correct
program lies in it, if each step rounds to the nearest number and the compiler does no
more than change the order of sums and products, move signs, and fuse.

Lean proves these statements, where it is installed and the kernel runs at most
:data:`LEAN_OPERATIONS` operations. Otherwise the same numbers are computed here,
and the result says *computed* and not *proved*. ``docs/right-values.md`` has the
theorems, and what stays trusted.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Context, Decimal
from fractions import Fraction
from math import ceil, floor, log10
from typing import Any

import numpy as np

from loopty.ir.contract import compiled_storage, resolve_sizes
from loopty.ir.lean_program import LeanProgram, NotExpressible, _quoted, export
from loopty.ir.term import ArrType, Term
from loopty.verify import lean_files
from loopty.verify.exact_run import (
    Around,
    Cell,
    Ran,
    Rounding,
    Tally,
    TooManySteps,
    Undefined,
    _said,
    run,
)

__all__ = [
    "LEAN_OPERATIONS",
    "Exactness",
    "Judgement",
    "LeanDisagrees",
    "NoRightValue",
    "RightValue",
    "Verdicts",
    "judge_runs",
    "must_be_exact",
    "right_value",
]

#: The most arithmetic operations given to Lean. It takes about 20 s and 3 GB for them.
LEAN_OPERATIONS = 2000


class NoRightValue(ValueError):
    """The right value cannot be worked out, with the reason."""


class LeanDisagrees(RuntimeError):
    """Lean refused a value that was computed here, so one of the two is at fault."""


# {{{ number formats


@dataclass(frozen=True)
class _Format:
    """``Format`` of ``verified/Rounding.lean``: whole numbers below ``2**digits``
    times ``2**e``, with ``e`` from ``low`` to ``high``."""

    digits: int
    low: int
    high: int

    def both(self, other: _Format) -> _Format:
        return _Format(
            min(self.digits, other.digits), max(self.low, other.low),
            min(self.high, other.high),
        )

    def lean(self) -> str:
        for name, known in _FORMATS.items():
            if known == self:
                return name
        return f"⟨{self.digits}, {self.low}, {self.high}⟩"


_FORMATS = {
    "float16": _Format(11, -14, 5),
    "bfloat16": _Format(8, -126, 120),
    "float32": _Format(24, -126, 104),
    "float64": _Format(53, -1022, 971),
    "int32": _Format(31, 0, 0),
    "int64": _Format(63, 0, 0),
}
#: Those that ``Rounding.lean`` has no name for.
_OTHERS = {"int8": _Format(7, 0, 0), "int16": _Format(15, 0, 0)}


def _format(names: Sequence[str]) -> _Format:
    """The numbers that every one of these types holds."""
    found = None
    for name in names:
        one = _FORMATS.get(name) or _OTHERS.get(name)
        if one is None:
            raise NoRightValue(f"it computes with {name}, which is not covered")
        found = one if found is None else found.both(one)
    assert found is not None
    return found


# }}}


# {{{ inputs


@dataclass(frozen=True)
class _Input:
    """``Input`` of ``verified/Value.lean``."""

    name: str
    shape: tuple[int, ...]
    step: int
    entries: tuple[int, ...]
    #: What keeps the kernel from reading it: an infinity or NaN.
    not_a_number: str = ""

    def lean(self) -> str:
        shape = ", ".join(map(str, self.shape))
        entries = ", ".join(map(str, self.entries))
        return f"⟨{_quoted(self.name)}, [{shape}], {self.step}, numbers![{entries}]⟩"


def _dyadic(value: Any) -> tuple[int, int] | None:
    """``(n, e)`` with ``value == n * 2**e`` and ``e <= 0``, or ``None``."""
    if isinstance(value, int | np.integer):
        return int(value), 0
    number = float(value)
    if not np.isfinite(number):
        return None
    exact = Fraction(number)
    return exact.numerator, 1 - exact.denominator.bit_length()


def _input(name: str, value: Any) -> _Input:
    array = np.asarray(value.numpy() if hasattr(value, "numpy") else value)
    if array.dtype.name not in _FORMATS | _OTHERS:
        raise NoRightValue(f"{name} holds {array.dtype}, which is not covered")
    numbers, bad = [], ""
    for index, entry in np.ndenumerate(array):
        number = _dyadic(entry)
        if number is None:
            bad = bad or (
                f"{_said((name, index))} is {entry}, and infinities and NaN are "
                "outside the model"
            )
            number = 0, 0
        numbers.append(number)
    step = min((e for _, e in numbers), default=0)
    entries = tuple(n << (e - step) for n, e in numbers)
    return _Input(name, array.shape, step, entries, bad)


_LITERAL = re.compile(r'\(\.lit ("(?:[^"\\]|\\.)*")\)')


def _literal(text: str) -> tuple[tuple[int, int] | None, str | None]:
    """A literal of a program as ``(n, e)``, and the numpy type it is written in."""
    typed = re.fullmatch(r"np\.(\w+)\((.*)\)", text)
    try:
        if typed:
            kind = np.dtype(typed[1]).type
            return _dyadic(kind(typed[2])), typed[1]
        return _dyadic(int(text) if re.fullmatch(r"-?\d+", text) else float(text)), None
    except (TypeError, ValueError, OverflowError):
        return None, None


# }}}


# {{{ a question


@dataclass(frozen=True)
class _Question:
    """A kernel at one size on given inputs, run on fractions."""

    name: str
    arguments: tuple[str, ...]
    program: LeanProgram
    sizes: dict[str, int]
    inputs: tuple[_Input, ...]
    literals: dict[str, tuple[int, int]]
    types: tuple[str, ...]
    format: _Format
    ran: Ran
    values: dict[Cell, Fraction]
    why_rounded: str
    ends: dict[Cell, tuple[Fraction, Fraction]]
    why_open: str

    @property
    def exact(self) -> bool:
        return not self.why_rounded

    def definitions(self, name: str) -> str:
        """The program, its sizes, inputs and literals, as Lean text."""
        sizes = ", ".join(str(self.sizes[size]) for size in self.program.sizes)
        inputs = ",\n  ".join(each.lean() for each in self.inputs)
        out = [
            self.program.definition(name),
            f"def {name}_sizes : Env := [{sizes}]\n",
            f"def {name}_inputs : List Input := [\n  {inputs}]\n",
        ]
        if self.literals:
            literals = ", ".join(
                f"({_quoted(text)}, {n}, {e})" for text, (n, e) in self.literals.items()
            )
            out.append(f"def {name}_literals : Literals := [{literals}]\n")
        return "\n".join(out)

    def theorem(self, name: str) -> str:
        """The strongest statements that hold: in any order, or without rounding, and
        then with the interval that rounding leaves."""
        literals = f"{name}_literals" if self.literals else "[]"
        out = []
        if self.values:
            out.append(self._value(name, literals))
        if self.ends and not self.exact:
            ends = ",\n      ".join(
                f"{_lean_cell(cell)} = {_lean_number(low)} .. {_lean_number(high)}"
                for cell, (low, high) in self.ends.items()
            )
            out.append(
                f"theorem {name}_within :\n"
                f"    {name}.GivesWithin {self.format.digits} {name}_sizes {literals} "
                f"{name}_inputs bounds![\n      {ends}] :=\n"
                "  givesWithin_sound (by decide +kernel)\n"
            )
        return "\n".join(out)

    def _value(self, name: str, literals: str) -> str:
        values = ",\n      ".join(
            f"{_lean_cell(cell)} = {_lean_number(value)}"
            for cell, value in self.values.items()
        )
        at = f"{name}_sizes {literals} {name}_inputs values![\n      {values}]"
        if self.exact:
            claim = f"{name}.GivesInAnyOrder {self.format.lean()} {at}"
            proof = "givesInAnyOrder_sound (by decide +kernel)"
        else:
            claim, proof = f"{name}.Gives {at}", "gives_sound (by decide +kernel)"
        return f"theorem {name}_value :\n    {claim} :=\n  {proof}\n"

    def lean(self) -> str:
        """A Lean file with the program, its inputs and the theorem."""
        return "\n".join([
            "import Written\n\nopen Loopty\n\nset_option maxRecDepth 1000000\n",
            "/-! An entry `n` of an array with the step `e` "
            "is the number `n * 2 ^ e`. -/\n",
            self.definitions("program"),
            self.theorem("program"),
            "#print axioms program_value\n" if self.values else "",
            "#print axioms program_within\n" if self.ends and not self.exact else "",
        ])


def _lean_cell(cell: Cell) -> str:
    return f"{_quoted(cell[0])}[{', '.join(map(str, cell[1]))}]"


def _lean_number(value: Fraction) -> str:
    return str(value).replace("/", " / ")


def _term(kernel: Any) -> Term:
    term = kernel if isinstance(kernel, Term) else getattr(kernel, "term", None)
    if not isinstance(term, Term):
        raise TypeError(f"expected a kernel or a schedule, got {kernel!r}")
    return term


def _asked(
    kernel: Any, inputs: Mapping[str, Any], intervals: bool = True
) -> _Question:
    """Run the kernel on fractions, or say why that cannot be done."""
    term = _term(kernel)
    types = dict(term.params)
    unknown = [name for name in inputs if name not in types and name not in term.sizes]
    if unknown:
        raise TypeError(
            f"{term.name} has no parameter {unknown[0]}. It has: {', '.join(types)}"
        )
    try:
        program = export(term)
    except NotExpressible as exc:
        raise NoRightValue(str(exc)) from exc

    given, sizes = {}, resolve_sizes(types, inputs)
    for name, value in inputs.items():
        if name in term.sizes:
            sizes[name] = int(value)
        elif isinstance(types[name], ArrType) and types[name].domain is not None:
            raise NoRightValue(f"{name} is laid out over a domain of its own")
        else:
            given[name] = _input(name, value)
    for name in program.sizes:
        if name not in sizes:
            raise NoRightValue(
                f"no argument gives the size {name}. Pass {name}=, or an array "
                f"that has it"
            )

    literals, names = {}, []
    for quoted in dict.fromkeys(_LITERAL.findall(program.text)):
        text = json.loads(quoted)
        literals[text], typed = _literal(text)
        names += [typed] if typed else []
    whole = []
    for name, typ in (*types.items(), *term.temporaries):
        dtype = compiled_storage(typ.dtype if isinstance(typ, ArrType) else typ)
        if dtype is not None and (isinstance(typ, ArrType) or name in given):
            names.append(dtype.name)
            whole += [name] if dtype.kind in "iu" else []
    names += [np.asarray(_buffer(inputs[name])).dtype.name for name in given]
    names = [name for name in dict.fromkeys(names)]
    number = _format(names)

    memory = {
        (each.name, index): (entry, each.step)
        for each in given.values()
        for index, entry in zip(np.ndindex(each.shape), each.entries, strict=True)
    }
    try:
        ran = run(program, sizes, memory, literals)
    except TooManySteps as exc:
        raise NoRightValue(f"it runs {exc}, which is too many for fractions") from exc
    for name in ran.read:
        if name in given and given[name].not_a_number:
            raise NoRightValue(given[name].not_a_number)

    values, tallies, missing = {}, [], ""
    for cell, value in ran.cells.items():
        if isinstance(value.exact, Undefined):
            reason = value.exact.reason
            missing = missing or f"{_said(cell)} has no right value here: {reason}"
        else:
            values[cell] = value.exact
        tallies.append((cell, value.tally))
    why = _why_rounded(number, _format_name(names), tallies)
    if why and whole:
        raise NoRightValue(
            f"it computes with integers in {', '.join(dict.fromkeys(whole))}, which "
            f"may overflow or be cut: {why}"
        )
    ends: dict[Cell, tuple[Fraction, Fraction]] = {}
    why_open = ""
    if why and intervals:
        rounding = _ROUNDED.get(names[0]) if len(names) == 1 else None
        if rounding is None:
            why_open = f"it computes with {_format_name(names)}"
        else:
            rounded = run(program, sizes, memory, literals, rounding=rounding)
            for cell, value in rounded.cells.items():
                if isinstance(value.around, Undefined):
                    why_open = f"for {_said(cell)}, {value.around.reason}"
                    ends = {}
                    break
                ends[cell] = _ends(value.around)
    if missing and not ends:
        known = not why_open or missing.endswith(why_open.partition(", ")[2])
        raise NoRightValue(missing + (f". Rounded, {why_open}" * (not known)))
    read = [name for name in types if name in ran.read]
    return _Question(
        name=term.name,
        arguments=tuple(read),
        program=program,
        sizes=sizes,
        inputs=tuple(given[name] for name in read if name in given),
        literals={text: value for text, value in literals.items() if value},
        types=tuple(names),
        format=number,
        ran=ran,
        values=values,
        why_rounded=why,
        ends=ends,
        why_open=why_open,
    )


#: The formats whose steps a compiled program rounds to the nearest number.
_ROUNDED = {
    name: Rounding(
        kind.digits, Fraction(2) ** kind.low, Fraction(2) ** (kind.digits + kind.high)
    )
    for name, kind in _FORMATS.items() if name in ("float32", "float64")
}


def _ends(around: Around) -> tuple[Fraction, Fraction]:
    """The ends of the interval, moved outwards to numbers with few digits."""
    low, high = around.center - around.radius, around.center + around.radius
    if low == high:
        return low, high
    width = high - low
    log = width.numerator.bit_length() - width.denominator.bit_length()
    step = Fraction(2) ** (log - 6)
    return floor(low / step) * step, ceil(high / step) * step


def _buffer(value: Any) -> Any:
    return value.numpy() if hasattr(value, "numpy") else value


def _format_name(names: Sequence[str]) -> str:
    return " and ".join(names)


def _why_rounded(
    number: _Format, name: str, tallies: Sequence[tuple[Cell, Tally | Undefined]]
) -> str:
    """Why a run may round, or nothing where none can."""
    for cell, tally in tallies:
        said = _said(cell)
        if isinstance(tally, Undefined):
            return f"{said} is not a sum of products, {tally.reason}"
        if tally.size >= 2**number.digits:
            return (
                f"the terms of {said} add up to {tally.size.bit_length()} binary "
                f"digits, and {name} holds {number.digits}"
            )
        if tally.low < number.low:
            return f"a step of {said} may be too small for {name}"
        if tally.high > number.high:
            return f"a step of {said} may be too large for {name}"
    return ""


# }}}


# {{{ answers


@dataclass(frozen=True)
class Exactness:
    """Whether every correct program returns the exact value on these inputs.

    It is true or false itself. ``reason`` says why it is false, and ``value`` has
    the exact numbers by cell where they are known.
    """

    exact: bool
    reason: str = ""
    value: Mapping[Cell, Fraction] = field(default_factory=dict, repr=False)

    def __bool__(self) -> bool:
        return self.exact


@dataclass(frozen=True)
class Judgement:
    """What the right value says about a result.

    ``verdict`` is ``"right"``, ``"wrong"``, ``"possible"`` or ``"unknown"``. A
    possible result lies in the interval that rounding explains, which does not make
    it right. ``wrong`` lists the cells that are wrong, each with what was returned.
    """

    verdict: str
    text: str
    wrong: tuple[tuple[Cell, Any], ...] = ()

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True, repr=False)
class RightValue:
    """The right value of a kernel on given inputs.

    Attributes:
        kernel: The name of the kernel.
        arguments: The arguments it reads.
        cells: The exact value of each cell it writes, by array and subscript. A cell
            made with a square root is not here.
        exact: Whether every order of the sums, with any rounding and fusing, has
            to return exactly these values.
        why_rounded: Why steps may round, where ``exact`` is false.
        low, high: The ends of an interval that holds every allowed result. They
            are ``cells`` where ``exact``, and ``None`` where no interval is known.
        why_open: Why no interval is known, where steps may round.
        how: ``"proved"`` by Lean, or ``"computed"`` in Python.
        why_computed: Why Lean did not prove it.
        types: The number types the kernel computes with.
        operations: How many arithmetic operations it runs.
        lean: The text that Lean checked, or would have checked.
        axioms, seconds, version: What Lean's proof rests on, its time, and which
            Lean it was.
    """

    kernel: str
    arguments: tuple[str, ...]
    cells: Mapping[Cell, Fraction]
    exact: bool
    why_rounded: str
    low: Mapping[Cell, Fraction] | None
    high: Mapping[Cell, Fraction] | None
    how: str
    why_computed: str
    types: tuple[str, ...]
    operations: int
    lean: str
    sums: str = ""
    why_open: str = ""
    axioms: tuple[str, ...] = ()
    seconds: float = 0.0
    version: str = ""

    @property
    def proved(self) -> bool:
        return self.how == "proved"

    @property
    def bounded(self) -> bool:
        """Whether steps may round, and an interval holds every allowed result."""
        return self.low is not None and not self.exact

    @property
    def assumed(self) -> str:
        """What the answer supposes of compilers and machines, if anything."""
        types = _format_name(self.types)
        if self.exact:
            return (
                f"a number that {types} holds is not changed by rounding, and the "
                "compiler regroups sums and products, fuses them, folds constants and "
                "moves signs, and does nothing else"
            )
        if self.bounded:
            return (
                f"each step returns the {types} number nearest to its exact result, "
                "nothing overflows or gets smaller than the normal numbers, and the "
                "compiler changes the order of sums and products, fuses them and moves "
                "signs, and does nothing else"
            )
        return ""

    @property
    def trusted(self) -> str:
        """What the answer rests on and nobody proved."""
        common = "the export of the kernel, and the bits of inputs and results"
        if not self.proved:
            return f"loopty's arithmetic with fractions, {common}"
        files = ["Program.lean", "Value.lean"]
        files += ["Rounding.lean"] * self.exact + ["Standard.lean"] * self.bounded
        return (
            f"Lean's kernel with the axioms {', '.join(self.axioms)}, the definitions "
            f"in {', '.join(files)}, {common}"
        )

    def _between(self, cell: Cell) -> str:
        assert self.low is not None and self.high is not None
        return " and ".join(_outwards(self.low[cell], self.high[cell]))

    @property
    def summary(self) -> str:
        """The answer in one sentence."""
        start = "Proved" if self.proved else "Computed, not proved"
        call = f"{self.kernel}({', '.join(self.arguments)})"
        order = f", in any order of {self.sums}" if self.sums else ""
        cells = list(self.low or self.cells)
        if not cells:
            return f"{start}: {call} writes nothing."

        def said(cell: Cell) -> str:
            if cell in self.cells:
                return f" = {_shown(self.cells[cell])}"
            return f" is between {self._between(cell)}"

        if len(cells) == 1:
            (cell,) = cells
            if self.exact:
                return f"{start}: {call}{said(cell)}, exactly{order}."
            if not self.bounded:
                return f"{start}: {call}{said(cell)}, in exact arithmetic."
            if cell not in self.cells:
                return f"{start}: {call}{said(cell)}, however it rounds{order}."
            return (
                f"{start}: {call}{said(cell)} in exact arithmetic, and between "
                f"{self._between(cell)} however it rounds{order}."
            )
        some = ", ".join(
            f"{_said(cell)}{said(cell).removeprefix(' is')}" for cell in cells[:4]
        )
        rest = f" and {len(cells) - 4} more" if len(cells) > 4 else ""
        if self.exact:
            return f"{start}: {call} gives {some}{rest}, exactly{order}."
        if not self.cells:
            return f"{start}: {call} gives {some}{rest}, however it rounds{order}."
        out = f"{start}: {call} gives {some}{rest}, in exact arithmetic."
        if self.bounded:
            assert self.low is not None and self.high is not None
            low, high = self.low, self.high
            widest = max(cells, key=lambda cell: high[cell] - low[cell])
            out += (
                f" However it rounds{order}, no interval is wider than that of "
                f"{_said(widest)}, between {self._between(widest)}."
            )
        return out

    def __str__(self) -> str:
        lines = [self.summary]
        if not self.exact and not self.bounded:
            known = self.why_rounded.endswith(self.why_open.partition(", ")[2] or "?")
            open_ = " for that" if known else f": {self.why_open}"
            lines.append(
                f"A compiled run may round: {self.why_rounded}. No interval is known"
                f"{open_}."
            )
        if self.proved:
            lines.append(
                f"  Checked by Lean {self.version} in {self.seconds:.1f} s, "
                f"{self.operations} operations."
            )
        else:
            lines.append(f"  Not checked by Lean: {self.why_computed}.")
        if self.assumed:
            lines.append(f"  Assumed: {self.assumed}.")
        lines.append(f"  Trusted: {self.trusted}.")
        return "\n".join(lines)

    __repr__ = __str__

    def judge(
        self, results: Mapping[str, Any], by: str = "The run", flags: Sequence[str] = ()
    ) -> Judgement:
        """Compare what a run left in its arrays with the right value.

        ``by`` names the compiler and its flags, for the message. Where steps may
        round, a result outside of the interval is wrong, and one inside is only
        possible. There is no verdict where no interval is known, or where a flag in
        ``flags`` or ``by`` lets the compiler do more than the interval allows, such
        as ``-ffast-math``.
        """
        ends = {cell: (value, value) for cell, value in self.cells.items()}
        if self.bounded:
            assert self.low is not None and self.high is not None
            ends = {cell: (self.low[cell], self.high[cell]) for cell in self.low}
        found = []
        for cell in ends:
            name, index = cell
            if name not in results:
                raise KeyError(f"no result was given for {name}")
            found.append((cell, np.asarray(_buffer(results[name]))[index]))
        alone = len(found) == 1

        def said(cell: Cell, number: Any) -> str:
            shown = _shown(number)
            return shown if alone else f"{_said(cell)} = {shown}"

        if not found:
            return Judgement("right", f"{by} returned nothing, as it has to.")
        loose = [flag for flag in (*flags, *by.split()) if flag in _LOOSE]
        if not self.exact and (not self.bounded or loose):
            why = (
                f"a correct run may round. {self.why_rounded}"
                if not self.bounded
                else f"{loose[0]} allows more than the interval covers"
            )
            return Judgement(
                "unknown", f"{by} returned {said(*found[0])}. No verdict: {why}."
            )
        wrong = tuple(
            (cell, returned) for cell, returned in found
            if not np.isfinite(returned)
            or not ends[cell][0] <= _fraction(returned) <= ends[cell][1]
        )
        note = "" if self.proved else " The right value is computed, not proved."
        if wrong:
            cell, returned = wrong[0]
            many = f" {len(wrong)} of {len(found)} cells are wrong." * (not alone)
            right = (
                f"rounding allows only what is between {self._between(cell)}"
                if self.bounded
                else f"it has to be {_shown(self.cells[cell])}"
            )
            text = (
                f"{by} returned {said(cell, returned)}. That is wrong: {right}."
                f"{many}{note}"
            )
            return Judgement("wrong", text, wrong)
        if self.bounded:
            what = said(*found[0]) if alone else f"{len(found)} cells"
            return Judgement(
                "possible",
                f"{by} returned {what}. That is possible: rounding explains it.{note}",
            )
        what = said(*found[0]) if alone else f"all {len(found)} cells exactly"
        return Judgement("right", f"{by} returned {what}. That is right.{note}")


#: Flags that let a compiler take out common factors, multiply by a reciprocal, or
#: call an approximate function. ``Standard.lean`` allows none of these.
_LOOSE = frozenset({
    "-Ofast", "-ffast-math", "-fassociative-math", "-funsafe-math-optimizations",
    "-freciprocal-math", "-fapprox-func", "-mrecip", "-ffp-model=fast",
    "-ffp-model=aggressive", "-fp-model=fast", "-cl-fast-relaxed-math",
    "-cl-unsafe-math-optimizations", "-use_fast_math", "--use_fast_math",
    "-prec-div=false", "-prec-sqrt=false", "--prec-div=false", "--prec-sqrt=false",
})


def _outwards(low: Fraction, high: Fraction) -> tuple[str, str]:
    """The ends of an interval as decimals, moved outwards a little."""
    if low == high:
        return _shown(low), _shown(high)
    width = high - low
    place = floor(log10(width.numerator) - log10(width.denominator)) - 1
    step = Fraction(10) ** place
    exact = Context(prec=1000)
    return tuple(  # type: ignore[return-value]
        str(exact.scaleb(Decimal(whole), place))
        for whole in (floor(low / step), ceil(high / step))
    )


def _fraction(number: Any) -> Fraction:
    if isinstance(number, np.integer | int):
        return Fraction(int(number))
    return number if isinstance(number, Fraction) else Fraction(float(number))


def _shown(number: Any) -> str:
    """A number for a message: whole, as a decimal, as a fraction, or rounded."""
    if not isinstance(number, Fraction):
        if not np.isfinite(number):
            return str(number)
        number = _fraction(number)
    if number.denominator == 1 and abs(number) < 10**17:
        return str(number.numerator)
    try:
        near = float(number)
    except OverflowError:
        return f"about 10**{len(str(abs(number.numerator // number.denominator))) - 1}"
    if Fraction(near) == number or Fraction(repr(near)) == number:
        return repr(near)
    if len(str(number)) <= 15:
        return str(number)
    return f"about {near!r}"


# }}}


def must_be_exact(kernel: Any, inputs: Mapping[str, Any]) -> Exactness:
    """Whether every correct program returns the exact value on ``inputs``.

    ``kernel`` is a kernel or a schedule, and ``inputs`` has its arguments by name.
    An array it only writes can be left out. Lean is not used. The answer is
    ``False`` with the reason also where the value cannot be worked out at all.
    """
    try:
        asked = _asked(kernel, inputs, intervals=False)
    except NoRightValue as exc:
        return Exactness(False, str(exc))
    return Exactness(asked.exact, asked.why_rounded, asked.values)


def right_value(
    kernel: Any,
    inputs: Mapping[str, Any],
    *,
    lean: bool = True,
    timeout: float = 600,
) -> RightValue:
    """The right value of ``kernel`` on ``inputs``, proved where Lean can.

    ``kernel`` is a kernel or a schedule, and ``inputs`` has its arguments by name.
    An array it only writes can be left out. Nothing is changed in them. With
    ``lean=False``, or without Lean, or past :data:`LEAN_OPERATIONS` operations or
    ``timeout`` seconds, the answer is computed and says so.

    Raises :class:`NoRightValue` where the value is not a fraction, or the kernel is
    outside what ``verified/Program.lean`` can say, and :class:`LeanDisagrees` where
    Lean refuses the value computed here.
    """
    asked = _asked(kernel, inputs)
    text = asked.lean()
    why, checked = "", None
    if not lean:
        why = "it was not asked"
    elif asked.ran.steps > LEAN_OPERATIONS:
        why = (
            f"{asked.ran.steps} operations are more than the {LEAN_OPERATIONS} it "
            "is given"
        )
    else:
        try:
            checked = lean_files.check(text, timeout=timeout)
        except lean_files.LeanMissing as exc:
            why = str(exc)
        except subprocess.TimeoutExpired:
            why = f"Lean {lean_files.TIMED_OUT} after {timeout:g} s"
        if checked is not None and lean_files.out_of_heartbeats(checked.said):
            why, checked = "Lean used up its heartbeats, so it gave no verdict", None
        if checked is not None and not checked.accepted:
            raise LeanDisagrees(
                f"Lean does not accept the value of {asked.name} that loopty "
                f"computed. Please report this. Lean said:\n{checked.said[:2000]}"
            )
    sums = ""
    if '(.bin "+"' in asked.program.text or '(.bin "-"' in asked.program.text:
        one = len(asked.values) == 1 and asked.program.text.count('(.bin "+"') == 1
        sums = "the sum" if one else "its sums"
    return RightValue(
        kernel=asked.name,
        arguments=asked.arguments,
        cells=asked.values,
        exact=asked.exact,
        why_rounded=asked.why_rounded,
        low=(
            asked.values if asked.exact
            else {cell: low for cell, (low, _) in asked.ends.items()} or None
        ),
        high=(
            asked.values if asked.exact
            else {cell: high for cell, (_, high) in asked.ends.items()} or None
        ),
        why_open=asked.why_open,
        how="proved" if checked else "computed",
        why_computed=why,
        types=asked.types,
        operations=asked.ran.steps,
        lean=text,
        sums=sums,
        axioms=checked.axioms if checked else (),
        seconds=checked.seconds if checked else 0.0,
        version=checked.version if checked else "",
    )


# {{{ several runs


@dataclass(frozen=True)
class Verdicts:
    """What the right value says about several runs, each by its name.

    ``right`` is ``None`` where there is no right value, and ``why_not`` says why. All
    verdicts are ``"unknown"`` then.
    """

    runs: Mapping[str, Judgement]
    right: RightValue | None
    why_not: str = ""

    @property
    def wrong(self) -> tuple[str, ...]:
        """The names of the runs that are wrong."""
        return tuple(name for name, one in self.runs.items() if one.verdict == "wrong")

    def __str__(self) -> str:
        first = (
            self.right.summary if self.right else f"No right value: {self.why_not}."
        )
        return "\n".join([first, *(f"  {one}" for one in self.runs.values())])


def judge_runs(
    kernel: Any,
    inputs: Mapping[str, Any],
    runs: Mapping[str, Mapping[str, Any]],
    *,
    flags: Mapping[str, Sequence[str]] | None = None,
    lean: bool | None = None,
    timeout: float = 600,
) -> Verdicts:
    """Judge what several backends or compilers left in the arrays of ``kernel``.

    ``runs`` has the arrays of each run by its name, such as ``"gcc 14.2 at -O3"``, and
    ``flags`` the flags of a run where the name does not have them. A kernel without a
    right value raises nothing: every verdict is ``"unknown"``, with the reason.

    Lean takes a second or more, so by default it is asked only before a run is called
    wrong. ``lean=True`` asks it always, and ``lean=False`` never.
    """
    flags = flags or {}

    def judged(right: RightValue) -> Verdicts:
        return Verdicts(
            {
                name: right.judge(left, by=name, flags=flags.get(name, ()))
                for name, left in runs.items()
            },
            right,
        )

    try:
        found = judged(right_value(kernel, inputs, lean=bool(lean), timeout=timeout))
        if lean is None and found.wrong:
            found = judged(right_value(kernel, inputs, timeout=timeout))
        return found
    except NoRightValue as exc:
        unknown = {
            name: Judgement("unknown", f"{name}: no verdict.") for name in runs
        }
        return Verdicts(unknown, None, str(exc))


# }}}
