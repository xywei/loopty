"""Where a generated file computes the address of a cell in too few bits.

:func:`narrow_addresses` reads C, OpenCL C or CUDA C++ as text, knowing nothing of
what printed it. It gives every name its declared type and every integer the values
it can take, works out what type C computes each operation in, and reports the
subscripts and pointer offsets that hold an operation, or a conversion, whose result
may leave its type::

    y[n * i + j]            // int const n: may reach 4611686014132420609 in int32
    y[(long) n * i + j]     // nothing to report

A size is worth what its type holds unless ``bounds`` says less. A loop counter is
worth what its loop gives it. Conditions around a statement are not read, so a
report can be wrong where a guard keeps a value small; silence is not.

Taken for granted: ``int`` has 32 bits and ``long`` 64, a block's or a group's
number along an axis fits what the file converts it to when ``bounds`` gives its
range, and no 64-bit count of cells overflows. What the reader cannot parse it
refuses (:class:`NotParsed`).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace

__all__ = ["NarrowAddress", "NotParsed", "narrow_addresses", "read_addresses"]


class NotParsed(ValueError):
    """Text that the reader does not take, with its line."""


@dataclass(frozen=True)
class NarrowAddress:
    """An address whose value may leave the type it is computed in."""

    function: str
    line: int
    address: str
    #: The operation or conversion that may overflow, and what it may reach.
    reason: str

    def __str__(self) -> str:
        return f"{self.function}, line {self.line}: [{self.address}]: {self.reason}"


# {{{ values


@dataclass(frozen=True)
class _Value:
    """What is known of an expression. ``bits`` is 0 for what is not an integer."""

    bits: int = 0
    signed: bool = True
    low: int = 0
    high: int = 0
    #: What it points to, for a pointer or an array.
    cell: _Value | None = None
    #: The first operation that may have left its type on the way here.
    fault: str | None = None
    #: Unsigned, and ``low`` and ``high`` are what it stands for: the number that
    #: ``convert_uint(-1)`` gives stands for -1, and ``as_int`` gives that back.
    modular: bool = False

    @property
    def whole(self) -> bool:
        return self.bits > 0 and self.cell is None


def _of_type(bits: int, signed: bool) -> _Value:
    if signed:
        return _Value(bits, True, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    return _Value(bits, False, 0, (1 << bits) - 1)


_REAL = _Value()

_WORDS: dict[str, tuple[int, bool]] = {
    "int": (32, True), "unsigned": (32, False), "uint": (32, False),
    "long": (64, True), "ulong": (64, False), "size_t": (64, False),
    "ptrdiff_t": (64, True), "short": (16, True), "ushort": (16, False),
    "char": (8, True), "uchar": (8, False), "bool": (8, False), "_Bool": (8, False),
    "signed": (32, True), "uintptr_t": (64, False), "intptr_t": (64, True),
    "half8": (0, True),
    **{f"int{b}_t": (b, True) for b in (8, 16, 32, 64)},
    **{f"uint{b}_t": (b, False) for b in (8, 16, 32, 64)},
}
_QUALIFIERS = {
    "const", "constexpr", "static", "inline", "volatile", "restrict", "__restrict__",
    "__restrict", "__global", "__local", "__constant", "__private", "global", "local",
    "extern", "__device__", "__forceinline__", "__global__", "__shared__", "__host__",
    "__constant__", "register", "_Complex", "complex", "struct", "typename",
    "__kernel", "kernel", "__extension__", "auto",
}
_REALS = re.compile(
    r"(void|float|double|half|__half|__nv_bfloat16|_Float16|__bf16|__float128"
    r"|c?(float|double)_t|(u?(char|short|int|long)|float|double|half)\d+"
    r"|(float|int|uint|poly)\d+x\d+(x\d)?_t"
    r"|__m(64|128|256|512|1024)[a-z]*|__mmask\d+|__tile1024i|v128_t|__bfloat16"
    r"|cudaStream_t|_tile\w*|event_t|sampler_t|image\w+_t)"
)


def _joined_type(words: list[str]) -> _Value:
    """The type a run of type words spells."""
    integers = [w for w in words if w in _WORDS]
    if not integers or any(w in ("float", "double") for w in words):
        return _REAL
    unsigned = any(w in ("unsigned",) for w in integers)
    rest = [w for w in integers if w not in ("unsigned", "signed")]
    if not rest:
        return _of_type(32, not unsigned)
    bits, signed = _WORDS[rest[0]]
    if "long" in rest:
        bits = 64
    elif "short" in rest:
        bits = 16
    return _of_type(bits, signed and not unsigned) if bits else _REAL


# }}}


# {{{ tokens

_TOKEN = re.compile(
    r"""(?P<number>0[xX][0-9a-fA-F]+[uUlL]*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[a-zA-Z]*)
    |(?P<name>[A-Za-z_]\w*)|(?P<text>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
    |(?P<sign><<=|>>=|\.\.\.|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|::
      |[-+*/%&|^~!<>=?:;,.(){}\[\]])""",
    re.VERBOSE,
)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    line: int


def _tokens(code: str) -> tuple[list[_Token], dict[str, list[_Token]], set[str]]:
    """The tokens of the file, what each ``#define`` of a plain name stands for,
    and the names of the macros that take arguments."""
    blank = lambda found: "\n" * found.group().count("\n")  # noqa: E731
    code = re.sub(r"/\*.*?\*/", blank, code, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"\\\n", " ", code)
    defines: dict[str, list[_Token]] = {}
    macros: set[str] = set()
    out: list[_Token] = []
    for number, line in enumerate(code.split("\n"), 1):
        if line.lstrip().startswith("#"):
            found = re.match(r"\s*#\s*define\s+(\w+)(\([^)]*\))?\s+(.*)", line)
            if found and found.group(2):
                macros.add(found.group(1))
            elif found:
                defines[found.group(1)] = list(_line(found.group(3), number))
            continue
        out.extend(_line(line, number))
    return out, defines, macros


def _line(line: str, number: int) -> Iterator[_Token]:
    at = 0
    while at < len(line):
        if line[at].isspace():
            at += 1
            continue
        found = _TOKEN.match(line, at)
        if found is None:
            raise NotParsed(f"line {number}: {line[at:at + 20]!r}")
        assert found.lastgroup is not None
        yield _Token(found.lastgroup, found.group(), number)
        at = found.end()


# }}}


@dataclass
class _Function:
    name: str
    params: list[tuple[str, _Value]]
    body: list[_Token]
    entry: bool
    #: What the calls in the file pass, for a function that is not an entry.
    given: list[_Value | None] = field(default_factory=list)


_BINARY = {
    "||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, ">": 7,
    "<=": 7, ">=": 7, "<<": 8, ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10,
}
_ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}

#: The calls that read where a thread is, by the most one can answer.
_PLACES = re.compile(
    r"get_(global|group|local)_(id|size)|get_num_groups|omp_get_(thread_num|num_threads"
    r"|max_threads)|[bt]Idx|[gl]id"
)


class _Reader:
    """One pass over one function, with the types and the values of its names."""

    def __init__(self, file: _File, function: _Function) -> None:
        self.file = file
        self.function = function
        self.tokens = function.body
        self.at = 0
        self.scopes: list[dict[str, _Value]] = [dict(file.globals)]
        self.found: list[NarrowAddress] = []

    # {{{ tokens

    def peek(self, ahead: int = 0) -> str:
        at = self.at + ahead
        return self.tokens[at].text if at < len(self.tokens) else ""

    def kind(self, ahead: int = 0) -> str:
        at = self.at + ahead
        return self.tokens[at].kind if at < len(self.tokens) else ""

    def take(self, wanted: str | None = None) -> str:
        text = self.peek()
        if not text or (wanted is not None and text != wanted):
            raise NotParsed(
                f"{self.function.name}, line {self.line()}: {wanted or 'more'!r} "
                f"wanted, not {text!r}"
            )
        self.at += 1
        return text

    def line(self) -> int:
        if not self.tokens:
            return 0
        return self.tokens[min(self.at, len(self.tokens) - 1)].line

    def skip(self, opening: str, closing: str) -> list[_Token]:
        """The tokens between ``opening``, which stands here, and its partner."""
        self.take(opening)
        start, depth = self.at, 1
        while depth:
            text = self.take()
            if closing == ">" and text == ">>":
                depth -= 2
            else:
                depth += (text == opening) - (text == closing)
        return self.tokens[start:self.at - 1]

    # }}}

    # {{{ names and types

    def look(self, name: str) -> _Value | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def starts_type(self, ahead: int = 0) -> bool:
        text = self.peek(ahead)
        if self.kind(ahead) != "name" or self.look(text) is not None:
            return False
        return bool(
            text in _QUALIFIERS or text in _WORDS or _REALS.fullmatch(text)
            or text in self.file.types
        )

    def starts_foreign(self) -> bool:
        """Whether a declaration of a header's own type starts: ``__half2 a = ...``."""
        at = self.at
        if self.kind() != "name" or self.look(self.peek()) is not None:
            return False
        self.foreign()
        found, self.at = self.kind() == "name", at
        return found

    def foreign(self) -> None:
        self.take()
        while self.peek() == "::":
            self.take()
            self.take()
        if self.peek() == "<":
            depth = 0
            while depth or self.peek() == "<":
                text = self.take()
                depth += (text == "<") - (text == ">")
                if text in (";", "{", ")", ""):  # it was a comparison
                    return

    def type(self) -> _Value:
        """A type with its stars, as a value that may be anything of it."""
        words, automatic = [], False
        if not self.starts_type():
            self.foreign()
        while self.kind() == "name" and (
            self.starts_type() or self.peek() in ("__attribute__", "alignas",
                                                  "__align__", "_Alignas")
        ):
            text = self.take()
            if self.peek() == "(" and text in ("__attribute__", "alignas", "__align__",
                                               "_Alignas"):
                self.skip("(", ")")
                continue
            automatic |= text == "auto"
            words.append(text)
            if self.peek() == "<":
                self.skip("<", ">")
            if self.peek() == "::":
                self.take()
        named = automatic or any(word not in _QUALIFIERS for word in words)
        if words and not named and self.kind() == "name" and (
            self.kind(1) == "name" or self.peek(1) in ("*", "&", ">", ")", "::")
        ):
            self.foreign()
        out = _joined_type(words)
        while self.peek() in ("*", "&", "const", "restrict", "__restrict__",
                              "__restrict", "volatile"):
            if self.take() == "*":
                out = _Value(64, False, cell=out)
        return replace(out, fault="auto") if automatic else out

    # }}}

    # {{{ expressions

    def expression(self) -> _Value:
        out = self.assignment()
        while self.peek() == ",":
            self.take()
            out = self.assignment()
        return out

    def assignment(self) -> _Value:
        start = self.at
        left = self.choice()
        if self.peek() in _ASSIGN:
            sign = self.take()
            right = self.assignment()
            name = self.tokens[start].text if self.at - start >= 2 else ""
            known = self.look(name)
            if known is not None and self.tokens[start + 1].text == sign:
                if sign != "=":
                    right = self.binary(sign[:-1], known, right)
                self.assign(name, known, right)
                return known
            return left
        return left

    def assign(self, name: str, known: _Value, value: _Value) -> None:
        """A name that is written to is worth all it was ever given."""
        if not known.whole or not value.whole:
            return
        value = self.converted(value, known)
        for scope in reversed(self.scopes):
            if name in scope:
                old = scope[name]
                anything = _of_type(old.bits, old.signed)
                if (value.low, value.high) != (old.low, old.high):
                    # a later round of a loop may read it before this line
                    old = replace(anything, fault=old.fault)
                scope[name] = replace(old, fault=old.fault or value.fault)
                return

    def choice(self) -> _Value:
        test = self.operation(1)
        if self.peek() != "?":
            return test
        self.take()
        then = self.assignment()
        self.take(":")
        other = self.assignment()
        if then.cell is not None or not (then.whole and other.whole):
            return then
        common = self.usual(then, other)
        a, b = self.converted(then, common), self.converted(other, common)
        return replace(
            common, low=min(a.low, b.low), high=max(a.high, b.high),
            fault=a.fault or b.fault,
        )

    def operation(self, least: int) -> _Value:
        left = self.unary()
        while _BINARY.get(self.peek(), 0) >= least:
            sign = self.take()
            left = self.binary(sign, left, self.operation(_BINARY[sign] + 1))
        return left

    @staticmethod
    def usual(a: _Value, b: _Value) -> _Value:
        """The type C computes an operation of two integers in (C11 6.3.1.8)."""
        kinds = [(32, True) if v.bits < 32 else (v.bits, v.signed) for v in (a, b)]
        bits = max(kinds)[0]
        signed = all(s for width, s in kinds if width == bits)
        return _of_type(bits, signed)

    def converted(self, value: _Value, to: _Value) -> _Value:
        """``value`` in the type of ``to``, with the fault if it may not fit."""
        if not to.whole or not value.whole:
            return to if to.cell or not value.whole else value
        bounds = _of_type(to.bits, to.signed)
        if value.modular:
            value = replace(_of_type(value.bits, False), fault=value.fault)
        if bounds.low <= value.low and value.high <= bounds.high:
            return replace(bounds, low=value.low, high=value.high, fault=value.fault)
        fault = value.fault
        if value.bits > to.bits:
            fault = fault or (
                f"a value from {value.low} to {value.high} converted to {_name(to)}"
            )
        return replace(bounds, fault=fault)

    def binary(self, sign: str, a: _Value, b: _Value) -> _Value:
        if a.cell is not None or b.cell is not None:
            if sign in ("+", "-") and (a.cell is None or b.cell is None):
                pointer, offset = (a, b) if a.cell is not None else (b, a)
                self.address(offset, "a pointer moved by it")
                return pointer
            return _of_type(64, True) if sign == "-" else _of_type(32, True)
        if sign in ("==", "!=", "<", ">", "<=", ">=", "&&", "||"):
            return replace(_of_type(32, True), low=0, high=1)
        if not (a.whole and b.whole):
            return _REAL
        common = self.usual(a, b)
        if a.modular and b.modular and a.bits == b.bits and sign in ("+", "-", "*"):
            low, high = self.range(sign, a, b, common)
            return replace(a, low=low, high=high, fault=a.fault or b.fault)
        if sign in ("<<", ">>"):
            common = _of_type(max(a.bits, 32), a.signed or a.bits < 32)
        else:
            a, b = self.converted(a, common), self.converted(b, common)
        low, high = self.range(sign, a, b, common)
        fault = a.fault or b.fault
        if low < common.low or high > common.high:
            # unsigned arithmetic on 64 bits wraps on purpose: as_long(ulong + ulong)
            if common.bits < 64:
                fault = fault or (
                    f"{sign!r} in {_name(common)} may reach "
                    f"{high if high > common.high else low}"
                )
            low, high = common.low, common.high
        return replace(common, low=low, high=high, fault=fault)

    @staticmethod
    def range(sign: str, a: _Value, b: _Value, common: _Value) -> tuple[int, int]:
        if sign == "+":
            return a.low + b.low, a.high + b.high
        if sign == "-":
            return a.low - b.high, a.high - b.low
        if sign == "*":
            ends = [x * y for x in (a.low, a.high) for y in (b.low, b.high)]
            return min(ends), max(ends)
        if sign == "/" and b.low > 0:
            ends = [abs(x) // y * (1 if x >= 0 else -1)
                    for x in (a.low, a.high) for y in (b.low, b.high)]
            return min(ends), max(ends)
        if sign == "%" and b.low > 0:
            most = b.high - 1
            return (max(-most, a.low) if a.low < 0 else 0), min(most, max(a.high, 0))
        if sign == "<<" and 0 <= b.low and b.high < 64:
            ends = [x << y for x in (a.low, a.high) for y in (b.low, b.high)]
            return min(ends), max(ends)
        if sign == ">>" and 0 <= b.low and b.high < 64:
            ends = [x >> y for x in (a.low, a.high) for y in (b.low, b.high)]
            return min(ends), max(ends)
        if sign == "&" and (a.low >= 0 or b.low >= 0):
            return 0, min(v.high for v in (a, b) if v.low >= 0)
        if sign in ("|", "^") and a.low >= 0 and b.low >= 0:
            return 0, (1 << max(a.high.bit_length(), b.high.bit_length())) - 1
        return common.low, common.high

    def unary(self) -> _Value:
        text = self.peek()
        if text in ("-", "+", "~", "!"):
            self.take()
            value = self.unary()
            if text == "!":
                return replace(_of_type(32, True), low=0, high=1)
            if not value.whole or text == "+":
                return value
            zero = replace(_of_type(32, True), low=0, high=0)
            if text == "~":
                common = self.usual(value, zero)
                value = self.converted(value, common)
                if common.signed:
                    return replace(value, low=~value.high, high=~value.low)
                return replace(common, fault=value.fault)
            return self.binary("-", zero, value)
        if text in ("++", "--"):
            self.take()
            return self.unary()
        if text == "&":
            self.take()
            value = self.unary()
            return _Value(64, False, cell=value)
        if text == "*":
            self.take()
            value = self.unary()
            return value.cell or _REAL
        if text == "(" and self.starts_type(1) and self.cast_ahead():
            self.take()
            to = self.type()
            self.take(")")
            if self.peek() == "{":
                self.braces()
                return to
            return self.cast(self.unary(), to)
        return self.postfix(self.primary())

    def cast_ahead(self) -> bool:
        """Whether the parenthesis here holds a type and nothing else."""
        depth, at = 0, self.at
        while at < len(self.tokens):
            text = self.tokens[at].text
            depth += (text == "(") - (text == ")")
            if depth == 0:
                return True
            if text in ("+", "-", "/", "[", ",", ";", "?", "."):
                return False
            at += 1
        return False

    def cast(self, value: _Value, to: _Value) -> _Value:
        if to.whole and value.whole:
            return self.converted(value, to)
        return to

    def primary(self) -> _Value:
        kind, text = self.kind(), self.peek()
        if kind == "number":
            self.take()
            return _literal(text)
        if kind == "text":
            self.take()
            return _Value(64, False, cell=_of_type(8, True))
        if text == "(":
            self.take()
            if self.peek() == "{":  # a statement expression
                self.block()
                self.take(")")
                return _REAL
            value = self.expression()
            self.take(")")
            return value
        if text == "{":
            self.braces()
            return _REAL
        if text == "[":  # a lambda
            self.skip("[", "]")
            if self.peek() == "(":
                self.skip("(", ")")
            self.block()
            return _REAL
        if kind != "name":
            raise NotParsed(f"{self.function.name}, line {self.line()}: {text!r}")
        if text == "sizeof":
            self.take()
            if self.peek() == "(":
                self.skip("(", ")")
            return replace(_of_type(64, False), low=0, high=1 << 20)
        if text in ("static_cast", "reinterpret_cast", "const_cast"):
            self.take()
            self.take("<")
            to = self.type()
            self.take(">")
            self.take("(")
            value = self.expression()
            self.take(")")
            return self.cast(value, to)
        self.take()
        while self.peek() == "::":
            self.take()
            text = self.take()
        known = self.look(text)
        if known is not None:
            return known
        if text in self.file.defines and self.file.defines[text]:
            return self.file.constant(text)
        if self.peek() == "<" and text in self.file.templates:
            self.skip("<", ">")
        if self.peek() == "<<" and self.peek(1) == "<":  # a launch, f<<<...>>>(...)
            while (self.peek(), self.peek(1)) != (">>", ">"):
                self.take()
            self.at += 2
        if self.peek() == "(":
            return self.call(text)
        if text in ("blockIdx", "threadIdx", "gridDim", "blockDim"):
            self.take(".")
            axis = self.take()
            return self.place(f"{text}.{axis}", _of_type(32, False))
        if text in ("true", "false"):
            return replace(_of_type(8, False), low=0, high=1)
        return _REAL

    def place(self, name: str, kind: _Value) -> _Value:
        low, high = self.file.bounds.get(name, (0, _MOST_PLACES.get(name)))
        return replace(kind, low=low, high=kind.high if high is None else high)

    def call(self, name: str) -> _Value:
        line = self.line()
        self.take("(")
        if _PLACES.fullmatch(name):
            inside = "".join(token.text for token in self.tokens[self.at:])
            axis = inside.split(")")[0]
            while self.take() != ")":
                pass
            return self.reads_place(name, axis)
        args = []
        while self.peek() != ")":
            args.append(self.type() if self.starts_type() else self.assignment())
            if self.peek() == ",":
                self.take()
        self.take(")")
        convert = re.fullmatch(r"(convert|as)_(u?)(char|short|int|long)", name)
        if convert and args:
            to = _joined_type([convert.group(3)])
            to = _of_type(to.bits, not convert.group(2))
            value = args[0]
            if not value.whole:
                return to
            if convert.group(2) and value.bits <= to.bits:
                return replace(value, bits=to.bits, signed=False, modular=True)
            if convert.group(1) == "as" and value.modular and to.signed:
                if value.bits < 64 and not (to.low <= value.low
                                            and value.high <= to.high):
                    end = value.high if value.high > to.high else value.low
                    to = replace(to, fault=value.fault or (
                        f"arithmetic in {_name(to)} may reach {end}"
                    ))
                    return to
                return replace(
                    to, low=max(to.low, value.low), high=min(to.high, value.high),
                    fault=value.fault,
                )
            return self.converted(value, to)
        if name in ("min", "max", "lpy_min", "lpy_max") and len(args) == 2:
            a, b = args
            if a.whole and b.whole:
                common = self.usual(a, b)
                pick = min if name.endswith("min") else max
                return replace(
                    common, low=pick(a.low, b.low), high=pick(a.high, b.high),
                    fault=a.fault or b.fault,
                )
        division = re.fullmatch(
            r"loop(?:y|ty)_(floor_div|mod)(?:_pos_b)?_int(32|64)", name
        )
        if division and len(args) == 2:
            to = _of_type(int(division.group(2)), True)
            a, b = (self.converted(each, to) for each in args)
            fault = a.fault or b.fault
            if b.low <= 0:
                return replace(to, fault=fault)
            if division.group(1) == "mod":
                return replace(to, low=0, high=b.high - 1, fault=fault)
            ends = [x // y for x in (a.low, a.high) for y in (b.low, b.high)]
            return replace(to, low=min(ends), high=max(ends), fault=fault)
        called = self.file.functions.get(name)
        if called is not None:
            self.passed(called, args, line)
            return self.file.returns.get(name, _REAL)
        return _REAL

    def reads_place(self, name: str, axis: str) -> _Value:
        kinds = {
            "gid": ("get_group_id", _of_type(32, True)),
            "lid": ("get_local_id", _of_type(32, True)),
            "bIdx": ("blockIdx", _of_type(32, True)),
            "tIdx": ("threadIdx", _of_type(32, True)),
        }
        spelled, kind = kinds.get(name, (name, _of_type(64, False)))
        if name.startswith("omp"):
            return replace(_of_type(32, True), low=0, high=1 << 16)
        full = f"{spelled}.{axis}" if "Idx" in spelled else f"{spelled}({axis})"
        wide = _of_type(32, False) if "Idx" in spelled else _of_type(64, False)
        return self.converted(self.place(full, wide), kind)

    def passed(self, called: _Function, args: list[_Value], line: int) -> None:
        given = called.given or [None] * len(called.params)
        pairs = zip(called.params, args, strict=False)
        for k, ((_, kind), value) in enumerate(pairs):
            if not kind.whole or not value.whole:
                continue
            value = self.converted(value, kind)
            old = given[k]
            if old is not None:
                value = replace(
                    value, low=min(old.low, value.low), high=max(old.high, value.high),
                    fault=old.fault or value.fault,
                )
            given[k] = value
        called.given = given

    def postfix(self, value: _Value) -> _Value:
        while True:
            text = self.peek()
            if text == "[":
                line, start = self.line(), self.at + 1
                self.take()
                index = self.expression()
                shown = _shown(self.tokens[start:self.at])
                self.take("]")
                self.address(index, shown, line)
                value = value.cell or _REAL
            elif text in (".", "->"):
                self.take()
                self.take()
                value = _REAL
                if self.peek() == "(":
                    self.call("")
            elif text in ("++", "--"):
                self.take()
            elif text == "(":
                self.call("")
                value = _REAL
            else:
                return value

    def address(self, index: _Value, shown: str, line: int | None = None) -> None:
        fault = index.fault if index.fault != "auto" else None
        if not index.whole:
            fault = "the reader has no type for it"
        if fault:
            report = NarrowAddress(
                self.function.name, line or self.line(), shown, fault
            )
            if report not in self.found:
                self.found.append(report)

    def braces(self) -> None:
        self.take("{")
        while self.peek() != "}":
            if self.peek() == ".":
                self.take()
                self.take()
                self.take("=")
            self.assignment()
            if self.peek() == ",":
                self.take()
        self.take("}")

    # }}}

    # {{{ statements

    def run(self) -> None:
        function = self.function
        inside = {}
        for k, (name, kind) in enumerate(function.params):
            given = function.given[k] if k < len(function.given) else None
            if name in self.file.bounds and kind.whole and function.entry:
                low, high = self.file.bounds[name]
                given = replace(
                    kind, low=max(low, kind.low), high=min(high, kind.high)
                )
            inside[name] = kind if given is None else given
        self.scopes.append(inside)
        while self.at < len(self.tokens):
            self.statement()

    def block(self) -> None:
        self.take("{")
        self.scopes.append({})
        while self.peek() != "}":
            self.statement()
        self.take("}")
        self.scopes.pop()

    def statement(self) -> None:
        text = self.peek()
        if text == "{":
            self.block()
        elif text == ";":
            self.take()
        elif text in ("if", "while", "switch"):
            self.take()
            if self.peek() == "constexpr":
                self.take()
            self.take("(")
            self.expression()
            self.take(")")
            self.statement()
            if self.peek() == "else":
                self.take()
                self.statement()
        elif text == "do":
            self.take()
            self.statement()
            self.take("while")
            self.take("(")
            self.expression()
            self.take(")")
            self.take(";")
        elif text == "for":
            self.loop()
        elif text in ("case", "default"):
            while self.take() != ":":
                pass
        elif text in ("break", "continue"):
            self.take()
            self.take(";")
        elif text in ("asm", "__asm__"):
            self.assembly()
        elif text == "return":
            self.take()
            if self.peek() != ";":
                value = self.assignment()
                self.returned(value)
            self.take(";")
        elif text == "using":
            while self.take() != ";":
                pass
        elif self.starts_type() or self.starts_foreign():
            self.declaration()
            self.take(";")
        else:
            self.expression()
            self.take(";")

    def returned(self, value: _Value) -> None:
        kind = self.file.returns.get(self.function.name)
        if kind is not None and kind.whole and value.whole:
            value = self.converted(value, kind)
            if value.fault:
                self.file.returns[self.function.name] = replace(kind, fault=value.fault)

    def assembly(self) -> None:
        self.take()
        if self.peek() == "volatile":
            self.take()
        self.skip("(", ")")
        self.take(";")

    def declaration(self) -> None:
        kind = self.type()
        base = kind
        while True:
            while self.peek() in ("*", "const", "__restrict__", "restrict", "&"):
                if self.take() == "*":
                    kind = _Value(64, False, cell=kind)
            name = self.take()
            while self.peek() == "[":
                self.take()
                if self.peek() != "]":
                    self.expression()
                self.take("]")
                kind = _Value(64, False, cell=kind if kind.cell is None else kind.cell)
            if self.peek() == "__attribute__":
                self.take()
                self.skip("(", ")")
            value = kind
            if self.peek() == "=":
                self.take()
                given = self.assignment()
                if kind.fault == "auto":
                    value = given
                elif kind.whole:
                    value = self.converted(given, kind) if given.whole else kind
            elif self.peek() in ("(", "{") and not kind.whole:
                self.skip(self.peek(), ")" if self.peek() == "(" else "}")
            elif kind.whole:
                # nothing yet: worth only what it is assigned
                value = replace(kind, low=0, high=0)
            self.scopes[-1][name] = value
            if self.peek() != ",":
                return
            self.take()
            kind = base

    def loop(self) -> None:
        self.take("for")
        self.take("(")
        self.scopes.append({})
        if self.starts_type():
            self.declaration()
        elif self.peek() != ";":
            self.expression()
        self.take(";")
        start = self.at
        if self.peek() != ";":
            self.expression()
        test = self.tokens[start:self.at]
        self.take(";")
        step = self.at
        depth = 0
        while depth or self.peek() != ")":
            depth += (self.peek() == "(") - (self.peek() == ")")
            self.take()
        steps = self.tokens[step:self.at]
        self.take(")")
        self.counted(test, steps)
        self.statement()
        self.scopes.pop()

    def counted(self, test: list[_Token], steps: list[_Token]) -> None:
        """Give the counter of ``for (T i = a; i < b; ++i)`` the values it takes."""
        texts = [token.text for token in steps]
        names = [name for name in self.scopes[-1] if name in texts]
        for name in names:
            known = self.scopes[-1][name]
            if not known.whole:
                continue
            whole = _of_type(known.bits, known.signed)
            low, high, fault = known.low, whole.high, known.fault
            down = "--" in texts or "-=" in texts
            least, most = self.limits(name, test)
            step = 1
            for sign in ("+=", "-="):
                if sign in texts:
                    by = self.evaluate(steps[texts.index(sign) + 1:])
                    step = by.high if by.whole and not by.fault else 1 << 63
            if down:
                low, high = whole.low if least is None else least.low, known.high
                past, end = low - step, least
            else:
                high = whole.high if most is None else max(most.high, low)
                past, end = high + step, most
            if end is not None:
                fault = fault or end.fault
            if known.bits < 64 and not whole.low <= past <= whole.high:
                fault = fault or f"{name}, a counter in {_name(known)}, may pass {past}"
            low, high = max(low, whole.low), min(high, whole.high)
            self.scopes[-1][name] = replace(whole, low=low, high=high, fault=fault)

    def limits(
        self, name: str, test: list[_Token]
    ) -> tuple[_Value | None, _Value | None]:
        """What a loop's test lets its counter be at the least and at the most."""
        least: _Value | None = None
        most: _Value | None = None
        part: list[_Token] = []
        depth = 0
        for token in [*test, _Token("sign", "&&", 0)]:
            depth += (token.text == "(") - (token.text == ")")
            if token.text != "&&" or depth:
                part.append(token)
                continue
            texts = [each.text for each in part]
            if len(part) > 2 and texts[0] == name and "||" not in texts:
                sign, bound = texts[1], self.evaluate(part[2:])
                if bound.whole and sign in ("<", "<=", "!="):
                    most = replace(bound, high=bound.high - (sign != "<="))
                elif bound.whole and sign in (">", ">="):
                    least = replace(bound, low=bound.low + (sign == ">"))
            part = []
        return least, most

    def evaluate(self, tokens: list[_Token]) -> _Value:
        kept = self.tokens, self.at, self.found
        self.tokens, self.at, self.found = tokens, 0, []
        try:
            return self.assignment()
        finally:
            self.tokens, self.at, self.found = kept

    # }}}


#: CUDA's limits on a grid and a block, where nothing smaller is known (the table of
#: architecture specifications in the CUDA C++ Programming Guide).
_MOST_PLACES = {
    "blockIdx.x": 2**31 - 2, "blockIdx.y": 65534, "blockIdx.z": 65534,
    "gridDim.x": 2**31 - 1, "gridDim.y": 65535, "gridDim.z": 65535,
    "threadIdx.x": 1023, "threadIdx.y": 1023, "threadIdx.z": 63,
    "blockDim.x": 1024, "blockDim.y": 1024, "blockDim.z": 64,
}


def _name(value: _Value) -> str:
    return f"{'' if value.signed else 'u'}int{value.bits}"


def _literal(text: str) -> _Value:
    digits = text.rstrip("uUlL") if text[:2].lower() == "0x" else text
    suffix = text[len(digits):].lower()
    if text[:2].lower() == "0x":
        value = int(digits, 16)
    else:
        found = re.fullmatch(r"(\d+)([uUlL]*)", text)
        if found is None:
            return _REAL
        value, suffix = int(found.group(1), 10), found.group(2).lower()
    bits = 64 if "l" in suffix or value >= 1 << 32 else 32
    signed = "u" not in suffix
    if bits == 32 and signed and value >= 1 << 31:
        bits, signed = (32, False) if text[:2].lower() == "0x" else (64, True)
    return replace(_of_type(bits, signed), low=value, high=value)


def _shown(tokens: list[_Token]) -> str:
    text = " ".join(token.text for token in tokens)
    text = re.sub(r"\s*([\[\]().,])\s*", r"\1", text)
    return text if len(text) <= 120 else text[:117] + "..."


class _File:
    """The functions of one file, and what it says at its top level."""

    def __init__(self, code: str, bounds: Mapping[str, tuple[int, int]]) -> None:
        self.bounds = dict(bounds)
        group = re.search(r"reqd_work_group_size\((\d+), (\d+), (\d+)\)", code)
        for axis, extent in enumerate(group.groups() if group else ()):
            self.bounds.setdefault(f"get_local_id({axis})", (0, int(extent) - 1))
        self.tokens, self.defines, self.macros = _tokens(code)
        self.globals: dict[str, _Value] = {}
        self.functions: dict[str, _Function] = {}
        self.returns: dict[str, _Value] = {}
        self.templates: set[str] = set()
        self.types: set[str] = set()
        self.split()

    def constant(self, name: str) -> _Value:
        function = _Function(name, [], self.defines[name], False)
        held, self.defines[name] = self.defines[name], []  # no recursion
        try:
            return _Reader(self, function).assignment()
        except NotParsed:
            return _REAL
        finally:
            self.defines[name] = held

    def split(self) -> None:
        """Cut the top level into functions and declarations."""
        reader = _Reader(self, _Function("the file", [], self.tokens, False))
        while reader.at < len(self.tokens):
            text = reader.peek()
            if text == "extern" and reader.kind(1) == "text":
                reader.at += 2
                if reader.peek() == "{":
                    reader.take()
                continue
            if text in (";", "}"):
                reader.take()
                continue
            if text in self.macros:  # it writes the functions of a preamble
                reader.take()
                reader.skip("(", ")")
                continue
            templated = text == "template"
            names: list[str] = []
            if templated:
                reader.take()
                names = [t.text for t in reader.skip("<", ">")]
            if reader.peek() in ("struct", "union", "typedef", "enum", "using"):
                self.record(reader)
                continue
            start = reader.at
            while reader.peek() not in ("(", ";", "=", "{", ""):
                if reader.peek() == "[":
                    reader.skip("[", "]")
                    continue
                reader.take()
                if reader.peek() == "(" and reader.peek(-1) in (
                    "__attribute__", "__launch_bounds__", "alignas", "__align__",
                    "_Alignas", "__declspec",
                ):
                    reader.skip("(", ")")
            if reader.peek() == "(" and reader.kind(-1) == "name":
                self.function(reader, start, names if templated else None)
                continue
            reader.at = start
            reader.scopes = [self.globals]
            if reader.starts_type():
                reader.declaration()
                reader.take(";")
            else:
                raise NotParsed(f"line {reader.line()}: {reader.peek()!r}")

    def record(self, reader: _Reader) -> None:
        depth = 0
        last = ""
        while depth or reader.peek() != ";":
            text = reader.take()
            if text in ("struct", "union") and reader.kind() == "name":
                self.types.add(reader.peek())
            depth += (text == "{") - (text == "}")
            last = text if reader.kind(-1) == "name" else last
        self.types.add(last)

    def function(
        self, reader: _Reader, start: int, template: list[str] | None
    ) -> None:
        name = reader.peek(-1)
        words = [token.text for token in self.tokens[start:reader.at]]
        inner = reader.skip("(", ")")
        head = _Reader(self, _Function(name, [], self.tokens[start:reader.at], False))
        returned = head.type() if head.starts_type() else _REAL
        params = []
        within = _Reader(self, _Function(name, [], inner, False))
        while within.at < len(inner):
            kind = within.type()
            if within.at >= len(inner):
                break
            if within.kind() != "name":
                break
            param = within.take()
            while within.peek() == "[":
                within.skip("[", "]")
                kind = _Value(64, False, cell=kind)
            while within.peek() not in (",", ""):  # a default
                within.take()
            if within.peek() == ",":
                within.take()
            params.append((param, kind))
        while reader.peek() == "__attribute__":
            reader.take()
            reader.skip("(", ")")
        if reader.peek() == ";":
            reader.take()
            return
        body = reader.skip("{", "}")
        if template is not None:
            self.templates.add(name)
            for at, word in enumerate(template[:-1]):
                if word == "int":
                    params.append((template[at + 1], _of_type(32, True)))
        entry = "static" not in words and "__device__" not in words
        entry = entry and "inline" not in words and template is None
        self.functions[name] = _Function(name, params, body, entry)
        self.returns[name] = returned


def narrow_addresses(
    code: str, bounds: Mapping[str, tuple[int, int]] | None = None
) -> tuple[NarrowAddress, ...]:
    """Every address in ``code`` that may leave the type it is computed in.

    ``bounds`` gives the least and the largest value of parameters of the functions
    that a caller outside the file calls, and of a place such as
    ``get_group_id(0)`` or ``blockIdx.x``, where something checks them.
    """
    file = _File(code, bounds or {})
    # callers first, so that a helper is read with what it is given; a helper that
    # nothing in the file calls is read as an entry
    order = list(reversed(file.functions.values()))
    for _ in range(len(order) + 1):
        known = dict(file.returns), [list(function.given) for function in order]
        found: list[NarrowAddress] = []
        for function in order:
            reader = _Reader(file, function)
            reader.run()
            found.extend(reader.found)
        # again, where a helper's result was not known when its caller was read
        if known == (file.returns, [function.given for function in order]):
            break
    return tuple(dict.fromkeys(found))



def read_addresses(
    obj: object, target: str | None = None, code: str | None = None
) -> tuple[NarrowAddress, ...]:
    """The addresses of a kernel's or a schedule's own code that may not fit.

    ``code`` is the text to read in place of the one loopty prints for ``obj``. The
    sizes, and the grid, are worth what isl allows them under what the schedule
    assumes, which every call checks.
    """
    from loopy.kernel.data import GroupInameTag

    from loopty.backends.executor import _resolve, emit_code
    from loopty.backends.widths import widths_of

    if code is None:
        code = emit_code(obj, target)
    kernel = _resolve(obj, target, running=False)[1].default_entrypoint
    widths = widths_of(kernel)
    # no size, stride or offset is below zero where isl knows nothing of it
    bounds = {name: widths.of(name) or (0, 2**63 - 1) for name in widths.sizes}
    grid = [
        (tag.axis, widths.of(iname))
        for iname in kernel.all_inames()
        for tag in kernel.iname_tags_of_type(iname, GroupInameTag)
    ]
    for axis in {axis for axis, _ in grid}:
        ends = [found for other, found in grid if other == axis]
        if None not in ends:
            most = max(high - low for low, high in ends)
            bounds[f"get_group_id({axis})"] = (0, most)
            bounds[f"blockIdx.{'xyz'[axis]}"] = (0, most)
    return narrow_addresses(code, bounds)
