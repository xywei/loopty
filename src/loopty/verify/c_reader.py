"""A reader for the C that loopty prints: loops, guards and typed assignments.

:func:`read_c` turns the text of one generated file into a :class:`Function`. It
knows C from the C standard and nothing of the code that printed the text, and
imports nothing from loopty. A construct it does not know is refused with its
line (:class:`NotRead`), never skipped.

Every conversion C makes silently is written out as a :class:`Cast`, and every
operation has the type C computes it in. So ``i * x[i]`` with a 64-bit ``i`` and a
``float`` array is a ``float32`` product of a cast and a read. Arithmetic on
literals is not worked out, and nothing is regrouped.

What the reader takes for granted about the machine: ``int`` has 32 bits and
``long`` 64, and a ``float`` operation is rounded to ``float`` (no x87).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

__all__ = [
    "Assign", "Call", "Cast", "Choice", "Expr", "Function", "If", "Loop", "NotRead",
    "Num", "Op", "Param", "Read", "Stmt", "Table", "Var", "binary", "convert",
    "library", "parse_alias_comment", "read_c", "remap_names", "show", "truth", "usual",
]


#: Statements the reader knows by name, and does not take.
_OTHERS = ("while", "do", "switch", "goto", "return", "break", "continue", ";")


class NotRead(ValueError):
    """C the reader does not take, with the construct and its line."""


# {{{ what is read


@dataclass(frozen=True)
class Num:
    """A literal, rounded to its type."""

    type: str
    value: Any


@dataclass(frozen=True)
class Var:
    """A loop counter, or an integer parameter, which nothing assigns."""

    type: str
    name: str


@dataclass(frozen=True)
class Read:
    """A cell of an array, or a scalar where ``index`` is ``None``."""

    type: str
    name: str
    index: Expr | None = None


@dataclass(frozen=True)
class Op:
    """An operation with a result of ``type``, computed in the type of ``args``.

    A comparison is an ``int32``, whatever it compares.

    ``/`` and ``%`` are C's, which cut toward zero on integers. ``//`` and ``mod``
    round down, and are what the helper functions compute.
    """

    type: str
    op: str
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class Cast:
    type: str
    arg: Expr


@dataclass(frozen=True)
class Choice:
    """``test ? then : other``."""

    type: str
    test: Expr
    then: Expr
    other: Expr


@dataclass(frozen=True)
class Call:
    """A function of the math library, by its name without the type's suffix."""

    type: str
    name: str
    args: tuple[Expr, ...]


Expr = Num | Var | Read | Op | Cast | Choice | Call


@dataclass(frozen=True, eq=False)
class Loop:
    """``var`` takes the values ``low, ..., high``, both included."""

    var: str
    type: str
    low: Expr
    high: Expr
    body: tuple[Stmt, ...]
    line: int


@dataclass(frozen=True, eq=False)
class If:
    test: Expr
    body: tuple[Stmt, ...]
    line: int


@dataclass(frozen=True, eq=False)
class Assign:
    target: Read
    value: Expr
    line: int


Stmt = Loop | If | Assign


@dataclass(frozen=True)
class Param:
    """A parameter or a local: its cells are ``size`` many, ``None`` for a scalar."""

    name: str
    type: str
    pointer: bool = False
    const: bool = False
    size: Expr | None = None


@dataclass(frozen=True)
class Table:
    """A constant array written out in the file."""

    name: str
    type: str
    size: int
    values: tuple[Num, ...]


@dataclass(frozen=True)
class Function:
    name: str
    params: tuple[Param, ...]
    tables: tuple[Table, ...]
    locals: tuple[Param, ...]
    body: tuple[Stmt, ...]
    #: Whether the file forbids fusing ``a * b + c`` into one rounding.
    contraction_off: bool


# }}}


# {{{ types


#: The range of each integer type.
RANGES: dict[str, tuple[int, int]] = {
    "bool": (0, 1),
    **{f"int{b}": (-(1 << (b - 1)), (1 << (b - 1)) - 1) for b in (8, 16, 32, 64)},
    **{f"uint{b}": (0, (1 << b) - 1) for b in (8, 16, 32, 64)},
}

_FLOATS = ("float32", "float64")
COMPLEX = {"complex64": "float32", "complex128": "float64"}

#: The types by the words that spell them. ``char`` is left out: whether it has a
#: sign is up to the compiler.
_TYPES = {
    "bool": "bool", "int": "int32", "long": "int64",
    "float": "float32", "double": "float64",
    "float complex": "complex64", "double complex": "complex128",
    **{f"{name}_t": name for name in RANGES if name != "bool"},
}
_TYPE_WORDS = {word for spelled in _TYPES for word in spelled.split()} | {
    "const", "char", "short", "signed", "unsigned", "void",
}


#: The operations whose value is 0 or 1.
TESTS = ("==", "!=", "<", "<=", ">", ">=", "&&", "||", "!")


def usual(a: str, b: str) -> str:
    """The type C computes ``a op b`` in (C11 6.3.1.8)."""
    if a in COMPLEX or b in COMPLEX:
        real = usual(COMPLEX.get(a, a), COMPLEX.get(b, b))
        return "complex64" if real == "float32" else "complex128"
    if a in _FLOATS or b in _FLOATS:
        return max(t for t in (a, b) if t in _FLOATS)
    # An integer narrower than int becomes an int.
    wide = [t if t in ("int64", "uint64", "uint32") else "int32" for t in (a, b)]
    for t in ("uint64", "int64", "uint32"):
        if t in wide:
            return t
    return "int32"


def convert(node: Expr, to: str) -> Expr:
    """``node`` as a value of type ``to``; only a literal it leaves exact is folded."""
    if node.type == to:
        return node
    if isinstance(node, Num) and to not in COMPLEX and node.type not in COMPLEX:
        if to in RANGES and node.type in RANGES:
            low, high = RANGES[to]
            if low <= node.value <= high:
                return Num(to, node.value)
        elif to in _FLOATS:
            kept = float(np.dtype(to).type(node.value))
            if kept == node.value or kept != kept:
                return Num(to, kept)
    return Cast(to, node)


def _operand(node: Expr, common: str) -> Expr:
    """An operand of an operation in ``common``: a real one stays real."""
    if common in COMPLEX and node.type not in COMPLEX:
        return convert(node, COMPLEX[common])
    return convert(node, common)


def binary(op: str, a: Expr, b: Expr) -> Expr:
    """``a op b`` with the conversions C makes."""
    common = usual(a.type, b.type)
    out = "int32" if op in TESTS else common
    return Op(out, op, (_operand(a, common), _operand(b, common)))


# }}}


# {{{ helper functions a generated file may define

#: The helpers by name, what each computes, and the text it must have.
_HELPERS: tuple[tuple[str, str, str], ...] = (
    (r"loopty_floor_div_int(?P<b>\d+)", "//", """
        static inline int{b}_t {name}(int{b}_t n, int{b}_t d) {{
          if (d == 0) return 0;
          if (d == -1) return (int{b}_t) ((uint{b}_t) 0 - (uint{b}_t) n);
          int{b}_t q = n / d;
          if (((n > 0) != (d > 0)) && q * d != n) q -= 1;
          return q; }}"""),
    (r"loopty_mod_int(?P<b>\d+)", "mod", """
        static inline int{b}_t {name}(int{b}_t n, int{b}_t d) {{
          if (d == 0 || d == -1) return 0;
          int{b}_t r = n % d;
          if ((n > 0) == (d > 0) || r == 0) return r;
          return r + d; }}"""),
    (r"loopty_floor_div_uint(?P<b>\d+)", "//", """
        static inline uint{b}_t {name}(uint{b}_t n, uint{b}_t d) {{
          return d == 0 ? 0 : n / d; }}"""),
    (r"loopty_mod_uint(?P<b>\d+)", "mod", """
        static inline uint{b}_t {name}(uint{b}_t n, uint{b}_t d) {{
          return d == 0 ? 0 : n % d; }}"""),
    (r"loopty_floor_div_(?P<k>float32|float64)", "//", """
        static inline {base} {name}({base} a, {base} b) {{
          if (!b) return a / b;
          {base} mod = fmod{s}(a, b);
          {base} div = (a - mod) / b;
          if (mod && ((b < 0) != (mod < 0))) div -= 1;
          if (div) {{
            {base} floordiv = floor{s}(div);
            if (div - floordiv > ({base}) 0.5) floordiv += 1;
            return floordiv; }}
          return copysign{s}(({base}) 0, a / b); }}"""),
    (r"loopty_mod_(?P<k>float32|float64)", "mod", """
        static inline {base} {name}({base} a, {base} b) {{
          {base} mod = fmod{s}(a, b);
          if (!b) return mod;
          if (mod) {{
            if ((b < 0) != (mod < 0)) mod += b; }}
          else mod = copysign{s}(({base}) 0, b);
          return mod; }}"""),
    (r"loopty_rshift_int(?P<b>\d+)", ">>", """
        static inline int{b}_t {name}(int{b}_t a, int{b}_t b) {{
          if ((uint{b}_t) b < {b}) return a >> b;
          return a < 0 ? -1 : 0; }}"""),
    (r"loopty_lshift_int(?P<b>\d+)", "<<", """
        static inline int{b}_t {name}(int{b}_t a, int{b}_t b) {{
          if ((uint{b}_t) b < {b}) return (int{b}_t) ((uint{b}_t) a << b);
          return 0; }}"""),
    (r"loopty_rshift_uint(?P<b>\d+)", ">>", """
        static inline uint{b}_t {name}(uint{b}_t a, uint{b}_t b) {{
          return b < {b} ? a >> b : 0; }}"""),
    (r"loopty_lshift_uint(?P<b>\d+)", "<<", """
        static inline uint{b}_t {name}(uint{b}_t a, uint{b}_t b) {{
          return b < {b} ? a << b : 0; }}"""),
    (r"loopy_pow_(?P<k>float64|complex128)_int(?P<b>32|64)", "**", """
        static inline {base} {name}({base} x, int{b}_t n) {{
          if (n == 0) return 1;
          if (n < 0) {{ x = 1.0/x; n = -n; }}
          {base} y = 1;
          while (n > 1) {{ if (n % 2) y = x * y; x = x * x; n = n / 2; }}
          return x*y; }}"""),
    (r"loopty_floordiv_i(?P<b>32|64)", "//", """
        static inline int{b}_t {name}(int{b}_t a, int{b}_t b) {{
          int{b}_t q = a / b;
          int{b}_t r = a % b;
          if (r != 0 && ((r < 0) != (b < 0))) q -= 1;
          return q; }}"""),
    (r"loopty_mod_i(?P<b>32|64)", "mod", """
        static inline int{b}_t {name}(int{b}_t a, int{b}_t b) {{
          int{b}_t r = a % b;
          if (r != 0 && ((r < 0) != (b < 0))) r += b;
          return r; }}"""),
    (r"loopty_min_i(?P<b>32|64)", "min", """
        static inline int{b}_t {name}(int{b}_t a, int{b}_t b) {{
          return a < b ? a : b; }}"""),
    (r"loopty_max_i(?P<b>32|64)", "max", """
        static inline int{b}_t {name}(int{b}_t a, int{b}_t b) {{
          return a > b ? a : b; }}"""),
)

#: Mapping from canonical LIR scalar names to ``c_reader`` NumPy-style names.
_LIR_SCALAR_TO_KIND: dict[str, str] = {
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
    "u64": "uint64",
    "f32": "float32",
    "f64": "float64",
}

#: LIR canonical helpers recognized word-for-word when ``allow_lir_syntax=True``.
#: Excludes hex-constant helpers (``popcount``/``clz``) outside ``_tokens``.
_LIR_HELPER_PREFIXES: tuple[str, ...] = (
    "loopty_floordiv_",
    "loopty_mod_",
    "loopty_min_",
    "loopty_max_",
    "loopty_abs_",
    "loopty_lshift_",
    "loopty_rshift_",
)


def _lir_canonical_helper_spec(
    name: str,
) -> tuple[str, str, int, str] | None:
    """Return ``(op, kind, arity, source)`` for a canonical LIR C99 helper."""
    if not name.startswith(_LIR_HELPER_PREFIXES):
        return None
    from loopty.verify.c_readback.lexer import (
        _CANONICAL_HELPER_SOURCES,
        _HELPER_BINARY_OPS,
        _HELPER_UNARY_OPS,
    )

    source = _CANONICAL_HELPER_SOURCES.get(name)
    if source is None:
        return None
    if name in _HELPER_BINARY_OPS:
        op, sc = _HELPER_BINARY_OPS[name]
        return ("mod" if op == "%" else op), _LIR_SCALAR_TO_KIND[sc], 2, source
    if name in _HELPER_UNARY_OPS:
        op, sc = _HELPER_UNARY_OPS[name]
        return op, _LIR_SCALAR_TO_KIND[sc], 1, source
    return None


#: The macros loopy defines its floor division with, for a positive divisor.
_FLOOR_DIV_MACROS = """
#define LOOPY_CALL_WITH_INTEGER_TYPES(MACRO_NAME) \
    MACRO_NAME(int8, char) MACRO_NAME(int16, short) \
    MACRO_NAME(int32, int) MACRO_NAME(int64, long)
#define LOOPY_DEFINE_FLOOR_DIV_POS_B(SUFFIX, TYPE) \
    static inline TYPE loopy_floor_div_pos_b_##SUFFIX(TYPE a, TYPE b) \
    { if (a<0) a = a - (b-1); return a/b; }
LOOPY_CALL_WITH_INTEGER_TYPES(LOOPY_DEFINE_FLOOR_DIV_POS_B)
#undef LOOPY_DEFINE_FLOOR_DIV_POS_B
#undef LOOPY_CALL_WITH_INTEGER_TYPES
"""

#: Canonical overflow-checked heap-allocation helpers emitted by LIR C99.
_HEAP_ALLOC_BLOCK = """
#ifndef LOOPTY_HEAP_ALLOC_HELPERS_DEFINED
#define LOOPTY_HEAP_ALLOC_HELPERS_DEFINED
static inline size_t loopty_dim_to_size(int64_t dim) {
    return dim > 0 ? (size_t)dim : (size_t)0;
}
static inline size_t loopty_checked_mul_size(size_t a, size_t b) {
    if (a != (size_t)0 && b > (~(size_t)0) / a) {
        abort();
    }
    return a * b;
}
static inline void *loopty_heap_alloc(size_t count, size_t elem_size) {
    size_t nbytes = loopty_checked_mul_size(count, elem_size);
    void *ptr = malloc(nbytes > (size_t)0 ? nbytes : (size_t)1);
    if (ptr == NULL) {
        abort();
    }
    return ptr;
}
#endif
"""

_BASES = {
    "float32": "float",
    "float64": "double",
    "complex128": "double complex",
}

#: The library functions the reader knows, by name without the ``f`` of ``float``.
_MATH = {
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt", "ceil",
    "copysign", "cos", "cosh", "erf", "erfc", "exp", "exp2", "expm1", "fabs",
    "floor", "fma", "fmax", "fmin", "fmod", "hypot", "log", "log10", "log1p",
    "log2", "pow", "rint", "sin", "sinh", "sqrt", "tan", "tanh", "trunc",
}
_COMPLEX_MATH = {"cabs", "carg", "cexp", "cimag", "clog", "conj", "creal", "csqrt"}
_TWO = {"atan2", "copysign", "fmax", "fmin", "fmod", "hypot", "pow"}
_THREE = {"fma"}


def library(name: str) -> tuple[str, str, str] | None:
    """A function of the math library: its plain name, and what it takes and gives."""
    known = _MATH | _COMPLEX_MATH
    single = name.endswith("f") and name[:-1] in known
    plain = name[:-1] if single else name
    if plain not in known:
        return None
    real = "float32" if single else "float64"
    if plain not in _COMPLEX_MATH:
        return plain, real, real
    whole = "complex64" if single else "complex128"
    parts = ("cabs", "carg", "cimag", "creal")
    return plain, whole, real if plain in parts else whole

# }}}


# {{{ tokens


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    line: int


_TOKENS = re.compile(r"""
    (?P<space>\s+|//[^\n]*|/\*.*?\*/)
  | (?P<float>(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?[fF]?|\d+[eE][+-]?\d+[fF]?)
  | (?P<int>(?:0|[1-9]\d*)[uUlL]*)(?![\w.])
  | (?P<name>[A-Za-z_]\w*)
  | (?P<mark>\+\+|--|<<=|>>=|[-+*/%&|^]=|<<|>>|<=|>=|==|!=|&&|\|\||->|\#\#
        |[-+*/%<>=!~&|^?:;,.(){}\[\]\#])
""", re.VERBOSE | re.DOTALL)


def _tokens(text: str, line: int = 1) -> list[_Token]:
    out, at = [], 0
    while at < len(text):
        found = _TOKENS.match(text, at)
        if found is None:
            raise NotRead(f"line {line}: {text[at:at + 20].splitlines()[0]!r}")
        if found.lastgroup != "space":
            out.append(_Token(str(found.lastgroup), found.group(), line))
        line += found.group().count("\n")
        at = found.end()
    return out


def _words(text: str) -> list[str]:
    return [token.text for token in _tokens(text.replace("\\\n", "\n"))]


# }}}


# {{{ the lines of the preprocessor

_HEADERS = {"stdint.h", "stdbool.h", "math.h", "complex.h"}
_LIR_HEADERS = _HEADERS | {"limits.h", "stddef.h", "stdlib.h"}
_GCC_OFF = (
    "#if defined(__GNUC__) && !defined(__clang__)\n"
    '#pragma GCC optimize ("fp-contract=off")\n'
    "#endif\n"
)
_GCC_LAST_TILE = (
    "#if defined(__GNUC__) && !defined(__clang__)\n"
    '#pragma GCC diagnostic ignored "-Wstringop-overflow"\n'
    "#endif\n"
)
_C99_OFF = "#pragma STDC FP_CONTRACT OFF\n"


def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + "\n" * text.count("\n", start, end) + text[end:]


def _without_preprocessor(
    text: str, *, allow_lir_syntax: bool = False
) -> tuple[str, set[str], bool]:
    """The text without its ``#`` lines, the names they define, and contraction."""
    allowed_headers = _LIR_HEADERS if allow_lir_syntax else _HEADERS
    known: set[str] = set()
    # Strip the GCC diagnostic pragma emitted for peeled final tiles first,
    # since loopy's preamble ordering can place it inside the floor-div macro block.
    while (at := text.find(_GCC_LAST_TILE)) >= 0:
        text = _blank(text, at, at + len(_GCC_LAST_TILE))
    start = text.find("#define LOOPY_CALL_WITH_INTEGER_TYPES")
    last = "#undef LOOPY_CALL_WITH_INTEGER_TYPES"
    if start >= 0 and (end := text.find(last, start)) >= 0:
        end += len(last)
        if _words(text[start:end]) == _words(_FLOOR_DIV_MACROS):
            text = _blank(text, start, end)
            known = {f"loopy_floor_div_pos_b_int{bits}" for bits in (32, 64)}
    if allow_lir_syntax:
        h_start = text.find("#ifndef LOOPTY_HEAP_ALLOC_HELPERS_DEFINED")
        if h_start >= 0 and (h_end := text.find("#endif", h_start)) >= 0:
            h_end += len("#endif")
            if _words(text[h_start:h_end]) == _words(_HEAP_ALLOC_BLOCK):
                text = _blank(text, h_start, h_end)
                known.add("loopty_heap_alloc")
    off = [part in text for part in (_C99_OFF, _GCC_OFF)]
    for part in (_C99_OFF, _GCC_OFF):
        if (at := text.find(part)) >= 0:
            text = _blank(text, at, at + len(part))
    lines = text.split("\n")
    for number, line in enumerate(lines):
        if not line.lstrip().startswith("#"):
            continue
        include = re.fullmatch(r"\s*#include <([\w.]+)>\s*", line)
        if include is None or include[1] not in allowed_headers:
            raise NotRead(f"line {number + 1}: {line.strip()}")
        lines[number] = ""
    return "\n".join(lines), known, all(off)


# }}}


def read_c(text: str, *, allow_lir_syntax: bool = False) -> Function:
    """The one function a generated file defines, or :class:`NotRead`."""
    text, known, off = _without_preprocessor(
        text, allow_lir_syntax=allow_lir_syntax
    )
    return _Parser(
        _tokens(text), known, allow_lir_syntax=allow_lir_syntax
    ).file(off)


@dataclass
class _Parser:
    tokens: list[_Token]
    helpers: set[str]
    at: int = 0
    allow_lir_syntax: bool = False
    #: What each name in scope stands for.
    scope: dict[str, Param | Table | Var] = field(default_factory=dict)
    #: Verified LIR heap-allocation count temporaries and pending frees.
    heap_counts: dict[str, Expr] = field(default_factory=dict)
    pending_frees: list[str] = field(default_factory=list)

    # {{{ reading tokens

    def peek(self, ahead: int = 0) -> str:
        k = self.at + ahead
        return self.tokens[k].text if k < len(self.tokens) else ""

    @property
    def line(self) -> int:
        k = min(self.at, len(self.tokens) - 1)
        return self.tokens[k].line if self.tokens else 0

    def fail(self, what: str, line: int | None = None) -> NotRead:
        return NotRead(f"line {self.line if line is None else line}: {what}")

    def take(self) -> _Token:
        if self.at >= len(self.tokens):
            raise self.fail("the text ends too early")
        self.at += 1
        return self.tokens[self.at - 1]

    def expect(self, *texts: str) -> None:
        for text in texts:
            if self.peek() != text:
                raise self.fail(f"expected {text!r}, found {self.peek()!r}")
            self.at += 1

    def accept(self, text: str) -> bool:
        if self.peek() == text:
            self.at += 1
            return True
        return False

    def name(self) -> str:
        token = self.take()
        if token.kind != "name" or token.text in _TYPE_WORDS:
            raise self.fail(f"expected a name, found {token.text!r}", token.line)
        return token.text

    # }}}

    # {{{ declarations

    def type(self) -> tuple[str, bool]:
        """A type and whether it is ``const``."""
        words, const = [], False
        while self.peek() in _TYPE_WORDS:
            word = self.take().text
            if word == "const":
                const = True
            else:
                words.append(word)
        spelled = " ".join(words)
        if spelled not in _TYPES:
            raise self.fail(f"the type {spelled or self.peek()!r}")
        return _TYPES[spelled], const

    def declare(self, name: str, meaning: Param | Table | Var) -> None:
        if name in self.scope or name in self.helpers:
            raise self.fail(f"{name} is declared twice")
        self.scope[name] = meaning

    def file(self, off: bool) -> Function:
        tables: list[Table] = []
        while self.peek() == "static":
            if self.peek(1) == "inline":
                self.helper()
            else:
                tables.append(self.table())
        self.expect("void")
        name = self.name()
        params = self.params()
        self.expect("{")
        local = tuple(self.locals())
        body = tuple(self.block())
        if self.pending_frees:
            raise self.fail(f"heap local {self.pending_frees[0]} is never freed")
        if self.at != len(self.tokens):
            raise self.fail(f"{self.peek()!r} after the function {name}")
        return Function(name, params, tuple(tables), local, body, off)

    def helper(self) -> None:
        """A helper function, which must be one of :data:`_HELPERS` word for word."""
        start, line = self.at, self.line
        while self.peek() != "(":
            self.take()
        name = self.tokens[self.at - 1].text
        while self.peek() != "{":
            self.take()
        depth = 0
        while True:
            word = self.take().text
            depth += (word == "{") - (word == "}")
            if not depth:
                break
        found = [token.text for token in self.tokens[start:self.at]]
        for pattern, _, text in _HELPERS:
            match = re.fullmatch(pattern, name)
            if match is None:
                continue
            parts = match.groupdict()
            k = parts.get("k", "")
            base = _BASES.get(k, "")
            s = "f" if k == "float32" else ""
            if found == _words(
                text.format(name=name, base=base, b=parts.get("b"), s=s)
            ):
                self.helpers.add(name)
                return
        if self.allow_lir_syntax:
            lir_spec = _lir_canonical_helper_spec(name)
            if lir_spec is not None and found == _words(lir_spec[3]):
                self.helpers.add(name)
                return
        raise self.fail(f"the helper function {name} is not one the reader knows", line)

    def table(self) -> Table:
        self.expect("static")
        self.accept("const")
        kind, _ = self.type()
        name = self.name()
        self.expect("[")
        size = _whole(self.expression())
        self.expect("]", "=", "{")
        values = []
        while not self.accept("}"):
            value = convert(self.expression(), kind)
            if not isinstance(value, Num):
                raise self.fail(f"an entry of {name} is not a literal of its type")
            values.append(value)
            if self.peek() != "}":
                self.expect(",")
        self.expect(";")
        if size != len(values):
            raise self.fail(f"{name} has {size} cells and {len(values)} values")
        table = Table(name, kind, size, tuple(values))
        self.declare(name, table)
        return table

    def params(self) -> tuple[Param, ...]:
        self.expect("(")
        out: list[Param] = []
        while not self.accept(")"):
            if out:
                self.expect(",")
            kind, const = self.type()
            pointer = self.accept("*")
            if pointer:
                self.accept("__restrict__") or self.expect("restrict")
            param = Param(self.name(), kind, pointer, const)
            is_int_var = (
                kind in RANGES
                and not pointer
                and (const or self.allow_lir_syntax)
            )
            self.declare(
                param.name,
                Var(kind, param.name) if is_int_var else param,
            )
            out.append(param)
        return tuple(out)

    def _heap_size(self) -> Expr:
        """Parse verified ``loopty_dim_to_size`` / ``loopty_checked_mul_size``."""
        fn = self.name()
        if fn == "loopty_dim_to_size":
            self.expect("(")
            expr = self.expression()
            self.expect(")")
            return convert(expr, "int64")
        if fn == "loopty_checked_mul_size":
            self.expect("(")
            a = self._heap_size()
            self.expect(",")
            b = self._heap_size()
            self.expect(")")
            return binary("*", a, b)
        raise self.fail(f"unexpected heap size helper {fn}")

    def locals(self) -> Iterator[Param]:
        """The declarations a function starts with. None has a first value."""
        has_heap = self.allow_lir_syntax and "loopty_heap_alloc" in self.helpers
        while self.peek() in _TYPE_WORDS:
            if has_heap and self.peek() == "const" and self.peek(1) == "size_t":
                self.expect("const", "size_t")
                cname = self.name()
                self.expect("=")
                self.heap_counts[cname] = self._heap_size()
                self.expect(";")
                continue
            mark = self.at
            kind, const = self.type()
            if has_heap and not const and self.accept("*"):
                self.accept("__restrict__") or self.accept("restrict")
                name = self.name()
                self.expect("=", "(")
                cast_kind, _ = self.type()
                self.expect("*", ")", "loopty_heap_alloc", "(")
                if self.peek() in self.heap_counts:
                    size = self.heap_counts[self.take().text]
                else:
                    if self.peek() == "(" and self.peek(1) == "size_t":
                        self.expect("(", "size_t", ")")
                    raw = self.expression()
                    if not isinstance(raw, Num) or raw.type not in RANGES:
                        raise self.fail(f"heap count of {name} is not a constant")
                    size = Num("int64", raw.value)
                self.expect(",", "sizeof", "(")
                sizeof_kind, _ = self.type()
                self.expect(")", ")", ";")
                if cast_kind != kind or sizeof_kind != kind:
                    raise self.fail(f"heap local {name} type mismatch")
                local = Param(name, kind, size=size)
                self.declare(name, local)
                self.pending_frees.append(name)
                yield local
                continue
            name = self.name()
            if const:
                # a loop of one iteration, which belongs to the statements
                self.at = mark
                return
            size = None
            if self.accept("["):
                size = self.expression()
                self.expect("]")
            if self.peek() == "=":
                raise self.fail(f"{name} is given a value where it is declared")
            self.expect(";")
            local = Param(name, kind, size=size)
            self.declare(name, local)
            yield local

    # }}}

    # {{{ statements

    def block(self) -> list[Stmt]:
        """The statements up to a closing brace."""
        out: list[Stmt] = []
        while not self.accept("}"):
            if (
                self.allow_lir_syntax
                and self.pending_frees
                and self.peek() == "free"
                and self.peek(1) == "("
            ):
                self.expect("free", "(")
                fname = self.name()
                self.expect(")", ";")
                if fname not in self.pending_frees:
                    raise self.fail(f"unexpected free({fname})")
                self.pending_frees.remove(fname)
                continue
            if self.peek() in _TYPE_WORDS:
                out.extend(self.once())
                break
            out.append(self.statement())
        return out

    def once(self) -> list[Stmt]:
        """``T const v = e;`` and what follows: a loop of one iteration."""
        line = self.line
        kind, const = self.type()
        name = self.name()
        if not const or kind not in RANGES:
            raise self.fail(f"{name} is declared inside a block", line)
        self.expect("=")
        value = self.expression()
        self.expect(";")
        self.declare(name, Var(kind, name))
        rest = self.block()
        del self.scope[name]
        if self.allow_lir_syntax:
            # LIR emits `const T v = e;` without enclosing `{ ... }` braces;
            # trailing statements that never reference `v` sit outside its 1-iter loop.
            last_use = -1
            for idx, st in enumerate(rest):
                if _stmt_uses_var(st, name):
                    last_use = idx
            if last_use >= 0 and last_use + 1 < len(rest):
                return [
                    Loop(name, kind, value, value, tuple(rest[: last_use + 1]), line),
                    *rest[last_use + 1 :],
                ]
        return [Loop(name, kind, value, value, tuple(rest), line)]

    def body(self) -> tuple[Stmt, ...]:
        return tuple(self.block()) if self.accept("{") else (self.statement(),)

    def statement(self) -> Stmt:
        line, word = self.line, self.peek()
        if word == "for":
            return self.loop()
        if word == "if":
            self.expect("if", "(")
            test = truth(self.expression())
            self.expect(")")
            body = self.body()
            if self.peek() == "else":
                raise self.fail("else")
            return If(test, body, line)
        if word == "{" and self.peek(1) in _TYPE_WORDS:
            self.expect("{")
            (only,) = self.block()
            return only
        if word in _OTHERS:
            raise self.fail(f"the statement {word!r}")
        target = self.unary()
        if not isinstance(target, Read):
            raise self.fail(f"{show(target)} is not something to assign to", line)
        meaning = self.scope[target.name]
        if not isinstance(meaning, Param) or meaning.const:
            raise self.fail(f"{target.name} is constant, and is assigned", line)
        self.expect("=")
        value = convert(self.expression(), target.type)
        self.expect(";")
        return Assign(target, value, line)

    def loop(self) -> Loop:
        line = self.line
        self.expect("for", "(")
        kind, const = self.type()
        if kind not in RANGES or const:
            raise self.fail(f"a loop counter of type {kind}")
        name = self.name()
        self.expect("=")
        low = self.expression()
        self.expect(";")
        self.declare(name, Var(kind, name))
        if not self.allow_lir_syntax:
            self.expect(name, "<=")
            high = self.expression(7)
            self.expect(";", "++", name, ")")
        else:
            self.expect(name)
            if self.accept("<="):
                high = self.expression(7)
            elif self.accept("<"):
                stop = self.expression(7)
                bound_type = usual(kind, stop.type)
                high = binary("-", stop, Num(bound_type, 1))
            else:
                raise self.fail(f"expected '<=' or '<', found {self.peek()!r}")
            self.expect(";")
            if self.accept("++"):
                self.expect(name, ")")
            else:
                self.expect(name, "+=")
                step = self.expression()
                if (
                    not isinstance(step, Num)
                    or step.type not in RANGES
                    or step.value != 1
                ):
                    raise self.fail(f"loop step of {name} is {show(step)}, not 1")
                self.expect(")")
        common = usual(kind, high.type)
        if common not in ("int32", "int64"):
            raise self.fail(f"the bound of {name} is compared as {common}")
        body = self.body()
        del self.scope[name]
        return Loop(name, kind, low, high, body, line)

    # }}}

    # {{{ expressions

    #: The binary operators, the loosest first.
    LEVELS = (
        ("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="),
        ("<", "<=", ">", ">="), ("<<", ">>"), ("+", "-"), ("*", "/", "%"),
    )

    def expression(self, level: int = -1) -> Expr:
        """An expression of operators that bind at least as tightly as ``level``."""
        if level < 0:
            test = self.expression(0)
            if not self.accept("?"):
                return test
            then = self.expression()
            self.expect(":")
            other = self.expression()
            common = then.type if then.type == other.type else usual(
                then.type, other.type
            )
            return Choice(
                common, truth(test), convert(then, common), convert(other, common)
            )
        if level == len(self.LEVELS):
            return self.unary()
        left = self.expression(level + 1)
        while self.peek() in self.LEVELS[level]:
            op = self.take().text
            left = self.apply(op, left, self.expression(level + 1))
        return left

    def apply(self, op: str, a: Expr, b: Expr) -> Expr:
        if op in ("&&", "||"):
            return Op("int32", op, (truth(a), truth(b)))
        common = usual(a.type, b.type)
        if op in ("<<", ">>") or (
            op in ("%", "&", "|", "^") and common not in RANGES
        ):
            raise self.fail(f"{op} on {a.type} and {b.type}")
        if op in ("<", "<=", ">", ">=") and common in COMPLEX:
            raise self.fail(f"{op} on complex values")
        return binary(op, a, b)

    def unary(self) -> Expr:
        token = self.take()
        word = token.text
        if word == "-":
            arg = self.unary()
            if isinstance(arg, Num) and not arg.type.startswith("uint"):
                return Num(arg.type, -arg.value)
            kind = usual(arg.type, arg.type)
            return Op(kind, "neg", (convert(arg, kind),))
        if word == "!":
            return Op("int32", "!", (truth(self.unary()),))
        if word == "(":
            if self.peek() in _TYPE_WORDS:
                kind, _ = self.type()
                self.expect(")")
                return convert(self.unary(), kind)
            inside = self.expression()
            self.expect(")")
            return inside
        if token.kind == "int":
            return self.integer(token)
        if token.kind == "float":
            return _floating(word)
        if token.kind == "name" and word not in _TYPE_WORDS:
            return self.call(word) if self.accept("(") else self.variable(token)
        raise self.fail(f"{word!r} in an expression", token.line)

    def integer(self, token: _Token) -> Num:
        """A decimal literal: the first type of C's list that holds it."""
        digits = token.text.rstrip("uUlL")
        suffix = token.text[len(digits):].lower()
        kinds = {
            "": ("int32", "int64"), "l": ("int64",), "ll": ("int64",),
            "u": ("uint32", "uint64"), "ul": ("uint64",), "lu": ("uint64",),
            "ull": ("uint64",), "llu": ("uint64",),
        }.get(suffix, ())
        for kind in kinds:
            if int(digits) <= RANGES[kind][1]:
                return Num(kind, int(digits))
        raise self.fail(f"the literal {token.text}", token.line)

    def variable(self, token: _Token) -> Expr:
        name = token.text
        if name in ("INFINITY", "NAN") and name not in self.scope:
            return Num("float32", float("inf" if name == "INFINITY" else "nan"))
        meaning = self.scope.get(name)
        if meaning is None:
            raise self.fail(f"{name} is not declared", token.line)
        if isinstance(meaning, Var):
            return meaning
        array = isinstance(meaning, Table) or meaning.pointer or (
            meaning.size is not None
        )
        if not array:
            return Read(meaning.type, name)
        self.expect("[")
        index = self.expression()
        self.expect("]")
        if index.type not in RANGES:
            raise self.fail(f"a subscript of type {index.type}", token.line)
        return Read(meaning.type, name, index)

    def call(self, name: str) -> Expr:
        line, args = self.line, []
        while not self.accept(")"):
            if args:
                self.expect(",")
            args.append(self.expression())
        if name in self.helpers:
            return self.helped(name, args, line)
        known = None if name in self.scope else library(name)
        if known is None:
            raise self.fail(f"the function {name}", line)
        plain, takes, gives = known
        want_arity = 3 if plain in _THREE else (2 if plain in _TWO else 1)
        if len(args) != want_arity:
            raise self.fail(f"{name} of {len(args)} arguments", line)
        return Call(gives, plain, tuple(convert(arg, takes) for arg in args))

    def helped(self, name: str, args: Sequence[Expr], line: int) -> Expr:
        if self.allow_lir_syntax:
            lir_spec = _lir_canonical_helper_spec(name)
            if lir_spec is not None:
                op, kind, arity, _ = lir_spec
                if len(args) != arity:
                    raise self.fail(f"{name} of {len(args)} arguments", line)
                if arity == 1:
                    return Call(kind, op, (convert(args[0], kind),))
                lhs = convert(args[0], kind)
                raw_rhs = args[1]
                if (
                    op in ("<<", ">>")
                    and isinstance(raw_rhs, Cast)
                    and raw_rhs.type == "uint64"
                    and raw_rhs.arg.type == kind
                ):
                    raw_rhs = raw_rhs.arg
                rhs = convert(raw_rhs, kind)
                if op == "min":
                    return Choice(kind, binary("<", lhs, rhs), lhs, rhs)
                if op == "max":
                    return Choice(kind, binary(">", lhs, rhs), lhs, rhs)
                return Op(kind, op, (lhs, rhs))
        if len(args) != 2:
            raise self.fail(f"{name} of {len(args)} arguments", line)
        if name.startswith("loopy_floor_div_pos_b_"):
            kind = name.rpartition("_")[2]
            divisor = convert(args[1], kind)
            if not isinstance(divisor, Num) or divisor.value <= 0:
                raise self.fail(f"{name} by {show(args[1])}", line)
            return Op(kind, "//", (convert(args[0], kind), divisor))
        if name.startswith("loopy_pow_"):
            _, _, kind, exponent = name.split("_")
            return Op(kind, "**", (convert(args[0], kind), _count(args[1], exponent)))
        raw_kind = name.rpartition("_")[2]
        kind = {"i32": "int32", "i64": "int64"}.get(raw_kind, raw_kind)
        op = next(op for pattern, op, _ in _HELPERS if re.fullmatch(pattern, name))
        lhs, rhs = (convert(arg, kind) for arg in args)
        if op == "min":
            return Choice(kind, binary("<", lhs, rhs), lhs, rhs)
        if op == "max":
            return Choice(kind, binary(">", lhs, rhs), lhs, rhs)
        return Op(kind, op, (lhs, rhs))

    # }}}


def _stmt_uses_var(stmt: Stmt, name: str) -> bool:
    """Return True if ``name`` appears anywhere inside ``stmt``."""

    def _expr_uses(node: Expr | None) -> bool:
        if node is None:
            return False
        if isinstance(node, Var):
            return node.name == name
        if isinstance(node, Read):
            return node.name == name or _expr_uses(node.index)
        if isinstance(node, Op | Call):
            return any(_expr_uses(a) for a in node.args)
        if isinstance(node, Cast):
            return _expr_uses(node.arg)
        if isinstance(node, Choice):
            return (
                _expr_uses(node.test)
                or _expr_uses(node.then)
                or _expr_uses(node.other)
            )
        return False

    if isinstance(stmt, Assign):
        return _expr_uses(stmt.target) or _expr_uses(stmt.value)
    if isinstance(stmt, If):
        return _expr_uses(stmt.test) or any(_stmt_uses_var(s, name) for s in stmt.body)
    return (
        _expr_uses(stmt.low)
        or _expr_uses(stmt.high)
        or any(_stmt_uses_var(s, name) for s in stmt.body)
    )


def _count(node: Expr, kind: str) -> Expr:
    """An argument passed as a whole number; a literal such as ``3.0`` is exact."""
    if isinstance(node, Num) and node.type in _FLOATS and node.value == int(node.value):
        node = Num("int64", int(node.value))
    return convert(node, kind)


def truth(node: Expr) -> Expr:
    """``node`` where C asks whether it is zero."""
    if isinstance(node, Op) and node.op in TESTS:
        return node
    return binary("!=", node, Num("int32", 0))


def _floating(text: str) -> Num:
    """A floating literal, rounded once to its type."""
    single = text[-1] in "fF"
    exact = Fraction(text.rstrip("fF"))
    if not single:
        return Num("float64", float(exact))
    near = np.float32(float(exact))
    around = [near, np.nextafter(near, np.float32(np.inf)),
              np.nextafter(near, np.float32(-np.inf))]
    best = min(
        (x for x in around if np.isfinite(x)),
        key=lambda x: (abs(Fraction(float(x)) - exact), int(x.view(np.uint32)) & 1),
        default=near,
    )
    return Num("float32", float(best if np.isfinite(near) else near))


def _whole(node: Expr) -> int:
    """The value of a product of integer literals."""
    if isinstance(node, Num) and node.type in RANGES:
        return node.value
    if isinstance(node, Op) and node.op == "*":
        a, b = map(_whole, node.args)
        return a * b
    raise NotRead(f"{show(node)} is not a constant")


def show(node: Expr) -> str:
    """``node`` as text, for a message."""
    if isinstance(node, Num):
        return str(node.value)
    if isinstance(node, Var):
        return node.name
    if isinstance(node, Read):
        return node.name if node.index is None else f"{node.name}[{show(node.index)}]"
    if isinstance(node, Cast):
        return f"({node.type}) {_inner(node.arg)}"
    if isinstance(node, Choice):
        parts = (node.test, node.then, node.other)
        return "{} ? {} : {}".format(*map(_inner, parts))
    if isinstance(node, Call):
        return f"{node.name}({', '.join(map(show, node.args))})"
    if len(node.args) == 1:
        return f"{'-' if node.op == 'neg' else node.op}{_inner(node.args[0])}"
    return f" {node.op} ".join(map(_inner, node.args))


def _inner(node: Expr) -> str:
    text = show(node)
    return f"({text})" if isinstance(node, Op | Choice | Cast) else text


def parse_alias_comment(text: str) -> dict[str, str]:
    """Parse ``// (c_name is logical_name; ...)`` into ``{logical: c_name}``."""
    out: dict[str, str] = {}
    inner = text.strip().removeprefix("//").strip()
    if inner.startswith("(") and inner.endswith(")"):
        for pair in inner[1:-1].split(";"):
            new_nm, sep, old_nm = pair.strip().partition(" is ")
            if sep:
                out[old_nm.strip()] = new_nm.strip()
    return out


def remap_names(function: Function, mapping: Mapping[str, str]) -> Function:
    """Simultaneously rename declared C identifiers in ``function`` per ``mapping``.

    Refuses with :class:`NotRead` if renaming would merge two distinct declared
    names in ``function`` (preserving injectivity).
    """
    if not mapping:
        return function
    declared = [
        *(p.name for p in function.params),
        *(t.name for t in function.tables),
        *(loc.name for loc in function.locals),
    ]
    mapped = [mapping.get(name, name) for name in declared]
    if len(set(mapped)) != len(set(declared)):
        raise NotRead("identifier remap would collide with an existing declaration")

    def _expr(node: Expr) -> Expr:
        if isinstance(node, Var):
            return Var(node.type, mapping.get(node.name, node.name))
        if isinstance(node, Read):
            idx = None if node.index is None else _expr(node.index)
            return Read(node.type, mapping.get(node.name, node.name), idx)
        if isinstance(node, Op):
            return Op(node.type, node.op, tuple(_expr(a) for a in node.args))
        if isinstance(node, Cast):
            return Cast(node.type, _expr(node.arg))
        if isinstance(node, Choice):
            return Choice(
                node.type, _expr(node.test), _expr(node.then), _expr(node.other)
            )
        if isinstance(node, Call):
            return Call(node.type, node.name, tuple(_expr(a) for a in node.args))
        return node

    def _stmt(stmt: Stmt) -> Stmt:
        if isinstance(stmt, Loop):
            return Loop(
                mapping.get(stmt.var, stmt.var),
                stmt.type,
                _expr(stmt.low),
                _expr(stmt.high),
                tuple(_stmt(s) for s in stmt.body),
                stmt.line,
            )
        if isinstance(stmt, If):
            return If(
                _expr(stmt.test), tuple(_stmt(s) for s in stmt.body), stmt.line
            )
        target = _expr(stmt.target)
        assert isinstance(target, Read)
        return Assign(target, _expr(stmt.value), stmt.line)

    params = tuple(
        Param(
            mapping.get(p.name, p.name),
            p.type,
            p.pointer,
            p.const,
            None if p.size is None else _expr(p.size),
        )
        for p in function.params
    )
    tables = tuple(
        Table(mapping.get(t.name, t.name), t.type, t.size, t.values)
        for t in function.tables
    )
    locals_ = tuple(
        Param(
            mapping.get(loc.name, loc.name),
            loc.type,
            loc.pointer,
            loc.const,
            None if loc.size is None else _expr(loc.size),
        )
        for loc in function.locals
    )
    return Function(
        function.name,
        params,
        tables,
        locals_,
        tuple(_stmt(s) for s in function.body),
        function.contraction_off,
    )
