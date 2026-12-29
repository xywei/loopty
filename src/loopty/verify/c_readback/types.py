# SPDX-License-Identifier: MIT
"""C99 readback IR nodes, exceptions, report, and scalar type rules."""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CReadbackParseError(ValueError):
    """Raised when C99 source uses syntax outside the plain-C99 readback subset."""

    def __init__(self, construct: str, detail: str, line: int) -> None:
        self.construct = construct
        self.detail = detail
        self.line = line
        super().__init__(f"line {line}: {construct}: {detail}")


class CReadbackMismatch(ValueError):
    """Semantic or structural mismatch between parsed C99 and its specification."""

    def __init__(self, kind: str, message: str, line: int | None = None) -> None:
        self.kind = kind
        self.message = message
        self.line = line
        prefix = f"line {line}: " if line is not None else ""
        super().__init__(f"[{kind}] {prefix}{message}")


# ---------------------------------------------------------------------------
# Canonical Readback IR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CParam:
    """One parsed C99 function parameter."""

    name: str
    dtype: str
    is_pointer: bool
    is_const: bool = False
    is_restrict: bool = False
    line: int = 0


@dataclass(frozen=True)
class CConst:
    """Typed scalar constant parsed from C99."""

    value: bool | int | float
    dtype: str


@dataclass(frozen=True)
class CVar:
    """Scalar variable reference (parameter, loop counter, let, or scalar local)."""

    name: str
    dtype: str


@dataclass(frozen=True)
class CLoad:
    """1D indexed load ``buffer[index]``."""

    buffer: str
    index: CExpr
    dtype: str


@dataclass(frozen=True)
class CUnary:
    """Unary operator ``-``, ``!``, or ``~``."""

    op: str
    operand: CExpr
    dtype: str


@dataclass(frozen=True)
class CBinary:
    """Binary operator with exact C99 result dtype.

    ``//`` and ``%`` denote Euclidean floor division and modulus from verified
    ``loopty_floordiv_i64`` / ``loopty_mod_i64`` helpers (or floating ``floor``
    / ``fmod``); ``c_rem`` denotes raw C truncating integer ``%`` so it can
    never silently alias floor modulus.
    """

    op: str
    left: CExpr
    right: CExpr
    dtype: str


@dataclass(frozen=True)
class CSelect:
    """Ternary conditional expression ``cond ? then_expr : else_expr``."""

    cond: CExpr
    then_expr: CExpr
    else_expr: CExpr
    dtype: str


@dataclass(frozen=True)
class CCast:
    """Explicit C99 type cast ``(dtype)(expr)``."""

    dtype: str
    expr: CExpr


@dataclass(frozen=True)
class CCall:
    """Pure scalar ``<math.h>`` / ``<stdlib.h>`` function call."""

    func: str
    args: tuple[CExpr, ...]
    dtype: str


CExpr = CConst | CVar | CLoad | CUnary | CBinary | CSelect | CCast | CCall


@dataclass(frozen=True)
class CAlloc:
    """Local scalar or 1D buffer declaration inside the kernel body."""

    name: str
    dtype: str
    size: CExpr | None = None
    init: CExpr | None = None
    line: int = 0


@dataclass(frozen=True)
class CLet:
    """Immutable local ``const T name = value;`` binding."""

    name: str
    dtype: str
    value: CExpr
    line: int = 0


@dataclass(frozen=True)
class CStore:
    """Scalar or indexed buffer assignment (``=``, ``+=``, ``-=``, ``*=``, ``/=``)."""

    buffer: str
    index: CExpr | None
    op: str | None
    value: CExpr
    line: int = 0


@dataclass(frozen=True)
class CAtomic:
    """Annotated atomic memory update."""

    buffer: str
    index: CExpr
    op: str
    value: CExpr
    result_var: str | None = None
    line: int = 0


@dataclass(frozen=True)
class CLoop:
    """Structured ascending ``for`` loop."""

    var: str
    dtype: str
    start: CExpr
    stop: CExpr
    step: CExpr
    inclusive: bool
    body: tuple[CStmt, ...]
    line: int = 0


@dataclass(frozen=True)
class CIf:
    """Structured ``if`` / ``else`` statement."""

    cond: CExpr
    then_body: tuple[CStmt, ...]
    else_body: tuple[CStmt, ...] = ()
    line: int = 0


@dataclass(frozen=True)
class CBarrier:
    """Annotated barrier marker."""

    scope: str
    line: int = 0


CStmt = CAlloc | CLet | CStore | CAtomic | CLoop | CIf | CBarrier


@dataclass(frozen=True)
class CKernel:
    """Canonical IR parsed from a single standalone C99 kernel file."""

    name: str
    return_type: str | None
    params: tuple[CParam, ...]
    body: tuple[CStmt, ...]
    helpers: frozenset[str] = frozenset()
    fp_contract_off: bool = False


# ---------------------------------------------------------------------------
# Readback Report
# ---------------------------------------------------------------------------

_ALL_CHECKED_PROPERTIES: tuple[str, ...] = (
    "signature",
    "loop_nests",
    "bounds_and_strides",
    "array_subscripts",
    "read_write_sets",
    "reduction_ops",
    "arithmetic_expressions",
    "integer_widths",
)


@dataclass(frozen=True)
class CReadbackReport:
    """Result of reading generated C99 back and verifying it against a spec.

    Attributes:
        name: Kernel name.
        verdict: ``"accepted"``, ``"refused"``, or ``"not read back"``.
        evidence_label: Explicit evidence status: ``"readback-checked"`` when
            accepted, ``"refused"`` when a discrepancy was detected, or
            ``"not read back"`` when the target or C construct is outside the
            plain-C99 readback subset.
        backend: Which C99 readback path produced the report (``"lir-c99"``,
            ``"loopy-c99"``, or a non-C target name).
        reason: Human-readable summary when not accepted.
        mismatches: All structured mismatch diagnostics collected during checks.
        not_read_construct: Named construct that caused ``"not read back"``.
        read_buffers: Sorted names of buffers read by the parsed C kernel.
        written_buffers: Sorted names of buffers written by the parsed C kernel.
        loop_vars: Ordered loop induction variables encountered in the C kernel.
        reduction_ops: Sorted reduction combine operators found in the C kernel.
        statement_count: Number of checked statements.
        checked_properties: Names of properties checked by readback.
        needs: Additional caller-level preconditions (for example integer
            overflow side conditions on caller scalars).
        parsed: Parsed :class:`CKernel` when available (hidden from ``repr``).
    """

    name: str
    verdict: str
    evidence_label: str
    backend: str = "lir-c99"
    reason: str = ""
    mismatches: tuple[str, ...] = ()
    not_read_construct: str = ""
    read_buffers: tuple[str, ...] = ()
    written_buffers: tuple[str, ...] = ()
    loop_vars: tuple[str, ...] = ()
    reduction_ops: tuple[str, ...] = ()
    statement_count: int = 0
    checked_properties: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    parsed: CKernel | None = field(default=None, repr=False)

    @property
    def accepted(self) -> bool:
        """Whether generated C99 was read back and verified against the spec."""
        return self.verdict == "accepted"

    @property
    def refused(self) -> bool:
        """Whether generated C99 contradicted the specification."""
        return self.verdict == "refused"

    def __str__(self) -> str:
        if self.accepted:
            parts = [
                f"C readback [{self.evidence_label}] ({self.backend}): "
                f"{self.statement_count} statements"
            ]
            if self.loop_vars:
                parts.append(f"loops=({', '.join(self.loop_vars)})")
            if self.read_buffers:
                parts.append(f"reads=({', '.join(self.read_buffers)})")
            if self.written_buffers:
                parts.append(f"writes=({', '.join(self.written_buffers)})")
            if self.reduction_ops:
                parts.append(f"reductions=({', '.join(self.reduction_ops)})")
            if self.needs:
                parts.append(f"needs=({'; '.join(self.needs)})")
            return ", ".join(parts)
        detail = self.reason or ("; ".join(self.mismatches) if self.mismatches else "")
        return f"C readback [{self.evidence_label}] ({self.backend}): {detail}"


# ---------------------------------------------------------------------------
# C99 Type Table & Rules
# ---------------------------------------------------------------------------

_INT_WIDTHS: dict[str, tuple[int, bool]] = {
    # scalar -> (bit_width, is_signed)
    "bool": (1, False),
    "i8": (8, True),
    "u8": (8, False),
    "i16": (16, True),
    "u16": (16, False),
    "i32": (32, True),
    "u32": (32, False),
    "i64": (64, True),
    "u64": (64, False),
}

_FLOAT_SCALARS = frozenset({"f32", "f64"})
_INT_SCALARS = frozenset(_INT_WIDTHS.keys()) - {"bool"}

#: Exact allowed C99 scalar type spellings -> canonical scalar name.
_C_TYPE_MAP: dict[tuple[str, ...], str] = {
    ("bool",): "bool",
    ("_Bool",): "bool",
    ("int8_t",): "i8",
    ("signed", "char"): "i8",
    ("uint8_t",): "u8",
    ("unsigned", "char"): "u8",
    ("int16_t",): "i16",
    ("short",): "i16",
    ("signed", "short"): "i16",
    ("uint16_t",): "u16",
    ("unsigned", "short"): "u16",
    ("int32_t",): "i32",
    ("int",): "i32",
    ("signed", "int"): "i32",
    ("uint32_t",): "u32",
    ("unsigned", "int"): "u32",
    ("unsigned",): "u32",
    ("int64_t",): "i64",
    ("long",): "i64",
    ("long", "int"): "i64",
    ("long", "long"): "i64",
    ("long", "long", "int"): "i64",
    ("signed", "long"): "i64",
    ("signed", "long", "long"): "i64",
    ("ptrdiff_t",): "i64",
    ("uint64_t",): "u64",
    ("unsigned", "long"): "u64",
    ("unsigned", "long", "int"): "u64",
    ("unsigned", "long", "long"): "u64",
    ("unsigned", "long", "long", "int"): "u64",
    ("size_t",): "u64",
    ("float",): "f32",
    ("double",): "f64",
}

_TYPE_START_WORDS: frozenset[str] = frozenset(
    w for words in _C_TYPE_MAP for w in words
) | frozenset({"const", "void", "char"})


def _usual_arith_type(left: str, right: str) -> str:
    """C99 usual arithmetic conversions on canonical scalar types."""
    if left == "f64" or right == "f64":
        return "f64"
    if left == "f32" or right == "f32":
        return "f32"

    # Integer promotion: narrower than int32 promotes to int32.
    def promote(t: str) -> str:
        bits, _signed = _INT_WIDTHS.get(t, (32, True))
        return "i32" if bits < 32 else t

    a = promote(left)
    b = promote(right)
    if a == b:
        return a
    ab, asgn = _INT_WIDTHS[a]
    bb, bsgn = _INT_WIDTHS[b]
    if asgn == bsgn:
        return a if ab >= bb else b
    if not asgn and ab >= bb:
        return a
    if not bsgn and bb >= ab:
        return b
    if asgn and ab > bb:
        return a
    if bsgn and bb > ab:
        return b
    return "u64" if max(ab, bb) == 64 else "u32"
