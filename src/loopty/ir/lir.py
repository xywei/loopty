# SPDX-License-Identifier: MIT
"""Structured Lowered IR (LIR) dialect, verifier, Term lowering, and C99 emitter.

Phase 2 IR foundation of Architecture RFC #971 (``Term -> Schedule -> LIR``):

- **Structured imperative dialect** (MLIR ``scf``-style): frozen dataclasses
  for typed parameters, scoped allocations, immutable ``LIRLet`` bindings,
  stores, atomics, structured ``LIRFor`` loops (with parallelism, unrolling,
  and SIMD vector-lane metadata), ``LIRIf`` conditionals (with uniformity
  annotations), ``LIRBarrier`` fences, and ``LIRKernel`` containers.
- **Structural verifier** (:func:`verify_lir`): checks defined-before-use for
  variables and buffers, rank/shape and dtype consistency, address-space
  compatibility, non-zero positive loop steps, and barrier placement validity
  (rejecting barriers inside non-uniform / divergent conditionals).
- **Direct ``Term -> LIR`` lowering** (:func:`lower_term_to_lir`): lowers
  affine/dense :class:`~loopty.ir.term.Term` kernels (nested loops, loads,
  stores, scalar/reduction accumulations, conditionals) to :class:`LIRKernel`
  with **zero** ``loopy`` imports.
- **Dependency-free C99 emitter** (:func:`emit_c`): emits clean, readable,
  standalone C99 directly from :class:`LIRKernel` (proving end-to-end
  ``Term -> LIR -> C`` with zero ``loopy`` coupling).
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.arena import NodeId, TermArena
    from loopty.ir.term import Term

__all__ = [
    "BOOL",
    "C64",
    "C128",
    "COMPLEX64",
    "COMPLEX128",
    "F32",
    "F64",
    "I32",
    "I64",
    "U32",
    "U64",
    "AddressSpace",
    "LIRAffineRegion",
    "LIRAlloc",
    "LIRArg",
    "LIRAtomic",
    "LIRBarrier",
    "LIRBinary",
    "LIRBufferSlice",
    "LIRCall",
    "LIRCallStmt",
    "LIRCast",
    "LIRConst",
    "LIRExpr",
    "LIRFor",
    "LIRIf",
    "LIRKernel",
    "LIRKernelCall",
    "LIRLet",
    "LIRLoad",
    "LIRParam",
    "LIRReturn",
    "LIRSelect",
    "LIRStmt",
    "LIRStore",
    "LIRType",
    "LIRUnary",
    "LIRVar",
    "LIRWhile",
    "arena_expr_to_lir",
    "emit_c",
    "is_affine_expr",
    "is_affine_region",
    "lower_term_to_lir",
    "lower_transformed_term_to_lir",
    "optimize_lir",
    "verify_lir",
]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REGION_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.+]*$")

_VALID_SCALARS = frozenset(
    {"f32", "f64", "i32", "i64", "u32", "u64", "bool", "complex64", "complex128"}
)
_SCALAR_ALIASES: dict[str, str] = {
    "c64": "complex64",
    "c128": "complex128",
}
_FLOAT_SCALARS = frozenset({"f32", "f64"})
_COMPLEX_SCALARS = frozenset({"complex64", "complex128"})
_INT_SCALARS = frozenset({"i32", "i64", "u32", "u64"})
_SIGNED_INT_SCALARS = frozenset({"i32", "i64"})

_SCALAR_TO_C: dict[str, str] = {
    "f32": "float",
    "f64": "double",
    "i32": "int32_t",
    "i64": "int64_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "bool": "bool",
    "complex64": "float",
    "complex128": "double",
}

_SCALAR_BYTES: dict[str, int] = {
    "f32": 4,
    "f64": 8,
    "i32": 4,
    "i64": 8,
    "u32": 4,
    "u64": 8,
    "bool": 1,
    "complex64": 8,
    "complex128": 16,
}

_VALID_UNARY_OPS = frozenset(
    {"-", "!", "~", "conj", "real", "imag", "cabs", "cexp", "cexp_i"}
)
_ARITH_BINARY_OPS = frozenset({"+", "-", "*", "/", "//", "%", "min", "max", "pow"})
_COMPLEX_ARITH_BINARY_OPS = frozenset({"+", "-", "*", "/"})
_CMP_BINARY_OPS = frozenset({"==", "!=", "<", "<=", ">", ">="})
_COMPLEX_CMP_BINARY_OPS = frozenset({"==", "!="})
_LOGIC_BINARY_OPS = frozenset({"&&", "||"})
_VALID_BINARY_OPS = _ARITH_BINARY_OPS | _CMP_BINARY_OPS | _LOGIC_BINARY_OPS
_VALID_ATOMIC_OPS = frozenset({"add", "min", "max", "and", "or", "xor", "xchg"})
_VALID_STORE_OPS = frozenset({"+", "-", "*", "/"})


class AddressSpace(Enum):
    """Memory address space for LIR buffers, allocations, and barriers."""

    GLOBAL = "global"
    SHARED = "shared"
    PRIVATE = "private"
    CONSTANT = "constant"


@dataclass(frozen=True)
class LIRType:
    """Scalar or fixed-width vector type in the LIR dialect."""

    scalar: str
    lanes: int = 1

    def __post_init__(self) -> None:
        norm = _SCALAR_ALIASES.get(self.scalar, self.scalar)
        if norm != self.scalar:
            object.__setattr__(self, "scalar", norm)
        if self.scalar not in _VALID_SCALARS:
            raise ValueError(
                f"Unsupported LIR scalar type {self.scalar!r}; "
                f"expected one of {sorted(_VALID_SCALARS)}"
            )
        if (
            not isinstance(self.lanes, int)
            or isinstance(self.lanes, bool)
            or self.lanes < 1
        ):
            raise ValueError(
                f"LIRType lanes must be a positive int, got {self.lanes!r}"
            )

    @property
    def is_float(self) -> bool:
        return self.scalar in _FLOAT_SCALARS

    @property
    def is_complex(self) -> bool:
        return self.scalar in _COMPLEX_SCALARS

    @property
    def component_type(self) -> LIRType:
        """Underlying real scalar type for complex types (or ``self`` otherwise)."""
        if self.scalar == "complex64":
            return LIRType("f32", self.lanes)
        if self.scalar == "complex128":
            return LIRType("f64", self.lanes)
        return self

    @property
    def is_int(self) -> bool:
        return self.scalar in _INT_SCALARS

    @property
    def is_signed(self) -> bool:
        return (
            self.scalar in _SIGNED_INT_SCALARS or self.is_float or self.is_complex
        )

    @property
    def is_bool(self) -> bool:
        return self.scalar == "bool"

    @property
    def is_vector(self) -> bool:
        return self.lanes > 1

    @property
    def c_type(self) -> str:
        return _SCALAR_TO_C[self.scalar]

    @property
    def byte_width(self) -> int:
        return _SCALAR_BYTES[self.scalar] * self.lanes

    def with_lanes(self, lanes: int) -> LIRType:
        return LIRType(self.scalar, lanes)

    @classmethod
    def f32(cls, lanes: int = 1) -> LIRType:
        return cls("f32", lanes)

    @classmethod
    def f64(cls, lanes: int = 1) -> LIRType:
        return cls("f64", lanes)

    @classmethod
    def i32(cls, lanes: int = 1) -> LIRType:
        return cls("i32", lanes)

    @classmethod
    def i64(cls, lanes: int = 1) -> LIRType:
        return cls("i64", lanes)

    @classmethod
    def u32(cls, lanes: int = 1) -> LIRType:
        return cls("u32", lanes)

    @classmethod
    def u64(cls, lanes: int = 1) -> LIRType:
        return cls("u64", lanes)

    @classmethod
    def bool_(cls, lanes: int = 1) -> LIRType:
        return cls("bool", lanes)

    @classmethod
    def complex64(cls, lanes: int = 1) -> LIRType:
        return cls("complex64", lanes)

    @classmethod
    def complex128(cls, lanes: int = 1) -> LIRType:
        return cls("complex128", lanes)

    @classmethod
    def c64(cls, lanes: int = 1) -> LIRType:
        return cls("complex64", lanes)

    @classmethod
    def c128(cls, lanes: int = 1) -> LIRType:
        return cls("complex128", lanes)

    @classmethod
    def from_dtype(cls, dtype: Any) -> LIRType:
        """Convert a Loopty/Lanky sort, NumPy dtype, or string into :class:`LIRType`."""
        if isinstance(dtype, LIRType):
            return dtype
        if isinstance(dtype, str):
            norm = dtype.strip().lower()
            aliases = {
                "float32": "f32",
                "float64": "f64",
                "double": "f64",
                "float": "f32",
                "int32": "i32",
                "int64": "i64",
                "uint32": "u32",
                "uint64": "u64",
                "real": "f64",
                "int": "i64",
                "nat": "i64",
                "bool": "bool",
                "bool_": "bool",
                "complex64": "complex64",
                "c64": "complex64",
                "complex128": "complex128",
                "c128": "complex128",
                "complex": "complex128",
            }
            return cls(aliases.get(norm, norm))
        # NumPy scalar class or dtype object.
        if hasattr(dtype, "name") and isinstance(dtype.name, str):
            name = dtype.name
            if name in ("Real",):
                return F64
            if name in ("Complex",):
                return C128
            if name in ("Int", "Nat"):
                return I64
            if name in ("Bool",):
                return BOOL
            mapping = {
                "float32": F32,
                "float64": F64,
                "int32": I32,
                "int64": I64,
                "uint32": U32,
                "uint64": U64,
                "bool": BOOL,
                "complex64": C64,
                "complex128": C128,
            }
            if name in mapping:
                return mapping[name]
        # Unwrap lanky Refined types (T & prop) to their base sort.
        if not isinstance(dtype, type):
            base = getattr(dtype, "base", None)
            if base is not None and base is not dtype:
                return cls.from_dtype(base)
        # Loopty Fin[...], Distinct[...], or Python builtin types.
        cls_name = type(dtype).__name__
        if cls_name in ("Fin", "FinType", "Distinct", "IndexSort"):
            return I32
        if dtype is float:
            return F64
        if dtype is complex:
            return C128
        if dtype is int:
            return I64
        if dtype is bool:
            return BOOL
        if isinstance(dtype, type):
            type_name = getattr(dtype, "__name__", "")
            if type_name:
                try:
                    return cls.from_dtype(type_name)
                except ValueError:
                    pass
        if hasattr(dtype, "dtype"):
            return cls.from_dtype(dtype.dtype)
        raise TypeError(f"Cannot map dtype {dtype!r} to LIRType")


F32 = LIRType("f32")
F64 = LIRType("f64")
I32 = LIRType("i32")
I64 = LIRType("i64")
U32 = LIRType("u32")
U64 = LIRType("u64")
BOOL = LIRType("bool")
C64 = LIRType("complex64")
C128 = LIRType("complex128")
COMPLEX64 = C64
COMPLEX128 = C128


def _coerce_lir_type(dtype: LIRType | str) -> LIRType:
    """Accept :class:`LIRType` or string dtype alias (e.g. ``'complex128'``)."""
    if isinstance(dtype, LIRType):
        return dtype
    return LIRType.from_dtype(dtype)


# ---------------------------------------------------------------------------
# LIR Expressions (pure value-level IR)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LIRConst:
    """Typed literal constant."""

    value: bool | int | float | complex | tuple[int | float, int | float]
    dtype: LIRType

    def __post_init__(self) -> None:
        dt = _coerce_lir_type(self.dtype)
        object.__setattr__(self, "dtype", dt)
        if dt.is_complex:
            v = self.value
            if isinstance(v, tuple) and len(v) == 2:
                object.__setattr__(self, "value", complex(float(v[0]), float(v[1])))
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                object.__setattr__(self, "value", complex(float(v), 0.0))


@dataclass(frozen=True)
class LIRVar:
    """Reference to a scalar variable (parameter, loop index, let, or scalar alloc)."""

    name: str
    dtype: LIRType = I64

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))


@dataclass(frozen=True)
class LIRUnary:
    """Unary arithmetic or logical operation."""

    op: str
    operand: LIRExpr
    dtype: LIRType

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))


@dataclass(frozen=True)
class LIRBinary:
    """Binary arithmetic, comparison, or logical operation."""

    op: str
    left: LIRExpr
    right: LIRExpr
    dtype: LIRType

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))


@dataclass(frozen=True)
class LIRSelect:
    """Value-level ternary conditional ``then_val if cond else else_val``."""

    cond: LIRExpr
    then_val: LIRExpr
    else_val: LIRExpr
    dtype: LIRType

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))


@dataclass(frozen=True)
class LIRLoad:
    """Typed read from a buffer in an explicit :class:`AddressSpace`."""

    buffer: str
    indices: tuple[LIRExpr, ...]
    dtype: LIRType
    address_space: AddressSpace = AddressSpace.GLOBAL

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))


@dataclass(frozen=True)
class LIRCall:
    """Call to a pure math/intrinsic function."""

    func: str
    args: tuple[LIRExpr, ...]
    dtype: LIRType

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))


@dataclass(frozen=True)
class LIRCast:
    """Explicit scalar/vector type conversion."""

    expr: LIRExpr
    dtype: LIRType

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))


LIRExpr = (
    LIRConst | LIRVar | LIRUnary | LIRBinary | LIRSelect | LIRLoad | LIRCall | LIRCast
)


def _coerce_index_expr(value: LIRExpr | int) -> LIRExpr:
    """Allow plain Python ints in loop bounds and shapes by wrapping as ``i64``."""
    if isinstance(value, int) and not isinstance(value, bool):
        return LIRConst(value, I64)
    return value


# ---------------------------------------------------------------------------
# LIR Statements & Kernel Container (MLIR scf-style)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LIRParam:
    """Kernel parameter: scalar if ``shape == ()``, buffer if ``shape`` is non-empty."""

    name: str
    dtype: LIRType
    shape: tuple[LIRExpr, ...] = ()
    address_space: AddressSpace = AddressSpace.GLOBAL
    readonly: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))
        coerced = tuple(_coerce_index_expr(s) for s in self.shape)
        object.__setattr__(self, "shape", coerced)

    @property
    def is_buffer(self) -> bool:
        return len(self.shape) > 0


#: Convenient alias for :class:`LIRParam`.
LIRArg = LIRParam


@dataclass(frozen=True)
class LIRAlloc:
    """Scoped allocation (scalar local when ``shape == ()``, array otherwise)."""

    name: str
    dtype: LIRType
    shape: tuple[LIRExpr, ...] = ()
    address_space: AddressSpace = AddressSpace.PRIVATE
    init: LIRExpr | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))
        coerced = tuple(_coerce_index_expr(s) for s in self.shape)
        object.__setattr__(self, "shape", coerced)

    @property
    def is_buffer(self) -> bool:
        return len(self.shape) > 0


@dataclass(frozen=True)
class LIRLet:
    """Immutable lexical value binding ``const name = value``."""

    name: str
    value: LIRExpr
    dtype: LIRType | None = None

    def __post_init__(self) -> None:
        if self.dtype is not None:
            object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))

    @property
    def resolved_dtype(self) -> LIRType:
        return self.value.dtype if self.dtype is None else self.dtype


@dataclass(frozen=True)
class LIRStore:
    """Typed write to a buffer cell or scalar allocation."""

    buffer: str
    indices: tuple[LIRExpr, ...]
    value: LIRExpr
    address_space: AddressSpace = AddressSpace.GLOBAL
    op: str | None = None


@dataclass(frozen=True)
class LIRAtomic:
    """Atomic read-modify-write on a ``GLOBAL`` or ``SHARED`` buffer cell."""

    op: str
    buffer: str
    indices: tuple[LIRExpr, ...]
    value: LIRExpr
    address_space: AddressSpace = AddressSpace.GLOBAL
    result_var: str | None = None


@dataclass(frozen=True)
class LIRFor:
    """Structured counted loop ``for var in range(start, stop, step)``."""

    var: str
    start: LIRExpr
    stop: LIRExpr
    step: LIRExpr = LIRConst(1, I64)
    body: tuple[LIRStmt, ...] = ()
    parallel: bool = False
    unroll: int | None = None
    vector_lanes: int = 1
    schedule_policy: str | None = None
    schedule_chunk: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _coerce_index_expr(self.start))
        object.__setattr__(self, "stop", _coerce_index_expr(self.stop))
        object.__setattr__(self, "step", _coerce_index_expr(self.step))
        object.__setattr__(self, "body", tuple(self.body))


@dataclass(frozen=True)
class LIRIf:
    """Structured conditional branch with explicit control-flow uniformity flag."""

    cond: LIRExpr
    then_body: tuple[LIRStmt, ...] = ()
    else_body: tuple[LIRStmt, ...] = ()
    uniform: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "then_body", tuple(self.then_body))
        object.__setattr__(self, "else_body", tuple(self.else_body))


@dataclass(frozen=True)
class LIRWhile:
    """Structured data-dependent loop ``while (cond) { body }`` (MLIR scf.while).

    Enables non-affine control flow inside LIR (adaptive tree stack walks,
    iterative convergence loops, dynamic CSR traversals). Optional ``max_iters``
    imposes a trip-count upper bound guard.
    """

    cond: LIRExpr
    body: tuple[LIRStmt, ...] = ()
    max_iters: LIRExpr | None = None
    name: str | None = None
    uniform: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", tuple(self.body))
        if self.max_iters is not None:
            object.__setattr__(
                self, "max_iters", _coerce_index_expr(self.max_iters)
            )


@dataclass(frozen=True)
class LIRBufferSlice:
    """Pointer slice ``buffer + offset`` passed to an inner :class:`LIRKernelCall`.

    Supports two forms:
    - Leading-axis slice ``buffer[i0, i1, :, ...]`` via ``indices=(i0, i1)``,
      where the flat element offset is computed from the buffer's trailing shape.
    - Explicit flat element offset ``buffer + offset`` via ``offset=expr``
      (with optional ``extent`` tuple describing the callee's expected slice shape).
    """

    buffer: str
    offset: LIRExpr = LIRConst(0, I64)
    indices: tuple[LIRExpr, ...] = ()
    extent: tuple[LIRExpr, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "offset", _coerce_index_expr(self.offset))
        object.__setattr__(
            self, "indices", tuple(_coerce_index_expr(i) for i in self.indices)
        )
        object.__setattr__(
            self, "extent", tuple(_coerce_index_expr(e) for e in self.extent)
        )


@dataclass(frozen=True)
class LIRKernelCall:
    """Statement-level call to an outlined sub-kernel or helper routine.

    Unlike :class:`LIRCall` (pure value-level math/intrinsic expression),
    :class:`LIRKernelCall` invokes a callable from enclosing structured LIR
    control flow and passes buffer references (by name ``str`` or
    :class:`LIRBufferSlice`) alongside scalar :class:`LIRExpr` arguments.
    """

    callee: str
    args: tuple[LIRExpr | str | LIRBufferSlice, ...] = ()
    result: str | None = None
    result_dtype: LIRType | None = None
    is_outlined_region: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))
        if self.result_dtype is not None:
            object.__setattr__(
                self, "result_dtype", _coerce_lir_type(self.result_dtype)
            )


#: Convenient alias for statement-level kernel/routine calls.
LIRCallStmt = LIRKernelCall


@dataclass(frozen=True)
class LIRAffineRegion:
    """Explicitly marked affine or anchored sub-region within an :class:`LIRKernel`.

    Models an MLIR ``affine.execute_region``-style structured region whose body
    contains strictly quasi-affine loops, conditions, and buffer accesses
    eligible for outlining and specialization by an affine peer backend, or an
    explicit math-body anchor (``with region("name"):`` or ``# @label: name``)
    awaiting structural shaping.
    """

    name: str
    body: tuple[LIRStmt, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    anchor_kind: str = "region"

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", tuple(self.body))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "params", tuple(self.params))


@dataclass(frozen=True)
class LIRBarrier:
    """Execution and memory barrier over ``SHARED`` or ``GLOBAL`` address space."""

    scope: AddressSpace = AddressSpace.SHARED


@dataclass(frozen=True)
class LIRReturn:
    """Structured return statement ``return [value];``."""

    value: LIRExpr | None = None


LIRStmt = (
    LIRAlloc
    | LIRLet
    | LIRStore
    | LIRAtomic
    | LIRFor
    | LIRWhile
    | LIRIf
    | LIRBarrier
    | LIRKernelCall
    | LIRAffineRegion
    | LIRReturn
)


@dataclass(frozen=True)
class LIRKernel:
    """Top-level structured imperative kernel in the LIR dialect."""

    name: str
    params: tuple[LIRParam, ...]
    body: tuple[LIRStmt, ...]
    return_type: LIRType | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", tuple(self.params))
        object.__setattr__(self, "body", tuple(self.body))
        if self.return_type is not None:
            object.__setattr__(
                self, "return_type", _coerce_lir_type(self.return_type)
            )


# ---------------------------------------------------------------------------
# Structural Verifier: verify_lir(kernel) -> list[str]
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BufferInfo:
    dtype: LIRType
    rank: int
    address_space: AddressSpace
    readonly: bool
    is_scalar_alloc: bool = False


def verify_lir(kernel: LIRKernel) -> list[str]:
    """Structurally verify an :class:`LIRKernel` and return all diagnostic errors.

    Returns an empty list when the kernel satisfies every LIR invariant:
    1. Valid kernel/parameter names without duplicates.
    2. All variables and buffers are defined in lexical scope before use.
    3. Address-space consistency across loads, stores, atomics, and barriers.
    4. Non-zero positive loop steps, valid unroll/vector-lane metadata, integer bounds.
    5. No :class:`LIRBarrier` inside non-uniform (divergent) :class:`LIRIf`.
    6. Consistent scalar/vector types and buffer ranks.
    """
    errors: list[str] = []

    if not _IDENT_RE.match(kernel.name):
        errors.append(f"Invalid kernel name: {kernel.name!r}")
    if kernel.return_type is not None and kernel.return_type.is_complex:
        errors.append(
            f"Kernel {kernel.name!r}: complex return type "
            f"{kernel.return_type.scalar!r} "
            "is not supported; pass an output buffer parameter instead"
        )

    defined_vars: dict[str, LIRType] = {}
    defined_buffers: dict[str, _BufferInfo] = {}
    seen_params: set[str] = set()
    uninit_local_bufs: set[str] = set()
    read_local_bufs: set[str] = set()
    written_local_bufs: set[str] = set()

    # Pass 1: register all scalar parameters so buffer shapes can reference them.
    for param in kernel.params:
        if not _IDENT_RE.match(param.name):
            errors.append(f"Invalid parameter name: {param.name!r}")
        if param.name in seen_params:
            errors.append(f"Duplicate parameter name: {param.name!r}")
        seen_params.add(param.name)

        if not param.is_buffer:
            defined_vars[param.name] = param.dtype
        else:
            if param.address_space is AddressSpace.PRIVATE:
                errors.append(
                    f"Buffer parameter {param.name!r} cannot use PRIVATE address space"
                )
            readonly = param.readonly or param.address_space is AddressSpace.CONSTANT
            defined_buffers[param.name] = _BufferInfo(
                dtype=param.dtype,
                rank=len(param.shape),
                address_space=param.address_space,
                readonly=readonly,
            )

    def check_expr(
        expr: LIRExpr,
        vars_scope: Mapping[str, LIRType],
        bufs_scope: Mapping[str, _BufferInfo],
        ctx: str,
    ) -> LIRType:
        if isinstance(expr, LIRConst):
            if expr.dtype.is_bool and not isinstance(expr.value, bool):
                errors.append(
                    f"{ctx}: bool LIRConst holds non-bool value {expr.value!r}"
                )
            elif expr.dtype.is_complex:
                if isinstance(expr.value, bool) or not isinstance(
                    expr.value, (int, float, complex)
                ):
                    errors.append(
                        f"{ctx}: complex LIRConst holds invalid value {expr.value!r}"
                    )
            elif isinstance(expr.value, complex):
                errors.append(
                    f"{ctx}: non-complex {expr.dtype.scalar} LIRConst holds complex "
                    f"value {expr.value!r}"
                )
            return expr.dtype

        if isinstance(expr, LIRVar):
            if expr.name not in vars_scope:
                errors.append(f"{ctx}: use of undefined variable {expr.name!r}")
                return expr.dtype
            declared = vars_scope[expr.name]
            if declared.scalar != expr.dtype.scalar:
                errors.append(
                    f"{ctx}: variable {expr.name!r} has declared type "
                    f"{declared.scalar}, used as {expr.dtype.scalar}"
                )
            return declared

        if isinstance(expr, LIRUnary):
            if expr.op not in _VALID_UNARY_OPS:
                errors.append(f"{ctx}: invalid unary op {expr.op!r}")
            op_ty = check_expr(expr.operand, vars_scope, bufs_scope, ctx)
            if expr.op == "!" and not op_ty.is_bool:
                errors.append(
                    f"{ctx}: logical '!' requires bool operand, got {op_ty.scalar}"
                )
            elif expr.op == "~" and (op_ty.is_float or op_ty.is_complex):
                errors.append(
                    f"{ctx}: bitwise '~' requires integer/bool operand, "
                    f"got {op_ty.scalar}"
                )
            elif expr.op == "conj":
                if not op_ty.is_complex:
                    errors.append(
                        f"{ctx}: 'conj' requires complex operand, got {op_ty.scalar}"
                    )
                elif expr.dtype.scalar != op_ty.scalar:
                    errors.append(
                        f"{ctx}: 'conj' result type {expr.dtype.scalar} must match "
                        f"operand type {op_ty.scalar}"
                    )
            elif expr.op in ("real", "imag", "cabs"):
                if not op_ty.is_complex:
                    errors.append(
                        f"{ctx}: {expr.op!r} requires complex operand, "
                        f"got {op_ty.scalar}"
                    )
                elif expr.dtype.scalar != op_ty.component_type.scalar:
                    errors.append(
                        f"{ctx}: {expr.op!r} on {op_ty.scalar} must have result type "
                        f"{op_ty.component_type.scalar}, got {expr.dtype.scalar}"
                    )
            elif expr.op == "cexp":
                if op_ty.is_complex:
                    if expr.dtype.scalar != op_ty.scalar:
                        errors.append(
                            f"{ctx}: 'cexp' on {op_ty.scalar} must return "
                            f"{op_ty.scalar}, got {expr.dtype.scalar}"
                        )
                elif op_ty.is_float:
                    expected = C64 if op_ty == F32 else C128
                    if expr.dtype.scalar != expected.scalar:
                        errors.append(
                            f"{ctx}: 'cexp' on {op_ty.scalar} must return "
                            f"{expected.scalar}, got {expr.dtype.scalar}"
                        )
                else:
                    errors.append(
                        f"{ctx}: 'cexp' requires complex or float operand, "
                        f"got {op_ty.scalar}"
                    )
            elif expr.op == "cexp_i":
                if op_ty.is_float:
                    expected = C64 if op_ty == F32 else C128
                    if expr.dtype.scalar != expected.scalar:
                        errors.append(
                            f"{ctx}: 'cexp_i' on {op_ty.scalar} must return "
                            f"{expected.scalar}, got {expr.dtype.scalar}"
                        )
                elif op_ty.is_complex:
                    if expr.dtype.scalar != op_ty.scalar:
                        errors.append(
                            f"{ctx}: 'cexp_i' on {op_ty.scalar} must return "
                            f"{op_ty.scalar}, got {expr.dtype.scalar}"
                        )
                else:
                    errors.append(
                        f"{ctx}: 'cexp_i' requires float or complex operand, "
                        f"got {op_ty.scalar}"
                    )
            elif expr.op == "-" and op_ty.is_complex:
                if expr.dtype.scalar != op_ty.scalar:
                    errors.append(
                        f"{ctx}: unary '-' on {op_ty.scalar} must return "
                        f"{op_ty.scalar}, got {expr.dtype.scalar}"
                    )
            return expr.dtype

        if isinstance(expr, LIRBinary):
            if expr.op not in _VALID_BINARY_OPS:
                errors.append(f"{ctx}: invalid binary op {expr.op!r}")
            lty = check_expr(expr.left, vars_scope, bufs_scope, ctx)
            rty = check_expr(expr.right, vars_scope, bufs_scope, ctx)
            if expr.op in _LOGIC_BINARY_OPS:
                if not lty.is_bool or not rty.is_bool:
                    errors.append(
                        f"{ctx}: logical op {expr.op!r} requires bool operands, "
                        f"got ({lty.scalar}, {rty.scalar})"
                    )
                if not expr.dtype.is_bool:
                    errors.append(
                        f"{ctx}: logical op {expr.op!r} must have bool result type, "
                        f"got {expr.dtype.scalar}"
                    )
            elif expr.op in _CMP_BINARY_OPS:
                if not expr.dtype.is_bool:
                    errors.append(
                        f"{ctx}: comparison {expr.op!r} must have bool result type, "
                        f"got {expr.dtype.scalar}"
                    )
                if lty.is_bool != rty.is_bool:
                    errors.append(
                        f"{ctx}: cannot compare {lty.scalar} with {rty.scalar}"
                    )
                if (lty.is_complex or rty.is_complex) and (
                    expr.op not in _COMPLEX_CMP_BINARY_OPS
                ):
                    errors.append(
                        f"{ctx}: ordered comparison {expr.op!r} is undefined on "
                        f"complex types ({lty.scalar}, {rty.scalar})"
                    )
            elif expr.op in _ARITH_BINARY_OPS:
                if lty.is_bool or rty.is_bool:
                    errors.append(
                        f"{ctx}: arithmetic op {expr.op!r} cannot take bool operands"
                    )
                if lty.is_complex or rty.is_complex:
                    if expr.op not in _COMPLEX_ARITH_BINARY_OPS:
                        errors.append(
                            f"{ctx}: binary op {expr.op!r} is not supported on complex "
                            f"types ({lty.scalar}, {rty.scalar})"
                        )
                    elif lty.scalar != rty.scalar:
                        # Allow matching real-component * complex mixed arithmetic.
                        c_ty = lty if lty.is_complex else rty
                        other_ty = rty if lty.is_complex else lty
                        if other_ty.scalar != c_ty.component_type.scalar:
                            errors.append(
                                f"{ctx}: mismatched types "
                                f"({lty.scalar} vs {rty.scalar}) "
                                f"in binary op {expr.op!r}"
                            )
                        elif expr.dtype.scalar != c_ty.scalar:
                            errors.append(
                                f"{ctx}: complex binary op {expr.op!r} must have "
                                f"result type {c_ty.scalar}, got {expr.dtype.scalar}"
                            )
                    elif expr.dtype.scalar != lty.scalar:
                        errors.append(
                            f"{ctx}: complex binary op {expr.op!r} must have result "
                            f"type {lty.scalar}, got {expr.dtype.scalar}"
                        )
                elif lty.scalar != rty.scalar:
                    errors.append(
                        f"{ctx}: mismatched types ({lty.scalar} vs {rty.scalar}) "
                        f"in binary op {expr.op!r}"
                    )
            return expr.dtype

        if isinstance(expr, LIRSelect):
            cty = check_expr(expr.cond, vars_scope, bufs_scope, ctx)
            tty = check_expr(expr.then_val, vars_scope, bufs_scope, ctx)
            ety = check_expr(expr.else_val, vars_scope, bufs_scope, ctx)
            if not cty.is_bool:
                errors.append(
                    f"{ctx}: LIRSelect condition must be bool, got {cty.scalar}"
                )
            if tty.scalar != ety.scalar:
                errors.append(
                    f"{ctx}: LIRSelect branch mismatch ({tty.scalar} vs {ety.scalar})"
                )
            if expr.dtype.scalar != tty.scalar:
                errors.append(
                    f"{ctx}: LIRSelect result type {expr.dtype.scalar} does not match "
                    f"branch type {tty.scalar}"
                )
            return expr.dtype

        if isinstance(expr, LIRLoad):
            read_local_bufs.add(expr.buffer)
            info = bufs_scope.get(expr.buffer)
            if info is None:
                errors.append(f"{ctx}: load from undefined buffer {expr.buffer!r}")
                for idx in expr.indices:
                    check_expr(idx, vars_scope, bufs_scope, ctx)
                return expr.dtype
            if expr.address_space is not info.address_space:
                errors.append(
                    f"{ctx}: load from {expr.buffer!r} uses address space "
                    f"{expr.address_space.value!r}, "
                    f"expected {info.address_space.value!r}"
                )
            if len(expr.indices) != info.rank:
                errors.append(
                    f"{ctx}: load from {expr.buffer!r} has {len(expr.indices)} "
                    f"indices, expected {info.rank}"
                )
            for pos, idx in enumerate(expr.indices):
                ity = check_expr(idx, vars_scope, bufs_scope, ctx)
                if not ity.is_int:
                    errors.append(
                        f"{ctx}: index {pos} of load from {expr.buffer!r} must be "
                        f"integer, got {ity.scalar}"
                    )
            if expr.dtype.scalar != info.dtype.scalar:
                errors.append(
                    f"{ctx}: load from {expr.buffer!r} has type {expr.dtype.scalar}, "
                    f"buffer element type is {info.dtype.scalar}"
                )
            return expr.dtype

        if isinstance(expr, LIRCall):
            if not _IDENT_RE.match(expr.func):
                errors.append(f"{ctx}: invalid function name {expr.func!r}")
            arg_tys = [
                check_expr(arg, vars_scope, bufs_scope, ctx) for arg in expr.args
            ]
            fn = expr.func
            if fn == "conj":
                if len(arg_tys) != 1 or not arg_tys[0].is_complex:
                    errors.append(
                        f"{ctx}: 'conj' requires 1 complex argument, "
                        f"got {[t.scalar for t in arg_tys]}"
                    )
                elif expr.dtype.scalar != arg_tys[0].scalar:
                    errors.append(
                        f"{ctx}: 'conj' result type {expr.dtype.scalar} must match "
                        f"argument type {arg_tys[0].scalar}"
                    )
            elif fn in ("real", "creal", "imag", "cimag", "cabs"):
                if len(arg_tys) != 1 or not arg_tys[0].is_complex:
                    errors.append(
                        f"{ctx}: {fn!r} requires 1 complex argument, "
                        f"got {[t.scalar for t in arg_tys]}"
                    )
                elif expr.dtype.scalar != arg_tys[0].component_type.scalar:
                    errors.append(
                        f"{ctx}: {fn!r} on {arg_tys[0].scalar} must have result type "
                        f"{arg_tys[0].component_type.scalar}, got {expr.dtype.scalar}"
                    )
            elif fn == "abs" and len(arg_tys) == 1 and arg_tys[0].is_complex:
                if expr.dtype.scalar != arg_tys[0].component_type.scalar:
                    errors.append(
                        f"{ctx}: 'abs' on {arg_tys[0].scalar} must have result type "
                        f"{arg_tys[0].component_type.scalar}, got {expr.dtype.scalar}"
                    )
            elif fn == "cexp":
                if len(arg_tys) != 1 or not (
                    arg_tys[0].is_complex or arg_tys[0].is_float
                ):
                    errors.append(
                        f"{ctx}: 'cexp' requires 1 complex or float argument, "
                        f"got {[t.scalar for t in arg_tys]}"
                    )
                else:
                    exp_dt = (
                        arg_tys[0]
                        if arg_tys[0].is_complex
                        else (C64 if arg_tys[0] == F32 else C128)
                    )
                    if expr.dtype.scalar != exp_dt.scalar:
                        errors.append(
                            f"{ctx}: 'cexp' must have result type {exp_dt.scalar}, "
                            f"got {expr.dtype.scalar}"
                        )
            elif fn == "cexp_i":
                if len(arg_tys) != 1 or not (
                    arg_tys[0].is_float or arg_tys[0].is_complex
                ):
                    errors.append(
                        f"{ctx}: 'cexp_i' requires 1 float or complex argument, "
                        f"got {[t.scalar for t in arg_tys]}"
                    )
                else:
                    exp_dt = (
                        arg_tys[0]
                        if arg_tys[0].is_complex
                        else (C64 if arg_tys[0] == F32 else C128)
                    )
                    if expr.dtype.scalar != exp_dt.scalar:
                        errors.append(
                            f"{ctx}: 'cexp_i' must have result type {exp_dt.scalar}, "
                            f"got {expr.dtype.scalar}"
                        )
            elif fn in ("cmplx", "complex", "make_complex"):
                if not expr.dtype.is_complex:
                    errors.append(
                        f"{ctx}: {fn!r} must have complex result type, "
                        f"got {expr.dtype.scalar}"
                    )
                elif len(arg_tys) != 2 or any(
                    t.scalar != expr.dtype.component_type.scalar for t in arg_tys
                ):
                    errors.append(
                        f"{ctx}: {fn!r} requires 2 {expr.dtype.component_type.scalar} "
                        f"arguments, got {[t.scalar for t in arg_tys]}"
                    )
            return expr.dtype

        if isinstance(expr, LIRCast):
            check_expr(expr.expr, vars_scope, bufs_scope, ctx)
            return expr.dtype

        errors.append(f"{ctx}: unrecognized LIRExpr node {type(expr).__name__}")
        return I64

    # Pass 2: validate buffer parameter shapes.
    for param in kernel.params:
        for ax, dim_expr in enumerate(param.shape):
            dty = check_expr(
                dim_expr,
                defined_vars,
                defined_buffers,
                f"param {param.name}.shape[{ax}]",
            )
            if not dty.is_int:
                errors.append(
                    f"param {param.name}.shape[{ax}]: shape extent must be integer, "
                    f"got {dty.scalar}"
                )

    def check_block(
        stmts: Sequence[LIRStmt],
        vars_scope: dict[str, LIRType],
        bufs_scope: dict[str, _BufferInfo],
        in_divergent_if: bool,
    ) -> None:
        local_vars = dict(vars_scope)
        local_bufs = dict(bufs_scope)

        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                if not _IDENT_RE.match(stmt.name):
                    errors.append(f"LIRAlloc: invalid name {stmt.name!r}")
                if stmt.address_space is AddressSpace.CONSTANT:
                    errors.append(
                        f"LIRAlloc {stmt.name!r}: cannot allocate in CONSTANT space"
                    )
                for ax, dim_expr in enumerate(stmt.shape):
                    dty = check_expr(
                        dim_expr,
                        local_vars,
                        local_bufs,
                        f"LIRAlloc {stmt.name}.shape[{ax}]",
                    )
                    if not dty.is_int:
                        errors.append(
                            f"LIRAlloc {stmt.name}.shape[{ax}]: extent must be "
                            f"integer, got {dty.scalar}"
                        )
                if stmt.init is not None:
                    ity = check_expr(
                        stmt.init, local_vars, local_bufs, f"LIRAlloc {stmt.name}.init"
                    )
                    if ity.scalar != stmt.dtype.scalar:
                        errors.append(
                            f"LIRAlloc {stmt.name!r}: init type {ity.scalar} does not "
                            f"match alloc dtype {stmt.dtype.scalar}"
                        )
                if stmt.is_buffer:
                    if stmt.init is None:
                        uninit_local_bufs.add(stmt.name)
                    local_bufs[stmt.name] = _BufferInfo(
                        dtype=stmt.dtype,
                        rank=len(stmt.shape),
                        address_space=stmt.address_space,
                        readonly=False,
                    )
                else:
                    # Scalar alloc: LIRVar for reads, LIRStore(indices=()) for writes.
                    local_vars[stmt.name] = stmt.dtype
                    local_bufs[stmt.name] = _BufferInfo(
                        dtype=stmt.dtype,
                        rank=0,
                        address_space=stmt.address_space,
                        readonly=False,
                        is_scalar_alloc=True,
                    )

            elif isinstance(stmt, LIRLet):
                if not _IDENT_RE.match(stmt.name):
                    errors.append(f"LIRLet: invalid name {stmt.name!r}")
                vty = check_expr(
                    stmt.value, local_vars, local_bufs, f"LIRLet {stmt.name}"
                )
                if stmt.dtype is not None and stmt.dtype.scalar != vty.scalar:
                    errors.append(
                        f"LIRLet {stmt.name!r}: annotated type {stmt.dtype.scalar} "
                        f"does not match value type {vty.scalar}"
                    )
                local_vars[stmt.name] = stmt.resolved_dtype

            elif isinstance(stmt, LIRStore):
                written_local_bufs.add(stmt.buffer)
                ctx = f"LIRStore({stmt.buffer})"
                info = local_bufs.get(stmt.buffer)
                if info is None:
                    errors.append(f"{ctx}: store to undefined buffer {stmt.buffer!r}")
                else:
                    if info.readonly or info.address_space is AddressSpace.CONSTANT:
                        errors.append(
                            f"{ctx}: cannot store to read-only/CONSTANT "
                            f"buffer {stmt.buffer!r}"
                        )
                    if stmt.address_space is not info.address_space:
                        errors.append(
                            f"{ctx}: address space {stmt.address_space.value!r} "
                            f"mismatches buffer space {info.address_space.value!r}"
                        )
                    if len(stmt.indices) != info.rank:
                        errors.append(
                            f"{ctx}: store has {len(stmt.indices)} indices, "
                            f"expected {info.rank}"
                        )
                if stmt.op is not None and stmt.op not in _VALID_STORE_OPS:
                    errors.append(f"{ctx}: invalid compound store op {stmt.op!r}")
                for pos, idx in enumerate(stmt.indices):
                    ity = check_expr(
                        idx, local_vars, local_bufs, f"{ctx}.indices[{pos}]"
                    )
                    if not ity.is_int:
                        errors.append(
                            f"{ctx}: index {pos} must be integer, got {ity.scalar}"
                        )
                vty = check_expr(stmt.value, local_vars, local_bufs, f"{ctx}.value")
                if info is not None and vty.scalar != info.dtype.scalar:
                    errors.append(
                        f"{ctx}: value type {vty.scalar} does not match buffer "
                        f"element type {info.dtype.scalar}"
                    )

            elif isinstance(stmt, LIRAtomic):
                written_local_bufs.add(stmt.buffer)
                ctx = f"LIRAtomic({stmt.op}, {stmt.buffer})"
                if stmt.op not in _VALID_ATOMIC_OPS:
                    errors.append(f"{ctx}: invalid atomic op {stmt.op!r}")
                if stmt.address_space not in (AddressSpace.GLOBAL, AddressSpace.SHARED):
                    errors.append(
                        f"{ctx}: atomic requires GLOBAL or SHARED address space, "
                        f"got {stmt.address_space.value!r}"
                    )
                info = local_bufs.get(stmt.buffer)
                if info is None:
                    errors.append(f"{ctx}: atomic on undefined buffer {stmt.buffer!r}")
                else:
                    if info.readonly or info.address_space is AddressSpace.CONSTANT:
                        errors.append(
                            f"{ctx}: cannot perform atomic on read-only/CONSTANT "
                            f"buffer {stmt.buffer!r}"
                        )
                    if stmt.address_space is not info.address_space:
                        errors.append(
                            f"{ctx}: address space {stmt.address_space.value!r} "
                            f"mismatches buffer space {info.address_space.value!r}"
                        )
                    if len(stmt.indices) != info.rank:
                        errors.append(
                            f"{ctx}: atomic has {len(stmt.indices)} indices, "
                            f"expected {info.rank}"
                        )
                for pos, idx in enumerate(stmt.indices):
                    ity = check_expr(
                        idx, local_vars, local_bufs, f"{ctx}.indices[{pos}]"
                    )
                    if not ity.is_int:
                        errors.append(
                            f"{ctx}: index {pos} must be integer, got {ity.scalar}"
                        )
                vty = check_expr(stmt.value, local_vars, local_bufs, f"{ctx}.value")
                if vty.is_complex or (info is not None and info.dtype.is_complex):
                    errors.append(
                        f"{ctx}: LIRAtomic is not supported on complex dtypes"
                    )
                if info is not None and vty.scalar != info.dtype.scalar:
                    errors.append(
                        f"{ctx}: value type {vty.scalar} does not match buffer "
                        f"element type {info.dtype.scalar}"
                    )
                if stmt.result_var is not None:
                    if not _IDENT_RE.match(stmt.result_var):
                        errors.append(f"{ctx}: invalid result_var {stmt.result_var!r}")
                    local_vars[stmt.result_var] = (
                        info.dtype if info is not None else vty
                    )

            elif isinstance(stmt, LIRFor):
                ctx = f"LIRFor({stmt.var})"
                if not _IDENT_RE.match(stmt.var):
                    errors.append(f"{ctx}: invalid loop variable name {stmt.var!r}")
                if stmt.var in local_bufs and not local_bufs[stmt.var].is_scalar_alloc:
                    errors.append(
                        f"{ctx}: loop variable {stmt.var!r} shadows buffer name"
                    )
                sty = check_expr(stmt.start, local_vars, local_bufs, f"{ctx}.start")
                ety = check_expr(stmt.stop, local_vars, local_bufs, f"{ctx}.stop")
                step_ty = check_expr(stmt.step, local_vars, local_bufs, f"{ctx}.step")
                if not sty.is_int:
                    errors.append(f"{ctx}: start must be integer, got {sty.scalar}")
                if not ety.is_int:
                    errors.append(f"{ctx}: stop must be integer, got {ety.scalar}")
                if not step_ty.is_int:
                    errors.append(f"{ctx}: step must be integer, got {step_ty.scalar}")
                if isinstance(stmt.step, LIRConst):
                    if isinstance(stmt.step.value, bool) or stmt.step.value <= 0:
                        errors.append(
                            f"{ctx}: loop step must be a positive non-zero integer, "
                            f"got {stmt.step.value!r}"
                        )
                if stmt.unroll is not None and stmt.unroll < 1:
                    errors.append(
                        f"{ctx}: unroll factor must be >= 1, got {stmt.unroll!r}"
                    )
                if stmt.vector_lanes < 1:
                    errors.append(
                        f"{ctx}: vector_lanes must be >= 1, got {stmt.vector_lanes!r}"
                    )
                if stmt.schedule_policy is not None and stmt.schedule_policy not in (
                    "static",
                    "dynamic",
                    "guided",
                    "worksteal",
                ):
                    errors.append(
                        f"{ctx}: invalid schedule_policy {stmt.schedule_policy!r}; "
                        "expected 'static', 'dynamic', 'guided', or 'worksteal'"
                    )
                if stmt.schedule_chunk is not None and (
                    isinstance(stmt.schedule_chunk, bool)
                    or not isinstance(stmt.schedule_chunk, int)
                    or stmt.schedule_chunk < 1
                ):
                    errors.append(
                        f"{ctx}: schedule_chunk must be a positive integer, "
                        f"got {stmt.schedule_chunk!r}"
                    )
                body_vars = dict(local_vars)
                body_vars[stmt.var] = sty if sty.is_int else I64
                check_block(stmt.body, body_vars, local_bufs, in_divergent_if)

            elif isinstance(stmt, LIRIf):
                cty = check_expr(stmt.cond, local_vars, local_bufs, "LIRIf.cond")
                if not cty.is_bool:
                    errors.append(f"LIRIf: condition must be bool, got {cty.scalar}")
                branch_divergent = in_divergent_if or (not stmt.uniform)
                check_block(stmt.then_body, local_vars, local_bufs, branch_divergent)
                if stmt.else_body:
                    check_block(
                        stmt.else_body, local_vars, local_bufs, branch_divergent
                    )

            elif isinstance(stmt, LIRWhile):
                ctx = f"LIRWhile({stmt.name})" if stmt.name else "LIRWhile"
                if stmt.name is not None and not _IDENT_RE.match(stmt.name):
                    errors.append(f"{ctx}: invalid loop name {stmt.name!r}")
                cty = check_expr(stmt.cond, local_vars, local_bufs, f"{ctx}.cond")
                if not cty.is_bool:
                    errors.append(
                        f"{ctx}: condition must be bool, got {cty.scalar}"
                    )
                if stmt.max_iters is not None:
                    mty = check_expr(
                        stmt.max_iters, local_vars, local_bufs, f"{ctx}.max_iters"
                    )
                    if not mty.is_int:
                        errors.append(
                            f"{ctx}: max_iters must be integer, got {mty.scalar}"
                        )
                    if isinstance(stmt.max_iters, LIRConst):
                        if (
                            isinstance(stmt.max_iters.value, bool)
                            or stmt.max_iters.value < 0
                        ):
                            errors.append(
                                f"{ctx}: max_iters must be non-negative, "
                                f"got {stmt.max_iters.value!r}"
                            )
                loop_divergent = in_divergent_if or (not stmt.uniform)
                check_block(stmt.body, local_vars, local_bufs, loop_divergent)

            elif isinstance(stmt, LIRKernelCall):
                ctx = f"LIRKernelCall({stmt.callee})"
                if not _IDENT_RE.match(stmt.callee):
                    errors.append(f"{ctx}: invalid callee name {stmt.callee!r}")
                for pos, arg in enumerate(stmt.args):
                    if isinstance(arg, str):
                        written_local_bufs.add(arg)
                        if arg not in local_bufs and arg not in local_vars:
                            errors.append(
                                f"{ctx}: arg {pos} references undefined "
                                f"buffer/variable {arg!r}"
                            )
                    elif isinstance(arg, LIRBufferSlice):
                        written_local_bufs.add(arg.buffer)
                        binfo = local_bufs.get(arg.buffer)
                        if binfo is None or binfo.is_scalar_alloc:
                            errors.append(
                                f"{ctx}: arg {pos} slice references undefined "
                                f"buffer {arg.buffer!r}"
                            )
                        elif len(arg.indices) > binfo.rank:
                            errors.append(
                                f"{ctx}: arg {pos} slice has {len(arg.indices)} "
                                f"leading indices for rank-{binfo.rank} buffer "
                                f"{arg.buffer!r}"
                            )
                        oty = check_expr(
                            arg.offset,
                            local_vars,
                            local_bufs,
                            f"{ctx}.args[{pos}].offset",
                        )
                        if not oty.is_int:
                            errors.append(
                                f"{ctx}: arg {pos} slice offset must be integer, "
                                f"got {oty.scalar}"
                            )
                        for i_idx, ix in enumerate(arg.indices):
                            ity = check_expr(
                                ix,
                                local_vars,
                                local_bufs,
                                f"{ctx}.args[{pos}].indices[{i_idx}]",
                            )
                            if not ity.is_int:
                                errors.append(
                                    f"{ctx}: arg {pos} slice index {i_idx} must be "
                                    f"integer, got {ity.scalar}"
                                )
                        for e_idx, ex in enumerate(arg.extent):
                            ety = check_expr(
                                ex,
                                local_vars,
                                local_bufs,
                                f"{ctx}.args[{pos}].extent[{e_idx}]",
                            )
                            if not ety.is_int:
                                errors.append(
                                    f"{ctx}: arg {pos} slice extent {e_idx} must be "
                                    f"integer, got {ety.scalar}"
                                )
                    else:
                        check_expr(arg, local_vars, local_bufs, f"{ctx}.args[{pos}]")
                if stmt.result is not None:
                    if not _IDENT_RE.match(stmt.result):
                        errors.append(f"{ctx}: invalid result name {stmt.result!r}")
                    existing_buf = local_bufs.get(stmt.result)
                    if existing_buf is not None and existing_buf.is_scalar_alloc:
                        if (
                            stmt.result_dtype is not None
                            and stmt.result_dtype.scalar != existing_buf.dtype.scalar
                        ):
                            errors.append(
                                f"{ctx}: result_dtype {stmt.result_dtype.scalar} "
                                f"mismatches scalar alloc {stmt.result!r} "
                                f"({existing_buf.dtype.scalar})"
                            )
                    elif existing_buf is not None:
                        errors.append(
                            f"{ctx}: result {stmt.result!r} shadows buffer name"
                        )
                    else:
                        if stmt.result_dtype is None:
                            errors.append(
                                f"{ctx}: result_dtype is required when binding "
                                f"fresh result variable {stmt.result!r}"
                            )
                        else:
                            local_vars[stmt.result] = stmt.result_dtype

            elif isinstance(stmt, LIRAffineRegion):
                ctx = f"LIRAffineRegion({stmt.name})"
                if not _REGION_NAME_RE.match(stmt.name):
                    errors.append(f"{ctx}: invalid region name {stmt.name!r}")
                for inp in stmt.inputs:
                    if inp not in local_bufs:
                        errors.append(
                            f"{ctx}: input buffer {inp!r} is not defined in scope"
                        )
                for out_name in stmt.outputs:
                    info = local_bufs.get(out_name)
                    if info is None:
                        errors.append(
                            f"{ctx}: output buffer {out_name!r} is not defined in scope"
                        )
                    elif info.readonly or info.address_space is AddressSpace.CONSTANT:
                        errors.append(
                            f"{ctx}: output buffer {out_name!r} is read-only/CONSTANT"
                        )
                for pname in stmt.params:
                    if pname not in local_vars:
                        errors.append(
                            f"{ctx}: scalar parameter {pname!r} is not defined in scope"
                        )
                if stmt.anchor_kind == "label":
                    # Point labels do not introduce a lexical block scope: a
                    # labeled LIRLet/LIRAlloc stays visible to following stmts.
                    check_block(stmt.body, local_vars, local_bufs, in_divergent_if)
                    for inner_s in stmt.body:
                        if isinstance(inner_s, LIRLet):
                            local_vars[inner_s.name] = inner_s.resolved_dtype
                        elif isinstance(inner_s, LIRAlloc):
                            local_bufs[inner_s.name] = _BufferInfo(
                                dtype=inner_s.dtype,
                                rank=len(inner_s.shape),
                                address_space=inner_s.address_space,
                                readonly=False,
                                is_scalar_alloc=not inner_s.is_buffer,
                            )
                            if not inner_s.is_buffer:
                                local_vars[inner_s.name] = inner_s.dtype
                else:
                    check_block(stmt.body, local_vars, local_bufs, in_divergent_if)

            elif isinstance(stmt, LIRBarrier):
                if stmt.scope not in (AddressSpace.SHARED, AddressSpace.GLOBAL):
                    errors.append(
                        f"LIRBarrier: scope must be SHARED or GLOBAL, "
                        f"got {stmt.scope.value!r}"
                    )
                if in_divergent_if:
                    errors.append(
                        "LIRBarrier: barrier inside non-uniform (divergent) LIRIf"
                    )

            elif isinstance(stmt, LIRReturn):
                if kernel.return_type is None:
                    if stmt.value is not None:
                        errors.append(
                            "LIRReturn: void kernel cannot return a value"
                        )
                else:
                    if stmt.value is None:
                        errors.append(
                            f"LIRReturn: kernel with return_type "
                            f"{kernel.return_type.scalar} must return a value"
                        )
                    else:
                        rty = check_expr(
                            stmt.value, local_vars, local_bufs, "LIRReturn.value"
                        )
                        if rty.scalar != kernel.return_type.scalar:
                            errors.append(
                                f"LIRReturn: return value type {rty.scalar} does not "
                                f"match kernel return_type {kernel.return_type.scalar}"
                            )

            else:
                errors.append(f"Unrecognized LIRStmt node: {type(stmt).__name__}")

    check_block(kernel.body, defined_vars, defined_buffers, in_divergent_if=False)
    for buf_name in sorted((uninit_local_bufs & read_local_bufs) - written_local_bufs):
        errors.append(
            f"Local buffer {buf_name!r} is read without ever being written "
            "(uninitialized memory / dropped producer)"
        )
    return errors


# ---------------------------------------------------------------------------
# Structural Quasi-Affine Region Predicates (ZERO loopy imports!)
# ---------------------------------------------------------------------------


def _eval_const_int(expr: LIRExpr) -> int | None:
    """Evaluate a constant integer LIR expression if purely constant."""
    if isinstance(expr, LIRConst):
        if expr.dtype.is_int and not isinstance(expr.value, bool):
            return int(expr.value)
        return None
    if isinstance(expr, LIRUnary) and expr.op == "-":
        val = _eval_const_int(expr.operand)
        return None if val is None else -val
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _eval_const_int(expr.expr)
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        lv = _eval_const_int(expr.left)
        rv = _eval_const_int(expr.right)
        if lv is None or rv is None:
            return None
        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op == "//" and rv != 0:
            return lv // rv
        if expr.op == "%" and rv != 0:
            return lv % rv
        if expr.op == "min":
            return min(lv, rv)
        if expr.op == "max":
            return max(lv, rv)
    return None


def is_affine_expr(
    expr: LIRExpr,
    affine_vars: Collection[str],
    *,
    allow_piecewise: bool = True,
) -> bool:
    """Return True if ``expr`` is a strictly quasi-affine integer expression.

    Quasi-affine expressions permit integer constants, variables in
    ``affine_vars``, unary negation, ``+``/``-``, multiplication where at least
    one factor is a compile-time integer constant, floor-division ``//`` and
    modulo ``%`` by a positive compile-time integer constant, integer casts,
    and (when ``allow_piecewise=True``) ``min``/``max`` of quasi-affine terms.
    Indirect memory loads (:class:`LIRLoad`), non-linear products ``i * j``,
    function calls, and non-affine variables return ``False``.
    """
    allowed = (
        affine_vars
        if isinstance(affine_vars, (set, frozenset))
        else set(affine_vars)
    )

    def _check(node: LIRExpr) -> bool:
        if isinstance(node, LIRConst):
            return node.dtype.is_int and not isinstance(node.value, bool)
        if isinstance(node, LIRVar):
            return node.dtype.is_int and node.name in allowed
        if isinstance(node, LIRUnary):
            return node.op == "-" and node.dtype.is_int and _check(node.operand)
        if isinstance(node, LIRCast):
            return node.dtype.is_int and _check(node.expr)
        if isinstance(node, LIRBinary):
            if not node.dtype.is_int:
                return False
            if node.op in ("+", "-"):
                return _check(node.left) and _check(node.right)
            if node.op == "*":
                lc = _eval_const_int(node.left)
                rc = _eval_const_int(node.right)
                if lc is not None:
                    return _check(node.right)
                if rc is not None:
                    return _check(node.left)
                return False
            if node.op in ("//", "%"):
                rc = _eval_const_int(node.right)
                return rc is not None and rc > 0 and _check(node.left)
            if node.op in ("min", "max"):
                return allow_piecewise and _check(node.left) and _check(node.right)
            return False
        return False

    return _check(expr)


def _is_affine_cond(expr: LIRExpr, affine_vars: set[str]) -> bool:
    """Return True if ``expr`` is a boolean combination of quasi-affine comparisons."""
    if isinstance(expr, LIRConst):
        return expr.dtype.is_bool
    if isinstance(expr, LIRUnary):
        return expr.op == "!" and _is_affine_cond(expr.operand, affine_vars)
    if isinstance(expr, LIRBinary):
        if expr.op in _LOGIC_BINARY_OPS:
            return _is_affine_cond(expr.left, affine_vars) and _is_affine_cond(
                expr.right, affine_vars
            )
        if expr.op in _CMP_BINARY_OPS:
            return is_affine_expr(
                expr.left, affine_vars, allow_piecewise=True
            ) and is_affine_expr(expr.right, affine_vars, allow_piecewise=True)
    return False


def _expr_has_only_affine_loads(expr: LIRExpr, affine_vars: set[str]) -> bool:
    """Return True if every :class:`LIRLoad` inside ``expr`` uses affine indices."""
    if isinstance(expr, (LIRConst, LIRVar)):
        return True
    if isinstance(expr, LIRUnary):
        return _expr_has_only_affine_loads(expr.operand, affine_vars)
    if isinstance(expr, LIRBinary):
        return _expr_has_only_affine_loads(
            expr.left, affine_vars
        ) and _expr_has_only_affine_loads(expr.right, affine_vars)
    if isinstance(expr, LIRSelect):
        return (
            _expr_has_only_affine_loads(expr.cond, affine_vars)
            and _expr_has_only_affine_loads(expr.then_val, affine_vars)
            and _expr_has_only_affine_loads(expr.else_val, affine_vars)
        )
    if isinstance(expr, LIRLoad):
        return all(
            is_affine_expr(idx, affine_vars, allow_piecewise=False)
            for idx in expr.indices
        )
    if isinstance(expr, LIRCall):
        return all(
            _expr_has_only_affine_loads(arg, affine_vars) for arg in expr.args
        )
    if isinstance(expr, LIRCast):
        return _expr_has_only_affine_loads(expr.expr, affine_vars)
    return False


def is_affine_region(
    stmts: Sequence[LIRStmt],
    *,
    affine_vars: Collection[str] = (),
    mutated_scalars: Collection[str] = (),
) -> bool:
    """Return True if ``stmts`` forms a strictly quasi-affine LIR sub-region.

    Rejects :class:`LIRWhile`, :class:`LIRKernelCall`, non-affine loop bounds
    or non-constant loop strides, data-dependent :class:`LIRIf` conditions,
    indirect buffer subscripts (e.g. ``A[row_ptr[i]]``), and any index or bound
    referencing a scalar mutated within the region.
    """
    mutated: set[str] = set(mutated_scalars)

    def _collect_mutated_scalars(block: Sequence[LIRStmt]) -> None:
        for s in block:
            if isinstance(s, LIRStore) and not s.indices:
                mutated.add(s.buffer)
            elif isinstance(s, LIRFor):
                _collect_mutated_scalars(s.body)
            elif isinstance(s, LIRWhile):
                _collect_mutated_scalars(s.body)
            elif isinstance(s, LIRIf):
                _collect_mutated_scalars(s.then_body)
                _collect_mutated_scalars(s.else_body)
            elif isinstance(s, LIRAffineRegion):
                _collect_mutated_scalars(s.body)

    _collect_mutated_scalars(stmts)

    def _check_block(block: Sequence[LIRStmt], cur_affine: set[str]) -> bool:
        local_affine = set(cur_affine) - mutated
        for s in block:
            if isinstance(s, (LIRWhile, LIRKernelCall)):
                return False
            if isinstance(s, LIRAlloc):
                if not all(
                    is_affine_expr(dim, local_affine, allow_piecewise=False)
                    for dim in s.shape
                ):
                    return False
                if s.init is not None and not _expr_has_only_affine_loads(
                    s.init, local_affine
                ):
                    return False
                if not s.is_buffer:
                    # Mutable scalar alloc cannot appear as an affine index var.
                    local_affine.discard(s.name)
            elif isinstance(s, LIRLet):
                if not _expr_has_only_affine_loads(s.value, local_affine):
                    return False
                if (
                    s.name not in mutated
                    and is_affine_expr(s.value, local_affine, allow_piecewise=False)
                ):
                    local_affine.add(s.name)
                else:
                    local_affine.discard(s.name)
            elif isinstance(s, LIRStore):
                if not all(
                    is_affine_expr(idx, local_affine, allow_piecewise=False)
                    for idx in s.indices
                ):
                    return False
                if not _expr_has_only_affine_loads(s.value, local_affine):
                    return False
            elif isinstance(s, LIRAtomic):
                if not all(
                    is_affine_expr(idx, local_affine, allow_piecewise=False)
                    for idx in s.indices
                ):
                    return False
                if not _expr_has_only_affine_loads(s.value, local_affine):
                    return False
            elif isinstance(s, LIRFor):
                step_val = _eval_const_int(s.step)
                if step_val is None or step_val <= 0:
                    return False
                if not is_affine_expr(
                    s.start, local_affine, allow_piecewise=True
                ) or not is_affine_expr(s.stop, local_affine, allow_piecewise=True):
                    return False
                body_affine = set(local_affine)
                if s.var not in mutated:
                    body_affine.add(s.var)
                if not _check_block(s.body, body_affine):
                    return False
            elif isinstance(s, LIRIf):
                if not _is_affine_cond(s.cond, local_affine):
                    return False
                if not _check_block(s.then_body, local_affine):
                    return False
                if s.else_body and not _check_block(s.else_body, local_affine):
                    return False
            elif isinstance(s, LIRAffineRegion):
                if not _check_block(s.body, local_affine):
                    return False
            elif isinstance(s, LIRBarrier):
                continue
            else:
                return False
        return True

    return _check_block(stmts, set(affine_vars))


# ---------------------------------------------------------------------------
# Arena -> LIR Expression Bridge
# ---------------------------------------------------------------------------


def _promote_numeric(lhs: LIRExpr, rhs: LIRExpr) -> tuple[LIRExpr, LIRExpr, LIRType]:
    """Promote two numeric LIR expressions to a common type with explicit LIRCast."""
    lt, rt = lhs.dtype, rhs.dtype
    if lt.scalar == rt.scalar:
        return lhs, rhs, lt
    # Complex promotion: f64 + complex64 -> complex128.
    if lt.is_complex or rt.is_complex:
        if "f64" in (lt.scalar, rt.scalar) or "complex128" in (lt.scalar, rt.scalar):
            target = C128
        else:
            target = C64
        if lt.scalar != target.scalar:
            lhs = LIRCast(lhs, target)
        if rt.scalar != target.scalar:
            rhs = LIRCast(rhs, target)
        return lhs, rhs, target
    # Prefer f64 > f32 > i64 > u64 > i32 > u32.
    order = {"u32": 0, "i32": 1, "u64": 2, "i64": 3, "f32": 4, "f64": 5}
    if lt.scalar in order and rt.scalar in order:
        target = lt if order[lt.scalar] >= order[rt.scalar] else rt
        if lt.scalar != target.scalar:
            lhs = LIRCast(lhs, target)
        if rt.scalar != target.scalar:
            rhs = LIRCast(rhs, target)
        return lhs, rhs, target
    return lhs, rhs, lt


def arena_expr_to_lir(
    arena: TermArena,
    node_id: NodeId,
    *,
    var_types: Mapping[str, LIRType] | None = None,
    buffer_types: Mapping[str, tuple[LIRType, AddressSpace]] | None = None,
) -> LIRExpr:
    """Lower a pure :class:`~loopty.ir.arena.TermArena` DAG to :class:`LIRExpr`."""
    from loopty.ir.arena import OpTag

    vtypes = dict(var_types) if var_types else {}
    btypes = dict(buffer_types) if buffer_types else {}
    memo: dict[int, LIRExpr] = {}

    for nid in arena.topological_order(node_id):
        op = arena.op_tags[nid]
        kids = [memo[c] for c in arena.children[nid]]
        lit = arena.literals[nid]

        if op is OpTag.CONST:
            if isinstance(lit, bool):
                memo[nid] = LIRConst(lit, BOOL)
            elif isinstance(lit, int):
                memo[nid] = LIRConst(lit, I64)
            else:
                memo[nid] = LIRConst(float(lit), F64)
        elif op is OpTag.VAR:
            memo[nid] = LIRVar(lit, vtypes.get(lit, I64))
        elif op is OpTag.NEG:
            memo[nid] = LIRUnary("-", kids[0], kids[0].dtype)
        elif op is OpTag.NOT:
            memo[nid] = LIRUnary("!", kids[0], BOOL)
        elif op in (OpTag.ADD, OpTag.MUL, OpTag.MIN, OpTag.MAX):
            sym = {
                OpTag.ADD: "+",
                OpTag.MUL: "*",
                OpTag.MIN: "min",
                OpTag.MAX: "max",
            }[op]
            acc = kids[0]
            for nxt in kids[1:]:
                a, b, ty = _promote_numeric(acc, nxt)
                acc = LIRBinary(sym, a, b, ty)
            memo[nid] = acc
        elif op in (OpTag.AND, OpTag.OR):
            sym = "&&" if op is OpTag.AND else "||"
            acc = kids[0]
            for nxt in kids[1:]:
                acc = LIRBinary(sym, acc, nxt, BOOL)
            memo[nid] = acc
        elif op in (OpTag.SUB, OpTag.DIV, OpTag.FLOORDIV, OpTag.MOD, OpTag.POW):
            sym = {
                OpTag.SUB: "-",
                OpTag.DIV: "/",
                OpTag.FLOORDIV: "//",
                OpTag.MOD: "%",
                OpTag.POW: "pow",
            }[op]
            a, b, ty = _promote_numeric(kids[0], kids[1])
            if op is OpTag.DIV and ty.is_int:
                a = LIRCast(a, F64)
                b = LIRCast(b, F64)
                ty = F64
            memo[nid] = LIRBinary(sym, a, b, ty)
        elif op is OpTag.CMP:
            a, b, _ = _promote_numeric(kids[0], kids[1])
            memo[nid] = LIRBinary(lit, a, b, BOOL)
        elif op is OpTag.SELECT:
            t_val, e_val, ty = _promote_numeric(kids[1], kids[2])
            memo[nid] = LIRSelect(kids[0], t_val, e_val, ty)
        elif op is OpTag.LOAD:
            bty, space = btypes.get(lit, (F64, AddressSpace.GLOBAL))
            idx_exprs = tuple(k if k.dtype.is_int else LIRCast(k, I64) for k in kids)
            memo[nid] = LIRLoad(lit, idx_exprs, bty, space)
        elif op is OpTag.CALL:
            ret_ty = kids[0].dtype if kids else F64
            if lit in (
                "sqrt",
                "exp",
                "exp2",
                "log",
                "log2",
                "log10",
                "sin",
                "cos",
                "tan",
                "asin",
                "acos",
                "atan",
                "atan2",
                "sinh",
                "cosh",
                "tanh",
                "erf",
                "erfc",
                "floor",
                "ceil",
            ):
                ret_ty = F32 if ret_ty == F32 else F64
                kids = [
                    k if k.dtype.scalar == ret_ty.scalar else LIRCast(k, ret_ty)
                    for k in kids
                ]
            memo[nid] = LIRCall(lit, tuple(kids), ret_ty)
        else:
            raise NotImplementedError(
                f"arena_expr_to_lir does not lower {op.name} directly"
            )

    return memo[node_id]


# ---------------------------------------------------------------------------
# Direct Term -> LIR Lowering (ZERO loopy imports!)
# ---------------------------------------------------------------------------


def _build_affine_expr(
    cst: int,
    terms: Sequence[tuple[int, str]],
) -> LIRExpr:
    """Build a simplified ``i64`` LIR expression for ``cst + sum(c * name)``."""
    pos_parts: list[LIRExpr] = []
    neg_parts: list[LIRExpr] = []

    for coeff, name in terms:
        if coeff == 0:
            continue
        var = LIRVar(name, I64)
        if coeff == 1:
            pos_parts.append(var)
        elif coeff == -1:
            neg_parts.append(var)
        elif coeff > 0:
            pos_parts.append(LIRBinary("*", LIRConst(coeff, I64), var, I64))
        else:
            neg_parts.append(LIRBinary("*", LIRConst(-coeff, I64), var, I64))

    if cst > 0:
        pos_parts.append(LIRConst(cst, I64))
    elif cst < 0:
        neg_parts.append(LIRConst(-cst, I64))

    if not pos_parts and not neg_parts:
        return LIRConst(0, I64)

    expr: LIRExpr | None = None
    for part in pos_parts:
        expr = part if expr is None else LIRBinary("+", expr, part, I64)

    if expr is None:
        first = neg_parts[0]
        if isinstance(first, LIRConst):
            expr = LIRConst(-int(first.value), I64)
        else:
            expr = LIRUnary("-", first, I64)
        for part in neg_parts[1:]:
            expr = LIRBinary("-", expr, part, I64)
    else:
        for part in neg_parts:
            expr = LIRBinary("-", expr, part, I64)

    return expr


def _aff_to_components(
    aff: Any,
    p_names: Sequence[str],
    s_names: Sequence[str],
    *,
    skip_set_dim: int | None = None,
) -> tuple[int, list[tuple[int, str]]]:
    """Extract constant and ``(coeff, name)`` terms from an ``isl.Aff``."""
    import islpy as isl

    cst = int(aff.get_constant_val().to_python())
    terms: list[tuple[int, str]] = []
    for p_idx, pname in enumerate(p_names):
        c = int(aff.get_coefficient_val(isl.dim_type.param, p_idx).to_python())
        if c != 0:
            terms.append((c, pname))
    for d_idx, sname in enumerate(s_names):
        if d_idx == skip_set_dim:
            continue
        c = int(aff.get_coefficient_val(isl.dim_type.in_, d_idx).to_python())
        if c != 0:
            terms.append((c, sname))
    return cst, terms


def _aff_constraint_to_cond(
    aff: Any,
    is_eq: bool,
    p_names: Sequence[str],
    s_names: Sequence[str],
) -> LIRExpr | None:
    """Convert an ``isl.Aff`` constraint (``== 0`` or ``>= 0``) to a bool LIRExpr."""
    cst, terms = _aff_to_components(aff, p_names, s_names)
    if not terms:
        # Constant constraint.
        ok = (cst == 0) if is_eq else (cst >= 0)
        return None if ok else LIRConst(False, BOOL)
    # Put positive terms on LHS and negated negative terms on RHS for readability.
    lhs_terms = [(c, n) for c, n in terms if c > 0]
    rhs_terms = [(-c, n) for c, n in terms if c < 0]
    lhs_cst = cst if cst > 0 else 0
    rhs_cst = -cst if cst < 0 else 0
    lhs = _build_affine_expr(lhs_cst, lhs_terms)
    rhs = _build_affine_expr(rhs_cst, rhs_terms)
    op = "==" if is_eq else ">="
    return LIRBinary(op, lhs, rhs, BOOL)


def _conjoin(conds: Sequence[LIRExpr]) -> LIRExpr | None:
    if not conds:
        return None
    acc = conds[0]
    for c in conds[1:]:
        acc = LIRBinary("&&", acc, c, BOOL)
    return acc


def _wrap_in_isl_loops(
    domain: Any,
    inames: Sequence[str],
    inner_stmts: Sequence[LIRStmt],
    *,
    already_bound: Sequence[str] = (),
) -> tuple[LIRStmt, ...]:
    """Wrap ``inner_stmts`` in structured ``LIRFor``/``LIRIf`` from an ``isl.Set``."""
    import islpy as isl

    if type(domain).__module__.split(".")[0] == "namedisl":
        domain = domain.as_isl()

    if domain.is_empty():
        return ()

    disjoint = domain.make_disjoint().coalesce()
    basic_sets = disjoint.get_basic_sets()
    if not basic_sets:
        return ()

    results: list[LIRStmt] = []
    bound_set = set(already_bound)

    for bs in basic_sets:
        n_param = bs.dim(isl.dim_type.param)
        n_set = bs.dim(isl.dim_type.set)
        p_names = [bs.get_dim_name(isl.dim_type.param, p) for p in range(n_param)]
        s_names = [bs.get_dim_name(isl.dim_type.set, d) for d in range(n_set)]

        # Determine which set dimensions need new loops (in order of appearance).
        loop_dims: list[int] = []
        for idx, name in enumerate(s_names):
            if name in inames and name not in bound_set:
                loop_dims.append(idx)

        # Build from innermost to outermost.
        cur_body: tuple[LIRStmt, ...] = tuple(inner_stmts)

        for dim_idx in reversed(loop_dims):
            iname = s_names[dim_idx]
            tail = n_set - 1 - dim_idx
            level_bs = (
                bs.project_out(isl.dim_type.set, dim_idx + 1, tail) if tail > 0 else bs
            )
            level_s_names = s_names[: dim_idx + 1]

            lbs: list[LIRExpr] = []
            ubs_excl: list[LIRExpr] = []
            extra_guards: list[LIRExpr] = []

            for c in level_bs.get_constraints():
                aff = c.get_aff()
                if aff.dim(isl.dim_type.div) > 0:
                    raise NotImplementedError(
                        f"Div/strided ISL constraints are not yet lowered: {c}"
                    )
                ck = int(aff.get_coefficient_val(isl.dim_type.in_, dim_idx).to_python())
                if ck == 0:
                    continue

                cst, rest_terms = _aff_to_components(
                    aff, p_names, level_s_names, skip_set_dim=dim_idx
                )
                if c.is_equality():
                    # ck * i + rest == 0  =>  i = (-rest) / ck
                    if ck > 0:
                        num_cst = -cst
                        num_terms = [(-coeff, nm) for coeff, nm in rest_terms]
                        denom = ck
                    else:
                        num_cst = cst
                        num_terms = rest_terms
                        denom = -ck
                    if denom == 1:
                        lb = _build_affine_expr(num_cst, num_terms)
                        ub = _build_affine_expr(num_cst + 1, num_terms)
                        lbs.append(lb)
                        ubs_excl.append(ub)
                    else:
                        num_expr = _build_affine_expr(num_cst, num_terms)
                        lb = LIRBinary("//", num_expr, LIRConst(denom, I64), I64)
                        ub = LIRBinary("+", lb, LIRConst(1, I64), I64)
                        lbs.append(lb)
                        ubs_excl.append(ub)
                        extra_guards.append(
                            LIRBinary(
                                "==",
                                LIRBinary("%", num_expr, LIRConst(denom, I64), I64),
                                LIRConst(0, I64),
                                BOOL,
                            )
                        )
                else:
                    # ck * i + rest >= 0
                    if ck > 0:
                        # i >= ceil((-rest) / ck) = (-rest + ck - 1) // ck
                        neg_cst = -cst
                        neg_terms = [(-coeff, nm) for coeff, nm in rest_terms]
                        if ck == 1:
                            lbs.append(_build_affine_expr(neg_cst, neg_terms))
                        else:
                            num_expr = _build_affine_expr(neg_cst + ck - 1, neg_terms)
                            lbs.append(
                                LIRBinary("//", num_expr, LIRConst(ck, I64), I64)
                            )
                    else:
                        # (-ck) * i <= rest => stop = floor(rest / d) + 1
                        d = -ck
                        if d == 1:
                            ubs_excl.append(_build_affine_expr(cst + 1, rest_terms))
                        else:
                            num_expr = _build_affine_expr(cst, rest_terms)
                            ubs_excl.append(
                                LIRBinary(
                                    "+",
                                    LIRBinary("//", num_expr, LIRConst(d, I64), I64),
                                    LIRConst(1, I64),
                                    I64,
                                )
                            )

            if not lbs or not ubs_excl:
                raise ValueError(
                    f"Unbounded loop dimension {iname!r} in ISL domain: {bs}"
                )

            start_expr = lbs[0]
            for lb in lbs[1:]:
                start_expr = LIRBinary("max", start_expr, lb, I64)

            stop_expr = ubs_excl[0]
            for ub in ubs_excl[1:]:
                stop_expr = LIRBinary("min", stop_expr, ub, I64)

            loop_body = cur_body
            guard = _conjoin(extra_guards)
            if guard is not None:
                loop_body = (LIRIf(guard, loop_body, uniform=False),)

            cur_body = (
                LIRFor(
                    var=iname,
                    start=start_expr,
                    stop=stop_expr,
                    step=LIRConst(1, I64),
                    body=loop_body,
                ),
            )

        # Extract outer/parameter constraints that aren't tied to any new loop dim.
        if not already_bound:
            param_bs = bs.project_out(isl.dim_type.set, 0, n_set) if n_set > 0 else bs
            param_conds: list[LIRExpr] = []
            for c in param_bs.get_constraints():
                aff = c.get_aff()
                if aff.dim(isl.dim_type.div) > 0:
                    continue
                cond = _aff_constraint_to_cond(aff, c.is_equality(), p_names, ())
                if cond is not None:
                    param_conds.append(cond)
            param_guard = _conjoin(param_conds)
            if param_guard is not None:
                cur_body = (LIRIf(param_guard, cur_body, uniform=True),)
        else:
            # For reductions nested inside outer loops, check constraints on outer dims.
            first_new = min(loop_dims) if loop_dims else n_set
            outer_bs = (
                bs.project_out(isl.dim_type.set, first_new, n_set - first_new)
                if first_new < n_set
                else bs
            )
            outer_s_names = s_names[:first_new]
            outer_conds: list[LIRExpr] = []
            for c in outer_bs.get_constraints():
                aff = c.get_aff()
                if aff.dim(isl.dim_type.div) > 0:
                    continue
                cond = _aff_constraint_to_cond(
                    aff, c.is_equality(), p_names, outer_s_names
                )
                if cond is not None:
                    outer_conds.append(cond)
            outer_guard = _conjoin(outer_conds)
            if outer_guard is not None:
                cur_body = (LIRIf(outer_guard, cur_body, uniform=False),)

        results.extend(cur_body)

    return tuple(results)


def _reduction_identity(op: str, dtype: LIRType) -> LIRConst:
    """Identity element for a monoid reduction."""
    if op == "sum":
        if dtype.is_complex:
            return LIRConst(0.0j, dtype)
        return LIRConst(0.0 if dtype.is_float else 0, dtype)
    if op == "prod":
        if dtype.is_complex:
            return LIRConst(1.0 + 0.0j, dtype)
        return LIRConst(1.0 if dtype.is_float else 1, dtype)
    if op == "max":
        if dtype.is_float:
            return LIRConst(float("-inf"), dtype)
        if dtype == I32:
            return LIRConst(-(1 << 31), dtype)
        if dtype == I64:
            return LIRConst(-(1 << 63), dtype)
        return LIRConst(0, dtype)
    if op == "min":
        if dtype.is_float:
            return LIRConst(float("inf"), dtype)
        if dtype == I32:
            return LIRConst((1 << 31) - 1, dtype)
        if dtype == I64:
            return LIRConst((1 << 63) - 1, dtype)
        return LIRConst((1 << 64) - 1 if dtype == U64 else (1 << 32) - 1, dtype)
    if op == "any":
        return LIRConst(False, BOOL)
    if op == "all":
        return LIRConst(True, BOOL)
    raise ValueError(f"Unsupported reduction op: {op!r}")


_REDUCTION_COMBINE_OP: dict[str, str] = {
    "sum": "+",
    "prod": "*",
    "max": "max",
    "min": "min",
    "any": "||",
    "all": "&&",
}


class _TermLowerer:
    """Stateful lowerer translating a :class:`Term` into an :class:`LIRKernel`."""

    def __init__(self, term: Term) -> None:
        self.term = term
        self._fresh_counter = 0
        self.var_types: dict[str, LIRType] = {}
        self.buffer_info: dict[str, tuple[LIRType, AddressSpace]] = {}
        self.written_arrays: set[str] = {s.assignee.array for s in term.stmts}

    def _fresh(self, prefix: str) -> str:
        name = f"__{prefix}_{self._fresh_counter}"
        self._fresh_counter += 1
        return name

    def _build_params_and_allocs(self) -> tuple[list[LIRParam], list[LIRStmt]]:
        from loopty.ir.term import ArrType

        params: list[LIRParam] = []
        param_names: set[str] = set()

        # First record scalar params and sizes so shapes can reference them.
        for name, typ in self.term.params:
            param_names.add(name)
            if not isinstance(typ, ArrType):
                self.var_types[name] = LIRType.from_dtype(typ)
        for sz in self.term.sizes:
            if sz not in self.var_types:
                self.var_types[sz] = I64

        # Build LIRParam list in signature order, then implicit size params.
        for name, typ in self.term.params:
            if isinstance(typ, ArrType):
                if any(typ.ragged) or typ.domain is not None:
                    raise NotImplementedError(
                        f"Ragged/domain array {name!r} is not yet lowered to LIR"
                    )
                elem_ty = LIRType.from_dtype(typ.dtype)
                shape = tuple(
                    self._lower_pure_expr(ax, target_type=I64) for ax in typ.axes
                )
                readonly = name not in self.written_arrays
                self.buffer_info[name] = (elem_ty, AddressSpace.GLOBAL)
                params.append(
                    LIRParam(
                        name=name,
                        dtype=elem_ty,
                        shape=shape,
                        address_space=AddressSpace.GLOBAL,
                        readonly=readonly,
                    )
                )
            else:
                sty = self.var_types[name]
                params.append(
                    LIRParam(
                        name=name,
                        dtype=sty,
                        shape=(),
                        address_space=AddressSpace.PRIVATE,
                    )
                )

        for sz in self.term.sizes:
            if sz not in param_names:
                params.append(
                    LIRParam(
                        name=sz,
                        dtype=I64,
                        shape=(),
                        address_space=AddressSpace.PRIVATE,
                    )
                )

        allocs: list[LIRStmt] = []

        # Lower kernel temporaries to LIRAlloc statements.
        scoped_mem = {st.name: st.memory for st in self.term.scoped_temporaries}
        for temp_name, arr_type in self.term.temporaries:
            if any(arr_type.ragged) or arr_type.domain is not None:
                raise NotImplementedError(
                    f"Ragged/domain temporary {temp_name!r} is not yet lowered to LIR"
                )
            elem_ty = LIRType.from_dtype(arr_type.dtype)
            shape = tuple(
                self._lower_pure_expr(ax, target_type=I64) for ax in arr_type.axes
            )
            space = (
                AddressSpace.SHARED
                if scoped_mem.get(temp_name) == "local"
                else AddressSpace.PRIVATE
            )
            self.buffer_info[temp_name] = (elem_ty, space)
            allocs.append(
                LIRAlloc(
                    name=temp_name,
                    dtype=elem_ty,
                    shape=shape,
                    address_space=space,
                )
            )
        return params, allocs

    def lower(self) -> LIRKernel:
        params, body = self._build_params_and_allocs()

        # Sort statements by schedule order when present.
        stmts = list(self.term.stmts)
        if all(s.order for s in stmts):
            stmts.sort(key=lambda s: s.order)

        for stmt in stmts:
            body.extend(self._lower_stmt(stmt))

        return LIRKernel(
            name=self.term.name,
            params=tuple(params),
            body=tuple(body),
            return_type=None,
        )

    def _lower_stmt_body(
        self, stmt: Any, active_inames: Sequence[str] | None = None
    ) -> tuple[LIRStmt, ...]:
        inames = tuple(stmt.inames) if active_inames is None else tuple(active_inames)
        prelude: list[LIRStmt] = []
        rhs = self._lower_expr(stmt.expr, inames, prelude)

        target_arr = stmt.assignee.array
        target_ty, target_space = self.buffer_info[target_arr]
        indices = tuple(
            self._lower_expr(idx, inames, prelude, target_type=I64)
            for idx in stmt.assignee.indices
        )
        if rhs.dtype.scalar != target_ty.scalar:
            rhs = LIRCast(rhs, target_ty)

        store = LIRStore(
            buffer=target_arr,
            indices=indices,
            value=rhs,
            address_space=target_space,
        )
        leaf_stmts: tuple[LIRStmt, ...] = (*prelude, store)

        if stmt.guard is not None:
            guard_prelude: list[LIRStmt] = []
            guard_expr = self._lower_expr(stmt.guard, inames, guard_prelude)
            leaf_stmts = (
                *guard_prelude,
                LIRIf(guard_expr, leaf_stmts, uniform=False),
            )
        return leaf_stmts

    def _lower_stmt(self, stmt: Any) -> tuple[LIRStmt, ...]:
        saved_vars = dict(self.var_types)
        for iname in stmt.inames:
            self.var_types[iname] = I64

        try:
            leaf_stmts = self._lower_stmt_body(stmt)

            if stmt.inames:
                return _wrap_in_isl_loops(stmt.domain, stmt.inames, leaf_stmts)

            # Scalar (0-D) statement: still honor any parameter guard on domain.
            return _wrap_in_isl_loops(stmt.domain, (), leaf_stmts)
        finally:
            self.var_types = saved_vars

    def _lower_pure_expr(
        self, expr: Any, *, target_type: LIRType | None = None
    ) -> LIRExpr:
        prelude: list[LIRStmt] = []
        out = self._lower_expr(expr, (), prelude, target_type=target_type)
        if prelude:
            raise ValueError(
                f"Expected pure expression without reductions, got {expr!r}"
            )
        return out

    def _lower_expr(
        self,
        expr: Any,
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
        *,
        target_type: LIRType | None = None,
    ) -> LIRExpr:
        import lanky.terms as lt

        from loopty.ir.expr import (
            ADD_TYPES,
            CALL_TYPES,
            COMPARISON_TYPES,
            FLOORDIV_TYPES,
            IF_TYPES,
            LOGICAL_AND_TYPES,
            LOGICAL_NOT_TYPES,
            LOGICAL_OR_TYPES,
            POWER_TYPES,
            PRODUCT_TYPES,
            QUOTIENT_TYPES,
            REMAINDER_TYPES,
            SUBSCRIPT_TYPES,
            VAR_TYPES,
        )
        from loopty.ir.term import Reduction

        # Constants (Python or NumPy scalars).
        if isinstance(expr, bool):
            res: LIRExpr = LIRConst(expr, BOOL)
        elif isinstance(expr, int):
            res = LIRConst(expr, I64)
        elif isinstance(expr, float):
            res = LIRConst(expr, F64)
        elif hasattr(expr, "item") and hasattr(expr, "dtype"):
            item = expr.item()
            ty = LIRType.from_dtype(expr.dtype)
            res = LIRConst(item, ty)
        elif isinstance(expr, Reduction):
            res = self._lower_reduction(expr, outer_inames, prelude)
        elif isinstance(expr, VAR_TYPES):
            res = LIRVar(expr.name, self.var_types.get(expr.name, I64))
        elif isinstance(expr, ADD_TYPES):
            # Covers both lanky.terms.Add and loopty.ir.term.Difference.
            kids = [self._lower_expr(c, outer_inames, prelude) for c in expr.children]
            acc = kids[0]
            for nxt in kids[1:]:
                a, b, ty = _promote_numeric(acc, nxt)
                acc = LIRBinary("+", a, b, ty)
            res = acc
        elif isinstance(expr, PRODUCT_TYPES):
            kids = expr.children
            if len(kids) == 2 and type(kids[0]) is int and kids[0] == -1:
                inner = self._lower_expr(kids[1], outer_inames, prelude)
                res = LIRUnary("-", inner, inner.dtype)
            else:
                l_kids = [self._lower_expr(c, outer_inames, prelude) for c in kids]
                acc = l_kids[0]
                for nxt in l_kids[1:]:
                    a, b, ty = _promote_numeric(acc, nxt)
                    acc = LIRBinary("*", a, b, ty)
                res = acc
        elif isinstance(expr, QUOTIENT_TYPES):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            if ty.is_int:
                a = LIRCast(a, F64)
                b = LIRCast(b, F64)
                ty = F64
            res = LIRBinary("/", a, b, ty)
        elif isinstance(expr, FLOORDIV_TYPES):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            res = LIRBinary("//", a, b, ty)
        elif isinstance(expr, REMAINDER_TYPES):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            res = LIRBinary("%", a, b, ty)
        elif isinstance(expr, POWER_TYPES):
            base = self._lower_expr(expr.base, outer_inames, prelude)
            exp = self._lower_expr(expr.exponent, outer_inames, prelude)
            a, b, ty = _promote_numeric(base, exp)
            res = LIRBinary("pow", a, b, ty)
        elif isinstance(expr, COMPARISON_TYPES):
            lhs = self._lower_expr(expr.left, outer_inames, prelude)
            rhs = self._lower_expr(expr.right, outer_inames, prelude)
            a, b, _ = _promote_numeric(lhs, rhs)
            res = LIRBinary(expr.operator, a, b, BOOL)
        elif isinstance(expr, LOGICAL_AND_TYPES):
            kids = [self._lower_expr(c, outer_inames, prelude) for c in expr.children]
            acc = kids[0]
            for nxt in kids[1:]:
                acc = LIRBinary("&&", acc, nxt, BOOL)
            res = acc
        elif isinstance(expr, LOGICAL_OR_TYPES):
            kids = [self._lower_expr(c, outer_inames, prelude) for c in expr.children]
            acc = kids[0]
            for nxt in kids[1:]:
                acc = LIRBinary("||", acc, nxt, BOOL)
            res = acc
        elif isinstance(expr, LOGICAL_NOT_TYPES):
            child = self._lower_expr(expr.child, outer_inames, prelude)
            res = LIRUnary("!", child, BOOL)
        elif isinstance(expr, IF_TYPES):
            cond = self._lower_expr(expr.condition, outer_inames, prelude)
            tv = self._lower_expr(expr.then, outer_inames, prelude)
            ev = self._lower_expr(expr.else_, outer_inames, prelude)
            t_val, e_val, ty = _promote_numeric(tv, ev)
            res = LIRSelect(cond, t_val, e_val, ty)
        elif isinstance(expr, SUBSCRIPT_TYPES):
            agg = expr.aggregate
            if not isinstance(agg, VAR_TYPES):
                raise TypeError(
                    f"Expected Variable in Subscript, got {type(agg).__name__}"
                )
            arr_name = agg.name
            elem_ty, space = self.buffer_info[arr_name]
            raw_idx = expr.index
            idx_tuple = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
            indices = tuple(
                self._lower_expr(i, outer_inames, prelude, target_type=I64)
                for i in idx_tuple
            )
            res = LIRLoad(arr_name, indices, elem_ty, space)
        elif isinstance(expr, lt.Abs):
            inner = self._lower_expr(expr.operand, outer_inames, prelude)
            res = LIRCall("abs", (inner,), inner.dtype)
        elif isinstance(expr, lt.Elementary):
            inner = self._lower_expr(expr.argument, outer_inames, prelude)
            ret_ty = F32 if inner.dtype == F32 else F64
            if inner.dtype.scalar != ret_ty.scalar:
                inner = LIRCast(inner, ret_ty)
            res = LIRCall(expr.function, (inner,), ret_ty)
        elif isinstance(expr, lt.Extremum):
            kids = [self._lower_expr(a, outer_inames, prelude) for a in expr.arguments]
            acc = kids[0]
            for nxt in kids[1:]:
                a, b, ty = _promote_numeric(acc, nxt)
                acc = LIRBinary(expr.function, a, b, ty)
            res = acc
        elif isinstance(expr, CALL_TYPES):
            fn_name = (
                expr.function.name
                if isinstance(expr.function, VAR_TYPES)
                else str(expr.function)
            )
            args = tuple(
                self._lower_expr(p, outer_inames, prelude) for p in expr.parameters
            )
            ret_ty = args[0].dtype if args else F64
            res = LIRCall(fn_name, args, ret_ty)
        else:
            raise NotImplementedError(
                f"Cannot lower {type(expr).__name__} to LIR: {expr!r}"
            )

        if target_type is not None and res.dtype.scalar != target_type.scalar:
            res = LIRCast(res, target_type)
        return res

    def _lower_reduction(
        self,
        red: Any,
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
    ) -> LIRExpr:
        saved_vars = dict(self.var_types)
        for iname in red.inames:
            self.var_types[iname] = I64

        try:
            body_prelude: list[LIRStmt] = []
            body_expr = self._lower_expr(
                red.body, (*outer_inames, *red.inames), body_prelude
            )
            acc_ty = (
                LIRType.from_dtype(red.dtype)
                if red.dtype is not None
                else (BOOL if red.op in ("any", "all") else body_expr.dtype)
            )
            if body_expr.dtype.scalar != acc_ty.scalar:
                body_expr = LIRCast(body_expr, acc_ty)

            acc_name = self._fresh(f"red_{red.op}")
            init_val = _reduction_identity(red.op, acc_ty)
            prelude.append(
                LIRAlloc(
                    name=acc_name,
                    dtype=acc_ty,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=init_val,
                )
            )

            combine = _REDUCTION_COMBINE_OP[red.op]
            update = LIRStore(
                buffer=acc_name,
                indices=(),
                value=LIRBinary(combine, LIRVar(acc_name, acc_ty), body_expr, acc_ty),
                address_space=AddressSpace.PRIVATE,
            )
            inner_stmts: tuple[LIRStmt, ...] = (*body_prelude, update)

            if red.clause is not None:
                clause_prelude: list[LIRStmt] = []
                clause_expr = self._lower_expr(
                    red.clause, (*outer_inames, *red.inames), clause_prelude
                )
                inner_stmts = (
                    *clause_prelude,
                    LIRIf(clause_expr, inner_stmts, uniform=False),
                )

            loop_stmts = _wrap_in_isl_loops(
                red.domain,
                red.inames,
                inner_stmts,
                already_bound=outer_inames,
            )
            prelude.extend(loop_stmts)
            return LIRVar(acc_name, acc_ty)
        finally:
            self.var_types = saved_vars


def lower_term_to_lir(term: Term) -> LIRKernel:
    """Lower an affine/dense :class:`~loopty.ir.term.Term` to an :class:`LIRKernel`.

    This lowering operates directly on ``Term`` and ``isl.Set`` domains with
    **zero** ``loopy`` imports.
    """
    return _TermLowerer(term).lower()


# ---------------------------------------------------------------------------
# Transformed Polyhedral Schedule -> LIR Lowering (ZERO loopy imports!)
# ---------------------------------------------------------------------------


def _isl_aff_to_lir(
    aff: Any,
    p_names: Sequence[str],
    s_names: Sequence[str],
) -> LIRExpr:
    """Convert an ``isl.Aff`` (with optional floor-div terms) to an ``i64`` expr."""
    import islpy as isl

    denom = int(aff.get_denominator_val().to_python())
    # Scale by denominator so coefficients are exact integers.
    scaled = (
        aff.scale_val(isl.Val.int_from_si(aff.get_ctx(), denom))
        if denom != 1
        else aff
    )

    cst = int(scaled.get_constant_val().to_python())
    pos_parts: list[LIRExpr] = []
    neg_parts: list[LIRExpr] = []

    def _add_term(coeff: int, expr: LIRExpr) -> None:
        if coeff == 0:
            return
        if coeff == 1:
            pos_parts.append(expr)
        elif coeff == -1:
            neg_parts.append(expr)
        elif coeff > 0:
            pos_parts.append(LIRBinary("*", LIRConst(coeff, I64), expr, I64))
        else:
            neg_parts.append(LIRBinary("*", LIRConst(-coeff, I64), expr, I64))

    for p_idx, pname in enumerate(p_names):
        c = int(scaled.get_coefficient_val(isl.dim_type.param, p_idx).to_python())
        _add_term(c, LIRVar(pname, I64))
    for d_idx, sname in enumerate(s_names):
        c = int(scaled.get_coefficient_val(isl.dim_type.in_, d_idx).to_python())
        _add_term(c, LIRVar(sname, I64))
    for k in range(scaled.dim(isl.dim_type.div)):
        c = int(scaled.get_coefficient_val(isl.dim_type.div, k).to_python())
        if c != 0:
            div_expr = _isl_aff_to_lir(scaled.get_div(k), p_names, s_names)
            _add_term(c, div_expr)

    if cst > 0:
        pos_parts.append(LIRConst(cst, I64))
    elif cst < 0:
        neg_parts.append(LIRConst(-cst, I64))

    if not pos_parts and not neg_parts:
        num_expr: LIRExpr = LIRConst(0, I64)
    else:
        expr: LIRExpr | None = None
        for part in pos_parts:
            expr = part if expr is None else LIRBinary("+", expr, part, I64)
        if expr is None:
            first = neg_parts[0]
            if isinstance(first, LIRConst):
                expr = LIRConst(-int(first.value), I64)
            else:
                expr = LIRUnary("-", first, I64)
            for part in neg_parts[1:]:
                expr = LIRBinary("-", expr, part, I64)
        else:
            for part in neg_parts:
                expr = LIRBinary("-", expr, part, I64)
        num_expr = expr

    if denom == 1:
        return num_expr
    return LIRBinary("//", num_expr, LIRConst(denom, I64), I64)


def _isl_set_to_cond(
    dom: Any,
    p_names: Sequence[str],
    s_names: Sequence[str],
) -> LIRExpr | None:
    """Convert an ``isl.Set`` to a boolean ``LIRExpr`` guard (``None`` if universal)."""
    import islpy as isl

    if type(dom).__module__.split(".")[0] == "namedisl":
        dom = dom.as_isl()
    if dom.is_empty():
        return LIRConst(False, BOOL)
    disjoint = dom.make_disjoint().coalesce()
    basic_sets = disjoint.get_basic_sets()
    if not basic_sets:
        return LIRConst(False, BOOL)

    bs_conds: list[LIRExpr] = []
    for bs in basic_sets:
        n_param = bs.dim(isl.dim_type.param)
        n_set = bs.dim(isl.dim_type.set)
        bp = [
            bs.get_dim_name(isl.dim_type.param, p) or p_names[p]
            for p in range(n_param)
        ]
        bsn = [
            bs.get_dim_name(isl.dim_type.set, d) or s_names[d]
            for d in range(n_set)
        ]
        c_list: list[LIRExpr] = []
        for c in bs.get_constraints():
            aff = c.get_aff()
            if aff.dim(isl.dim_type.div) == 0:
                cond = _aff_constraint_to_cond(aff, c.is_equality(), bp, bsn)
            else:
                lhs = _isl_aff_to_lir(aff, bp, bsn)
                op = "==" if c.is_equality() else ">="
                cond = LIRBinary(op, lhs, LIRConst(0, I64), BOOL)
            if cond is not None:
                c_list.append(cond)
        if not c_list:
            # Universal basic set => whole union is universally true.
            return None
        conj = _conjoin(c_list)
        if conj is not None:
            bs_conds.append(conj)

    if not bs_conds:
        return None
    acc = bs_conds[0]
    for nxt in bs_conds[1:]:
        acc = LIRBinary("||", acc, nxt, BOOL)
    return acc


def _isl_pw_aff_to_lir(
    pw_aff: Any,
    p_names: Sequence[str],
    s_names: Sequence[str],
) -> LIRExpr:
    """Convert an ``isl.PwAff`` into an ``LIRExpr`` (using ``LIRSelect`` if needed)."""
    pieces: list[tuple[Any, Any]] = []
    pw_aff.foreach_piece(lambda dom, aff: pieces.append((dom, aff)))
    if not pieces:
        return LIRConst(0, I64)
    if len(pieces) == 1:
        return _isl_aff_to_lir(pieces[0][1], p_names, s_names)
    expr = _isl_aff_to_lir(pieces[-1][1], p_names, s_names)
    for dom, aff in reversed(pieces[:-1]):
        val = _isl_aff_to_lir(aff, p_names, s_names)
        cond = _isl_set_to_cond(dom, p_names, s_names)
        if cond is None:
            expr = val
        else:
            expr = LIRSelect(cond, val, expr, I64)
    return expr


def _extract_dim_bounds(
    bs: Any,
    dim_idx: int,
    p_names: Sequence[str],
    level_s_names: Sequence[str],
) -> tuple[LIRExpr, LIRExpr, list[LIRExpr], int | None, int | None]:
    """Extract ``(start, stop, extra_guards, min_const, max_const)`` for ``dim_idx``."""
    import islpy as isl

    lbs: list[LIRExpr] = []
    ubs_excl: list[LIRExpr] = []
    extra_guards: list[LIRExpr] = []
    iname = level_s_names[dim_idx]

    for c in bs.get_constraints():
        aff = c.get_aff()
        ck = int(aff.get_coefficient_val(isl.dim_type.in_, dim_idx).to_python())
        if ck == 0:
            continue

        if aff.dim(isl.dim_type.div) > 0:
            # Check whether any div depends on dim_idx; if not, keep as affine expr.
            for k in range(aff.dim(isl.dim_type.div)):
                d_aff = aff.get_div(k)
                dc = int(
                    d_aff.get_coefficient_val(isl.dim_type.in_, dim_idx).to_python()
                )
                if dc != 0:
                    raise NotImplementedError(
                        f"Div constraint involving loop variable {iname!r} "
                        f"is not yet lowered: {c}"
                    )
            # rest = aff - ck * iname
            rest_aff = aff.set_coefficient_si(isl.dim_type.in_, dim_idx, 0)
            rest_expr = _isl_aff_to_lir(rest_aff, p_names, level_s_names)
            if c.is_equality():
                # ck * i + rest == 0 => i = -rest / ck
                neg_rest = LIRUnary("-", rest_expr, I64) if ck > 0 else rest_expr
                denom = abs(ck)
                if denom == 1:
                    lbs.append(neg_rest)
                    ubs_excl.append(LIRBinary("+", neg_rest, LIRConst(1, I64), I64))
                else:
                    lb = LIRBinary("//", neg_rest, LIRConst(denom, I64), I64)
                    lbs.append(lb)
                    ubs_excl.append(LIRBinary("+", lb, LIRConst(1, I64), I64))
                    extra_guards.append(
                        LIRBinary(
                            "==",
                            LIRBinary("%", neg_rest, LIRConst(denom, I64), I64),
                            LIRConst(0, I64),
                            BOOL,
                        )
                    )
            elif ck > 0:
                neg_rest = LIRUnary("-", rest_expr, I64)
                if ck == 1:
                    lbs.append(neg_rest)
                else:
                    lbs.append(
                        LIRBinary(
                            "//",
                            LIRBinary("+", neg_rest, LIRConst(ck - 1, I64), I64),
                            LIRConst(ck, I64),
                            I64,
                        )
                    )
            else:
                d = -ck
                if d == 1:
                    ubs_excl.append(LIRBinary("+", rest_expr, LIRConst(1, I64), I64))
                else:
                    ubs_excl.append(
                        LIRBinary(
                            "+",
                            LIRBinary("//", rest_expr, LIRConst(d, I64), I64),
                            LIRConst(1, I64),
                            I64,
                        )
                    )
            continue

        cst, rest_terms = _aff_to_components(
            aff, p_names, level_s_names, skip_set_dim=dim_idx
        )
        if c.is_equality():
            if ck > 0:
                num_cst = -cst
                num_terms = [(-coeff, nm) for coeff, nm in rest_terms]
                denom = ck
            else:
                num_cst = cst
                num_terms = rest_terms
                denom = -ck
            if denom == 1:
                lbs.append(_build_affine_expr(num_cst, num_terms))
                ubs_excl.append(_build_affine_expr(num_cst + 1, num_terms))
            else:
                num_expr = _build_affine_expr(num_cst, num_terms)
                lb = LIRBinary("//", num_expr, LIRConst(denom, I64), I64)
                lbs.append(lb)
                ubs_excl.append(LIRBinary("+", lb, LIRConst(1, I64), I64))
                extra_guards.append(
                    LIRBinary(
                        "==",
                        LIRBinary("%", num_expr, LIRConst(denom, I64), I64),
                        LIRConst(0, I64),
                        BOOL,
                    )
                )
        elif ck > 0:
            neg_cst = -cst
            neg_terms = [(-coeff, nm) for coeff, nm in rest_terms]
            if ck == 1:
                lbs.append(_build_affine_expr(neg_cst, neg_terms))
            else:
                num_expr = _build_affine_expr(neg_cst + ck - 1, neg_terms)
                lbs.append(LIRBinary("//", num_expr, LIRConst(ck, I64), I64))
        else:
            d = -ck
            if d == 1:
                ubs_excl.append(_build_affine_expr(cst + 1, rest_terms))
            else:
                num_expr = _build_affine_expr(cst, rest_terms)
                ubs_excl.append(
                    LIRBinary(
                        "+",
                        LIRBinary("//", num_expr, LIRConst(d, I64), I64),
                        LIRConst(1, I64),
                        I64,
                    )
                )

    if not lbs or not ubs_excl:
        raise ValueError(f"Unbounded loop dimension {iname!r} in ISL domain: {bs}")

    start_expr = lbs[0]
    for lb in lbs[1:]:
        start_expr = LIRBinary("max", start_expr, lb, I64)

    stop_expr = ubs_excl[0]
    for ub in ubs_excl[1:]:
        stop_expr = LIRBinary("min", stop_expr, ub, I64)

    # Extract static constant [min_v, max_v] bounds when ISL can bound dim_idx.
    min_const: int | None = None
    max_const: int | None = None
    try:
        full_set = isl.Set.from_basic_set(bs)
        lo_val = full_set.dim_min_val(dim_idx)
        hi_val = full_set.dim_max_val(dim_idx)
        if lo_val.is_int():
            min_const = int(lo_val.to_python())
        if hi_val.is_int():
            max_const = int(hi_val.to_python())
    except Exception:  # noqa: BLE001 - symbolic bounds simply have None
        pass

    return start_expr, stop_expr, extra_guards, min_const, max_const


def _stmt_read_arrays(stmt: Any) -> set[str]:
    """Return every array name read by ``stmt`` (excluding its write target)."""
    from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
    from loopty.ir.term import Access, Reduction

    found: set[str] = set()

    def _walk(node: Any) -> None:
        if node is None or isinstance(node, (bool, int, float, str)):
            return
        if isinstance(node, VAR_TYPES):
            return
        if isinstance(node, Access):
            found.add(node.array)
            for sub in node.indices:
                _walk(sub)
            return
        if isinstance(node, SUBSCRIPT_TYPES):
            if isinstance(node.aggregate, VAR_TYPES):
                found.add(node.aggregate.name)
            idx = node.index
            for sub in (idx if isinstance(idx, tuple) else (idx,)):
                _walk(sub)
            return
        if isinstance(node, Reduction):
            _walk(node.body)
            _walk(node.clause)
            return
        for attr in ("children", "arguments", "parameters"):
            kids = getattr(node, attr, None)
            if callable(kids):
                kids = kids()
            if kids is not None:
                for k in kids:
                    _walk(k)
        for attr in (
            "operand",
            "argument",
            "child",
            "numerator",
            "denominator",
            "base",
            "exponent",
            "left",
            "right",
            "condition",
            "then",
            "else_",
        ):
            sub = getattr(node, attr, None)
            if sub is not None:
                _walk(sub)

    for idx in stmt.assignee.indices:
        _walk(idx)
    _walk(stmt.expr)
    _walk(stmt.guard)
    return found



class _MinimalSpecLowerer(_TermLowerer):
    """Minimal zero-``loopy`` ISL-reindex lowerer for standalone ``LIRScheduleSpec``.

    All real Loopty :class:`~loopty.schedule.Schedule` objects lower through
    ``loopy -> LIRTarget``
    (:func:`~loopty.backends.lir_target.compose.lower_loopy_to_lir`).
    This compact fallback handles simple tiled/reordered/tagged ``LIRScheduleSpec``
    snapshots in processes that explicitly block ``loopy`` imports.
    """

    def __init__(
        self,
        term: Term,
        *,
        layout_coords: Mapping[str, tuple[str, ...]],
        order: Sequence[str],
        domains: Mapping[str, Any],
        reindex: Any | None = None,
        origin_stmt_ids: Sequence[str] | None = None,
        origin_coords: Mapping[str, tuple[str, ...]] | None = None,
        ordered_stmt_ids: Sequence[str] | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(term)
        self.layout_coords = dict(layout_coords)
        self.order = tuple(order)
        self.domains = dict(domains)
        self.reindex = reindex
        self.origin_stmt_ids = (
            tuple(origin_stmt_ids)
            if origin_stmt_ids is not None
            else tuple(s.id for s in term.stmts)
        )
        self.origin_coords = (
            dict(origin_coords)
            if origin_coords is not None
            else {s.id: tuple(s.inames) for s in term.stmts}
        )
        self.ordered_stmt_ids = (
            tuple(ordered_stmt_ids)
            if ordered_stmt_ids is not None
            else tuple(s.id for s in term.stmts)
        )
        self.tags = dict(tags) if tags is not None else {}
        self._var_subst: dict[str, LIRExpr] = {}

    def _lower_expr(
        self,
        expr: Any,
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
        *,
        target_type: LIRType | None = None,
    ) -> LIRExpr:
        from loopty.ir.expr import VAR_TYPES

        if isinstance(expr, VAR_TYPES) and expr.name in self._var_subst:
            val = self._var_subst[expr.name]
            if target_type is not None and val.dtype.scalar != target_type.scalar:
                return LIRCast(val, target_type)
            return val
        return super()._lower_expr(
            expr, outer_inames, prelude, target_type=target_type
        )

    def _build_stmt_nest(self, stmt: Any) -> list[LIRStmt]:
        import islpy as isl

        sid = stmt.id
        orig_c = tuple(self.origin_coords.get(sid, stmt.inames))
        new_c = tuple(self.layout_coords.get(sid, orig_c))
        dom_orig = self.domains.get(sid, stmt.domain)
        if type(dom_orig).__module__.split(".")[0] == "namedisl":
            dom_orig = dom_orig.as_isl()
        nest = tuple(v for v in self.order if v in new_c) + tuple(
            v for v in new_c if v not in self.order
        )
        p_names = tuple(
            dom_orig.get_dim_name(isl.dim_type.param, p) or f"_p{p}"
            for p in range(dom_orig.dim(isl.dim_type.param))
        )

        var_subst: dict[str, LIRExpr] = {}
        if self.reindex is not None and sid in self.origin_stmt_ids:
            s_idx = self.origin_stmt_ids.index(sid)
            w_orig = max((len(c) for c in self.origin_coords.values()), default=0)
            e_orig = _embed_isl_set(dom_orig, s_idx, w_orig)
            m = self.reindex.intersect_domain(e_orig)
            w_out = m.dim(isl.dim_type.out)
            k_new = len(new_c)
            m = m.project_out(isl.dim_type.out, 0, 1)
            if w_out - 1 > k_new:
                m = m.project_out(isl.dim_type.out, k_new, (w_out - 1) - k_new)
            m = m.project_out(isl.dim_type.in_, 0, 1)
            if w_orig > len(orig_c):
                m = m.project_out(isl.dim_type.in_, len(orig_c), w_orig - len(orig_c))
            for idx, nm in enumerate(orig_c):
                m = m.set_dim_name(isl.dim_type.in_, idx, nm)
            for idx, nm in enumerate(new_c):
                m = m.set_dim_name(isl.dim_type.out, idx, nm)
            if new_c != nest:
                m = m.apply_range(_perm_map(new_c, nest))
            dom_nest = m.range().coalesce()
            inv = m.reverse()
            for idx, orig_nm in enumerate(orig_c):
                pa = inv.dim_max(idx)
                var_subst[orig_nm] = _isl_pw_aff_to_lir(pa, p_names, nest)
        else:
            dom_nest = (
                _permute_set_dims(dom_orig, orig_c, nest)
                if orig_c != nest
                else dom_orig
            )
            for orig_nm, new_nm in zip(orig_c, new_c):
                if orig_nm != new_nm:
                    var_subst[orig_nm] = LIRVar(new_nm, I64)

        saved_subst = self._var_subst
        saved_vars = dict(self.var_types)
        self._var_subst = var_subst
        for nm in nest:
            self.var_types[nm] = I64
        try:
            body_stmts = self._lower_stmt_body(stmt, active_inames=nest)
        finally:
            self._var_subst = saved_subst
            self.var_types = saved_vars

        bs_list = dom_nest.make_disjoint().coalesce().get_basic_sets()
        if not bs_list:
            return []
        bs = bs_list[0]
        cur: tuple[LIRStmt, ...] = tuple(body_stmts)
        for lvl in range(len(nest) - 1, -1, -1):
            iname = nest[lvl]
            proj = bs
            if lvl + 1 < len(nest):
                proj = proj.project_out(
                    isl.dim_type.set, lvl + 1, len(nest) - (lvl + 1)
                )
            start_e, stop_e, extra_g, min_c, max_c = _extract_dim_bounds(
                proj, lvl, p_names, nest[: lvl + 1]
            )
            inner = cur
            if extra_g:
                gc = _conjoin(extra_g)
                if gc is not None:
                    inner = (LIRIf(gc, inner, (), uniform=False),)
            tag = self.tags.get(iname, "")
            parallel = tag in ("threads", "parallel", "omp")
            lanes = 4 if tag in ("lanes", "simd", "vectorize", "vec") else 1
            unroll: int | None = None
            if tag == "unr":
                unroll = (
                    (max_c - min_c + 1)
                    if (min_c is not None and max_c is not None and max_c >= min_c)
                    else (_const_trip_upper(start_e, stop_e) or 4)
                )
            elif isinstance(tag, str) and tag.startswith("unroll:"):
                unroll = int(tag.split(":", 1)[1])
            cur = (
                LIRFor(
                    var=iname,
                    start=start_e,
                    stop=stop_e,
                    step=LIRConst(1, I64),
                    body=inner,
                    parallel=parallel,
                    unroll=unroll,
                    vector_lanes=lanes,
                ),
            )
        return list(cur)

    def lower(self) -> LIRKernel:
        params, allocs = self._build_params_and_allocs()
        by_id = {s.id: s for s in self.term.stmts}
        stmts_out: list[LIRStmt] = list(allocs)
        for sid in self.ordered_stmt_ids:
            if sid in by_id:
                stmts_out.extend(self._build_stmt_nest(by_id[sid]))
        return LIRKernel(
            name=self.term.name,
            params=tuple(params),
            body=tuple(stmts_out),
            return_type=None,
        )


def _embed_isl_set(domain: Any, stmt_idx: int, width: int) -> Any:
    """Embed a statement's ``isl.Set`` into the uniform ``[s, x0..x_{w-1}]`` space."""
    import islpy as isl

    k = domain.dim(isl.dim_type.set)
    in_names = [f"i{j}" for j in range(k)]
    out_names = ["s", *(f"x{j}" for j in range(width))]
    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=in_names, out=out_names
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    c0 = isl.Constraint.equality_alloc(ls).set_coefficient_val(
        isl.dim_type.out, 0, 1
    ).set_constant_val(-stmt_idx)
    bmap = bmap.add_constraint(c0)
    for j in range(k):
        cj = (
            isl.Constraint.equality_alloc(ls)
            .set_coefficient_val(isl.dim_type.out, j + 1, 1)
            .set_coefficient_val(isl.dim_type.in_, j, -1)
        )
        bmap = bmap.add_constraint(cj)
    for j in range(k, width):
        cj = isl.Constraint.equality_alloc(ls).set_coefficient_val(
            isl.dim_type.out, j + 1, 1
        )
        bmap = bmap.add_constraint(cj)
    return domain.apply(isl.Map.from_basic_map(bmap))


def _perm_map(src_names: Sequence[str], dst_names: Sequence[str]) -> Any:
    """Build an ``isl.Map`` permuting dimensions from ``src_names`` to ``dst_names``."""
    import islpy as isl

    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=list(src_names), out=list(dst_names)
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    src_pos = {nm: i for i, nm in enumerate(src_names)}
    for out_idx, nm in enumerate(dst_names):
        c = (
            isl.Constraint.equality_alloc(ls)
            .set_coefficient_val(isl.dim_type.out, out_idx, 1)
            .set_coefficient_val(isl.dim_type.in_, src_pos[nm], -1)
        )
        bmap = bmap.add_constraint(c)
    return isl.Map.from_basic_map(bmap)


def _permute_set_dims(
    dom: Any, src_names: Sequence[str], dst_names: Sequence[str]
) -> Any:
    """Permute set dimensions of ``dom`` from ``src_names`` to ``dst_names``."""
    return dom.apply(_perm_map(src_names, dst_names)).coalesce()


def _const_trip_upper(start: LIRExpr, stop: LIRExpr) -> int | None:
    """Infer a small positive upper bound on ``stop - start`` when obvious."""
    if isinstance(start, LIRConst) and not isinstance(start.value, bool):
        lo = int(start.value)
        if isinstance(stop, LIRConst) and not isinstance(stop.value, bool):
            hi = int(stop.value)
            return hi - lo if hi > lo else None
        if isinstance(stop, LIRBinary) and stop.op == "min":
            for branch in (stop.left, stop.right):
                if isinstance(branch, LIRConst) and not isinstance(branch.value, bool):
                    hi = int(branch.value)
                    if hi > lo:
                        return hi - lo
    return None


def lower_transformed_term_to_lir(
    term: Term,
    *,
    layout_coords: Mapping[str, tuple[str, ...]],
    order: Sequence[str],
    domains: Mapping[str, Any],
    reindex: Any | None = None,
    origin_stmt_ids: Sequence[str] | None = None,
    origin_coords: Mapping[str, tuple[str, ...]] | None = None,
    ordered_stmt_ids: Sequence[str] | None = None,
    tags: Mapping[str, str] | None = None,
    windows: Mapping[str, Any] | None = None,
    gone: Sequence[str] | frozenset[str] = (),
    sums: Mapping[str, tuple[str, ...]] | None = None,
    reduction_splits: Sequence[tuple[str, str, str, int]] = (),
    optimize: bool = True,
) -> LIRKernel:
    """Lower a lightweight zero-``loopy`` ``LIRScheduleSpec`` to :class:`LIRKernel`.

    Real transformed :class:`~loopty.schedule.Schedule` objects lower through
    ``loopy -> LIRTarget`` via :func:`~loopty.backends.lir_lower.lower_schedule_to_lir`.
    """
    if windows or gone or sums or reduction_splits:
        raise NotImplementedError(
            "Contracted windows, eliminated statements, and reduction splits "
            "require lowering a Schedule through loopy -> LIRTarget via "
            "lower_schedule_to_lir(schedule)."
        )
    kernel = _MinimalSpecLowerer(
        term,
        layout_coords=layout_coords,
        order=order,
        domains=domains,
        reindex=reindex,
        origin_stmt_ids=origin_stmt_ids,
        origin_coords=origin_coords,
        ordered_stmt_ids=ordered_stmt_ids,
        tags=tags,
    ).lower()
    if optimize:
        kernel = optimize_lir(kernel)
    return kernel


# ---------------------------------------------------------------------------
# Generic LIR AST Passes: Affine Algebra, Full-Tile Specialization, &
# Register-Accumulator Promotion (ZERO kernel-specific templates!)
# ---------------------------------------------------------------------------


def _expr_vars(expr: LIRExpr) -> set[str]:
    """Return every scalar variable name referenced by ``expr``."""
    found: set[str] = set()

    def _walk(node: LIRExpr) -> None:
        if isinstance(node, LIRVar):
            found.add(node.name)
        elif isinstance(node, LIRUnary):
            _walk(node.operand)
        elif isinstance(node, LIRBinary):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, LIRSelect):
            _walk(node.cond)
            _walk(node.then_val)
            _walk(node.else_val)
        elif isinstance(node, LIRLoad):
            for idx in node.indices:
                _walk(idx)
        elif isinstance(node, LIRCall):
            for arg in node.args:
                _walk(arg)
        elif isinstance(node, LIRCast):
            _walk(node.expr)

    _walk(expr)
    return found


def _expr_loads(expr: LIRExpr) -> set[str]:
    """Return every buffer name loaded inside ``expr``."""
    found: set[str] = set()

    def _walk(node: LIRExpr) -> None:
        if isinstance(node, LIRLoad):
            found.add(node.buffer)
            for idx in node.indices:
                _walk(idx)
        elif isinstance(node, LIRUnary):
            _walk(node.operand)
        elif isinstance(node, LIRBinary):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, LIRSelect):
            _walk(node.cond)
            _walk(node.then_val)
            _walk(node.else_val)
        elif isinstance(node, LIRCall):
            for arg in node.args:
                _walk(arg)
        elif isinstance(node, LIRCast):
            _walk(node.expr)

    _walk(expr)
    return found


def _const_i64(expr: LIRExpr) -> int | None:
    if (
        isinstance(expr, LIRConst)
        and expr.dtype.is_int
        and not isinstance(expr.value, bool)
    ):
        return int(expr.value)
    return None


def _simplify_arith(expr: LIRExpr) -> LIRExpr:
    """Fold trivial integer constant identities in an ``LIRExpr``."""
    if isinstance(expr, LIRUnary) and expr.op == "-" and expr.dtype.is_int:
        v = _const_i64(expr.operand)
        if v is not None:
            return LIRConst(-v, expr.dtype)
        return expr
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        lv = _const_i64(expr.left)
        rv = _const_i64(expr.right)
        if expr.op == "+":
            if lv is not None and rv is not None:
                return LIRConst(lv + rv, expr.dtype)
            if lv == 0:
                return expr.right
            if rv == 0:
                return expr.left
            if (
                rv is not None
                and isinstance(expr.left, LIRBinary)
                and expr.left.op == "+"
            ):
                inner_rv = _const_i64(expr.left.right)
                if inner_rv is not None:
                    return _simplify_arith(
                        LIRBinary(
                            "+",
                            expr.left.left,
                            LIRConst(inner_rv + rv, expr.dtype),
                            expr.dtype,
                        )
                    )
        elif expr.op == "-":
            if lv is not None and rv is not None:
                return LIRConst(lv - rv, expr.dtype)
            if rv == 0:
                return expr.left
            if lv == 0:
                return _simplify_arith(LIRUnary("-", expr.right, expr.dtype))
        elif expr.op == "*":
            if lv is not None and rv is not None:
                return LIRConst(lv * rv, expr.dtype)
            if lv == 0 or rv == 0:
                return LIRConst(0, expr.dtype)
            if lv == 1:
                return expr.right
            if rv == 1:
                return expr.left
    return expr


def _subst_expr(expr: LIRExpr, env: Mapping[str, LIRExpr]) -> LIRExpr:
    """Substitute scalar variables in ``expr`` according to ``env``."""
    if isinstance(expr, LIRConst):
        return expr
    if isinstance(expr, LIRVar):
        return env.get(expr.name, expr)
    if isinstance(expr, LIRUnary):
        return _simplify_arith(
            LIRUnary(expr.op, _subst_expr(expr.operand, env), expr.dtype)
        )
    if isinstance(expr, LIRBinary):
        return _simplify_arith(
            LIRBinary(
                expr.op,
                _subst_expr(expr.left, env),
                _subst_expr(expr.right, env),
                expr.dtype,
            )
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _subst_expr(expr.cond, env),
            _subst_expr(expr.then_val, env),
            _subst_expr(expr.else_val, env),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        return LIRLoad(
            expr.buffer,
            tuple(_subst_expr(i, env) for i in expr.indices),
            expr.dtype,
            expr.address_space,
        )
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func, tuple(_subst_expr(a, env) for a in expr.args), expr.dtype
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_subst_expr(expr.expr, env), expr.dtype)
    return expr


def _affine_linear_form(expr: LIRExpr) -> tuple[int, dict[str, int]] | None:
    """Represent an integer affine ``LIRExpr`` as ``(const, {var: coeff})``."""
    if isinstance(expr, LIRConst) and expr.dtype.is_int and not isinstance(
        expr.value, bool
    ):
        return int(expr.value), {}
    if isinstance(expr, LIRVar) and expr.dtype.is_int:
        return 0, {expr.name: 1}
    if isinstance(expr, LIRUnary) and expr.op == "-" and expr.dtype.is_int:
        sub = _affine_linear_form(expr.operand)
        if sub is None:
            return None
        return -sub[0], {k: -v for k, v in sub[1].items() if v != 0}
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        if expr.op in ("+", "-"):
            lf = _affine_linear_form(expr.left)
            rf = _affine_linear_form(expr.right)
            if lf is None or rf is None:
                return None
            sign = 1 if expr.op == "+" else -1
            cst = lf[0] + sign * rf[0]
            terms = dict(lf[1])
            for k, v in rf[1].items():
                nv = terms.get(k, 0) + sign * v
                if nv == 0:
                    terms.pop(k, None)
                else:
                    terms[k] = nv
            return cst, terms
        if expr.op == "*":
            lf = _affine_linear_form(expr.left)
            rf = _affine_linear_form(expr.right)
            if lf is None or rf is None:
                return None
            if not lf[1]:
                c = lf[0]
                return c * rf[0], {k: c * v for k, v in rf[1].items() if c * v != 0}
            if not rf[1]:
                c = rf[0]
                return c * lf[0], {k: c * v for k, v in lf[1].items() if c * v != 0}
            return None
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _affine_linear_form(expr.expr)
    return None


def _simplify_affine_diff(lhs: LIRExpr, rhs: LIRExpr) -> LIRExpr:
    """Compute a simplified ``i64`` expression for ``lhs - rhs``."""
    lf = _affine_linear_form(lhs)
    rf = _affine_linear_form(rhs)
    if lf is not None and rf is not None:
        cst = lf[0] - rf[0]
        terms = dict(lf[1])
        for k, v in rf[1].items():
            nv = terms.get(k, 0) - v
            if nv == 0:
                terms.pop(k, None)
            else:
                terms[k] = nv
        ordered = [(c, nm) for nm, c in sorted(terms.items()) if c != 0]
        return _build_affine_expr(cst, ordered)
    return _simplify_arith(LIRBinary("-", lhs, rhs, I64))


def _split_min_const_bound(stop: LIRExpr) -> tuple[LIRExpr, int] | None:
    """Match ``min(C, expr)`` or ``min(expr, C)`` with ``2 <= C <= 64``."""
    if not (isinstance(stop, LIRBinary) and stop.op == "min" and stop.dtype.is_int):
        return None
    lv = _const_i64(stop.left)
    rv = _const_i64(stop.right)
    if lv is not None and rv is None and 2 <= lv <= 64:
        return stop.right, lv
    if rv is not None and lv is None and 2 <= rv <= 64:
        return stop.left, rv
    return None


def _count_stmts(stmts: Sequence[LIRStmt]) -> int:
    total = 0
    for s in stmts:
        total += 1
        if isinstance(s, (LIRFor, LIRWhile, LIRAffineRegion)):
            total += _count_stmts(s.body)
        elif isinstance(s, LIRIf):
            total += _count_stmts(s.then_body) + _count_stmts(s.else_body)
    return total


def _all_inner_loops_small_tile(stmts: Sequence[LIRStmt]) -> bool:
    """Return True if every nested ``LIRFor`` is a small tagged/leaf tile."""
    for s in stmts:
        if isinstance(s, LIRFor):
            if s.parallel:
                return False
            upper = _const_trip_upper(s.start, s.stop)
            if upper is None or upper > 32:
                return False
            is_leaf = not _contains_loop_or_sync(s.body)
            is_tagged = (s.unroll is not None and s.unroll > 1) or s.vector_lanes > 1
            if not (is_leaf or is_tagged):
                return False
            if not _all_inner_loops_small_tile(s.body):
                return False
        elif isinstance(s, LIRIf):
            if not (
                _all_inner_loops_small_tile(s.then_body)
                and _all_inner_loops_small_tile(s.else_body)
            ):
                return False
        elif isinstance(s, LIRAffineRegion):
            if not _all_inner_loops_small_tile(s.body):
                return False
        elif isinstance(s, (LIRWhile, LIRKernelCall, LIRBarrier, LIRAtomic)):
            return False
    return True


def _specialize_full_tiles(kernel: LIRKernel) -> LIRKernel:
    """Generically specialize interior full-tile loops with ``min(C, bound)`` stops.

    For any compact non-parallel loop ``L`` whose body consists solely of small
    bounded tile loops (``<= 64``) with ``min(C, bound_expr)`` stops where
    ``bound_expr`` is invariant across ``L``, emits:

        if (bound_expr >= C && ...) {
            /* fast path: exact constant tile stops C */
        } else {
            /* boundary fallback: original dynamic min(C, bound_expr) */
        }
    """

    def _collect_invar_bounds(
        stmts: Sequence[LIRStmt],
        forbidden: set[str],
        out: list[tuple[LIRExpr, int]],
    ) -> None:
        local_forb = set(forbidden)
        for s in stmts:
            if isinstance(s, LIRAlloc):
                local_forb.add(s.name)
            elif isinstance(s, LIRLet):
                local_forb.add(s.name)
            elif isinstance(s, LIRFor):
                if _const_i64(s.start) == 0 and _const_i64(s.step) == 1:
                    matched = _split_min_const_bound(s.stop)
                    if matched is not None:
                        bound_expr, cst = matched
                        if _expr_vars(bound_expr).isdisjoint(local_forb):
                            if (bound_expr, cst) not in out:
                                out.append((bound_expr, cst))
                inner_forb = local_forb | {s.var}
                _collect_invar_bounds(s.body, inner_forb, out)
            elif isinstance(s, LIRIf):
                _collect_invar_bounds(s.then_body, local_forb, out)
                _collect_invar_bounds(s.else_body, local_forb, out)

    def _replace_bounds(
        stmts: Sequence[LIRStmt],
        known: set[tuple[LIRExpr, int]],
    ) -> tuple[LIRStmt, ...]:
        res: list[LIRStmt] = []
        for s in stmts:
            if isinstance(s, LIRFor):
                new_stop = s.stop
                if _const_i64(s.start) == 0 and _const_i64(s.step) == 1:
                    matched = _split_min_const_bound(s.stop)
                    if matched is not None and matched in known:
                        new_stop = LIRConst(matched[1], s.stop.dtype)
                res.append(
                    LIRFor(
                        var=s.var,
                        start=s.start,
                        stop=new_stop,
                        step=s.step,
                        body=_replace_bounds(s.body, known),
                        parallel=s.parallel,
                        unroll=s.unroll,
                        vector_lanes=s.vector_lanes,
                    )
                )
            elif isinstance(s, LIRIf):
                res.append(
                    LIRIf(
                        s.cond,
                        _replace_bounds(s.then_body, known),
                        _replace_bounds(s.else_body, known),
                        uniform=s.uniform,
                    )
                )
            else:
                res.append(s)
        return tuple(res)

    def _transform_block(stmts: Sequence[LIRStmt]) -> tuple[LIRStmt, ...]:
        out: list[LIRStmt] = []
        for s in stmts:
            if isinstance(s, LIRFor):
                if (
                    not s.parallel
                    and _count_stmts(s.body) <= 32
                    and _all_inner_loops_small_tile(s.body)
                ):
                    bounds: list[tuple[LIRExpr, int]] = []
                    _collect_invar_bounds(s.body, {s.var}, bounds)
                    if bounds:
                        conds = [
                            LIRBinary(">=", b_expr, LIRConst(cst, b_expr.dtype), BOOL)
                            for b_expr, cst in bounds
                        ]
                        cond = _conjoin(conds)
                        assert cond is not None
                        fast_loop = LIRFor(
                            var=s.var,
                            start=s.start,
                            stop=s.stop,
                            step=s.step,
                            body=_replace_bounds(s.body, set(bounds)),
                            parallel=s.parallel,
                            unroll=s.unroll,
                            vector_lanes=s.vector_lanes,
                        )
                        out.append(LIRIf(cond, (fast_loop,), (s,), uniform=False))
                        continue
                out.append(
                    LIRFor(
                        var=s.var,
                        start=s.start,
                        stop=s.stop,
                        step=s.step,
                        body=_transform_block(s.body),
                        parallel=s.parallel,
                        unroll=s.unroll,
                        vector_lanes=s.vector_lanes,
                    )
                )
            elif isinstance(s, LIRIf):
                out.append(
                    LIRIf(
                        s.cond,
                        _transform_block(s.then_body),
                        _transform_block(s.else_body),
                        uniform=s.uniform,
                    )
                )
            elif isinstance(s, LIRWhile):
                out.append(
                    LIRWhile(
                        cond=s.cond,
                        body=_transform_block(s.body),
                        max_iters=s.max_iters,
                        name=s.name,
                        uniform=s.uniform,
                    )
                )
            elif isinstance(s, LIRAffineRegion):
                out.append(
                    LIRAffineRegion(
                        name=s.name,
                        body=_transform_block(s.body),
                        inputs=s.inputs,
                        outputs=s.outputs,
                        params=s.params,
                    )
                )
            else:
                out.append(s)
        return tuple(out)

    return LIRKernel(
        name=kernel.name,
        params=kernel.params,
        body=_transform_block(kernel.body),
        return_type=kernel.return_type,
    )


def _indices_injective_2d(
    indices: Sequence[LIRExpr],
    i_var: str,
    mr: int,
    j_var: str,
    nr: int,
) -> bool:
    """Return True if ``(i_var, j_var) in [0..mr) x [0..nr)`` maps injectively."""
    forms = [_affine_linear_form(idx) for idx in indices]
    i_only_axes: list[int] = []
    j_only_axes: list[int] = []
    for ax, form in enumerate(forms):
        if form is None:
            continue
        ci = form[1].get(i_var, 0)
        cj = form[1].get(j_var, 0)
        if ci != 0 and cj == 0:
            i_only_axes.append(ax)
        elif cj != 0 and ci == 0:
            j_only_axes.append(ax)
    if i_only_axes and j_only_axes:
        return True
    # Also support 1D flattened indexing: ci * i_var + cj * j_var without overlap.
    for form in forms:
        if form is None:
            continue
        ci = abs(form[1].get(i_var, 0))
        cj = abs(form[1].get(j_var, 0))
        if ci > 0 and cj > 0 and (ci >= nr * cj or cj >= mr * ci):
            return True
    return False


def _promote_register_accumulators(kernel: LIRKernel) -> LIRKernel:
    """Generically hoist 2D constant-bound register-tile accumulators out of reductions.

    Matches ANY non-parallel reduction loop ``L_k`` wrapping a constant-bound 2D
    inner nest ``L_i`` (``unroll > 1``, ``2 <= MR <= 12``) -> ``L_j``
    (``vector_lanes > 1`` or ``unroll > 1``, ``2 <= NR <= 16``, ``MR * NR <= 64``)
    that accumulates into an injective, ``L_k``-invariant slice of a non-aliased
    ``restrict`` buffer parameter or ``PRIVATE`` allocation:

        buf[idx(i, j)] = buf[idx(i, j)] <+|*> contrib(k, i, j)

    Rewrites into pure LIR nodes:
    1. Hoisted scalar register accumulators ``__reg_<id>_<r>_<c>`` loaded once
       before ``L_k`` (preserving exact IEEE-754 evaluation order per cell).
    2. Inside ``L_k``: hoists ``i``-invariant loads once per column ``c``, hoists
       ``j``-invariant loads once per row ``r``, and emits scalar compound updates
       (enabling compiler SLP AVX2/NEON ``vfmadd231pd`` vectorization with zero
       register spills).
    3. Single writeback to ``buf[idx(r, c)]`` after ``L_k``.
    """
    # Buffers known to be non-aliased with other buffers in the kernel.
    top_bufs: dict[str, tuple[LIRType, AddressSpace]] = {}
    for p in kernel.params:
        if (
            p.is_buffer
            and not p.readonly
            and p.address_space is not AddressSpace.CONSTANT
        ):
            top_bufs[p.name] = (p.dtype, p.address_space)

    tag_counter = 0

    def _next_tag() -> int:
        nonlocal tag_counter
        cur = tag_counter
        tag_counter += 1
        return cur

    def _classify_loads(
        expr: LIRExpr, i_var: str, j_var: str
    ) -> tuple[list[LIRLoad], list[LIRLoad], list[LIRLoad]]:
        """Partition distinct ``LIRLoad`` nodes by dependence on ``(i_var, j_var)``."""
        invar: list[LIRLoad] = []
        j_only: list[LIRLoad] = []
        i_only: list[LIRLoad] = []

        def _walk(node: LIRExpr) -> None:
            if isinstance(node, LIRLoad):
                vs = _expr_vars(node)
                has_i = i_var in vs
                has_j = j_var in vs
                if not has_i and not has_j:
                    if node not in invar:
                        invar.append(node)
                elif has_j and not has_i:
                    if node not in j_only:
                        j_only.append(node)
                elif has_i and not has_j:
                    if node not in i_only:
                        i_only.append(node)
                return
            if isinstance(node, LIRUnary):
                _walk(node.operand)
            elif isinstance(node, LIRBinary):
                _walk(node.left)
                _walk(node.right)
            elif isinstance(node, LIRSelect):
                _walk(node.cond)
                _walk(node.then_val)
                _walk(node.else_val)
            elif isinstance(node, LIRCall):
                for a in node.args:
                    _walk(a)
            elif isinstance(node, LIRCast):
                _walk(node.expr)

        _walk(expr)
        return invar, j_only, i_only

    def _replace_loads(
        expr: LIRExpr, load_map: Mapping[LIRLoad, LIRVar]
    ) -> LIRExpr:
        if isinstance(expr, LIRLoad):
            return load_map.get(expr, expr)
        if isinstance(expr, LIRUnary):
            return LIRUnary(expr.op, _replace_loads(expr.operand, load_map), expr.dtype)
        if isinstance(expr, LIRBinary):
            return LIRBinary(
                expr.op,
                _replace_loads(expr.left, load_map),
                _replace_loads(expr.right, load_map),
                expr.dtype,
            )
        if isinstance(expr, LIRSelect):
            return LIRSelect(
                _replace_loads(expr.cond, load_map),
                _replace_loads(expr.then_val, load_map),
                _replace_loads(expr.else_val, load_map),
                expr.dtype,
            )
        if isinstance(expr, LIRCall):
            return LIRCall(
                expr.func,
                tuple(_replace_loads(a, load_map) for a in expr.args),
                expr.dtype,
            )
        if isinstance(expr, LIRCast):
            return LIRCast(_replace_loads(expr.expr, load_map), expr.dtype)
        return expr

    def _try_promote_loop(
        loop: LIRFor,
        bufs: Mapping[str, tuple[LIRType, AddressSpace]],
    ) -> tuple[LIRStmt, ...] | None:
        if loop.parallel or len(loop.body) != 1:
            return None
        li = loop.body[0]
        if not isinstance(li, LIRFor) or li.parallel or len(li.body) != 1:
            return None
        if _const_i64(li.start) != 0 or _const_i64(li.step) != 1:
            return None
        mr = _const_i64(li.stop)
        if mr is None or not (2 <= mr <= 12):
            return None
        if li.unroll is None or li.unroll <= 1:
            return None

        lj = li.body[0]
        if not isinstance(lj, LIRFor) or lj.parallel or not lj.body:
            return None
        if _const_i64(lj.start) != 0 or _const_i64(lj.step) != 1:
            return None
        nr = _const_i64(lj.stop)
        if nr is None or not (2 <= nr <= 16) or mr * nr > 64:
            return None
        if lj.vector_lanes <= 1 and (lj.unroll is None or lj.unroll <= 1):
            return None

        # Inner body: optional pure LIRLet bindings followed by one LIRStore.
        let_env: dict[str, LIRExpr] = {}
        for pre in lj.body[:-1]:
            if not isinstance(pre, LIRLet):
                return None
            let_env[pre.name] = _subst_expr(pre.value, let_env)
        st = lj.body[-1]
        if not isinstance(st, LIRStore) or not st.indices:
            return None
        if st.buffer not in bufs:
            return None
        buf_ty, buf_space = bufs[st.buffer]
        if st.address_space is not buf_space:
            return None

        st_indices = tuple(_subst_expr(idx, let_env) for idx in st.indices)
        st_value = _subst_expr(st.value, let_env)

        acc_op: str | None = None
        contrib: LIRExpr | None = None
        expected_load = LIRLoad(st.buffer, st_indices, buf_ty, buf_space)
        if st.op in ("+", "*"):
            acc_op = st.op
            contrib = st_value
        elif (
            st.op is None
            and isinstance(st_value, LIRBinary)
            and st_value.op in ("+", "*")
        ):
            if st_value.left == expected_load:
                acc_op = st_value.op
                contrib = st_value.right
            elif st_value.right == expected_load:
                acc_op = st_value.op
                contrib = st_value.left
        if acc_op is None or contrib is None:
            return None

        # Safety checks:
        # 1) Target buffer must not be loaded elsewhere inside contrib.
        if st.buffer in _expr_loads(contrib):
            return None
        # 2) Target indices must be invariant in the reduction loop variable.
        for idx in st_indices:
            if loop.var in _expr_vars(idx):
                return None
        # 3) Distinct (i_var, j_var) cells must map to distinct buffer locations.
        if not _indices_injective_2d(st_indices, li.var, mr, lj.var, nr):
            return None

        tag = _next_tag()

        # 1) Hoisted scalar register accumulators initialized from buf before loop.
        pre_allocs: list[LIRStmt] = []
        reg_names: list[list[str]] = []
        cell_indices: list[list[tuple[LIRExpr, ...]]] = []
        li_dt = li.start.dtype
        lj_dt = lj.start.dtype
        for r in range(mr):
            row_regs: list[str] = []
            row_idxs: list[tuple[LIRExpr, ...]] = []
            for c in range(nr):
                env_rc = {li.var: LIRConst(r, li_dt), lj.var: LIRConst(c, lj_dt)}
                idx_rc = tuple(_subst_expr(idx, env_rc) for idx in st_indices)
                rname = f"__reg_{tag}_{r}_{c}"
                row_regs.append(rname)
                row_idxs.append(idx_rc)
                pre_allocs.append(
                    LIRAlloc(
                        name=rname,
                        dtype=buf_ty,
                        shape=(),
                        address_space=AddressSpace.PRIVATE,
                        init=LIRLoad(st.buffer, idx_rc, buf_ty, buf_space),
                    )
                )
            reg_names.append(row_regs)
            cell_indices.append(row_idxs)

        # 2) Inside reduction loop: hoist loop-invariant, j-only (shared across
        #    rows), and i-only (shared across columns) loads as immutable LIRLets.
        invar_loads, j_loads, i_loads = _classify_loads(contrib, li.var, lj.var)
        k_body: list[LIRStmt] = []

        invar_map: dict[LIRLoad, LIRVar] = {}
        for l_idx, ld in enumerate(invar_loads):
            lname = f"__inv_{tag}_{l_idx}"
            k_body.append(LIRLet(lname, ld, ld.dtype))
            invar_map[ld] = LIRVar(lname, ld.dtype)

        j_maps: list[dict[LIRLoad, LIRVar]] = [dict(invar_map) for _ in range(nr)]
        for l_idx, ld in enumerate(j_loads):
            for c in range(nr):
                lname = f"__sh_{tag}_{l_idx}_{c}"
                ld_c = _subst_expr(ld, {lj.var: LIRConst(c, lj_dt)})
                k_body.append(LIRLet(lname, ld_c, ld.dtype))
                j_maps[c][ld] = LIRVar(lname, ld.dtype)

        for r in range(mr):
            row_map: dict[LIRLoad, LIRVar] = {}
            for l_idx, ld in enumerate(i_loads):
                lname = f"__row_{tag}_{l_idx}_{r}"
                ld_r = _subst_expr(ld, {li.var: LIRConst(r, li_dt)})
                k_body.append(LIRLet(lname, ld_r, ld.dtype))
                row_map[ld] = LIRVar(lname, ld.dtype)

            for c in range(nr):
                combined_map = {**j_maps[c], **row_map}
                expr_rc = _replace_loads(contrib, combined_map)
                expr_rc = _subst_expr(
                    expr_rc, {li.var: LIRConst(r, li_dt), lj.var: LIRConst(c, lj_dt)}
                )
                k_body.append(
                    LIRStore(
                        buffer=reg_names[r][c],
                        indices=(),
                        value=expr_rc,
                        address_space=AddressSpace.PRIVATE,
                        op=acc_op,
                    )
                )

        promoted_loop = LIRFor(
            var=loop.var,
            start=loop.start,
            stop=loop.stop,
            step=loop.step,
            body=tuple(k_body),
            parallel=False,
            unroll=loop.unroll,
            vector_lanes=1,
        )

        # 3) Write back register accumulators once after the reduction loop.
        post_stores: list[LIRStmt] = []
        for r in range(mr):
            for c in range(nr):
                post_stores.append(
                    LIRStore(
                        buffer=st.buffer,
                        indices=cell_indices[r][c],
                        value=LIRVar(reg_names[r][c], buf_ty),
                        address_space=buf_space,
                    )
                )

        return (*pre_allocs, promoted_loop, *post_stores)

    def _transform_block(
        stmts: Sequence[LIRStmt],
        bufs: Mapping[str, tuple[LIRType, AddressSpace]],
    ) -> tuple[LIRStmt, ...]:
        local_bufs = dict(bufs)
        out: list[LIRStmt] = []
        for s in stmts:
            if isinstance(s, LIRAlloc):
                if s.is_buffer and s.address_space is AddressSpace.PRIVATE:
                    local_bufs[s.name] = (s.dtype, s.address_space)
                out.append(s)
            elif isinstance(s, LIRFor):
                promoted = _try_promote_loop(s, local_bufs)
                if promoted is not None:
                    out.extend(promoted)
                else:
                    out.append(
                        LIRFor(
                            var=s.var,
                            start=s.start,
                            stop=s.stop,
                            step=s.step,
                            body=_transform_block(s.body, local_bufs),
                            parallel=s.parallel,
                            unroll=s.unroll,
                            vector_lanes=s.vector_lanes,
                        )
                    )
            elif isinstance(s, LIRIf):
                out.append(
                    LIRIf(
                        s.cond,
                        _transform_block(s.then_body, local_bufs),
                        _transform_block(s.else_body, local_bufs),
                        uniform=s.uniform,
                    )
                )
            elif isinstance(s, LIRWhile):
                out.append(
                    LIRWhile(
                        cond=s.cond,
                        body=_transform_block(s.body, local_bufs),
                        max_iters=s.max_iters,
                        name=s.name,
                        uniform=s.uniform,
                    )
                )
            elif isinstance(s, LIRAffineRegion):
                out.append(
                    LIRAffineRegion(
                        name=s.name,
                        body=_transform_block(s.body, local_bufs),
                        inputs=s.inputs,
                        outputs=s.outputs,
                        params=s.params,
                    )
                )
            else:
                out.append(s)
        return tuple(out)

    return LIRKernel(
        name=kernel.name,
        params=kernel.params,
        body=_transform_block(kernel.body, top_bufs),
        return_type=kernel.return_type,
    )


def optimize_lir(kernel: LIRKernel) -> LIRKernel:
    """Apply generic, semantics-preserving LIR optimizations.

    1. :func:`_specialize_full_tiles`: hoists loop-invariant ``min(C, bound)``
       checks out of compact tile nests so interior tiles use constant bounds.
    2. :func:`_promote_register_accumulators`: promotes 2D constant-bound
       unrolled/SIMD reduction tiles to hoisted scalar register accumulators
       with shared-load hoisting and single post-reduction writeback.
    """
    opt = _specialize_full_tiles(kernel)
    opt = _promote_register_accumulators(opt)
    return opt


# ---------------------------------------------------------------------------
# Dependency-free C99 Emitter: emit_c(kernel) -> str
# ---------------------------------------------------------------------------


_C_MATH_F32: dict[str, str] = {
    "abs": "fabsf",
    "fabs": "fabsf",
    "sqrt": "sqrtf",
    "exp": "expf",
    "exp2": "exp2f",
    "log": "logf",
    "log2": "log2f",
    "log10": "log10f",
    "sin": "sinf",
    "cos": "cosf",
    "tan": "tanf",
    "asin": "asinf",
    "acos": "acosf",
    "atan": "atanf",
    "atan2": "atan2f",
    "sinh": "sinhf",
    "cosh": "coshf",
    "tanh": "tanhf",
    "floor": "floorf",
    "ceil": "ceilf",
    "erf": "erff",
    "erfc": "erfcf",
    "fmin": "fminf",
    "fmax": "fmaxf",
    "pow": "powf",
}

_C_MATH_F64: dict[str, str] = {
    "abs": "fabs",
    "fabs": "fabs",
    "sqrt": "sqrt",
    "exp": "exp",
    "exp2": "exp2",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "atan2": "atan2",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "floor": "floor",
    "ceil": "ceil",
    "erf": "erf",
    "erfc": "erfc",
    "fmin": "fmin",
    "fmax": "fmax",
    "pow": "pow",
}


def _contains_loop_or_sync(stmts: Sequence[LIRStmt]) -> bool:
    """Return True if ``stmts`` contains a nested loop, call, barrier, or atomic."""
    for s in stmts:
        if isinstance(s, (LIRFor, LIRWhile, LIRKernelCall, LIRBarrier, LIRAtomic)):
            return True
        if isinstance(s, LIRAffineRegion) and _contains_loop_or_sync(s.body):
            return True
        if isinstance(s, LIRIf) and (
            _contains_loop_or_sync(s.then_body) or _contains_loop_or_sync(s.else_body)
        ):
            return True
    return False


class _CEmitter:
    """Clean C99 code generator consuming :class:`LIRKernel`."""

    def __init__(
        self,
        kernel: LIRKernel,
        *,
        openmp: bool = True,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
        callees: Sequence[LIRKernel] = (),
        emit_callee_defs: bool = False,
    ) -> None:
        self.kernel = kernel
        self.openmp = openmp
        self.simd = simd
        self.unroll_pragmas = unroll_pragmas
        self.restrict = restrict
        self.callees = tuple(callees)
        self.emit_callee_defs = emit_callee_defs
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {}
        self.buffer_dtypes: dict[str, LIRType] = {}
        self.scalar_dtypes: dict[str, LIRType] = {}
        self.scalar_allocs: set[str] = set()
        self.helpers: set[str] = set()
        self._while_counter = 0
        self._ctmp_counter = 0
        for p in kernel.params:
            if p.is_buffer:
                self.buffer_shapes[p.name] = p.shape
                self.buffer_dtypes[p.name] = p.dtype
            else:
                self.scalar_dtypes[p.name] = p.dtype

    def _fresh_ctmp(self, prefix: str = "__ctmp") -> str:
        idx = self._ctmp_counter
        self._ctmp_counter += 1
        return f"{prefix}_{idx}"

    def _format_signature(self, knl: LIRKernel) -> str:
        ret_c = "void" if knl.return_type is None else knl.return_type.c_type
        sig_params: list[str] = []
        for p in knl.params:
            if p.is_buffer:
                qual = (
                    "const "
                    if (p.readonly or p.address_space is AddressSpace.CONSTANT)
                    else ""
                )
                r_qual = "__restrict__ " if self.restrict else ""
                sig_params.append(f"{qual}{p.dtype.c_type} *{r_qual}{p.name}")
            elif p.dtype.is_complex:
                comp_c = p.dtype.component_type.c_type
                sig_params.append(f"{comp_c} {p.name}_re")
                sig_params.append(f"{comp_c} {p.name}_im")
            else:
                sig_params.append(f"{p.dtype.c_type} {p.name}")
        param_str = ", ".join(sig_params) if sig_params else "void"
        return f"{ret_c} {knl.name}({param_str})"

    def emit(self) -> str:
        callee_blocks: list[list[str]] = []
        for callee in self.callees:
            if self.emit_callee_defs:
                sub = _CEmitter(
                    callee,
                    openmp=self.openmp,
                    simd=self.simd,
                    unroll_pragmas=self.unroll_pragmas,
                    restrict=self.restrict,
                )
                sub_body: list[str] = []
                sub._emit_block(callee.body, sub_body, indent=1, in_parallel=False)
                if callee.return_type is not None and (
                    "__return__" in sub.scalar_dtypes
                    or "__return__" in sub.scalar_allocs
                ):
                    sub_body.append("    return __return__;")
                self.helpers.update(sub.helpers)
                sig = self._format_signature(callee)
                callee_blocks.append([f"static {sig} {{", *sub_body, "}", ""])
            else:
                callee_blocks.append([f"extern {self._format_signature(callee)};", ""])

        body_lines: list[str] = []
        self._emit_block(self.kernel.body, body_lines, indent=1, in_parallel=False)
        if self.kernel.return_type is not None and (
            "__return__" in self.scalar_dtypes
            or "__return__" in self.scalar_allocs
        ):
            body_lines.append("    return __return__;")

        lines: list[str] = [
            "/* Generated by loopty.ir.lir.emit_c (zero-loopy LIR -> C99) */",
            "#include <limits.h>",
            "#include <math.h>",
            "#include <stdbool.h>",
            "#include <stdint.h>",
            "#include <stdlib.h>",
            "",
        ]

        if "floordiv_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_floordiv_i64(int64_t a, int64_t b) {",
                    "    int64_t q = a / b;",
                    "    int64_t r = a % b;",
                    "    if (r != 0 && ((r < 0) != (b < 0))) q -= 1;",
                    "    return q;",
                    "}",
                    "",
                ]
            )
        if "mod_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_mod_i64(int64_t a, int64_t b) {",
                    "    int64_t r = a % b;",
                    "    if (r != 0 && ((r < 0) != (b < 0))) r += b;",
                    "    return r;",
                    "}",
                    "",
                ]
            )
        if "min_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_min_i64(int64_t a, int64_t b) {",
                    "    return a < b ? a : b;",
                    "}",
                    "",
                ]
            )
        if "max_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_max_i64(int64_t a, int64_t b) {",
                    "    return a > b ? a : b;",
                    "}",
                    "",
                ]
            )

        for block in callee_blocks:
            lines.extend(block)

        lines.append(f"{self._format_signature(self.kernel)} {{")
        lines.extend(body_lines)
        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    def _linear_index(
        self,
        buffer: str,
        indices: Sequence[LIRExpr],
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if len(indices) == 1:
            return self._emit_expr(indices[0], pre, pad)
        shape = self.buffer_shapes.get(buffer, ())
        acc = self._emit_expr(indices[0], pre, pad)
        for k in range(1, len(indices)):
            stride_expr = self._emit_expr(shape[k], pre, pad) if k < len(shape) else "1"
            idx_expr = self._emit_expr(indices[k], pre, pad)
            acc = f"(({acc}) * ({stride_expr}) + ({idx_expr}))"
        return acc

    def _emit_float_lit(self, fv: float, *, f32: bool) -> str:
        if f32:
            if math.isnan(fv):
                return "((float)NAN)"
            if math.isinf(fv):
                return "((float)INFINITY)" if fv > 0 else "((float)-INFINITY)"
            txt = repr(fv)
            if "." not in txt and "e" not in txt and "E" not in txt:
                txt += ".0"
            return f"{txt}f"
        if math.isnan(fv):
            return "((double)NAN)"
        if math.isinf(fv):
            return "((double)INFINITY)" if fv > 0 else "((double)-INFINITY)"
        txt = repr(fv)
        if "." not in txt and "e" not in txt and "E" not in txt:
            txt += ".0"
        return txt

    def _emit_const(self, expr: LIRConst) -> str:
        val = expr.value
        sc = expr.dtype.scalar
        if sc == "bool":
            return "true" if bool(val) else "false"
        if sc == "f64":
            return self._emit_float_lit(float(val), f32=False)  # type: ignore[arg-type]
        if sc == "f32":
            return self._emit_float_lit(float(val), f32=True)  # type: ignore[arg-type]
        iv = int(val)  # type: ignore[arg-type]
        if sc == "i64":
            if iv == -(1 << 63):
                return "INT64_MIN"
            return f"{iv}LL"
        if sc == "i32":
            if iv == -(1 << 31):
                return "INT32_MIN"
            return f"{iv}"
        if sc == "u64":
            return f"{iv}ULL"
        if sc == "u32":
            return f"{iv}U"
        return str(val)

    def _emit_complex_expr(
        self,
        expr: LIRExpr,
        pre: list[str],
        pad: str,
    ) -> tuple[str, str]:
        """Lower complex ``LIRExpr`` to explicit scalar ``(re, im)`` C99 exprs."""
        dt = expr.dtype
        f32 = dt.scalar == "complex64"
        comp_c = "float" if f32 else "double"
        zero_lit = "0.0f" if f32 else "0.0"

        if not dt.is_complex:
            val = self._emit_expr(expr, pre, pad)
            if dt.scalar not in ("f32", "f64"):
                val = f"(({comp_c})({val}))"
            return val, zero_lit

        if isinstance(expr, LIRConst):
            z = complex(expr.value)  # type: ignore[arg-type]
            return (
                self._emit_float_lit(z.real, f32=f32),
                self._emit_float_lit(z.imag, f32=f32),
            )

        if isinstance(expr, LIRVar):
            return f"{expr.name}_re", f"{expr.name}_im"

        if isinstance(expr, LIRLoad):
            if not expr.indices:
                return f"{expr.buffer}_re", f"{expr.buffer}_im"
            idx_c = self._linear_index(expr.buffer, expr.indices, pre, pad)
            idx_var = self._fresh_ctmp("__cidx")
            re_var = self._fresh_ctmp("__cre")
            im_var = self._fresh_ctmp("__cim")
            pre.append(f"{pad}const int64_t {idx_var} = (int64_t)({idx_c});")
            pre.append(
                f"{pad}const {comp_c} {re_var} = {expr.buffer}[2LL * {idx_var}];"
            )
            pre.append(
                f"{pad}const {comp_c} {im_var} = {expr.buffer}[2LL * {idx_var} + 1LL];"
            )
            return re_var, im_var

        if isinstance(expr, LIRUnary):
            if expr.op == "-":
                are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                return f"(-({are}))", f"(-({aim}))"
            if expr.op == "conj":
                are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                return are, f"(-({aim}))"
            if expr.op == "cexp_i":
                cos_fn = "cosf" if f32 else "cos"
                sin_fn = "sinf" if f32 else "sin"
                exp_fn = "expf" if f32 else "exp"
                if expr.operand.dtype.is_complex:
                    are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                    mag_v = self._fresh_ctmp("__cmag")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {mag_v} = {exp_fn}(-({aim}));")
                    pre.append(
                        f"{pad}const {comp_c} {re_v} = {mag_v} * {cos_fn}({are});"
                    )
                    pre.append(
                        f"{pad}const {comp_c} {im_v} = {mag_v} * {sin_fn}({are});"
                    )
                    return re_v, im_v
                th_c = self._emit_expr(expr.operand, pre, pad)
                th_v = self._fresh_ctmp("__cth")
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {th_v} = {th_c};")
                pre.append(f"{pad}const {comp_c} {re_v} = {cos_fn}({th_v});")
                pre.append(f"{pad}const {comp_c} {im_v} = {sin_fn}({th_v});")
                return re_v, im_v
            if expr.op == "cexp":
                cos_fn = "cosf" if f32 else "cos"
                sin_fn = "sinf" if f32 else "sin"
                exp_fn = "expf" if f32 else "exp"
                if expr.operand.dtype.is_complex:
                    are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                    mag_v = self._fresh_ctmp("__cexp")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {mag_v} = {exp_fn}({are});")
                    pre.append(
                        f"{pad}const {comp_c} {re_v} = {mag_v} * {cos_fn}({aim});"
                    )
                    pre.append(
                        f"{pad}const {comp_c} {im_v} = {mag_v} * {sin_fn}({aim});"
                    )
                    return re_v, im_v
                val_c = self._emit_expr(expr.operand, pre, pad)
                re_v = self._fresh_ctmp("__cre")
                pre.append(f"{pad}const {comp_c} {re_v} = {exp_fn}({val_c});")
                return re_v, zero_lit

        if isinstance(expr, LIRBinary):
            op = expr.op
            if not expr.left.dtype.is_complex and expr.right.dtype.is_complex:
                sc = self._emit_expr(expr.left, pre, pad)
                bre, bim = self._emit_complex_expr(expr.right, pre, pad)
                are, aim = sc, zero_lit
                if op == "+":
                    return f"({sc} + {bre})", bim
                if op == "-":
                    return f"({sc} - {bre})", f"(-({bim}))"
                if op == "*":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({sc_v} * {bre});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({sc_v} * {bim});")
                    return re_v, im_v
            elif expr.left.dtype.is_complex and not expr.right.dtype.is_complex:
                are, aim = self._emit_complex_expr(expr.left, pre, pad)
                sc = self._emit_expr(expr.right, pre, pad)
                bre, bim = sc, zero_lit
                if op == "+":
                    return f"({are} + {sc})", aim
                if op == "-":
                    return f"({are} - {sc})", aim
                if op == "*":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({are} * {sc_v});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({aim} * {sc_v});")
                    return re_v, im_v
                if op == "/":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({are} / {sc_v});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({aim} / {sc_v});")
                    return re_v, im_v
            else:
                are, aim = self._emit_complex_expr(expr.left, pre, pad)
                bre, bim = self._emit_complex_expr(expr.right, pre, pad)

            if op == "+":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {re_v} = ({are} + {bre});")
                pre.append(f"{pad}const {comp_c} {im_v} = ({aim} + {bim});")
                return re_v, im_v
            if op == "-":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {re_v} = ({are} - {bre});")
                pre.append(f"{pad}const {comp_c} {im_v} = ({aim} - {bim});")
                return re_v, im_v
            if op == "*":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(
                    f"{pad}const {comp_c} {re_v} = ({are} * {bre} - {aim} * {bim});"
                )
                pre.append(
                    f"{pad}const {comp_c} {im_v} = ({are} * {bim} + {aim} * {bre});"
                )
                return re_v, im_v
            if op == "/":
                den_v = self._fresh_ctmp("__cden")
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(
                    f"{pad}const {comp_c} {den_v} = ({bre} * {bre} + {bim} * {bim});"
                )
                pre.append(
                    f"{pad}const {comp_c} {re_v} = "
                    f"({are} * {bre} + {aim} * {bim}) / {den_v};"
                )
                pre.append(
                    f"{pad}const {comp_c} {im_v} = "
                    f"({aim} * {bre} - {are} * {bim}) / {den_v};"
                )
                return re_v, im_v

        if isinstance(expr, LIRSelect):
            cond_c = self._emit_expr(expr.cond, pre, pad)
            cond_v = self._fresh_ctmp("__ccond")
            pre.append(f"{pad}const bool {cond_v} = ({cond_c});")
            tre, tim = self._emit_complex_expr(expr.then_val, pre, pad)
            ere, eim = self._emit_complex_expr(expr.else_val, pre, pad)
            re_v = self._fresh_ctmp("__cre")
            im_v = self._fresh_ctmp("__cim")
            pre.append(f"{pad}const {comp_c} {re_v} = ({cond_v} ? ({tre}) : ({ere}));")
            pre.append(f"{pad}const {comp_c} {im_v} = ({cond_v} ? ({tim}) : ({eim}));")
            return re_v, im_v

        if isinstance(expr, LIRCall):
            fn = expr.func
            if fn in ("conj", "cexp", "cexp_i") and len(expr.args) == 1:
                return self._emit_complex_expr(
                    LIRUnary(fn, expr.args[0], expr.dtype), pre, pad
                )
            if fn in ("cmplx", "complex", "make_complex") and len(expr.args) == 2:
                re_c = self._emit_expr(expr.args[0], pre, pad)
                im_c = self._emit_expr(expr.args[1], pre, pad)
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {re_v} = ({comp_c})({re_c});")
                pre.append(f"{pad}const {comp_c} {im_v} = ({comp_c})({im_c});")
                return re_v, im_v

        if isinstance(expr, LIRCast):
            if expr.expr.dtype.is_complex:
                are, aim = self._emit_complex_expr(expr.expr, pre, pad)
                return f"(({comp_c})({are}))", f"(({comp_c})({aim}))"
            val_c = self._emit_expr(expr.expr, pre, pad)
            return f"(({comp_c})({val_c}))", zero_lit

        raise TypeError(
            f"Unsupported complex LIRExpr in emit_c: {type(expr).__name__}"
        )

    def _emit_expr(
        self,
        expr: LIRExpr,
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if isinstance(expr, LIRConst):
            return self._emit_const(expr)
        if isinstance(expr, LIRVar):
            return expr.name
        if isinstance(expr, LIRUnary):
            if expr.op in ("real", "imag", "cabs"):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.operand, buf, pad)
                if expr.op == "real":
                    return are
                if expr.op == "imag":
                    return aim
                fn = "hypotf" if expr.dtype == F32 else "hypot"
                return f"{fn}({are}, {aim})"
            inner = self._emit_expr(expr.operand, pre, pad)
            return f"({expr.op}({inner}))"
        if isinstance(expr, LIRBinary):
            if expr.left.dtype.is_complex or expr.right.dtype.is_complex:
                buf = pre if pre is not None else []
                lre, lim = self._emit_complex_expr(expr.left, buf, pad)
                rre, rim = self._emit_complex_expr(expr.right, buf, pad)
                if expr.op == "==":
                    return f"(({lre} == {rre}) && ({lim} == {rim}))"
                if expr.op == "!=":
                    return f"(({lre} != {rre}) || ({lim} != {rim}))"
                raise TypeError(
                    f"Unsupported complex scalar binary op in emit_c: {expr.op!r}"
                )
            lhs = self._emit_expr(expr.left, pre, pad)
            rhs = self._emit_expr(expr.right, pre, pad)
            op = expr.op
            if op == "//":
                if expr.dtype.is_float:
                    fn = "floorf" if expr.dtype == F32 else "floor"
                    return f"{fn}(({lhs}) / ({rhs}))"
                self.helpers.add("floordiv_i64")
                return f"loopty_floordiv_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "%":
                if expr.dtype.is_float:
                    fn = "fmodf" if expr.dtype == F32 else "fmod"
                    return f"{fn}({lhs}, {rhs})"
                self.helpers.add("mod_i64")
                return f"loopty_mod_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "min":
                if expr.dtype == F32:
                    return f"fminf({lhs}, {rhs})"
                if expr.dtype == F64:
                    return f"fmin({lhs}, {rhs})"
                self.helpers.add("min_i64")
                return f"loopty_min_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "max":
                if expr.dtype == F32:
                    return f"fmaxf({lhs}, {rhs})"
                if expr.dtype == F64:
                    return f"fmax({lhs}, {rhs})"
                self.helpers.add("max_i64")
                return f"loopty_max_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "pow":
                fn = "powf" if expr.dtype == F32 else "pow"
                return (
                    f"{fn}((double)({lhs}), (double)({rhs}))"
                    if fn == "pow"
                    else f"{fn}({lhs}, {rhs})"
                )
            if (
                op == "+"
                and isinstance(expr.right, LIRConst)
                and not isinstance(expr.right.value, (bool, complex))
                and expr.right.value < 0  # type: ignore[operator]
            ):
                pos_rhs = self._emit_const(
                    LIRConst(-expr.right.value, expr.right.dtype)  # type: ignore[operator]
                )
                return f"({lhs} - {pos_rhs})"
            return f"({lhs} {op} {rhs})"
        if isinstance(expr, LIRSelect):
            c = self._emit_expr(expr.cond, pre, pad)
            t = self._emit_expr(expr.then_val, pre, pad)
            e = self._emit_expr(expr.else_val, pre, pad)
            return f"(({c}) ? ({t}) : ({e}))"
        if isinstance(expr, LIRLoad):
            if not expr.indices:
                return expr.buffer
            idx = self._linear_index(expr.buffer, expr.indices, pre, pad)
            return f"{expr.buffer}[{idx}]"
        if isinstance(expr, LIRCall):
            if expr.func in ("real", "creal") and len(expr.args) == 1:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return are
            if expr.func in ("imag", "cimag") and len(expr.args) == 1:
                buf = pre if pre is not None else []
                _are, aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return aim
            if (
                expr.func in ("cabs", "abs")
                and len(expr.args) == 1
                and expr.args[0].dtype.is_complex
            ):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.args[0], buf, pad)
                fn = "hypotf" if expr.dtype == F32 else "hypot"
                return f"{fn}({are}, {aim})"
            call_args: list[str] = []
            for a in expr.args:
                if a.dtype.is_complex:
                    buf = pre if pre is not None else []
                    are, aim = self._emit_complex_expr(a, buf, pad)
                    call_args.extend((are, aim))
                else:
                    call_args.append(self._emit_expr(a, pre, pad))
            args_c = ", ".join(call_args)
            if expr.func == "abs":
                if expr.dtype == F32:
                    return f"fabsf({args_c})"
                if expr.dtype == F64:
                    return f"fabs({args_c})"
                if expr.dtype == I64:
                    return f"llabs({args_c})"
                return f"abs({args_c})"
            if expr.dtype == F32 and expr.func in _C_MATH_F32:
                return f"{_C_MATH_F32[expr.func]}({args_c})"
            if expr.func in _C_MATH_F64:
                return f"{_C_MATH_F64[expr.func]}({args_c})"
            return f"{expr.func}({args_c})"
        if isinstance(expr, LIRCast):
            if expr.expr.dtype.is_complex:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.expr, buf, pad)
                return f"(({expr.dtype.c_type})({are}))"
            inner = self._emit_expr(expr.expr, pre, pad)
            return f"(({expr.dtype.c_type})({inner}))"
        raise TypeError(f"Unsupported LIRExpr in emit_c: {type(expr).__name__}")

    def _emit_buffer_slice(
        self,
        sl: LIRBufferSlice,
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        shape = self.buffer_shapes.get(sl.buffer, ())
        parts: list[str] = []
        if sl.indices:
            acc = self._emit_expr(sl.indices[0], pre, pad)
            for k in range(1, len(sl.indices)):
                stride_e = (
                    self._emit_expr(shape[k], pre, pad) if k < len(shape) else "1LL"
                )
                idx_e = self._emit_expr(sl.indices[k], pre, pad)
                acc = f"(({acc}) * ({stride_e}) + ({idx_e}))"
            for k in range(len(sl.indices), len(shape)):
                stride_e = self._emit_expr(shape[k], pre, pad)
                acc = f"(({acc}) * ({stride_e}))"
            parts.append(acc)
        if not (
            isinstance(sl.offset, LIRConst)
            and sl.offset.dtype.is_int
            and not isinstance(sl.offset.value, bool)
            and int(sl.offset.value) == 0
        ):
            parts.append(self._emit_expr(sl.offset, pre, pad))
        if not parts:
            return sl.buffer
        flat_off = parts[0] if len(parts) == 1 else f"(({parts[0]}) + ({parts[1]}))"
        bdt = self.buffer_dtypes.get(sl.buffer)
        if bdt is not None and bdt.is_complex:
            flat_off = f"(2LL * ({flat_off}))"
        return f"({sl.buffer} + ({flat_off}))"

    def _emit_block(
        self,
        stmts: Sequence[LIRStmt],
        out: list[str],
        indent: int,
        *,
        in_parallel: bool = False,
    ) -> None:
        pad = "    " * indent
        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                if stmt.is_buffer:
                    self.buffer_shapes[stmt.name] = stmt.shape
                    self.buffer_dtypes[stmt.name] = stmt.dtype
                    pre: list[str] = []
                    if all(
                        isinstance(s, LIRConst)
                        and s.dtype.is_int
                        and not isinstance(s.value, bool)
                        and int(s.value) > 0  # type: ignore[arg-type]
                        for s in stmt.shape
                    ):
                        static_prod = 1
                        for s in stmt.shape:
                            assert isinstance(s, LIRConst)
                            static_prod *= int(s.value)  # type: ignore[arg-type]
                        if stmt.dtype.is_complex:
                            total_decl = str(2 * static_prod)
                            total_bound = f"{static_prod}LL"
                        else:
                            total_decl = str(static_prod)
                            total_bound = f"{static_prod}LL"
                    else:
                        raw_prod = " * ".join(
                            f"({self._emit_expr(s, pre, pad)})" for s in stmt.shape
                        )
                        total_decl = (
                            f"2LL * ({raw_prod})" if stmt.dtype.is_complex else raw_prod
                        )
                        total_bound = raw_prod
                    out.extend(pre)
                    out.append(f"{pad}{stmt.dtype.c_type} {stmt.name}[{total_decl}];")
                    if stmt.init is not None:
                        idx_var = f"__init_{stmt.name}"
                        if stmt.dtype.is_complex:
                            init_pre: list[str] = []
                            ire, iim = self._emit_complex_expr(stmt.init, init_pre, pad)
                            out.extend(init_pre)
                            out.append(
                                f"{pad}for (int64_t {idx_var} = 0; "
                                f"{idx_var} < ({total_bound}); ++{idx_var}) {{"
                            )
                            out.append(
                                f"{pad}    {stmt.name}[2LL * {idx_var}] = {ire};"
                            )
                            out.append(
                                f"{pad}    {stmt.name}[2LL * {idx_var} + 1LL] = {iim};"
                            )
                            out.append(f"{pad}}}")
                        else:
                            init_pre = []
                            init_c = self._emit_expr(stmt.init, init_pre, pad)
                            out.extend(init_pre)
                            out.append(
                                f"{pad}for (int64_t {idx_var} = 0; "
                                f"{idx_var} < ({total_bound}); ++{idx_var}) {{"
                            )
                            out.append(f"{pad}    {stmt.name}[{idx_var}] = {init_c};")
                            out.append(f"{pad}}}")
                else:
                    self.scalar_allocs.add(stmt.name)
                    self.scalar_dtypes[stmt.name] = stmt.dtype
                    if stmt.dtype.is_complex:
                        comp_c = stmt.dtype.component_type.c_type
                        if stmt.init is not None:
                            init_pre = []
                            ire, iim = self._emit_complex_expr(stmt.init, init_pre, pad)
                            out.extend(init_pre)
                            out.append(f"{pad}{comp_c} {stmt.name}_re = {ire};")
                            out.append(f"{pad}{comp_c} {stmt.name}_im = {iim};")
                        else:
                            out.append(f"{pad}{comp_c} {stmt.name}_re;")
                            out.append(f"{pad}{comp_c} {stmt.name}_im;")
                    else:
                        if stmt.init is not None:
                            init_pre = []
                            init_c = self._emit_expr(stmt.init, init_pre, pad)
                            out.extend(init_pre)
                            out.append(
                                f"{pad}{stmt.dtype.c_type} {stmt.name} = {init_c};"
                            )
                        else:
                            out.append(f"{pad}{stmt.dtype.c_type} {stmt.name};")

            elif isinstance(stmt, LIRLet):
                rdt = stmt.resolved_dtype
                self.scalar_dtypes[stmt.name] = rdt
                if rdt.is_complex:
                    comp_c = rdt.component_type.c_type
                    let_pre: list[str] = []
                    vre, vim = self._emit_complex_expr(stmt.value, let_pre, pad)
                    out.extend(let_pre)
                    out.append(f"{pad}const {comp_c} {stmt.name}_re = {vre};")
                    out.append(f"{pad}const {comp_c} {stmt.name}_im = {vim};")
                else:
                    let_pre = []
                    val_c = self._emit_expr(stmt.value, let_pre, pad)
                    out.extend(let_pre)
                    out.append(f"{pad}const {rdt.c_type} {stmt.name} = {val_c};")

            elif isinstance(stmt, LIRStore):
                if stmt.value.dtype.is_complex:
                    st_pre: list[str] = []
                    vre, vim = self._emit_complex_expr(stmt.value, st_pre, pad)
                    comp_c = stmt.value.dtype.component_type.c_type
                    if not stmt.indices:
                        lhs_re = f"{stmt.buffer}_re"
                        lhs_im = f"{stmt.buffer}_im"
                        out.extend(st_pre)
                    else:
                        idx_c = self._linear_index(
                            stmt.buffer, stmt.indices, st_pre, pad
                        )
                        idx_var = self._fresh_ctmp("__cidx")
                        st_pre.append(
                            f"{pad}const int64_t {idx_var} = (int64_t)({idx_c});"
                        )
                        out.extend(st_pre)
                        lhs_re = f"{stmt.buffer}[2LL * {idx_var}]"
                        lhs_im = f"{stmt.buffer}[2LL * {idx_var} + 1LL]"
                    if stmt.op is None:
                        out.append(f"{pad}{lhs_re} = {vre};")
                        out.append(f"{pad}{lhs_im} = {vim};")
                    elif stmt.op in ("+", "-"):
                        out.append(f"{pad}{lhs_re} {stmt.op}= {vre};")
                        out.append(f"{pad}{lhs_im} {stmt.op}= {vim};")
                    elif stmt.op == "*":
                        old_re = self._fresh_ctmp("__cold_re")
                        old_im = self._fresh_ctmp("__cold_im")
                        out.append(f"{pad}const {comp_c} {old_re} = {lhs_re};")
                        out.append(f"{pad}const {comp_c} {old_im} = {lhs_im};")
                        out.append(
                            f"{pad}{lhs_re} = ({old_re} * {vre} - {old_im} * {vim});"
                        )
                        out.append(
                            f"{pad}{lhs_im} = ({old_re} * {vim} + {old_im} * {vre});"
                        )
                    elif stmt.op == "/":
                        old_re = self._fresh_ctmp("__cold_re")
                        old_im = self._fresh_ctmp("__cold_im")
                        den_v = self._fresh_ctmp("__cden")
                        out.append(f"{pad}const {comp_c} {old_re} = {lhs_re};")
                        out.append(f"{pad}const {comp_c} {old_im} = {lhs_im};")
                        out.append(
                            f"{pad}const {comp_c} {den_v} = "
                            f"({vre} * {vre} + {vim} * {vim});"
                        )
                        out.append(
                            f"{pad}{lhs_re} = "
                            f"({old_re} * {vre} + {old_im} * {vim}) / {den_v};"
                        )
                        out.append(
                            f"{pad}{lhs_im} = "
                            f"({old_im} * {vre} - {old_re} * {vim}) / {den_v};"
                        )
                else:
                    st_pre = []
                    val_c = self._emit_expr(stmt.value, st_pre, pad)
                    op_c = f"{stmt.op}=" if stmt.op is not None else "="
                    if not stmt.indices:
                        out.extend(st_pre)
                        out.append(f"{pad}{stmt.buffer} {op_c} {val_c};")
                    else:
                        idx_c = self._linear_index(
                            stmt.buffer, stmt.indices, st_pre, pad
                        )
                        out.extend(st_pre)
                        out.append(f"{pad}{stmt.buffer}[{idx_c}] {op_c} {val_c};")

            elif isinstance(stmt, LIRAtomic):
                at_pre: list[str] = []
                idx_c = self._linear_index(stmt.buffer, stmt.indices, at_pre, pad)
                lhs = f"{stmt.buffer}[{idx_c}]"
                val_c = self._emit_expr(stmt.value, at_pre, pad)
                out.extend(at_pre)
                if stmt.result_var is not None:
                    rty = stmt.value.dtype.c_type
                    out.append(f"{pad}const {rty} {stmt.result_var} = {lhs};")
                if stmt.op == "add":
                    out.append(f"{pad}/* atomic_add */ {lhs} += {val_c};")
                elif stmt.op == "min":
                    out.append(
                        f"{pad}/* atomic_min */ if (({val_c}) < {lhs}) {lhs} = {val_c};"
                    )
                elif stmt.op == "max":
                    out.append(
                        f"{pad}/* atomic_max */ if (({val_c}) > {lhs}) {lhs} = {val_c};"
                    )
                elif stmt.op == "and":
                    out.append(f"{pad}/* atomic_and */ {lhs} &= {val_c};")
                elif stmt.op == "or":
                    out.append(f"{pad}/* atomic_or */ {lhs} |= {val_c};")
                elif stmt.op == "xor":
                    out.append(f"{pad}/* atomic_xor */ {lhs} ^= {val_c};")
                elif stmt.op == "xchg":
                    out.append(f"{pad}/* atomic_xchg */ {lhs} = {val_c};")

            elif isinstance(stmt, LIRFor):
                hints: list[str] = []
                if stmt.parallel:
                    hints.append("parallel")
                if stmt.schedule_policy is not None:
                    if stmt.schedule_chunk is not None:
                        hints.append(
                            f"schedule={stmt.schedule_policy}({stmt.schedule_chunk})"
                        )
                    else:
                        hints.append(f"schedule={stmt.schedule_policy}")
                if stmt.unroll is not None and stmt.unroll > 1:
                    hints.append(f"unroll={stmt.unroll}")
                if stmt.vector_lanes > 1:
                    hints.append(f"vector_lanes={stmt.vector_lanes}")
                if hints:
                    out.append(f"{pad}/* lir.for: {', '.join(hints)} */")

                emit_omp_par = self.openmp and stmt.parallel and not in_parallel
                emit_simd = (
                    self.simd
                    and stmt.vector_lanes > 1
                    and not emit_omp_par
                    and not _contains_loop_or_sync(stmt.body)
                )
                emit_unroll = (
                    self.unroll_pragmas
                    and stmt.unroll is not None
                    and stmt.unroll > 1
                    and not emit_omp_par
                    and not emit_simd
                )
                if emit_omp_par:
                    raw_policy = stmt.schedule_policy or "static"
                    omp_policy = (
                        "guided" if raw_policy == "worksteal" else raw_policy
                    )
                    if stmt.schedule_chunk is not None:
                        sched_clause = f"schedule({omp_policy}, {stmt.schedule_chunk})"
                    else:
                        sched_clause = f"schedule({omp_policy})"
                    out.append(f"{pad}#ifdef _OPENMP")
                    if raw_policy == "worksteal":
                        out.append(
                            f"{pad}/* worksteal lowered to OpenMP {sched_clause} */"
                        )
                    out.append(f"{pad}#pragma omp parallel for {sched_clause}")
                    out.append(f"{pad}#endif")
                elif emit_simd:
                    out.append(f"{pad}#ifdef _OPENMP")
                    out.append(f"{pad}#pragma omp simd")
                    out.append(f"{pad}#elif defined(__GNUC__) && !defined(__clang__)")
                    out.append(f"{pad}#pragma GCC ivdep")
                    out.append(f"{pad}#elif defined(__clang__)")
                    out.append(f"{pad}#pragma clang loop vectorize(enable)")
                    out.append(f"{pad}#endif")
                elif emit_unroll:
                    assert stmt.unroll is not None
                    out.append(f"{pad}#if defined(__GNUC__) && !defined(__clang__)")
                    out.append(f"{pad}#pragma GCC unroll {stmt.unroll}")
                    out.append(f"{pad}#elif defined(__clang__)")
                    out.append(f"{pad}#pragma clang loop unroll_count({stmt.unroll})")
                    out.append(f"{pad}#endif")

                for_pre: list[str] = []
                v_ty = stmt.start.dtype.c_type
                s_c = self._emit_expr(stmt.start, for_pre, pad)
                e_c = self._emit_expr(stmt.stop, for_pre, pad)
                step_c = self._emit_expr(stmt.step, for_pre, pad)
                out.extend(for_pre)
                out.append(
                    f"{pad}for ({v_ty} {stmt.var} = {s_c}; "
                    f"{stmt.var} < {e_c}; {stmt.var} += {step_c}) {{"
                )
                self._emit_block(
                    stmt.body,
                    out,
                    indent + 1,
                    in_parallel=in_parallel or stmt.parallel,
                )
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRIf):
                if_pre: list[str] = []
                cond_c = self._emit_expr(stmt.cond, if_pre, pad)
                out.extend(if_pre)
                out.append(f"{pad}if ({cond_c}) {{")
                self._emit_block(
                    stmt.then_body, out, indent + 1, in_parallel=in_parallel
                )
                if stmt.else_body:
                    out.append(f"{pad}}} else {{")
                    self._emit_block(
                        stmt.else_body, out, indent + 1, in_parallel=in_parallel
                    )
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRWhile):
                if stmt.name:
                    out.append(f"{pad}/* lir.while: {stmt.name} */")
                cond_pre: list[str] = []
                inner_pad = "    " * (indent + 1)
                cond_c = self._emit_expr(stmt.cond, cond_pre, inner_pad)
                if stmt.max_iters is None:
                    if cond_pre:
                        out.append(f"{pad}while (true) {{")
                        out.extend(cond_pre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(f"{pad}while ({cond_c}) {{")
                else:
                    iter_var = f"__while_iter_{self._while_counter}"
                    self._while_counter += 1
                    max_pre: list[str] = []
                    max_c = self._emit_expr(stmt.max_iters, max_pre, pad)
                    out.extend(max_pre)
                    if cond_pre:
                        out.append(
                            f"{pad}for (int64_t {iter_var} = 0LL; "
                            f"{iter_var} < ({max_c}); ++{iter_var}) {{"
                        )
                        out.extend(cond_pre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(
                            f"{pad}for (int64_t {iter_var} = 0LL; "
                            f"({iter_var} < ({max_c})) && ({cond_c}); "
                            f"++{iter_var}) {{"
                        )
                self._emit_block(
                    stmt.body, out, indent + 1, in_parallel=in_parallel
                )
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRKernelCall):
                call_pre: list[str] = []
                formatted_args: list[str] = []
                for a in stmt.args:
                    if isinstance(a, str):
                        if (
                            a in self.scalar_dtypes
                            and self.scalar_dtypes[a].is_complex
                            and a not in self.buffer_shapes
                        ):
                            formatted_args.extend((f"{a}_re", f"{a}_im"))
                        else:
                            formatted_args.append(a)
                    elif isinstance(a, LIRBufferSlice):
                        formatted_args.append(self._emit_buffer_slice(a, call_pre, pad))
                    elif a.dtype.is_complex:
                        are, aim = self._emit_complex_expr(a, call_pre, pad)
                        formatted_args.extend((are, aim))
                    else:
                        formatted_args.append(self._emit_expr(a, call_pre, pad))
                args_c = ", ".join(formatted_args)
                out.extend(call_pre)
                if stmt.is_outlined_region:
                    out.append(f"{pad}/* lir.outlined_call: {stmt.callee} */")
                if stmt.result is None:
                    out.append(f"{pad}{stmt.callee}({args_c});")
                elif stmt.result in self.scalar_allocs:
                    out.append(f"{pad}{stmt.result} = {stmt.callee}({args_c});")
                else:
                    assert stmt.result_dtype is not None
                    self.scalar_dtypes[stmt.result] = stmt.result_dtype
                    out.append(
                        f"{pad}const {stmt.result_dtype.c_type} {stmt.result} = "
                        f"{stmt.callee}({args_c});"
                    )

            elif isinstance(stmt, LIRAffineRegion):
                if stmt.anchor_kind == "label":
                    out.append(f"{pad}/* @label: {stmt.name} */")
                    self._emit_block(
                        stmt.body, out, indent, in_parallel=in_parallel
                    )
                else:
                    out.append(f"{pad}/* lir.affine_region: {stmt.name} */")
                    out.append(f"{pad}{{")
                    self._emit_block(
                        stmt.body, out, indent + 1, in_parallel=in_parallel
                    )
                    out.append(f"{pad}}}")

            elif isinstance(stmt, LIRBarrier):
                out.append(f"{pad}/* lir.barrier({stmt.scope.value}) */")

            elif isinstance(stmt, LIRReturn):
                if stmt.value is None:
                    out.append(f"{pad}return;")
                else:
                    ret_pre: list[str] = []
                    ret_c = self._emit_expr(stmt.value, ret_pre, pad)
                    out.extend(ret_pre)
                    out.append(f"{pad}return {ret_c};")

            else:
                raise TypeError(f"Unsupported LIRStmt in emit_c: {type(stmt).__name__}")


def emit_c(
    kernel: LIRKernel,
    *,
    openmp: bool = True,
    simd: bool = True,
    unroll_pragmas: bool = True,
    restrict: bool = True,
    callees: Sequence[LIRKernel] = (),
    emit_callee_defs: bool = False,
) -> str:
    """Emit standalone C99 source code for ``kernel`` with zero ``loopy`` deps."""
    return _CEmitter(
        kernel,
        openmp=openmp,
        simd=simd,
        unroll_pragmas=unroll_pragmas,
        restrict=restrict,
        callees=callees,
        emit_callee_defs=emit_callee_defs,
    ).emit()
