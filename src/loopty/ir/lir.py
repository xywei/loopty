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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.arena import NodeId, TermArena
    from loopty.ir.term import Term

__all__ = [
    "BOOL",
    "F32",
    "F64",
    "I32",
    "I64",
    "U32",
    "U64",
    "AddressSpace",
    "LIRAlloc",
    "LIRAtomic",
    "LIRBarrier",
    "LIRBinary",
    "LIRCall",
    "LIRCast",
    "LIRConst",
    "LIRExpr",
    "LIRFor",
    "LIRIf",
    "LIRKernel",
    "LIRLet",
    "LIRLoad",
    "LIRParam",
    "LIRSelect",
    "LIRStmt",
    "LIRStore",
    "LIRType",
    "LIRUnary",
    "LIRVar",
    "arena_expr_to_lir",
    "emit_c",
    "lower_term_to_lir",
    "lower_transformed_term_to_lir",
    "verify_lir",
]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_VALID_SCALARS = frozenset({"f32", "f64", "i32", "i64", "u32", "u64", "bool"})
_FLOAT_SCALARS = frozenset({"f32", "f64"})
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
}

_SCALAR_BYTES: dict[str, int] = {
    "f32": 4,
    "f64": 8,
    "i32": 4,
    "i64": 8,
    "u32": 4,
    "u64": 8,
    "bool": 1,
}

_VALID_UNARY_OPS = frozenset({"-", "!", "~"})
_ARITH_BINARY_OPS = frozenset({"+", "-", "*", "/", "//", "%", "min", "max", "pow"})
_CMP_BINARY_OPS = frozenset({"==", "!=", "<", "<=", ">", ">="})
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
    def is_int(self) -> bool:
        return self.scalar in _INT_SCALARS

    @property
    def is_signed(self) -> bool:
        return self.scalar in _SIGNED_INT_SCALARS or self.is_float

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
    def from_dtype(cls, dtype: Any) -> LIRType:
        """Convert a Loopty/Lanky sort, NumPy dtype, or string into :class:`LIRType`."""
        if isinstance(dtype, LIRType):
            return dtype
        if isinstance(dtype, str):
            norm = dtype.lower()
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
            }
            return cls(aliases.get(norm, norm))
        # NumPy scalar class or dtype object.
        if hasattr(dtype, "name") and isinstance(dtype.name, str):
            name = dtype.name
            if name in ("Real",):
                return F64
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
            }
            if name in mapping:
                return mapping[name]
        # Loopty Fin[...], Distinct[...], or Python builtin types.
        cls_name = type(dtype).__name__
        if cls_name in ("Fin", "Distinct", "IndexSort"):
            return I64
        if dtype is float:
            return F64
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


# ---------------------------------------------------------------------------
# LIR Expressions (pure value-level IR)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LIRConst:
    """Typed literal constant."""

    value: bool | int | float
    dtype: LIRType


@dataclass(frozen=True)
class LIRVar:
    """Reference to a scalar variable (parameter, loop index, let, or scalar alloc)."""

    name: str
    dtype: LIRType = I64


@dataclass(frozen=True)
class LIRUnary:
    """Unary arithmetic or logical operation."""

    op: str
    operand: LIRExpr
    dtype: LIRType


@dataclass(frozen=True)
class LIRBinary:
    """Binary arithmetic, comparison, or logical operation."""

    op: str
    left: LIRExpr
    right: LIRExpr
    dtype: LIRType


@dataclass(frozen=True)
class LIRSelect:
    """Value-level ternary conditional ``then_val if cond else else_val``."""

    cond: LIRExpr
    then_val: LIRExpr
    else_val: LIRExpr
    dtype: LIRType


@dataclass(frozen=True)
class LIRLoad:
    """Typed read from a buffer in an explicit :class:`AddressSpace`."""

    buffer: str
    indices: tuple[LIRExpr, ...]
    dtype: LIRType
    address_space: AddressSpace = AddressSpace.GLOBAL


@dataclass(frozen=True)
class LIRCall:
    """Call to a pure math/intrinsic function."""

    func: str
    args: tuple[LIRExpr, ...]
    dtype: LIRType


@dataclass(frozen=True)
class LIRCast:
    """Explicit scalar/vector type conversion."""

    expr: LIRExpr
    dtype: LIRType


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
        coerced = tuple(_coerce_index_expr(s) for s in self.shape)
        object.__setattr__(self, "shape", coerced)

    @property
    def is_buffer(self) -> bool:
        return len(self.shape) > 0


@dataclass(frozen=True)
class LIRAlloc:
    """Scoped allocation (scalar local when ``shape == ()``, array otherwise)."""

    name: str
    dtype: LIRType
    shape: tuple[LIRExpr, ...] = ()
    address_space: AddressSpace = AddressSpace.PRIVATE
    init: LIRExpr | None = None

    def __post_init__(self) -> None:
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
class LIRBarrier:
    """Execution and memory barrier over ``SHARED`` or ``GLOBAL`` address space."""

    scope: AddressSpace = AddressSpace.SHARED


LIRStmt = LIRAlloc | LIRLet | LIRStore | LIRAtomic | LIRFor | LIRIf | LIRBarrier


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

    defined_vars: dict[str, LIRType] = {}
    defined_buffers: dict[str, _BufferInfo] = {}
    seen_params: set[str] = set()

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
            elif expr.op in _ARITH_BINARY_OPS:
                if lty.is_bool or rty.is_bool:
                    errors.append(
                        f"{ctx}: arithmetic op {expr.op!r} cannot take bool operands"
                    )
                if lty.scalar != rty.scalar:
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
            for arg in expr.args:
                check_expr(arg, vars_scope, bufs_scope, ctx)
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

            else:
                errors.append(f"Unrecognized LIRStmt node: {type(stmt).__name__}")

    check_block(kernel.body, defined_vars, defined_buffers, in_divergent_if=False)
    return errors


# ---------------------------------------------------------------------------
# Arena -> LIR Expression Bridge
# ---------------------------------------------------------------------------


def _promote_numeric(lhs: LIRExpr, rhs: LIRExpr) -> tuple[LIRExpr, LIRExpr, LIRType]:
    """Promote two numeric LIR expressions to a common type with explicit LIRCast."""
    lt, rt = lhs.dtype, rhs.dtype
    if lt.scalar == rt.scalar:
        return lhs, rhs, lt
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
        return LIRConst(0.0 if dtype.is_float else 0, dtype)
    if op == "prod":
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

    def lower(self) -> LIRKernel:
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

        body: list[LIRStmt] = []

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
            body.append(
                LIRAlloc(
                    name=temp_name,
                    dtype=elem_ty,
                    shape=shape,
                    address_space=space,
                )
            )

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

    def _lower_stmt(self, stmt: Any) -> tuple[LIRStmt, ...]:
        saved_vars = dict(self.var_types)
        for iname in stmt.inames:
            self.var_types[iname] = I64

        try:
            prelude: list[LIRStmt] = []
            rhs = self._lower_expr(stmt.expr, stmt.inames, prelude)

            target_arr = stmt.assignee.array
            target_ty, target_space = self.buffer_info[target_arr]
            indices = tuple(
                self._lower_expr(idx, stmt.inames, prelude, target_type=I64)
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
                guard_expr = self._lower_expr(stmt.guard, stmt.inames, guard_prelude)
                leaf_stmts = (
                    *guard_prelude,
                    LIRIf(guard_expr, leaf_stmts, uniform=False),
                )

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
        import pymbolic.primitives as prim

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
        elif isinstance(expr, prim.Variable):
            res = LIRVar(expr.name, self.var_types.get(expr.name, I64))
        elif isinstance(expr, prim.Sum):
            # Covers both lanky.terms.Add and loopty.ir.term.Difference.
            kids = [self._lower_expr(c, outer_inames, prelude) for c in expr.children]
            acc = kids[0]
            for nxt in kids[1:]:
                a, b, ty = _promote_numeric(acc, nxt)
                acc = LIRBinary("+", a, b, ty)
            res = acc
        elif isinstance(expr, prim.Product):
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
        elif isinstance(expr, prim.Quotient):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            if ty.is_int:
                a = LIRCast(a, F64)
                b = LIRCast(b, F64)
                ty = F64
            res = LIRBinary("/", a, b, ty)
        elif isinstance(expr, prim.FloorDiv):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            res = LIRBinary("//", a, b, ty)
        elif isinstance(expr, prim.Remainder):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            res = LIRBinary("%", a, b, ty)
        elif isinstance(expr, prim.Power):
            base = self._lower_expr(expr.base, outer_inames, prelude)
            exp = self._lower_expr(expr.exponent, outer_inames, prelude)
            a, b, ty = _promote_numeric(base, exp)
            res = LIRBinary("pow", a, b, ty)
        elif isinstance(expr, prim.Comparison):
            lhs = self._lower_expr(expr.left, outer_inames, prelude)
            rhs = self._lower_expr(expr.right, outer_inames, prelude)
            a, b, _ = _promote_numeric(lhs, rhs)
            res = LIRBinary(expr.operator, a, b, BOOL)
        elif isinstance(expr, prim.LogicalAnd):
            kids = [self._lower_expr(c, outer_inames, prelude) for c in expr.children]
            acc = kids[0]
            for nxt in kids[1:]:
                acc = LIRBinary("&&", acc, nxt, BOOL)
            res = acc
        elif isinstance(expr, prim.LogicalOr):
            kids = [self._lower_expr(c, outer_inames, prelude) for c in expr.children]
            acc = kids[0]
            for nxt in kids[1:]:
                acc = LIRBinary("||", acc, nxt, BOOL)
            res = acc
        elif isinstance(expr, prim.LogicalNot):
            child = self._lower_expr(expr.child, outer_inames, prelude)
            res = LIRUnary("!", child, BOOL)
        elif isinstance(expr, prim.If):
            cond = self._lower_expr(expr.condition, outer_inames, prelude)
            tv = self._lower_expr(expr.then, outer_inames, prelude)
            ev = self._lower_expr(expr.else_, outer_inames, prelude)
            t_val, e_val, ty = _promote_numeric(tv, ev)
            res = LIRSelect(cond, t_val, e_val, ty)
        elif isinstance(expr, prim.Subscript):
            agg = expr.aggregate
            if not isinstance(agg, prim.Variable):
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
        elif isinstance(expr, prim.Call):
            fn_name = (
                expr.function.name
                if isinstance(expr.function, prim.Variable)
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


def _simplify_mod_expr(
    lhs: LIRExpr,
    modulus: int,
    loop_bounds: Mapping[str, tuple[int | None, int | None]],
) -> LIRExpr | None:
    """Simplify ``(k*q + r) % B`` to ``r`` when ``B | k`` and ``0 <= r < B``."""
    if modulus <= 0:
        return None

    def _is_multiple(e: LIRExpr) -> bool:
        if isinstance(e, LIRConst) and e.dtype.is_int and not isinstance(e.value, bool):
            return int(e.value) % modulus == 0
        if isinstance(e, LIRBinary) and e.op == "*":
            return _is_multiple(e.left) or _is_multiple(e.right)
        if isinstance(e, LIRBinary) and e.op in ("+", "-"):
            return _is_multiple(e.left) and _is_multiple(e.right)
        if isinstance(e, LIRUnary) and e.op == "-":
            return _is_multiple(e.operand)
        return False

    def _in_range(e: LIRExpr) -> bool:
        if isinstance(e, LIRConst) and e.dtype.is_int and not isinstance(e.value, bool):
            return 0 <= int(e.value) < modulus
        if isinstance(e, LIRVar):
            b = loop_bounds.get(e.name)
            if b is not None and b[0] is not None and b[1] is not None:
                return 0 <= b[0] and b[1] < modulus
        return False

    if _in_range(lhs):
        return lhs
    if isinstance(lhs, LIRBinary) and lhs.op == "+":
        if _is_multiple(lhs.left) and _in_range(lhs.right):
            return lhs.right
        if _is_multiple(lhs.right) and _in_range(lhs.left):
            return lhs.left
    return None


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


def _stmt_referenced_arrays(stmt: Any) -> set[str]:
    """Return every array name read or written by ``stmt``."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Reduction

    found: set[str] = {stmt.assignee.array}

    def _walk(node: Any) -> None:
        if node is None or isinstance(node, (bool, int, float, str)):
            return
        if isinstance(node, prim.Variable):
            return
        if isinstance(node, prim.Subscript):
            if isinstance(node.aggregate, prim.Variable):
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


@dataclass(frozen=True)
class _ScheduledStmtDesc:
    """Polyhedral description of one active statement in transformed coordinates."""

    stmt: Any
    nest: tuple[str, ...]
    dom_nest: Any
    var_subst: Mapping[str, LIRExpr]
    referenced_arrays: frozenset[str]


class _TransformedTermLowerer(_TermLowerer):
    """Lower a transformed polyhedral schedule (Term + ISL maps/order/tags) to LIR."""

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
        windows: Mapping[str, Any] | None = None,
        gone: Sequence[str] | frozenset[str] = (),
        sums: Mapping[str, tuple[str, ...]] | None = None,
        reduction_splits: Sequence[tuple[str, str, str, int]] = (),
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
        self.windows = dict(windows) if windows is not None else {}
        self.gone = frozenset(gone)
        self.sums = dict(sums) if sums is not None else {}
        self.reduction_splits = tuple(reduction_splits)
        # Recompute written_arrays ignoring gone statements.
        self.written_arrays = {
            s.assignee.array for s in term.stmts if s.id not in self.gone
        }
        # Current lexical variable substitution (orig_iname -> LIRExpr in new coords).
        self._var_subst: dict[str, LIRExpr] = {}
        # Active loop variable constant bounds (iname -> (min_const, max_const)).
        self._loop_bounds: dict[str, tuple[int | None, int | None]] = {}
        # Counter of reductions lowered inside the current statement.
        self._cur_stmt_id: str = ""
        self._cur_red_pos: int = 0
        # Deferred LIRAlloc nodes placed at lowest common ancestor loop of users.
        self._deferred_allocs: dict[str, LIRAlloc] = {}
        self._temp_users: dict[str, set[str]] = {}
        self._emitted_allocs: set[str] = set()

    def _remap_buffer_indices(
        self,
        arr_name: str,
        raw_indices: Sequence[Any],
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
    ) -> tuple[LIRExpr, ...]:
        """Lower buffer indices, applying window contraction placement if active."""
        lowered = tuple(
            self._lower_expr(idx, outer_inames, prelude, target_type=I64)
            for idx in raw_indices
        )
        window = self.windows.get(arr_name)
        if window is None:
            return lowered
        placement = window.placement
        saved_subst = dict(self._var_subst)
        try:
            for pname, expr in zip(placement.names, lowered, strict=True):
                self._var_subst[pname] = expr
            mapped: list[LIRExpr] = []
            for slot_expr in placement.slots:
                mapped.append(
                    self._lower_expr(slot_expr, outer_inames, prelude, target_type=I64)
                )
            return tuple(mapped)
        finally:
            self._var_subst = saved_subst

    def _lower_expr(
        self,
        expr: Any,
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
        *,
        target_type: LIRType | None = None,
    ) -> LIRExpr:
        import pymbolic.primitives as prim

        if isinstance(expr, prim.Variable) and expr.name in self._var_subst:
            res = self._var_subst[expr.name]
            if target_type is not None and res.dtype.scalar != target_type.scalar:
                res = LIRCast(res, target_type)
            return res

        if isinstance(expr, prim.Remainder):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            if (
                ty.is_int
                and isinstance(b, LIRConst)
                and not isinstance(b.value, bool)
                and int(b.value) > 0
            ):
                simplified = _simplify_mod_expr(a, int(b.value), self._loop_bounds)
                if simplified is not None:
                    res = simplified
                    if (
                        target_type is not None
                        and res.dtype.scalar != target_type.scalar
                    ):
                        res = LIRCast(res, target_type)
                    return res
            res = LIRBinary("%", a, b, ty)
            if target_type is not None and res.dtype.scalar != target_type.scalar:
                res = LIRCast(res, target_type)
            return res

        if isinstance(expr, prim.Subscript):
            agg = expr.aggregate
            if not isinstance(agg, prim.Variable):
                raise TypeError(
                    f"Expected Variable in Subscript, got {type(agg).__name__}"
                )
            arr_name = agg.name
            elem_ty, space = self.buffer_info[arr_name]
            raw_idx = expr.index
            idx_tuple = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
            indices = self._remap_buffer_indices(
                arr_name, idx_tuple, outer_inames, prelude
            )
            res = LIRLoad(arr_name, indices, elem_ty, space)
            if target_type is not None and res.dtype.scalar != target_type.scalar:
                res = LIRCast(res, target_type)
            return res

        return super()._lower_expr(
            expr, outer_inames, prelude, target_type=target_type
        )

    def _lower_reduction(
        self,
        red: Any,
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
    ) -> LIRExpr:
        import islpy as isl

        key = f"{self._cur_stmt_id}:{self._cur_red_pos}"
        self._cur_red_pos += 1

        target_inames = self.sums.get(key, tuple(red.inames))
        red_dom = red.domain
        if type(red_dom).__module__.split(".")[0] == "namedisl":
            red_dom = red_dom.as_isl()

        # Check if any reduction loop was split (without expand_reduction).
        active_splits = [
            sp
            for sp in self.reduction_splits
            if sp[0] in red.inames or sp[1] in target_inames
        ]

        saved_vars = dict(self.var_types)
        saved_subst = dict(self._var_subst)
        try:
            # First substitute outer inames in red_dom if outer loops were transformed.
            # Without reduction splits, delegate directly with tag metadata.
            if not active_splits and tuple(target_inames) == tuple(red.inames):
                # Lower unsplit reduction with outer coordinate substitutions active.
                for iname in red.inames:
                    self.var_types[iname] = I64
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
                prelude.append(
                    LIRAlloc(
                        name=acc_name,
                        dtype=acc_ty,
                        shape=(),
                        address_space=AddressSpace.PRIVATE,
                        init=_reduction_identity(red.op, acc_ty),
                    )
                )
                combine = _REDUCTION_COMBINE_OP[red.op]
                update = LIRStore(
                    buffer=acc_name,
                    indices=(),
                    value=LIRBinary(
                        combine, LIRVar(acc_name, acc_ty), body_expr, acc_ty
                    ),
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
                    red_dom,
                    red.inames,
                    inner_stmts,
                    already_bound=outer_inames,
                )
                loop_stmts = self._apply_loop_tags(loop_stmts)
                prelude.extend(loop_stmts)
                return LIRVar(acc_name, acc_ty)

            # Build split reduction domain in ISL.
            cur_dom = red_dom
            n_set = cur_dom.dim(isl.dim_type.set)
            cur_names = [
                cur_dom.get_dim_name(isl.dim_type.set, d) for d in range(n_set)
            ]
            subst_map: dict[str, LIRExpr] = {}
            for orig_name, out_name, in_name, factor in active_splits:
                if orig_name not in cur_names:
                    continue
                pos = cur_names.index(orig_name)
                before_n = cur_names[:pos]
                after_n = cur_names[pos + 1 :]
                new_names = [*before_n, out_name, in_name, *after_n]
                in_str = ", ".join(cur_names)
                out_str = ", ".join(new_names)
                eq_parts = [f"{nm} = {nm}" for nm in before_n + after_n]
                eq_parts.append(f"{orig_name} = {factor} * {out_name} + {in_name}")
                eq_parts.append(f"0 <= {in_name} < {factor}")
                split_map = isl.Map(
                    f"{{ [{in_str}] -> [{out_str}] : {' and '.join(eq_parts)} }}"
                )
                cur_dom = cur_dom.apply(split_map).coalesce()
                for d_i, nm in enumerate(new_names):
                    cur_dom = cur_dom.set_dim_name(isl.dim_type.set, d_i, nm)
                cur_names = new_names
                subst_map[orig_name] = LIRBinary(
                    "+",
                    LIRBinary("*", LIRConst(factor, I64), LIRVar(out_name, I64), I64),
                    LIRVar(in_name, I64),
                    I64,
                )

            # Reorder reduction set dimensions to match target_inames.
            outer_present = [nm for nm in cur_names if nm not in target_inames]
            desired_names = [
                *outer_present,
                *(nm for nm in target_inames if nm in cur_names),
            ]
            if desired_names != cur_names:
                cur_dom = _permute_set_dims(cur_dom, cur_names, desired_names)

            for nm in target_inames:
                self.var_types[nm] = I64
            # Chain substitutions if a reduction was split multiple times.
            for k_nm, v_expr in subst_map.items():
                self._var_subst[k_nm] = v_expr

            body_prelude = []
            body_expr = self._lower_expr(
                red.body, (*outer_inames, *target_inames), body_prelude
            )
            acc_ty = (
                LIRType.from_dtype(red.dtype)
                if red.dtype is not None
                else (BOOL if red.op in ("any", "all") else body_expr.dtype)
            )
            if body_expr.dtype.scalar != acc_ty.scalar:
                body_expr = LIRCast(body_expr, acc_ty)
            acc_name = self._fresh(f"red_{red.op}")
            prelude.append(
                LIRAlloc(
                    name=acc_name,
                    dtype=acc_ty,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=_reduction_identity(red.op, acc_ty),
                )
            )
            combine = _REDUCTION_COMBINE_OP[red.op]
            update = LIRStore(
                buffer=acc_name,
                indices=(),
                value=LIRBinary(combine, LIRVar(acc_name, acc_ty), body_expr, acc_ty),
                address_space=AddressSpace.PRIVATE,
            )
            inner_stmts = (*body_prelude, update)
            if red.clause is not None:
                clause_prelude = []
                clause_expr = self._lower_expr(
                    red.clause, (*outer_inames, *target_inames), clause_prelude
                )
                inner_stmts = (
                    *clause_prelude,
                    LIRIf(clause_expr, inner_stmts, uniform=False),
                )
            loop_stmts = _wrap_in_isl_loops(
                cur_dom,
                target_inames,
                inner_stmts,
                already_bound=outer_inames,
            )
            loop_stmts = self._apply_loop_tags(loop_stmts)
            prelude.extend(loop_stmts)
            return LIRVar(acc_name, acc_ty)
        finally:
            self.var_types = saved_vars
            self._var_subst = saved_subst

    def _apply_loop_tags(self, stmts: Sequence[LIRStmt]) -> tuple[LIRStmt, ...]:
        """Attach schedule tags (unroll/simd/parallel) to emitted reduction loops."""
        out: list[LIRStmt] = []
        for s in stmts:
            if isinstance(s, LIRFor):
                new_body = self._apply_loop_tags(s.body)
                tag = self.tags.get(s.var, "")
                parallel = s.parallel or tag == "threads" or tag.startswith("g.")
                unroll = s.unroll
                vector_lanes = s.vector_lanes
                trip = _const_trip_upper(s.start, s.stop)
                if tag == "unr":
                    unroll = trip if trip is not None and trip > 1 else 4
                elif tag in ("lanes", "omp_simd", "vec", "c_vec"):
                    vector_lanes = trip if trip is not None and 2 <= trip <= 64 else 4
                out.append(
                    LIRFor(
                        var=s.var,
                        start=s.start,
                        stop=s.stop,
                        step=s.step,
                        body=new_body,
                        parallel=parallel,
                        unroll=unroll,
                        vector_lanes=vector_lanes,
                    )
                )
            elif isinstance(s, LIRIf):
                out.append(
                    LIRIf(
                        s.cond,
                        self._apply_loop_tags(s.then_body),
                        self._apply_loop_tags(s.else_body),
                        uniform=s.uniform,
                    )
                )
            else:
                out.append(s)
        return tuple(out)

    def _extract_stmt_desc(self, stmt: Any) -> _ScheduledStmtDesc:
        import islpy as isl

        sid = stmt.id
        orig_c = tuple(self.origin_coords.get(sid, stmt.inames))
        new_c = tuple(self.layout_coords.get(sid, stmt.inames))
        nest = tuple(iname for iname in self.order if iname in new_c)
        # Preserve any coordinate not listed in order at the end.
        for c in new_c:
            if c not in nest:
                nest = (*nest, c)

        dom_orig = self.domains.get(sid, stmt.domain)
        if type(dom_orig).__module__.split(".")[0] == "namedisl":
            dom_orig = dom_orig.as_isl()

        if self.reindex is not None and sid in self.origin_stmt_ids:
            stmt_idx = self.origin_stmt_ids.index(sid)
            w_orig = max((len(c) for c in self.origin_coords.values()), default=0)
            e_orig = _embed_isl_set(dom_orig, stmt_idx, w_orig)
            r_map = self.reindex.intersect_domain(e_orig)
            w_in = r_map.dim(isl.dim_type.in_)
            w_out = r_map.dim(isl.dim_type.out)
            m = r_map
            if w_in > 1 + len(orig_c):
                m = m.project_out(
                    isl.dim_type.in_, 1 + len(orig_c), w_in - 1 - len(orig_c)
                )
            m = m.project_out(isl.dim_type.in_, 0, 1)
            if w_out > 1 + len(new_c):
                m = m.project_out(
                    isl.dim_type.out, 1 + len(new_c), w_out - 1 - len(new_c)
                )
            m = m.project_out(isl.dim_type.out, 0, 1)
            for p, nm in enumerate(orig_c):
                m = m.set_dim_name(isl.dim_type.in_, p, nm)
            for p, nm in enumerate(new_c):
                m = m.set_dim_name(isl.dim_type.out, p, nm)
            # Permute output dimensions from new_c to nest order.
            if nest != new_c:
                m = m.apply_range(_perm_map(new_c, nest))
            dom_nest = m.range().coalesce()
            p_names = [
                dom_nest.get_dim_name(isl.dim_type.param, p)
                for p in range(dom_nest.dim(isl.dim_type.param))
            ]
            var_subst: dict[str, LIRExpr] = {}
            if orig_c:
                inv_pma = isl.PwMultiAff.from_map(m.reverse())
                for k, orig_nm in enumerate(orig_c):
                    pa = inv_pma.get_pw_aff(k)
                    var_subst[orig_nm] = _isl_pw_aff_to_lir(pa, p_names, nest)
        else:
            dom_nest = (
                _permute_set_dims(dom_orig, orig_c, nest)
                if nest != orig_c
                else dom_orig
            )
            var_subst = {nm: LIRVar(nm, I64) for nm in orig_c}

        return _ScheduledStmtDesc(
            stmt=stmt,
            nest=nest,
            dom_nest=dom_nest,
            var_subst=var_subst,
            referenced_arrays=frozenset(_stmt_referenced_arrays(stmt)),
        )

    def _emit_leaf(
        self,
        desc: _ScheduledStmtDesc,
        bound_vars: tuple[str, ...],
        enclosing_dom: Any | None,
    ) -> tuple[LIRStmt, ...]:
        import islpy as isl

        stmt = desc.stmt
        saved_vars = dict(self.var_types)
        saved_subst = dict(self._var_subst)
        self._cur_stmt_id = stmt.id
        self._cur_red_pos = 0
        for v in bound_vars:
            self.var_types[v] = I64
        self._var_subst.update(desc.var_subst)
        try:
            prelude: list[LIRStmt] = []
            rhs = self._lower_expr(stmt.expr, bound_vars, prelude)

            target_arr = stmt.assignee.array
            target_ty, target_space = self.buffer_info[target_arr]
            indices = self._remap_buffer_indices(
                target_arr, stmt.assignee.indices, bound_vars, prelude
            )
            if rhs.dtype.scalar != target_ty.scalar:
                rhs = LIRCast(rhs, target_ty)

            store = LIRStore(
                buffer=target_arr,
                indices=indices,
                value=rhs,
                address_space=target_space,
            )
            leaf: tuple[LIRStmt, ...] = (*prelude, store)

            if stmt.guard is not None:
                guard_prelude: list[LIRStmt] = []
                guard_expr = self._lower_expr(stmt.guard, bound_vars, guard_prelude)
                leaf = (*guard_prelude, LIRIf(guard_expr, leaf, uniform=False))

            # Add any domain constraints not already guaranteed by enclosing loops.
            dom = desc.dom_nest
            p_names = [
                dom.get_dim_name(isl.dim_type.param, p)
                for p in range(dom.dim(isl.dim_type.param))
            ]
            if enclosing_dom is not None:
                aligned_enc = enclosing_dom.align_params(dom.get_space())
                aligned_dom = dom.align_params(aligned_enc.get_space())
                if not aligned_enc.is_subset(aligned_dom):
                    residual = aligned_dom.gist(aligned_enc)
                    cond = _isl_set_to_cond(residual, p_names, bound_vars)
                    if cond is not None:
                        leaf = (LIRIf(cond, leaf, uniform=False),)
            else:
                cond = _isl_set_to_cond(dom, p_names, bound_vars)
                if cond is not None:
                    leaf = (LIRIf(cond, leaf, uniform=True),)
            return leaf
        finally:
            self.var_types = saved_vars
            self._var_subst = saved_subst

    def _build_loop_tree(
        self,
        items: Sequence[_ScheduledStmtDesc],
        depth: int,
        bound_vars: tuple[str, ...],
        enclosing_dom: Any | None,
    ) -> tuple[LIRStmt, ...]:
        import islpy as isl

        out: list[LIRStmt] = []
        n_items = len(items)
        idx = 0
        while idx < n_items:
            cur = items[idx]
            if depth >= len(cur.nest):
                out.extend(self._emit_leaf(cur, bound_vars, enclosing_dom))
                idx += 1
                continue

            loop_var = cur.nest[depth]
            j = idx + 1
            while (
                j < n_items
                and depth < len(items[j].nest)
                and items[j].nest[depth] == loop_var
            ):
                j += 1
            group = items[idx:j]
            idx = j

            # Project each statement's domain onto bound_vars + (loop_var,).
            proj_sets: list[Any] = []
            for item in group:
                n_set = item.dom_nest.dim(isl.dim_type.set)
                tail = n_set - (depth + 1)
                ps = (
                    item.dom_nest.project_out(isl.dim_type.set, depth + 1, tail)
                    if tail > 0
                    else item.dom_nest
                )
                proj_sets.append(ps)

            union_dom = proj_sets[0]
            for ps in proj_sets[1:]:
                union_dom = union_dom.align_params(ps.get_space()).union(
                    ps.align_params(union_dom.get_space())
                )
            union_dom = union_dom.coalesce()
            if union_dom.is_empty():
                continue

            # If statements share this loop with differing sub-domains, use convex
            # hull for shared loop bounds; per-leaf gist() adds exact guards inside.
            basic_sets = union_dom.make_disjoint().coalesce().get_basic_sets()
            if len(basic_sets) > 1 and len(group) > 1:
                basic_sets = [union_dom.convex_hull()]

            for bs in basic_sets:
                n_param = bs.dim(isl.dim_type.param)
                p_names = [
                    bs.get_dim_name(isl.dim_type.param, p) for p in range(n_param)
                ]
                level_s_names = [*bound_vars, loop_var]

                # Parameter guard when at top level (depth == 0).
                outer_guard: LIRExpr | None = None
                if depth == 0:
                    param_bs = bs.project_out(isl.dim_type.set, 0, 1)
                    param_conds: list[LIRExpr] = []
                    for c in param_bs.get_constraints():
                        aff = c.get_aff()
                        if aff.dim(isl.dim_type.div) > 0:
                            continue
                        cond = _aff_constraint_to_cond(
                            aff, c.is_equality(), p_names, ()
                        )
                        if cond is not None:
                            param_conds.append(cond)
                    outer_guard = _conjoin(param_conds)

                start_expr, stop_expr, extra_guards, min_c, max_c = _extract_dim_bounds(
                    bs, depth, p_names, level_s_names
                )

                # Determine which deferred private allocations belong in this loop.
                group_stmt_ids = {item.stmt.id for item in group}
                # Partition group at depth+1 to see if any alloc is shared across
                # multiple child sub-groups (or lives at this exact leaf loop).
                child_groups: list[set[str]] = []
                ci = 0
                while ci < len(group):
                    if depth + 1 >= len(group[ci].nest):
                        child_groups.append({group[ci].stmt.id})
                        ci += 1
                    else:
                        cv = group[ci].nest[depth + 1]
                        cj = ci + 1
                        while (
                            cj < len(group)
                            and depth + 1 < len(group[cj].nest)
                            and group[cj].nest[depth + 1] == cv
                        ):
                            cj += 1
                        child_groups.append({group[k].stmt.id for k in range(ci, cj)})
                        ci = cj

                local_allocs: list[LIRStmt] = []
                for tname, alloc in list(self._deferred_allocs.items()):
                    if tname in self._emitted_allocs:
                        continue
                    users = self._temp_users.get(tname, set())
                    if users and users <= group_stmt_ids:
                        # Place here unless completely contained inside one child group.
                        in_single_child = any(users <= cg for cg in child_groups)
                        if not in_single_child:
                            local_allocs.append(alloc)
                            self._emitted_allocs.add(tname)

                # Recurse inside loop_var.
                next_enclosing = isl.Set.from_basic_set(bs)
                if enclosing_dom is not None:
                    # Intersect with lifted enclosing_dom.
                    enc_lifted = enclosing_dom.insert_dims(isl.dim_type.set, depth, 1)
                    enc_lifted = enc_lifted.set_dim_name(
                        isl.dim_type.set, depth, loop_var
                    )
                    enc_lifted = enc_lifted.align_params(next_enclosing.get_space())
                    next_enclosing = next_enclosing.align_params(
                        enc_lifted.get_space()
                    ).intersect(enc_lifted)

                prev_bound = self._loop_bounds.get(loop_var)
                self._loop_bounds[loop_var] = (min_c, max_c)
                try:
                    inner_body = self._build_loop_tree(
                        group, depth + 1, (*bound_vars, loop_var), next_enclosing
                    )
                finally:
                    if prev_bound is None:
                        self._loop_bounds.pop(loop_var, None)
                    else:
                        self._loop_bounds[loop_var] = prev_bound

                body_stmts: tuple[LIRStmt, ...] = (*local_allocs, *inner_body)
                guard = _conjoin(extra_guards)
                if guard is not None:
                    body_stmts = (LIRIf(guard, body_stmts, uniform=False),)

                tag = self.tags.get(loop_var, "")
                parallel = tag == "threads" or tag.startswith("g.")
                trip_upper = (
                    (max_c - min_c + 1)
                    if (min_c is not None and max_c is not None and max_c >= min_c)
                    else _const_trip_upper(start_expr, stop_expr)
                )
                unroll: int | None = None
                vector_lanes = 1
                if tag == "unr":
                    unroll = (
                        trip_upper if trip_upper is not None and trip_upper > 1 else 4
                    )
                elif tag in ("lanes", "omp_simd", "vec", "c_vec"):
                    vector_lanes = (
                        trip_upper
                        if trip_upper is not None and 2 <= trip_upper <= 64
                        else 4
                    )

                loop_stmt: LIRStmt = LIRFor(
                    var=loop_var,
                    start=start_expr,
                    stop=stop_expr,
                    step=LIRConst(1, I64),
                    body=body_stmts,
                    parallel=parallel,
                    unroll=unroll,
                    vector_lanes=vector_lanes,
                )
                if outer_guard is not None:
                    out.append(LIRIf(outer_guard, (loop_stmt,), uniform=True))
                else:
                    out.append(loop_stmt)

        return tuple(out)

    def lower(self) -> LIRKernel:
        from loopty.ir.term import ArrType

        params: list[LIRParam] = []
        param_names: set[str] = set()

        for name, typ in self.term.params:
            param_names.add(name)
            if not isinstance(typ, ArrType):
                self.var_types[name] = LIRType.from_dtype(typ)
        for sz in self.term.sizes:
            if sz not in self.var_types:
                self.var_types[sz] = I64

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

        # Build active statement descriptors in scheduled statement order.
        stmt_by_id = {s.id: s for s in self.term.stmts}
        active_descs: list[_ScheduledStmtDesc] = []
        for sid in self.ordered_stmt_ids:
            if sid in self.gone or sid not in stmt_by_id:
                continue
            active_descs.append(self._extract_stmt_desc(stmt_by_id[sid]))

        # Register temporaries (honoring contracted windows & LCA loop scoping).
        scoped_mem = {st.name: st.memory for st in self.term.scoped_temporaries}
        top_allocs: list[LIRStmt] = []
        for temp_name, arr_type in self.term.temporaries:
            if any(arr_type.ragged) or arr_type.domain is not None:
                raise NotImplementedError(
                    f"Ragged/domain temporary {temp_name!r} is not yet lowered to LIR"
                )
            users = {
                d.stmt.id for d in active_descs if temp_name in d.referenced_arrays
            }
            if not users:
                continue  # Dead temporary (e.g. eliminated by substitute).
            elem_ty = LIRType.from_dtype(arr_type.dtype)
            window = self.windows.get(temp_name)
            if window is not None:
                extents = getattr(window, "padded_extents", window.extents)
                shape = tuple(
                    self._lower_pure_expr(ax, target_type=I64) for ax in extents
                )
                space = (
                    AddressSpace.SHARED
                    if getattr(window, "scratchpad", False)
                    else AddressSpace.PRIVATE
                )
            else:
                shape = tuple(
                    self._lower_pure_expr(ax, target_type=I64) for ax in arr_type.axes
                )
                space = (
                    AddressSpace.SHARED
                    if scoped_mem.get(temp_name) == "local"
                    else AddressSpace.PRIVATE
                )
            self.buffer_info[temp_name] = (elem_ty, space)
            alloc = LIRAlloc(
                name=temp_name,
                dtype=elem_ty,
                shape=shape,
                address_space=space,
            )
            if space is AddressSpace.PRIVATE:
                self._deferred_allocs[temp_name] = alloc
                self._temp_users[temp_name] = users
            else:
                top_allocs.append(alloc)

        tree_stmts = self._build_loop_tree(
            active_descs, depth=0, bound_vars=(), enclosing_dom=None
        )

        # Private temps whose users span distinct top-level loops go at kernel scope.
        remaining_allocs = [
            alloc
            for tname, alloc in self._deferred_allocs.items()
            if tname not in self._emitted_allocs
        ]

        return LIRKernel(
            name=self.term.name,
            params=tuple(params),
            body=(*top_allocs, *remaining_allocs, *tree_stmts),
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
) -> LIRKernel:
    """Lower a transformed polyhedral schedule directly to :class:`LIRKernel`.

    Consumes a :class:`~loopty.ir.term.Term` plus its transformed polyhedral
    coordinate layout, loop nest order, ISL domains, reindexing map, loop tags
    (parallel/SIMD/unroll), and contracted storage windows — with **zero**
    ``loopy`` imports.
    """
    return _TransformedTermLowerer(
        term,
        layout_coords=layout_coords,
        order=order,
        domains=domains,
        reindex=reindex,
        origin_stmt_ids=origin_stmt_ids,
        origin_coords=origin_coords,
        ordered_stmt_ids=ordered_stmt_ids,
        tags=tags,
        windows=windows,
        gone=gone,
        sums=sums,
        reduction_splits=reduction_splits,
    ).lower()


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
    """Return True if ``stmts`` contains a nested loop, barrier, or atomic."""
    for s in stmts:
        if isinstance(s, (LIRFor, LIRBarrier, LIRAtomic)):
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
    ) -> None:
        self.kernel = kernel
        self.openmp = openmp
        self.simd = simd
        self.unroll_pragmas = unroll_pragmas
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {}
        self.helpers: set[str] = set()
        for p in kernel.params:
            if p.is_buffer:
                self.buffer_shapes[p.name] = p.shape

    def emit(self) -> str:
        body_lines: list[str] = []
        self._emit_block(self.kernel.body, body_lines, indent=1, in_parallel=False)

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

        ret_c = (
            "void"
            if self.kernel.return_type is None
            else self.kernel.return_type.c_type
        )
        sig_params: list[str] = []
        for p in self.kernel.params:
            if p.is_buffer:
                qual = (
                    "const "
                    if (p.readonly or p.address_space is AddressSpace.CONSTANT)
                    else ""
                )
                sig_params.append(f"{qual}{p.dtype.c_type} *restrict {p.name}")
            else:
                sig_params.append(f"{p.dtype.c_type} {p.name}")
        param_str = ", ".join(sig_params) if sig_params else "void"

        lines.append(f"{ret_c} {self.kernel.name}({param_str}) {{")
        lines.extend(body_lines)
        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    def _linear_index(self, buffer: str, indices: Sequence[LIRExpr]) -> str:
        if len(indices) == 1:
            return self._emit_expr(indices[0])
        shape = self.buffer_shapes.get(buffer, ())
        acc = self._emit_expr(indices[0])
        for k in range(1, len(indices)):
            stride_expr = self._emit_expr(shape[k]) if k < len(shape) else "1"
            idx_expr = self._emit_expr(indices[k])
            acc = f"(({acc}) * ({stride_expr}) + ({idx_expr}))"
        return acc

    def _emit_const(self, expr: LIRConst) -> str:
        val = expr.value
        sc = expr.dtype.scalar
        if sc == "bool":
            return "true" if bool(val) else "false"
        if sc == "f64":
            fv = float(val)
            if math.isnan(fv):
                return "((double)NAN)"
            if math.isinf(fv):
                return "((double)INFINITY)" if fv > 0 else "((double)-INFINITY)"
            txt = repr(fv)
            if "." not in txt and "e" not in txt and "E" not in txt:
                txt += ".0"
            return txt
        if sc == "f32":
            fv = float(val)
            if math.isnan(fv):
                return "((float)NAN)"
            if math.isinf(fv):
                return "((float)INFINITY)" if fv > 0 else "((float)-INFINITY)"
            txt = repr(fv)
            if "." not in txt and "e" not in txt and "E" not in txt:
                txt += ".0"
            return f"{txt}f"
        iv = int(val)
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

    def _emit_expr(self, expr: LIRExpr) -> str:
        if isinstance(expr, LIRConst):
            return self._emit_const(expr)
        if isinstance(expr, LIRVar):
            return expr.name
        if isinstance(expr, LIRUnary):
            inner = self._emit_expr(expr.operand)
            return f"({expr.op}({inner}))"
        if isinstance(expr, LIRBinary):
            lhs = self._emit_expr(expr.left)
            rhs = self._emit_expr(expr.right)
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
                and not isinstance(expr.right.value, bool)
                and expr.right.value < 0
            ):
                pos_rhs = self._emit_const(
                    LIRConst(-expr.right.value, expr.right.dtype)
                )
                return f"({lhs} - {pos_rhs})"
            return f"({lhs} {op} {rhs})"
        if isinstance(expr, LIRSelect):
            c = self._emit_expr(expr.cond)
            t = self._emit_expr(expr.then_val)
            e = self._emit_expr(expr.else_val)
            return f"(({c}) ? ({t}) : ({e}))"
        if isinstance(expr, LIRLoad):
            if not expr.indices:
                return expr.buffer
            idx = self._linear_index(expr.buffer, expr.indices)
            return f"{expr.buffer}[{idx}]"
        if isinstance(expr, LIRCall):
            args_c = ", ".join(self._emit_expr(a) for a in expr.args)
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
            inner = self._emit_expr(expr.expr)
            return f"(({expr.dtype.c_type})({inner}))"
        raise TypeError(f"Unsupported LIRExpr in emit_c: {type(expr).__name__}")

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
                    if all(
                        isinstance(s, LIRConst)
                        and s.dtype.is_int
                        and not isinstance(s.value, bool)
                        and int(s.value) > 0
                        for s in stmt.shape
                    ):
                        static_prod = 1
                        for s in stmt.shape:
                            assert isinstance(s, LIRConst)
                            static_prod *= int(s.value)
                        total_decl = str(static_prod)
                        total_bound = f"{static_prod}LL"
                    else:
                        total_decl = " * ".join(
                            f"({self._emit_expr(s)})" for s in stmt.shape
                        )
                        total_bound = total_decl
                    out.append(f"{pad}{stmt.dtype.c_type} {stmt.name}[{total_decl}];")
                    if stmt.init is not None:
                        init_c = self._emit_expr(stmt.init)
                        idx_var = f"__init_{stmt.name}"
                        out.append(
                            f"{pad}for (int64_t {idx_var} = 0; "
                            f"{idx_var} < ({total_bound}); ++{idx_var}) {{"
                        )
                        out.append(f"{pad}    {stmt.name}[{idx_var}] = {init_c};")
                        out.append(f"{pad}}}")
                else:
                    if stmt.init is not None:
                        init_c = self._emit_expr(stmt.init)
                        out.append(f"{pad}{stmt.dtype.c_type} {stmt.name} = {init_c};")
                    else:
                        out.append(f"{pad}{stmt.dtype.c_type} {stmt.name};")

            elif isinstance(stmt, LIRLet):
                ty_c = stmt.resolved_dtype.c_type
                out.append(
                    f"{pad}const {ty_c} {stmt.name} = {self._emit_expr(stmt.value)};"
                )

            elif isinstance(stmt, LIRStore):
                val_c = self._emit_expr(stmt.value)
                op_c = f"{stmt.op}=" if stmt.op is not None else "="
                if not stmt.indices:
                    out.append(f"{pad}{stmt.buffer} {op_c} {val_c};")
                else:
                    idx_c = self._linear_index(stmt.buffer, stmt.indices)
                    out.append(f"{pad}{stmt.buffer}[{idx_c}] {op_c} {val_c};")

            elif isinstance(stmt, LIRAtomic):
                idx_c = self._linear_index(stmt.buffer, stmt.indices)
                lhs = f"{stmt.buffer}[{idx_c}]"
                val_c = self._emit_expr(stmt.value)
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
                    out.append(f"{pad}#ifdef _OPENMP")
                    out.append(f"{pad}#pragma omp parallel for schedule(static)")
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

                v_ty = stmt.start.dtype.c_type
                s_c = self._emit_expr(stmt.start)
                e_c = self._emit_expr(stmt.stop)
                step_c = self._emit_expr(stmt.step)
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
                cond_c = self._emit_expr(stmt.cond)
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

            elif isinstance(stmt, LIRBarrier):
                out.append(f"{pad}/* lir.barrier({stmt.scope.value}) */")

            else:
                raise TypeError(f"Unsupported LIRStmt in emit_c: {type(stmt).__name__}")


def emit_c(
    kernel: LIRKernel,
    *,
    openmp: bool = True,
    simd: bool = True,
    unroll_pragmas: bool = True,
) -> str:
    """Emit standalone C99 source code for ``kernel`` with zero ``loopy`` deps."""
    return _CEmitter(
        kernel,
        openmp=openmp,
        simd=simd,
        unroll_pragmas=unroll_pragmas,
    ).emit()
