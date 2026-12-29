# SPDX-License-Identifier: MIT
"""LIR expression, statement, and kernel container AST dataclasses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from loopty.ir.lir.types import (
    I64,
    AddressSpace,
    LIRType,
    _coerce_lir_type,
)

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
    layout: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _coerce_lir_type(self.dtype))
        coerced = tuple(_coerce_index_expr(s) for s in self.shape)
        object.__setattr__(self, "shape", coerced)
        if self.layout is not None and self.layout not in ("C", "F", "any"):
            raise ValueError(
                f"LIRParam {self.name!r}: layout must be 'C', 'F', 'any', or None, "
                f"got {self.layout!r}"
            )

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
class LIRForeignCall:
    """Statement-level call to a typed external C/Fortran :class:`ForeignFunc`.

    Carries the full declarative :class:`~loopty.ir.foreign.ForeignFunc` contract
    alongside bound caller arguments and explicit caller-level ``reads``,
    ``writes``, ``thread_safe``, and ``pure`` metadata so ``verify_lir``,
    ``emit_c``, and ``LIRSchedule`` can reason across FFI boundaries soundly.
    """

    spec: object
    args: tuple[LIRExpr | str | bytes | LIRBufferSlice, ...] = ()
    result: str | None = None
    result_dtype: LIRType | None = None
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    thread_safe: bool | None = None
    pure: bool | None = None

    def __post_init__(self) -> None:
        from loopty.ir.foreign import ForeignFunc

        if not isinstance(self.spec, ForeignFunc):
            raise TypeError(
                f"LIRForeignCall.spec must be a ForeignFunc, "
                f"got {type(self.spec).__name__}"
            )
        coerced_args: list[LIRExpr | str | bytes | LIRBufferSlice] = []
        for idx, arg in enumerate(self.args):
            if isinstance(arg, int) and not isinstance(arg, bool):
                if idx < len(self.spec.params) and not self.spec.params[idx].is_buffer:
                    pdt = self.spec.params[idx].dtype
                    coerced_args.append(LIRConst(arg, pdt if pdt.is_int else I64))
                else:
                    coerced_args.append(LIRConst(arg, I64))
            else:
                coerced_args.append(arg)
        args_t = tuple(coerced_args)
        object.__setattr__(self, "args", args_t)

        if self.result_dtype is not None:
            object.__setattr__(
                self, "result_dtype", _coerce_lir_type(self.result_dtype)
            )
        elif self.result is not None and self.spec.return_type is not None:
            object.__setattr__(self, "result_dtype", self.spec.return_type)

        if self.thread_safe is None:
            object.__setattr__(self, "thread_safe", bool(self.spec.thread_safe))
        else:
            object.__setattr__(self, "thread_safe", bool(self.thread_safe))

        if self.pure is None:
            object.__setattr__(self, "pure", bool(self.spec.pure))
        else:
            object.__setattr__(self, "pure", bool(self.pure))

        # Derive actual caller buffer read/write footprints from bound args if omitted.
        if not self.reads and not self.writes and len(args_t) == len(self.spec.params):
            r_bufs: list[str] = []
            w_bufs: list[str] = []
            for param, arg in zip(self.spec.params, args_t, strict=True):
                if not param.is_buffer:
                    continue
                bname: str | None = None
                if isinstance(arg, str):
                    bname = arg
                elif isinstance(arg, LIRBufferSlice):
                    bname = arg.buffer
                if bname is not None:
                    if param.is_read and bname not in r_bufs:
                        r_bufs.append(bname)
                    if param.is_written and bname not in w_bufs:
                        w_bufs.append(bname)
            object.__setattr__(self, "reads", tuple(r_bufs))
            object.__setattr__(self, "writes", tuple(w_bufs))
        else:
            object.__setattr__(self, "reads", tuple(str(r) for r in self.reads))
            object.__setattr__(self, "writes", tuple(str(w) for w in self.writes))

    @property
    def evidence(self) -> str:
        from loopty.ir.foreign import ForeignFunc

        assert isinstance(self.spec, ForeignFunc)
        return self.spec.evidence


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


@dataclass(frozen=True)
class LIRBreak:
    """Structured loop-exit statement ``break;`` inside ``LIRFor`` / ``LIRWhile``."""


@dataclass(frozen=True)
class LIRContinue:
    """Structured loop-continuation statement ``continue;`` inside loops."""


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
    | LIRForeignCall
    | LIRAffineRegion
    | LIRReturn
    | LIRBreak
    | LIRContinue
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


def _contains_loop_or_sync(stmts: Sequence[LIRStmt]) -> bool:
    """Return True if ``stmts`` contains a nested loop, call, barrier, or atomic."""
    for s in stmts:
        if isinstance(
            s,
            (
                LIRFor,
                LIRWhile,
                LIRKernelCall,
                LIRForeignCall,
                LIRBarrier,
                LIRAtomic,
                LIRBreak,
            ),
        ):
            return True
        if isinstance(s, LIRAffineRegion) and _contains_loop_or_sync(s.body):
            return True
        if isinstance(s, LIRIf) and (
            _contains_loop_or_sync(s.then_body) or _contains_loop_or_sync(s.else_body)
        ):
            return True
    return False
