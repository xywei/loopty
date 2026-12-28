"""Core data types, view descriptors, and dtype helpers for pipeline arenas."""

from __future__ import annotations

import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from loopty.pipeline.expr import eval_dim_expr

_eval_dim_expr = eval_dim_expr
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")
_MATH_CALL_RE = re.compile(
    r"\b(?:sqrtf?|expf?|logf?|sinf?|cosf?|tanhf?|fabsf?|powf?|fmaxf?|fminf?)\s*\("
)
_RW_PARAMS_CACHE: dict[int, tuple[Any, frozenset[str], frozenset[str]]] = {}
_STAGE_C_CACHE: dict[
    tuple[int, str, bool], tuple[Any, bool, tuple[tuple[str, str], ...], str, str]
] = {}
_DTYPE_C_NAME: dict[str, str] = {
    "float32": "float", "float64": "double", "int8": "int8_t",
    "uint8": "uint8_t", "int16": "int16_t", "uint16": "uint16_t",
    "int32": "int32_t", "uint32": "uint32_t", "int64": "int64_t",
    "uint64": "uint64_t", "bool": "bool",
}


def _numpy_dtype_to_c(dtype: Any) -> str:
    dt = _resolve_numpy_dtype(dtype)
    name = _DTYPE_C_NAME.get(dt.name)
    if name is None:
        raise TypeError(f"unsupported C pipeline dtype: {dtype!r}")
    return name


def _numpy_dtype_to_ctypes(dtype: Any) -> Any:
    import ctypes

    dt = _resolve_numpy_dtype(dtype)
    table = {
        "float32": ctypes.c_float, "float64": ctypes.c_double,
        "int8": ctypes.c_int8, "uint8": ctypes.c_uint8,
        "int16": ctypes.c_int16, "uint16": ctypes.c_uint16,
        "int32": ctypes.c_int32, "uint32": ctypes.c_uint32,
        "int64": ctypes.c_int64, "uint64": ctypes.c_uint64,
        "bool": ctypes.c_bool,
    }
    if dt.name not in table:
        raise TypeError(f"unsupported ctypes scalar dtype: {dtype!r}")
    return table[dt.name]


def _resolve_numpy_dtype(spec: Any) -> Any:
    import numpy as np

    if isinstance(spec, np.dtype):
        return spec
    if isinstance(spec, type) and issubclass(spec, np.generic):
        return np.dtype(spec)
    if spec is float:
        return np.dtype(np.float64)
    if spec is int:
        return np.dtype(np.int64)
    if spec is bool:
        return np.dtype(np.bool_)
    try:
        from loopty.ir.contract import compiled_storage

        stored = compiled_storage(spec)
        if stored is not None:
            return stored
    except Exception:  # noqa: BLE001
        pass
    return np.dtype(spec)


def _stage_array_dtype(term: Any, name: str, typ: Any) -> Any:
    """The dtype the kernel ``term`` is compiled to read its array ``name`` in."""
    from loopty.ir.contract import array_storage

    stored = array_storage(term, name, typ.dtype)
    return _resolve_numpy_dtype(typ.dtype if stored is None else stored)


def _stored_as_sort(sort: Any) -> bool:
    """Whether Loopty, and not the caller, chooses the integers ``sort`` is kept in."""
    from loopty.ir.contract import _index_sort

    return _index_sort(sort) or getattr(sort, "name", None) == "Bool"


def _is_concrete_dim(ax: Any) -> int | None:
    if isinstance(ax, numbers.Integral) and not isinstance(ax, bool):
        return int(ax)
    if isinstance(ax, str):
        s = ax.strip()
        if s.isdigit():
            return int(s)
    return None


def _shape_of(value: Any) -> tuple[int, ...]:
    """The lengths of an array argument, without a copy of it."""
    import numpy as np

    if hasattr(value, "shape"):
        return tuple(int(length) for length in value.shape)
    return np.shape(value.numpy() if hasattr(value, "numpy") else value)


def _check_view_buffer(cls_name: str, buf: Any) -> None:
    if not isinstance(buf, str) or not buf.isidentifier():
        raise ValueError(f"{cls_name} buffer must be a valid identifier, got {buf!r}")


def _check_view_shape(cls_name: str, shape: Any, *, empty_msg: str) -> tuple[Any, ...]:
    if isinstance(shape, str | bytes) or not isinstance(shape, Sequence):
        raise TypeError(f"{cls_name} shape must be a sequence of dims, got {shape!r}")
    norm = tuple(shape)
    if not norm:
        raise ValueError(empty_msg)
    for dim in norm:
        c = _is_concrete_dim(dim)
        if c is not None and c <= 0:
            raise ValueError(
                f"{cls_name} dimensions must be positive, got {dim!r} in {norm!r}"
            )
    return norm


def _check_view_int_or_str(
    cls_name: str, field_name: str, val: Any, *, non_empty_str: bool = False
) -> None:
    if isinstance(val, bool):
        raise ValueError(f"{cls_name} {field_name} cannot be bool, got {val!r}")
    if isinstance(val, int):
        if val < 0:
            raise ValueError(f"{cls_name} {field_name} must be non-negative, got {val}")
    elif isinstance(val, str):
        if non_empty_str and not val.strip():
            raise ValueError(f"{cls_name} {field_name} expression cannot be empty")
    else:
        raise TypeError(
            f"{cls_name} {field_name} must be int or str, got {type(val).__name__}"
        )


@dataclass(frozen=True)
class SliceRef:
    """Reference to an offset slice of a pipeline buffer inside a stage or loop."""

    buffer: str
    offset: str | int = 0


@dataclass(frozen=True)
class IndexView:
    """Zero-copy leading-axis slice into a stacked pipeline tensor."""

    buffer: str
    index: int | str

    def __post_init__(self) -> None:
        _check_view_buffer("IndexView", self.buffer)
        _check_view_int_or_str("IndexView", "index", self.index, non_empty_str=True)


@dataclass(frozen=True)
class ReshapeView:
    """Zero-copy contiguous reinterpretation of a pipeline buffer under ``shape``."""

    buffer: str
    shape: tuple[Any, ...]

    def __post_init__(self) -> None:
        _check_view_buffer("ReshapeView", self.buffer)
        norm = _check_view_shape(
            "ReshapeView", self.shape, empty_msg="ReshapeView shape must be non-empty"
        )
        object.__setattr__(self, "shape", norm)


@dataclass(frozen=True)
class SubView:
    """Zero-copy sub-tensor view at element ``offset`` with optional ``shape``."""

    buffer: str
    offset: int | str = 0
    shape: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        _check_view_buffer("SubView", self.buffer)
        _check_view_int_or_str("SubView", "offset", self.offset)
        if self.shape is not None:
            norm = _check_view_shape(
                "SubView", self.shape,
                empty_msg="SubView shape must be non-empty when provided",
            )
            object.__setattr__(self, "shape", norm)


TensorView = SliceRef | IndexView | ReshapeView | SubView


@dataclass(frozen=True)
class BufferSpec:
    """Unified descriptor for an input, output, or internal ``Pipeline`` buffer."""

    name: str = ""
    shape: tuple[Any, ...] = ()
    dtype: Any = None
    is_scalar: bool = False
    nbytes: int | None = None
    alignment: int | None = None
    zero_init: bool = False

    def __post_init__(self) -> None:
        if self.alignment is not None and (
            isinstance(self.alignment, bool)
            or not isinstance(self.alignment, int)
            or self.alignment <= 0
            or (self.alignment & (self.alignment - 1)) != 0
        ):
            raise ValueError(
                f"alignment must be a positive power of two, got {self.alignment!r}"
            )
        if self.nbytes is not None and (
            isinstance(self.nbytes, bool)
            or not isinstance(self.nbytes, int)
            or self.nbytes < 0
        ):
            raise ValueError(
                f"nbytes must be a non-negative integer, got {self.nbytes!r}"
            )


@dataclass(frozen=True)
class Stage:
    """One kernel/schedule stage in a :class:`Pipeline`."""

    schedule: Any
    args: Mapping[str, Any] = field(default_factory=dict)
    name: str | None = None

    def __post_init__(self) -> None:
        inner = getattr(self.schedule, "schedule", None)
        if inner is not None and not hasattr(self.schedule, "term"):
            object.__setattr__(self, "schedule", inner)


@dataclass(frozen=True)
class LoopStage:
    """Counted loop over pipeline stages emitted directly in the entrypoint."""

    var: str
    count: int | str
    stages: tuple[Stage | LoopStage, ...]
    name: str | None = None

    def __init__(
        self,
        var: str,
        count: int | str,
        stages: Sequence[Stage | LoopStage],
        *,
        name: str | None = None,
    ) -> None:
        if not var.isidentifier():
            raise ValueError(f"invalid loop variable name: {var!r}")
        object.__setattr__(self, "var", var)
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "stages", tuple(stages))
        object.__setattr__(self, "name", name)


@dataclass(frozen=True)
class ArenaAllocation:
    """Liveness interval and byte-offset assignment for one scratch buffer."""

    name: str
    offset: int
    nbytes: int
    aligned_nbytes: int
    first_write: int
    last_read: int
    color: int
    dtype: Any = None
    shape: tuple[int, ...] = ()


@dataclass(frozen=True)
class ArenaPlan:
    """Exact liveness-colored byte-arena layout for a :class:`Pipeline`."""

    allocations: dict[str, ArenaAllocation]
    alignment: int
    naive_scratch_bytes: int
    arena_bytes: int

    @property
    def offsets(self) -> dict[str, int]:
        return {n: a.offset for n, a in self.allocations.items()}

    @property
    def liveness(self) -> dict[str, tuple[int, int]]:
        return {n: (a.first_write, a.last_read) for n, a in self.allocations.items()}

    @property
    def colors(self) -> dict[str, int]:
        return {n: a.color for n, a in self.allocations.items()}

    @property
    def savings_bytes(self) -> int:
        return self.naive_scratch_bytes - self.arena_bytes

    @property
    def savings_ratio(self) -> float:
        return (
            0.0
            if self.naive_scratch_bytes <= 0
            else self.savings_bytes / self.naive_scratch_bytes
        )

    def verify_disjoint(self) -> bool:
        """Prove every simultaneously live buffer pair has disjoint byte ranges."""
        items = list(self.allocations.values())
        for a in items:
            if a.offset < 0:
                raise AssertionError(f"negative offset for {a.name}: {a.offset}")
            if a.offset % self.alignment != 0:
                raise AssertionError(
                    f"offset {a.offset} for {a.name} is not "
                    f"{self.alignment}-byte aligned"
                )
            if a.offset + a.nbytes > self.arena_bytes:
                raise AssertionError(
                    f"buffer {a.name} [{a.offset}, {a.offset + a.nbytes}) "
                    f"exceeds arena_bytes={self.arena_bytes}"
                )
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                if not (a.first_write <= b.last_read and b.first_write <= a.last_read):
                    continue
                if not (
                    a.offset + a.nbytes <= b.offset or b.offset + b.nbytes <= a.offset
                ):
                    raise AssertionError(
                        f"live scratch buffers {a.name} "
                        f"([{a.first_write},{a.last_read}] "
                        f"bytes [{a.offset},{a.offset + a.nbytes})) and {b.name} "
                        f"([{b.first_write},{b.last_read}] "
                        f"bytes [{b.offset},{b.offset + b.nbytes})) overlap in arena"
                    )
        return True


@dataclass
class _FlatStage:
    index: int
    stage: Stage
    term: Any
    loop_stack: tuple[LoopStage, ...]
    resolved_args: dict[str, Any]
    read_buffers: set[str]
    written_buffers: set[str]
