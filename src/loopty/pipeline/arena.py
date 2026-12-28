"""Whole-pipeline single-entrypoint lowering and liveness-colored scratch arena.

Internal implementation module for :mod:`loopty.pipeline`. All public symbols
are re-exported by :mod:`loopty.pipeline`.
"""

from __future__ import annotations

import functools
import hashlib
import numbers
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty.ir.expr import (
    ADD_TYPES,
    FLOORDIV_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)
from loopty.pipeline.expr import align_up, eval_dim_expr, parse_dim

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

if TYPE_CHECKING:
    from loopty.pipeline.conditioning import PipelineConditioning
    from loopty.pipeline.slicing import SliceReport

__all__ = [
    "ArenaAllocation",
    "ArenaPlan",
    "BufferSpec",
    "CompiledPipeline",
    "IndexView",
    "LoopStage",
    "Pipeline",
    "ReshapeView",
    "SliceRef",
    "Stage",
    "SubView",
    "TensorView",
    "compile_pipeline",
    "emit_pipeline_c",
    "pipeline_from_program",
]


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


def _check_pointer(pipeline: Pipeline, buffer: str, lp_arg: Any, stage: Any) -> None:
    """Refuse a stage whose code reads the bytes of ``buffer`` as another type."""
    have = pipeline._buffer_dtypes.get(buffer)
    want = lp_arg.dtype.numpy_dtype
    if have is not None and have != want:
        raise TypeError(
            f"the pipeline stores the buffer {buffer!r} as {have}, and the stage "
            f"{stage.name or _stage_term(stage).name!r} reads it as {want} through "
            f"its argument {lp_arg.name!r}"
        )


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


def _shape_expr_to_c(expr: Any, size_map: Mapping[str, str]) -> str:
    if isinstance(expr, numbers.Integral):
        return str(int(expr))
    if isinstance(expr, str):
        expr = size_map.get(expr, expr)
        if "//" in expr:  # which starts a comment in C
            return _shape_expr_to_c(parse_dim(expr), {})
        return expr
    if isinstance(expr, VAR_TYPES):
        mapped = size_map.get(expr.name, expr.name)
        return mapped if mapped == expr.name else _shape_expr_to_c(mapped, {})
    if isinstance(expr, ADD_TYPES):
        return (
            "(" + " + ".join(_shape_expr_to_c(c, size_map) for c in expr.children) + ")"
        )
    if isinstance(expr, PRODUCT_TYPES):
        return (
            "(" + " * ".join(_shape_expr_to_c(c, size_map) for c in expr.children) + ")"
        )
    if isinstance(expr, FLOORDIV_TYPES):
        return (
            f"({_shape_expr_to_c(expr.numerator, size_map)} / "
            f"{_shape_expr_to_c(expr.denominator, size_map)})"
        )
    if isinstance(expr, REMAINDER_TYPES):
        return (
            f"({_shape_expr_to_c(expr.numerator, size_map)} % "
            f"{_shape_expr_to_c(expr.denominator, size_map)})"
        )
    from lanky.ir import Var

    from loopty.ir.expr import render_expr
    from loopty.ir.visitor import substitute_expr

    renamed = substitute_expr(expr, {k: Var(v) for k, v in size_map.items()})
    return render_expr(renamed)


def _binding_target(value: Any) -> tuple[str | None, str | None, Any]:
    if isinstance(value, str):
        text = value.strip()
        if text.isidentifier():
            return text, None, None
        if "+" in text:
            head, tail = text.split("+", 1)
            head = head.strip()
            if head.isidentifier():
                return head, tail.strip(), None
        return text, None, None
    if isinstance(value, SliceRef | SubView):
        off = str(value.offset) if value.offset not in (0, "0", "") else None
        return value.buffer, off, None
    if isinstance(value, IndexView):
        return value.buffer, f"__index__:{value.index}", None
    if isinstance(value, ReshapeView):
        return value.buffer, None, None
    if isinstance(value, int | float | complex) or isinstance(value, numbers.Number):
        return None, None, value
    raise TypeError(f"unsupported stage argument binding: {value!r}")


def _subst_c_expr(expr: str, stage_smap: Mapping[str, str]) -> str:
    if not stage_smap:
        return expr
    out = expr
    for k, v in stage_smap.items():
        if k != v and k in out:
            c_text = _shape_expr_to_c(v, {})
            out = re.sub(rf"\b{re.escape(k)}\b", f"({c_text})", out)
    return out


def _resolve_binding_c_offset(
    value: Any,
    buffer_shapes: Mapping[str, tuple[Any, ...]],
    stage_smap: Mapping[str, str],
) -> tuple[str | None, str | None, Any]:
    if isinstance(value, IndexView):
        buf_shape = buffer_shapes.get(value.buffer, ())
        if len(buf_shape) < 2:
            raise ValueError(
                f"IndexView on buffer {value.buffer!r} requires rank >= 2, "
                f"got shape {buf_shape!r}"
            )
        trailing = buf_shape[1:]
        concrete = [_is_concrete_dim(ax) for ax in trailing]
        if all(c is not None for c in concrete):
            stride = 1
            for c in concrete:
                assert c is not None
                stride *= c
            if isinstance(value.index, int):
                off_val = value.index * stride
                return value.buffer, (None if off_val == 0 else str(off_val)), None
            idx_s = _subst_c_expr(value.index.strip(), stage_smap)
            off_s = None if idx_s == "0" else f"(({idx_s}) * {stride})"
            return value.buffer, off_s, None
        if value.index in (0, "0"):
            return value.buffer, None, None
        stride_c = " * ".join(
            f"({_shape_expr_to_c(ax, stage_smap)})" for ax in trailing
        )
        idx_c = (
            str(value.index)
            if isinstance(value.index, int)
            else _subst_c_expr(value.index.strip(), stage_smap)
        )
        return value.buffer, f"(({idx_c}) * ({stride_c}))", None
    if isinstance(value, ReshapeView):
        return value.buffer, None, None
    if isinstance(value, SubView):
        if value.offset in (0, "0", ""):
            return value.buffer, None, None
        off = (
            str(value.offset)
            if isinstance(value.offset, int)
            else _subst_c_expr(value.offset.strip(), stage_smap)
        )
        return value.buffer, off, None
    return _binding_target(value)


def _try_eval_numel(shape: Sequence[Any], sizes: Mapping[str, int]) -> int | None:
    if not shape:
        return None
    total = 1
    for ax in shape:
        try:
            d = eval_dim_expr(ax, sizes)
        except ValueError:
            return None
        if d < 0:
            raise ValueError(f"negative dimension {d} in shape {tuple(shape)!r}")
        total *= d
    return total


def _try_eval_int(
    expr: int | str, sizes: Mapping[str, int], skip: set[str]
) -> int | None:
    if isinstance(expr, int):
        return expr
    s = expr.strip()
    if s in skip:
        return None
    try:
        return eval_dim_expr(s, sizes)
    except ValueError:
        return None


def _validate_views(pipeline: Pipeline, sizes: Mapping[str, int]) -> None:
    from loopty.ir.term import ArrType

    for flat in pipeline._flat_stages:
        stage_label = flat.stage.name or flat.term.name
        stage_smap = pipeline._stage_size_maps.get(flat.index, {})
        loop_vars = {lp.var for lp in flat.loop_stack}
        for pname, ptype in flat.term.params:
            if not isinstance(ptype, ArrType):
                continue
            binding = flat.resolved_args[pname]
            if isinstance(binding, IndexView):
                buf_shape = pipeline._buffer_shapes.get(binding.buffer, ())
                if len(buf_shape) < 2:
                    raise ValueError(
                        f"IndexView on buffer {binding.buffer!r} in stage "
                        f"{stage_label!r} param {pname!r} requires rank >= 2, "
                        f"got shape {buf_shape!r}"
                    )
                if len(buf_shape) - 1 != len(ptype.axes):
                    raise ValueError(
                        f"IndexView on buffer {binding.buffer!r} (shape "
                        f"{buf_shape!r}) yields rank {len(buf_shape) - 1}, "
                        f"incompatible with stage {stage_label!r} param "
                        f"{pname!r} rank {len(ptype.axes)}"
                    )
                dim0 = _try_eval_numel((buf_shape[0],), sizes)
                idx_val = _try_eval_int(binding.index, sizes, loop_vars)
                if (
                    idx_val is None
                    and isinstance(binding.index, str)
                    and dim0 is not None
                ):
                    stripped = binding.index.strip()
                    for lp in flat.loop_stack:
                        if lp.var == stripped:
                            cnt = _try_eval_int(lp.count, sizes, set())
                            if cnt is not None and cnt > dim0:
                                raise ValueError(
                                    f"IndexView on buffer {binding.buffer!r} "
                                    f"indexed by loop {lp.var!r} (count {cnt}) "
                                    f"exceeds leading axis size {dim0}"
                                )
                            break
                if idx_val is not None:
                    if idx_val < 0:
                        raise ValueError(
                            f"IndexView on buffer {binding.buffer!r} index "
                            f"{idx_val} must be non-negative"
                        )
                    if dim0 is not None and idx_val >= dim0:
                        raise ValueError(
                            f"IndexView on buffer {binding.buffer!r} index "
                            f"{idx_val} out of bounds for leading axis size {dim0}"
                        )
            elif isinstance(binding, ReshapeView):
                if len(binding.shape) != len(ptype.axes):
                    raise ValueError(
                        f"ReshapeView on buffer {binding.buffer!r} shape "
                        f"{binding.shape!r} rank {len(binding.shape)} does not "
                        f"match stage {stage_label!r} param {pname!r} rank "
                        f"{len(ptype.axes)}"
                    )
                buf_shape = pipeline._buffer_shapes.get(binding.buffer, ())
                buf_n = _try_eval_numel(buf_shape, sizes)
                view_n = _try_eval_numel(binding.shape, sizes)
                if buf_n is not None and view_n is not None and buf_n != view_n:
                    raise ValueError(
                        f"ReshapeView on buffer {binding.buffer!r} shape "
                        f"{binding.shape!r} has {view_n} elements, expected "
                        f"{buf_n} for buffer shape {buf_shape!r}"
                    )
            elif isinstance(binding, SubView):
                if binding.shape is not None and len(binding.shape) != len(ptype.axes):
                    raise ValueError(
                        f"SubView on buffer {binding.buffer!r} shape "
                        f"{binding.shape!r} rank {len(binding.shape)} does not "
                        f"match stage {stage_label!r} param {pname!r} rank "
                        f"{len(ptype.axes)}"
                    )
                buf_shape = pipeline._buffer_shapes.get(binding.buffer, ())
                buf_n = _try_eval_numel(buf_shape, sizes)
                view_shape = (
                    binding.shape
                    if binding.shape is not None
                    else tuple(_subst_axis(ax, stage_smap) for ax in ptype.axes)
                )
                view_n = _try_eval_numel(view_shape, sizes)
                off_val = _try_eval_int(binding.offset, sizes, loop_vars)
                if off_val is not None:
                    if off_val < 0:
                        raise ValueError(
                            f"SubView on buffer {binding.buffer!r} offset "
                            f"{off_val} must be non-negative"
                        )
                    if (
                        buf_n is not None
                        and view_n is not None
                        and off_val + view_n > buf_n
                    ):
                        raise ValueError(
                            f"SubView on buffer {binding.buffer!r} covers "
                            f"elements [{off_val}, {off_val + view_n}), "
                            f"exceeding buffer size {buf_n}"
                        )


def _stage_term(stage: Stage) -> Any:
    obj = stage.schedule
    if hasattr(obj, "term"):
        return obj.term
    if hasattr(obj, "trace"):
        return obj.trace()
    raise TypeError(f"stage schedule must be a Kernel or Schedule, got {obj!r}")


def _stage_rw_params(term: Any) -> tuple[frozenset[str], frozenset[str]]:
    tid = id(term)
    cached = _RW_PARAMS_CACHE.get(tid)
    if cached is not None and cached[0] is term:
        return cached[1], cached[2]
    from loopty.ir.flow import statement_accesses

    reads: set[str] = set()
    writes: set[str] = set()
    param_names = {name for name, _ in term.params}
    for stmt in term.stmts:
        for arr_name, _indices, kind, _inames, _dom in statement_accesses(stmt, term):
            if arr_name not in param_names:
                continue
            if kind in ("write", "acc"):
                writes.add(arr_name)
            if kind != "write":
                reads.add(arr_name)
    r_f, w_f = frozenset(reads), frozenset(writes)
    if len(_RW_PARAMS_CACHE) >= 256:
        _RW_PARAMS_CACHE.clear()
    _RW_PARAMS_CACHE[tid] = (term, r_f, w_f)
    return r_f, w_f


def _normalize_buffer_specs(
    raw: Any, *, allow_nbytes: bool = False
) -> dict[str, BufferSpec]:
    out: dict[str, BufferSpec] = {}
    if raw is None:
        return out
    if isinstance(raw, Mapping):
        for name, spec in raw.items():
            if isinstance(spec, BufferSpec):
                out[name] = spec if spec.name == name else replace(spec, name=name)
            elif (
                allow_nbytes
                and isinstance(spec, numbers.Integral)
                and not isinstance(spec, bool)
            ):
                out[name] = BufferSpec(name=name, nbytes=int(spec))
            elif isinstance(spec, tuple) and len(spec) == 2:
                shape_raw, dtype = spec
                shape = (
                    tuple(shape_raw)
                    if isinstance(shape_raw, tuple | list)
                    else (shape_raw,)
                )
                out[name] = BufferSpec(name=name, shape=shape, dtype=dtype)
            elif spec is None:
                out[name] = BufferSpec(name=name)
            else:
                out[name] = BufferSpec(name=name, dtype=spec)
        return out
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
        for item in raw:
            if isinstance(item, BufferSpec):
                if not item.name:
                    raise ValueError(
                        "BufferSpec passed in a sequence must specify a non-empty name"
                    )
                out[item.name] = item
            elif isinstance(item, str):
                out[item] = BufferSpec(name=item)
            else:
                raise TypeError(f"unsupported buffer spec: {item!r}")
        return out
    raise TypeError(f"expected mapping or sequence of buffer specs, got {raw!r}")


def _shape_text(shape: Sequence[Any]) -> str:
    """A shape as Python writes it."""
    texts = [str(axis) for axis in shape]
    return f"({', '.join(texts)}{',' if len(texts) == 1 else ''})"


def _is_concrete_dim(ax: Any) -> int | None:
    if isinstance(ax, numbers.Integral) and not isinstance(ax, bool):
        return int(ax)
    if isinstance(ax, str):
        s = ax.strip()
        if s.isdigit():
            return int(s)
    return None


def _subst_axis(ax: Any, stage_smap: Mapping[str, str]) -> Any:
    from loopty.ir.compose import rename_expr
    from loopty.pipeline.lengths import parsed, size_names

    if isinstance(ax, str):
        s = ax.strip()
        if s.isdigit():
            return int(s)
        return parsed(stage_smap[s]) if s in stage_smap else ax
    used = size_names(ax) & set(stage_smap)
    return rename_expr(ax, {}, {name: parsed(stage_smap[name]) for name in used})


def _sizes_at(
    stage_smap: Mapping[str, str], sizes: Mapping[str, int]
) -> dict[str, int]:
    """The sizes of a stage where the pipeline has ``sizes``."""
    from loopty.ir.expr import eval_expr
    from loopty.pipeline.lengths import parsed, size_names

    return {
        name: int(eval_expr(parsed(length), dict(sizes)))
        for name, length in stage_smap.items()
        if size_names(length) <= set(sizes)
    }


@dataclass
class _FlatStage:
    index: int
    stage: Stage
    term: Any
    loop_stack: tuple[LoopStage, ...]
    resolved_args: dict[str, Any]
    read_buffers: set[str]
    written_buffers: set[str]


class Pipeline:
    """Whole-pipeline single-entrypoint specification with liveness-colored arena."""

    def __init__(
        self,
        name: str,
        stages: Sequence[Stage | LoopStage | Any],
        *,
        inputs: Any = (),
        outputs: Any = (),
        buffers: Any = (),
        alignment: int = 64,
        size_hints: Mapping[str, int] | None = None,
    ) -> None:
        if not name.isidentifier():
            raise ValueError(f"pipeline name must be a valid identifier, got {name!r}")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(
                f"alignment must be a positive power of two, got {alignment}"
            )
        self.name = name
        self.alignment = int(alignment)
        self.size_hints: dict[str, int] = dict(size_hints or {})
        self.stages: tuple[Stage | LoopStage, ...] = tuple(
            s if isinstance(s, Stage | LoopStage) else Stage(s) for s in stages
        )
        if not self.stages:
            raise ValueError("Pipeline requires at least one stage")

        self._input_specs = _normalize_buffer_specs(inputs)
        self._output_specs = _normalize_buffer_specs(outputs)
        explicit_buffers = _normalize_buffer_specs(buffers, allow_nbytes=True)
        io_overlap = set(explicit_buffers) & (
            set(self._input_specs) | set(self._output_specs)
        )
        if io_overlap:
            raise ValueError(
                f"buffer(s) {sorted(io_overlap)} are already declared in "
                "inputs=/outputs=; use buffers= only for internal arena buffers"
            )
        self._scratch_specs: dict[str, BufferSpec] = dict(explicit_buffers)
        self._flat_stages: list[_FlatStage] = []
        self._loop_count_params: list[str] = []
        self._buffer_dtypes: dict[str, Any] = {}
        self._buffer_shapes: dict[str, tuple[Any, ...]] = {}
        self._buffer_is_scalar: dict[str, bool] = {}
        self._size_params: list[str] = []
        self._stage_size_maps: dict[int, dict[str, str]] = {}
        self._arena_plan_cache: dict[
            tuple[tuple[tuple[str, int], ...], int], ArenaPlan
        ] = {}
        self._lifetimes: dict[str, tuple[int, int]] | None = None
        self._precision_report: Any = None
        self._conditioning: Any = None
        self._analyze()

    def _analyze(self) -> None:
        from loopty.ir.term import ArrType
        from loopty.pipeline.lengths import size_names

        def flatten(
            nodes: Sequence[Stage | LoopStage], loop_stack: tuple[LoopStage, ...]
        ) -> None:
            loop_vars = {lp.var for lp in loop_stack}
            for node in nodes:
                if isinstance(node, LoopStage):
                    if isinstance(node.count, str):
                        for tok in _IDENT_RE.findall(node.count):
                            if tok not in self._loop_count_params:
                                self._loop_count_params.append(tok)
                    flatten(node.stages, (*loop_stack, node))
                    continue

                term = _stage_term(node)
                reads, writes = _stage_rw_params(term)
                resolved: dict[str, Any] = {}
                read_bufs: set[str] = set()
                write_bufs: set[str] = set()
                for pname, ptype in term.params:
                    binding = node.args.get(pname, pname)
                    resolved[pname] = binding
                    target, _off, lit = _binding_target(binding)
                    if target is None and lit is not None:
                        continue
                    assert target is not None
                    if isinstance(ptype, ArrType):
                        if pname in reads:
                            read_bufs.add(target)
                        if pname in writes:
                            write_bufs.add(target)
                    elif (
                        target.isidentifier()
                        and target not in self._input_specs
                        and target not in self._output_specs
                        and target not in loop_vars
                    ):
                        self._input_specs[target] = BufferSpec(
                            name=target, dtype=_resolve_numpy_dtype(ptype),
                            is_scalar=True,
                        )
                self._flat_stages.append(
                    _FlatStage(
                        index=len(self._flat_stages), stage=node, term=term,
                        loop_stack=loop_stack, resolved_args=resolved,
                        read_buffers=read_bufs, written_buffers=write_bufs,
                    )
                )

        flatten(self.stages, ())

        dtype_source: dict[str, str] = {}
        shape_source: dict[str, str] = {}
        for role_label, spec_map in (
            ("inputs", self._input_specs),
            ("outputs", self._output_specs),
            ("buffers", self._scratch_specs),
        ):
            for name, spec in spec_map.items():
                if spec.dtype is not None:
                    self._buffer_dtypes[name] = _resolve_numpy_dtype(spec.dtype)
                    dtype_source[name] = f"{role_label} spec"
                if spec.shape:
                    self._buffer_shapes[name] = tuple(spec.shape)
                    shape_source[name] = f"{role_label} spec"
                if role_label == "buffers":
                    self._buffer_is_scalar[name] = False
                elif spec.is_scalar:
                    self._buffer_is_scalar[name] = True

        # Pass 0.5: unify polymorphic (unbound DType) stages against concrete
        # pipeline BufferSpec / non-polymorphic stage dtypes (e.g. float32 W7A8).
        known_dtypes: dict[str, Any] = dict(self._buffer_dtypes)
        for flat in self._flat_stages:
            src_k = getattr(flat.stage.schedule, "source", flat.stage.schedule)
            unbound = tuple(getattr(src_k, "unbound_type_params", ()))
            p_dts = getattr(src_k, "_param_dtypes", {}) if unbound else {}
            loop_vars = {lp.var for lp in flat.loop_stack}
            for pname, ptype in flat.term.params:
                if pname in p_dts:
                    continue
                target, _off, lit = _binding_target(flat.resolved_args[pname])
                if (target is None and lit is not None) or target in loop_vars:
                    continue
                assert target is not None
                if isinstance(ptype, ArrType):
                    known_dtypes.setdefault(
                        target, _stage_array_dtype(flat.term, pname, ptype)
                    )

        stage_replacements: dict[int, Stage] = {}
        for _ in range(max(2, len(self._flat_stages) + 1)):
            progressed = False
            for flat in self._flat_stages:
                sched_obj = flat.stage.schedule
                src_k = getattr(sched_obj, "source", sched_obj)
                unbound = tuple(getattr(src_k, "unbound_type_params", ()))
                if not unbound or not hasattr(sched_obj, "specialize"):
                    continue
                p_dts = getattr(src_k, "_param_dtypes", {})
                loop_vars = {lp.var for lp in flat.loop_stack}
                bindings: dict[Any, Any] = {}
                for dt in unbound:
                    seen: set[Any] = set()
                    for pname, param_dt in p_dts.items():
                        if param_dt != dt or pname not in flat.resolved_args:
                            continue
                        target, _off, lit = _binding_target(flat.resolved_args[pname])
                        if target is None and lit is not None:
                            if hasattr(lit, "dtype"):
                                seen.add(_resolve_numpy_dtype(lit.dtype))
                            continue
                        if target in loop_vars or target is None:
                            continue
                        if target in known_dtypes:
                            seen.add(known_dtypes[target])
                    if len(seen) == 1:
                        chosen = next(iter(seen))
                        try:
                            bindings[dt] = dt.check(chosen)
                        except TypeError:
                            pass
                if not bindings:
                    continue
                spec_sched = sched_obj.specialize(bindings)
                if spec_sched is sched_obj:
                    continue
                new_stage = replace(flat.stage, schedule=spec_sched)
                new_term = _stage_term(new_stage)
                stage_replacements[id(flat.stage)] = new_stage
                flat.stage = new_stage
                flat.term = new_term
                for pname, ptype in new_term.params:
                    target, _off, lit = _binding_target(flat.resolved_args[pname])
                    if (target is None and lit is not None) or target in loop_vars:
                        continue
                    assert target is not None
                    if isinstance(ptype, ArrType):
                        known_dtypes.setdefault(
                            target, _stage_array_dtype(new_term, pname, ptype)
                        )
                progressed = True
            if not progressed:
                break

        if stage_replacements:
            def _rewrite_nodes(
                nodes: tuple[Stage | LoopStage, ...],
            ) -> tuple[Stage | LoopStage, ...]:
                rebuilt: list[Stage | LoopStage] = []
                for node in nodes:
                    if isinstance(node, LoopStage):
                        rebuilt.append(
                            LoopStage(
                                node.var,
                                node.count,
                                _rewrite_nodes(node.stages),
                                name=node.name,
                            )
                        )
                    else:
                        rebuilt.append(stage_replacements.get(id(node), node))
                return tuple(rebuilt)

            self.stages = _rewrite_nodes(self.stages)

        # Pass 1: discover internal buffers, infer & validate dtypes, classify scalars
        for flat in self._flat_stages:
            term = flat.term
            stage_label = flat.stage.name or term.name
            loop_vars = {lp.var for lp in flat.loop_stack}
            for pname, ptype in term.params:
                target, _off, lit = _binding_target(flat.resolved_args[pname])
                if (target is None and lit is not None) or target in loop_vars:
                    continue
                assert target is not None
                if isinstance(ptype, ArrType):
                    dt = _stage_array_dtype(term, pname, ptype)
                    from_spec = dtype_source.get(target, "").endswith(" spec")
                    if (
                        from_spec
                        and _stored_as_sort(ptype.dtype)
                        and self._buffer_dtypes[target].kind in "iub"
                    ):
                        # The caller's integers are converted, with a range check.
                        self._buffer_dtypes[target] = dt
                    if target in self._buffer_dtypes:
                        if self._buffer_dtypes[target] != dt:
                            raise ValueError(
                                f"dtype mismatch for buffer {target!r}: "
                                f"{self._buffer_dtypes[target]} "
                                f"(from {dtype_source.get(target, 'spec')}) vs "
                                f"{dt} (from stage {stage_label!r} param {pname!r})"
                            )
                    else:
                        self._buffer_dtypes[target] = dt
                    dtype_source[target] = f"stage {stage_label!r} param {pname!r}"
                    self._buffer_is_scalar[target] = False
                    if (
                        target not in self._input_specs
                        and target not in self._output_specs
                        and target not in self._scratch_specs
                    ):
                        self._scratch_specs[target] = BufferSpec(name=target, dtype=dt)
                elif target.isidentifier():
                    dt = _resolve_numpy_dtype(ptype)
                    have = self._buffer_dtypes.setdefault(target, dt)
                    if have.kind == dt.kind == "i" and dt.itemsize < have.itemsize:
                        # The range check of a call has to be the narrower one.
                        self._buffer_dtypes[target] = dt
                    self._buffer_is_scalar.setdefault(target, True)
                    in_spec = self._input_specs.get(target)
                    if in_spec is not None and not in_spec.is_scalar:
                        self._input_specs[target] = BufferSpec(
                            name=target, dtype=dt, is_scalar=True
                        )

        # Pass 2: fixed-point shape & symbolic-size unification across all stages
        stage_smaps: dict[int, dict[str, str]] = {
            flat.index: {} for flat in self._flat_stages
        }
        for _ in range(max(4, len(self._flat_stages) * 2 + 2)):
            changed = False
            for flat in self._flat_stages:
                term = flat.term
                stage_label = flat.stage.name or term.name
                stage_smap = stage_smaps[flat.index]
                loop_vars = {lp.var for lp in flat.loop_stack}

                for pname, ptype in term.params:
                    if not isinstance(ptype, ArrType) or not ptype.axes:
                        continue
                    binding = flat.resolved_args[pname]
                    target, off, _lit = _binding_target(binding)
                    if target is None or target in loop_vars:
                        continue
                    if isinstance(binding, ReshapeView) or (
                        isinstance(binding, SubView) and binding.shape is not None
                    ):
                        vcls = type(binding).__name__
                        assert binding.shape is not None
                        if len(binding.shape) != len(ptype.axes):
                            raise ValueError(
                                f"{vcls} on buffer {target!r} shape "
                                f"{binding.shape!r} rank {len(binding.shape)} "
                                f"does not match stage {stage_label!r} param "
                                f"{pname!r} rank {len(ptype.axes)}"
                            )
                        aligned: tuple[Any, ...] | None = binding.shape
                        existing = self._buffer_shapes.get(target, binding.shape)
                    elif target not in self._buffer_shapes:
                        continue
                    else:
                        existing = self._buffer_shapes[target]
                        if isinstance(binding, IndexView):
                            if len(existing) != len(ptype.axes) + 1:
                                raise ValueError(
                                    f"IndexView on buffer {target!r} (shape "
                                    f"{existing!r}) yields rank "
                                    f"{len(existing) - 1}, incompatible with "
                                    f"stage {stage_label!r} param {pname!r} "
                                    f"rank {len(ptype.axes)}"
                                )
                            aligned = existing[1:]
                        elif isinstance(binding, SubView) or off is not None:
                            aligned = (
                                existing[-len(ptype.axes) :]
                                if len(existing) > len(ptype.axes)
                                else None
                            )
                        else:
                            if len(existing) != len(ptype.axes):
                                raise ValueError(
                                    f"incompatible shape rank for buffer "
                                    f"{target!r}: {existing!r} "
                                    f"(from {shape_source.get(target, 'spec')}) "
                                    f"vs {tuple(ptype.axes)!r} "
                                    f"(from stage {stage_label!r} param {pname!r})"
                                )
                            aligned = existing
                    if aligned is None:
                        continue
                    for ex_ax, st_ax in zip(aligned, ptype.axes, strict=True):
                        ex_c, st_c = _is_concrete_dim(ex_ax), _is_concrete_dim(st_ax)
                        if ex_c is not None and st_c is not None:
                            if ex_c != st_c:
                                raise ValueError(
                                    f"incompatible shape for buffer {target!r}: "
                                    f"{existing!r} "
                                    f"(from {shape_source.get(target, 'spec')}) vs "
                                    f"{tuple(ptype.axes)!r} "
                                    f"(from stage {stage_label!r} param {pname!r})"
                                )
                            continue
                        if not isinstance(st_ax, VAR_TYPES):
                            continue
                        cand = str(ex_ax if ex_c is None else ex_c).strip()
                        if not (cand.isidentifier() or cand.isdigit()):
                            cand = f"({cand})"
                        if not cand.isidentifier() and st_ax.name in size_names(cand):
                            continue  # one name is one size: they are compared below
                        prev = stage_smap.get(st_ax.name)
                        if prev is None or (not prev.isdigit() and cand.isdigit()):
                            stage_smap[st_ax.name] = cand
                            changed = True
                        elif (
                            prev.isdigit()
                            and cand.isdigit()
                            and int(prev) != int(cand)
                        ):
                            raise ValueError(
                                f"incompatible shape for buffer {target!r}: "
                                f"dimension {st_ax.name!r} resolves to both "
                                f"{prev} and {cand} in stage {stage_label!r} "
                                f"param {pname!r}"
                            )

                for pname, ptype in term.params:
                    if not isinstance(ptype, ArrType) or not ptype.axes:
                        continue
                    binding = flat.resolved_args[pname]
                    target, off, _lit = _binding_target(binding)
                    if target is None or target in loop_vars or off is not None:
                        continue
                    if isinstance(binding, ReshapeView | SubView):
                        if target not in self._buffer_shapes:
                            src_axes = (
                                binding.shape
                                if binding.shape is not None
                                else ptype.axes
                            )
                            self._buffer_shapes[target] = tuple(
                                _subst_axis(ax, stage_smap) for ax in src_axes
                            )
                            shape_source[target] = (
                                f"{type(binding).__name__} in stage "
                                f"{stage_label!r} param {pname!r}"
                            )
                            changed = True
                        continue
                    inferred = tuple(_subst_axis(ax, stage_smap) for ax in ptype.axes)
                    if target not in self._buffer_shapes:
                        self._buffer_shapes[target] = inferred
                        shape_source[target] = f"stage {stage_label!r} param {pname!r}"
                        changed = True
                        continue
                    existing = self._buffer_shapes[target]
                    if len(existing) != len(inferred):
                        raise ValueError(
                            f"incompatible shape rank for buffer {target!r}: "
                            f"{existing!r} (from {shape_source.get(target, 'spec')}) "
                            f"vs {inferred!r} "
                            f"(from stage {stage_label!r} param {pname!r})"
                        )
                    refined: list[Any] = []
                    did_refine = False
                    for ex_ax, inf_ax in zip(existing, inferred, strict=True):
                        ex_c, inf_c = _is_concrete_dim(ex_ax), _is_concrete_dim(inf_ax)
                        if ex_c is not None and inf_c is not None:
                            if ex_c != inf_c:
                                raise ValueError(
                                    f"incompatible shape for buffer {target!r}: "
                                    f"{existing!r} "
                                    f"(from {shape_source.get(target, 'spec')}) vs "
                                    f"{inferred!r} "
                                    f"(from stage {stage_label!r} param {pname!r})"
                                )
                            refined.append(ex_ax)
                        elif ex_c is None and inf_c is not None:
                            refined.append(inf_c)
                            did_refine = True
                            shape_source[target] = (
                                f"stage {stage_label!r} param {pname!r}"
                            )
                        else:
                            refined.append(ex_ax)
                    if did_refine:
                        self._buffer_shapes[target] = tuple(refined)
                        changed = True
            if not changed and not self._name_sizes_alike(stage_smaps):
                break

        # Pass 3: register canonical size parameters deterministically
        canonical_sizes: list[str] = []

        def reg_size(sname: str) -> None:
            if sname not in canonical_sizes:
                canonical_sizes.append(sname)

        def reg_axes(axes: Sequence[Any]) -> None:
            for ax in axes:
                if isinstance(ax, VAR_TYPES):
                    reg_size(ax.name)
                elif isinstance(ax, str) and ax.strip().isidentifier():
                    reg_size(ax.strip())

        for flat in self._flat_stages:
            stage_smap = stage_smaps[flat.index]
            loop_vars = {lp.var for lp in flat.loop_stack}
            for pname, ptype in flat.term.params:
                if not isinstance(ptype, ArrType):
                    continue
                binding = flat.resolved_args[pname]
                target, off, _lit = _binding_target(binding)
                if target is None or target in loop_vars:
                    continue
                if isinstance(binding, ReshapeView) or (
                    isinstance(binding, SubView) and binding.shape is not None
                ):
                    assert binding.shape is not None
                    reg_axes(binding.shape)
                elif off is not None and not isinstance(binding, IndexView):
                    continue
                if target in self._buffer_shapes:
                    reg_axes(self._buffer_shapes[target])
            for sname in flat.term.sizes:
                if sname not in stage_smap:
                    stage_smap[sname] = sname
                    reg_size(sname)
                else:
                    for used in sorted(size_names(stage_smap[sname])):
                        reg_size(used)
            self._stage_size_maps[flat.index] = stage_smap
        self._compare_shapes(shape_source)

        self._size_params = canonical_sizes
        for name, sspec in list(self._scratch_specs.items()):
            self._scratch_specs[name] = BufferSpec(
                name=name,
                shape=self._buffer_shapes.get(name, sspec.shape) or sspec.shape,
                dtype=(
                    self._buffer_dtypes[name]
                    if name in self._buffer_dtypes
                    else sspec.dtype
                ),
                is_scalar=False, nbytes=sspec.nbytes,
                alignment=sspec.alignment, zero_init=sspec.zero_init,
            )
        _validate_views(self, self.size_hints)

    def _name_sizes_alike(self, stage_smaps: Mapping[int, dict[str, str]]) -> bool:
        """Take ``(n + 3) // 4`` for a buffer of ``(m + 3) // 4``: ``n`` is ``m``.

        A name stays where the pipeline or a binding has it, or where one stage has
        both. Says whether it found one.
        """
        from loopty.ir.compose import rename_expr
        from loopty.ir.term import ArrType
        from loopty.pipeline.lengths import compare, parsed, size_names

        specs = (self._input_specs, self._output_specs, self._scratch_specs)
        declared = {
            name
            for spec in (spec for group in specs for spec in group.values())
            for length in spec.shape or ()
            for name in size_names(length)
        }
        used = []
        for flat in self._flat_stages:
            known = stage_smaps[flat.index]
            lengths = (known.get(size, size) for size in flat.term.sizes)
            used.append({name for length in lengths for name in size_names(length)})
            for given in (*flat.resolved_args.values(), *flat.loop_stack):
                declared.update(re.findall(r"[^\W\d]\w*", str(given)))

        def renamed(length: Any, old: str, new: str) -> Any:
            return rename_expr(parsed(length), {}, {old: prim.Variable(new)})

        for flat in self._flat_stages:
            for pname, ptype in flat.term.params:
                binding = flat.resolved_args[pname]
                if not isinstance(ptype, ArrType) or not isinstance(binding, str):
                    continue
                target, off, _lit = _binding_target(binding)
                if target not in self._buffer_shapes or off is not None:
                    continue
                for have, axis in zip(
                    self._buffer_shapes[target], ptype.axes, strict=True
                ):
                    want = _subst_axis(axis, stage_smaps[flat.index])
                    ours, theirs = size_names(want), size_names(have)
                    if len(ours) != 1 or len(theirs) != 1 or ours == theirs:
                        continue
                    (old,), (new,) = ours, theirs
                    if (
                        isinstance(parsed(want), VAR_TYPES)
                        or old in declared
                        or any({old, new} <= names for names in used)
                        or compare(renamed(want, old, new), have) is not None
                    ):
                        continue
                    for known, stage in zip(
                        stage_smaps.values(), self._flat_stages, strict=True
                    ):
                        for size in stage.term.sizes:
                            length = known.get(size, size)
                            if length == old:
                                known[size] = new
                            elif old in size_names(length):
                                known[size] = f"({renamed(length, old, new)})"
                    for name, shape in self._buffer_shapes.items():
                        self._buffer_shapes[name] = tuple(
                            renamed(ax, old, new) if old in size_names(ax) else ax
                            for ax in shape
                        )
                    return True
        return False

    def _compare_shapes(self, declared_by: Mapping[str, str]) -> None:
        """Refuse a stage that declares another shape for a buffer than it has."""
        from loopty.ir.term import ArrType
        from loopty.pipeline.lengths import compare

        for flat in self._flat_stages:
            label = flat.stage.name or flat.term.name
            names = dict(self._stage_size_maps[flat.index])
            for pname, ptype in flat.term.params:
                bound = flat.resolved_args[pname]
                if not isinstance(ptype, ArrType) and isinstance(bound, int | str):
                    names[pname] = f"({bound})"
            for pname, ptype in flat.term.params:
                if not isinstance(ptype, ArrType) or not ptype.axes:
                    continue
                binding = flat.resolved_args[pname]
                target, off, _lit = _binding_target(binding)
                have = getattr(binding, "shape", None)
                what = f"the view of {target!r}"
                if have is None:
                    if target not in self._buffer_shapes:
                        continue
                    have, what = self._buffer_shapes[target], f"the buffer {target!r}"
                    if isinstance(binding, IndexView):
                        have, what = have[1:], f"a row of {target!r}"
                    elif off is not None or isinstance(binding, SubView):
                        continue  # any part of the buffer
                want = tuple(_subst_axis(ax, names) for ax in ptype.axes)
                for axis, (one, other) in enumerate(zip(have, want, strict=True)):
                    if ptype.ragged[axis]:
                        continue
                    found = compare(one, other)
                    if found is not None:
                        source = declared_by.get(target or "", "")
                        raise ValueError(
                            f"{self.name}: {what} has shape {_shape_text(have)}"
                            + (f" (from {source})" if source else "")
                            + f", and stage {label!r} declares {pname!r} with shape "
                            f"{_shape_text(want)}. The lengths of axis {axis} are "
                            f"{found}."
                        )

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(self._input_specs.keys())

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(self._output_specs.keys())

    @property
    def internal_buffers(self) -> tuple[str, ...]:
        return tuple(self._scratch_specs.keys())

    @property
    def scratch_buffers(self) -> tuple[str, ...]:
        return tuple(self._scratch_specs.keys())

    @property
    def buffer_specs(self) -> dict[str, BufferSpec]:
        out: dict[str, BufferSpec] = {}
        for spec_map in (self._input_specs, self._output_specs):
            for name, spec in spec_map.items():
                out[name] = BufferSpec(
                    name=name,
                    shape=self._buffer_shapes.get(name, spec.shape),
                    dtype=self._buffer_dtypes.get(name, spec.dtype),
                    is_scalar=self._buffer_is_scalar.get(name, spec.is_scalar),
                    nbytes=spec.nbytes, alignment=spec.alignment,
                    zero_init=spec.zero_init,
                )
        out.update(self._scratch_specs)
        return out

    @property
    def stage_count(self) -> int:
        return len(self._flat_stages)

    @property
    def size_params(self) -> tuple[str, ...]:
        return tuple(self._size_params)

    @property
    def loop_count_params(self) -> tuple[str, ...]:
        return tuple(self._loop_count_params)

    def liveness_intervals(self) -> dict[str, tuple[int, int]]:
        """The first and the last stage at which each scratch buffer is in use.

        See :func:`loopty.pipeline.lifetimes.buffer_lifetimes`.
        """
        if self._lifetimes is None:
            from loopty.pipeline.lifetimes import buffer_lifetimes

            self._lifetimes = buffer_lifetimes(self)
        return dict(self._lifetimes)

    def _scratch_nbytes(
        self, spec: BufferSpec, sizes: Mapping[str, int]
    ) -> tuple[int, tuple[int, ...]]:
        if spec.nbytes is not None:
            # A request for more: the cells of the shape have their place anyway.
            needed = 0
            if spec.shape and spec.dtype is not None:
                needed, _ = self._scratch_nbytes(replace(spec, nbytes=None), sizes)
            return max(int(spec.nbytes), needed), ()
        if not spec.shape:
            raise ValueError(
                f"internal buffer {spec.name!r} has neither nbytes nor shape"
            )
        if spec.dtype is None:
            raise ValueError(f"internal buffer {spec.name!r} has unknown dtype")
        dt = _resolve_numpy_dtype(spec.dtype)
        dims = tuple(eval_dim_expr(ax, sizes) for ax in spec.shape)
        numel = 1
        for d in dims:
            numel *= d
        return numel * int(dt.itemsize), dims

    def _scratch_nbytes_c(self, spec: BufferSpec) -> str:
        if spec.nbytes is not None:
            least = f"((size_t){int(spec.nbytes)}ULL)"
            if not spec.shape or spec.dtype is None:
                return least
            needed = self._scratch_nbytes_c(replace(spec, nbytes=None))
            return f"({needed} > {least} ? {needed} : {least})"
        if not spec.shape or spec.dtype is None:
            raise ValueError(
                f"internal buffer {spec.name!r} needs shape+dtype or nbytes"
            )
        dt = _resolve_numpy_dtype(spec.dtype)
        factors = [f"(size_t)({_shape_expr_to_c(ax, {})})" for ax in spec.shape]
        factors.append(f"(size_t){int(dt.itemsize)}ULL")
        return "(" + " * ".join(factors) + ")"

    def plan_arena(
        self, *, sizes: Mapping[str, int] | None = None, alignment: int | None = None
    ) -> ArenaPlan:
        """Run greedy interval-graph coloring & aligned offset packing."""
        align = self.alignment if alignment is None else int(alignment)
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {align}")
        merged_sizes = {**self.size_hints, **(sizes or {})}
        plan_key = (tuple(sorted(merged_sizes.items())), align)
        if plan_key in self._arena_plan_cache:
            return self._arena_plan_cache[plan_key]
        _validate_views(self, merged_sizes)
        intervals = self.liveness_intervals()

        entries: list[tuple[str, int, int, int, int, int, tuple[int, ...], Any]] = []
        naive_bytes = 0
        for name, spec in self._scratch_specs.items():
            nbytes, shape = self._scratch_nbytes(spec, merged_sizes)
            buf_align = max(align, spec.alignment or align)
            aligned_nbytes = align_up(max(nbytes, 1), buf_align)
            naive_bytes += aligned_nbytes
            fw, lr = intervals[name]
            entries.append((
                name, fw, lr, nbytes, aligned_nbytes, buf_align, shape, spec.dtype
            ))
        entries.sort(key=lambda item: (item[1], -item[4], item[0]))

        allocs: dict[str, ArenaAllocation] = {}
        arena_bytes = 0
        for name, fw, lr, nbytes, aligned_nbytes, buf_align, shape, dtype in entries:
            active = [
                o for o in allocs.values()
                if o.first_write <= lr and fw <= o.last_read
            ]
            used_colors = {o.color for o in active}
            color = 0
            while color in used_colors:
                color += 1
            cand = 0
            ranges = sorted((o.offset, o.offset + o.aligned_nbytes) for o in active)
            for sb, eb in ranges:
                if cand + aligned_nbytes <= sb:
                    break
                if cand < eb:
                    cand = align_up(eb, buf_align)
            allocs[name] = ArenaAllocation(
                name=name, offset=cand, nbytes=nbytes, aligned_nbytes=aligned_nbytes,
                first_write=fw, last_read=lr, color=color, dtype=dtype, shape=shape,
            )
            arena_bytes = max(arena_bytes, align_up(cand + aligned_nbytes, align))

        plan = ArenaPlan(
            allocations=allocs, alignment=align,
            naive_scratch_bytes=naive_bytes, arena_bytes=arena_bytes,
        )
        plan.verify_disjoint()
        self._arena_plan_cache[plan_key] = plan
        return plan

    def _symbolic_color_groups(self) -> tuple[dict[str, int], dict[int, list[str]]]:
        intervals = self.liveness_intervals()
        colors: dict[str, int] = {}
        groups: dict[int, list[str]] = {}
        for name, (fw, lr) in sorted(
            intervals.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0])
        ):
            used = {
                colors[other]
                for other, (ofw, olr) in intervals.items()
                if other in colors and ofw <= lr and fw <= olr
            }
            c = 0
            while c in used:
                c += 1
            colors[name] = c
            groups.setdefault(c, []).append(name)
        return colors, groups

    def call_sizes(
        self, arguments: Mapping[str, Any], hints: Mapping[str, int] | None = None
    ) -> dict[str, int]:
        """The sizes of a call with ``arguments``.

        The lengths of the arrays decide, and arrays that disagree are refused.
        ``hints`` (and ``size_hints``) fill in only what no array has.
        """
        from loopty.ir.contract import agreed_sizes, given_sizes

        lengths = []
        for name, declared in self._buffer_shapes.items():
            if name in self._scratch_specs or arguments.get(name) is None:
                continue
            shape = _shape_of(arguments[name])
            if len(shape) != len(declared):
                raise ValueError(
                    f"{self.name}: {name} has {len(shape)} axes, and "
                    f"{len(declared)} are declared"
                )
            lengths += [
                (name, axis, parse_dim(one) if isinstance(one, str) else one, length)
                for axis, (one, length) in enumerate(zip(declared, shape, strict=True))
            ]
        return agreed_sizes(
            self.name, lengths, given_sizes(arguments),
            {**self.size_hints, **(hints or {})},
        )

    def _stop_where_outgrown(
        self, planned: Mapping[str, tuple[BufferSpec, int]]
    ) -> list[str]:
        """C lines that stop where a buffer needs more than its fixed place has.

        The offsets in the source are those of the planned sizes, and the entrypoint
        gets the sizes from its caller. The products are taken in 64 bits, which
        ``size_t`` does not have in WebAssembly.
        """
        return [
            f"  if ({self._scratch_nbytes_c(spec).replace('size_t', 'uint64_t')} > "
            f"{nbytes}ULL) __builtin_trap(); /* {name} has {nbytes} bytes */"
            for name, (spec, nbytes) in planned.items()
            if any(_is_concrete_dim(ax) is None for ax in spec.shape)
        ]

    def _outgrown(self, plan: ArenaPlan, sizes: Mapping[str, int]) -> bool:
        """Whether a buffer needs more memory at ``sizes`` than ``plan`` gives it."""
        return any(
            self._scratch_nbytes(spec, sizes)[0] > plan.allocations[name].nbytes
            for name, spec in self._scratch_specs.items()
        )

    def arena_plan(
        self, *, sizes: Mapping[str, int] | None = None, alignment: int | None = None
    ) -> ArenaPlan:
        return self.plan_arena(sizes=sizes, alignment=alignment)

    def prune_dead_slices(
        self,
        output_demand: Mapping[str, Mapping[str | int, tuple[int, int] | int]],
        *,
        size_hints: Mapping[str, int] | None = None,
    ) -> tuple[Pipeline, SliceReport]:
        """ISL backward demand slicing across pipeline stages and ``LoopStage``s."""
        from loopty.pipeline.slicing import _prune_dead_slices

        return _prune_dead_slices(self, output_demand, size_hints=size_hints)

    def fuse_stages(
        self,
        stage_a: str | int | Sequence[str | int],
        stage_b: str | int | None = None,
        *,
        contract_intermediates: bool = True,
        keep_intermediates: bool = False,
        name: str | None = None,
    ) -> Pipeline:
        """Fuse two (or a chain of) adjacent stages connected by an internal buffer."""
        from loopty.schedule import Schedule
        from loopty.schedule.fusion import FusionError, fuse_kernels

        if stage_b is None:
            if isinstance(stage_a, str | bytes) or not isinstance(stage_a, Sequence):
                raise TypeError(
                    "fuse_stages requires either (stage_a, stage_b) or a "
                    "sequence of >= 2 adjacent stage names/indices"
                )
            seq = list(stage_a)
            if len(seq) < 2:
                raise ValueError(
                    "fuse_stages sequence requires at least 2 adjacent stages"
                )
            cur = self
            cur_first: str | int = seq[0]
            for idx_step, nxt in enumerate(seq[1:]):
                step_name = name if idx_step == len(seq) - 2 else None
                cur = cur.fuse_stages(
                    cur_first, nxt,
                    contract_intermediates=contract_intermediates,
                    keep_intermediates=keep_intermediates,
                    name=step_name,
                )
                cur_first = (
                    step_name
                    if step_name is not None
                    else cur._last_fused_stage_name  # type: ignore[attr-defined]
                )
            return cur

        def _stage_label(st: Stage) -> str:
            return st.name or _stage_term(st).name

        flat_by_id = {id(f.stage): f for f in self._flat_stages}

        def _matches(st: Stage, sel: str | int, local_idx: int) -> bool:
            if isinstance(sel, int) and not isinstance(sel, bool):
                flat = flat_by_id.get(id(st))
                return (flat is not None and flat.index == sel) or local_idx == sel
            return _stage_label(st) == sel or _stage_term(st).name == sel

        found_pair: tuple[Stage, Stage] | None = None

        def _find_in(nodes: Sequence[Stage | LoopStage]) -> None:
            nonlocal found_pair
            for i, node in enumerate(nodes):
                if found_pair is not None:
                    return
                if isinstance(node, LoopStage):
                    _find_in(node.stages)
                elif (
                    i + 1 < len(nodes)
                    and isinstance(nodes[i + 1], Stage)
                    and _matches(node, stage_a, i)
                    and _matches(nodes[i + 1], stage_b, i + 1)
                ):
                    found_pair = (node, nodes[i + 1])  # type: ignore[assignment]
                    return

        _find_in(self.stages)
        if found_pair is None:
            raise ValueError(
                f"could not find adjacent Stage pair ({stage_a!r}, {stage_b!r}) "
                f"in pipeline {self.name!r}"
            )
        sa, sb = found_pair
        fa, fb = flat_by_id[id(sa)], flat_by_id[id(sb)]
        la, lb = _stage_label(sa), _stage_label(sb)

        excl = (
            set(self._input_specs)
            if keep_intermediates
            else (set(self._input_specs) | set(self._output_specs))
        )
        candidates = sorted((fa.written_buffers & fb.read_buffers) - excl)
        if not candidates:
            raise FusionError(
                f"stages {la!r} and {lb!r} share no pipeline-internal intermediate "
                "buffer to fuse",
                producer=la, consumer=lb,
            )
        if len(candidates) > 1:
            raise FusionError(
                f"stages {la!r} and {lb!r} share multiple internal buffers "
                f"{candidates}; fuse one at a time",
                producer=la, consumer=lb,
            )
        mid = candidates[0]

        other_users = [
            _stage_label(f.stage)
            for f in self._flat_stages
            if f.index not in (fa.index, fb.index)
            and (mid in f.read_buffers or mid in f.written_buffers)
        ]
        keep_mid = bool(
            keep_intermediates and (other_users or mid in self._output_specs)
        )
        if other_users and not keep_intermediates:
            raise FusionError(
                f"cannot fuse stages over internal buffer {mid!r}: also used by "
                f"stage(s) {other_users}",
                producer=la, consumer=lb, buffer=mid,
            )

        p_mid = [
            pn for pn, _ in fa.term.params
            if _binding_target(fa.resolved_args[pn])[0] == mid
        ]
        c_mid = [
            pn for pn, _ in fb.term.params
            if _binding_target(fb.resolved_args[pn])[0] == mid
        ]
        if len(p_mid) != 1 or len(c_mid) != 1:
            raise FusionError(
                f"expected unique producer/consumer parameter binding for {mid!r}",
                producer=la, consumer=lb, buffer=mid,
            )
        p_buf_param, c_buf_param = p_mid[0], c_mid[0]
        for lbl, bval in (
            (la, fa.resolved_args[p_buf_param]),
            (lb, fb.resolved_args[c_buf_param]),
        ):
            if isinstance(bval, SliceRef | IndexView | SubView | ReshapeView):
                raise FusionError(
                    f"cannot fuse over viewed intermediate buffer {mid!r} in "
                    f"stage {lbl!r} ({bval!r})",
                    producer=la, consumer=lb, buffer=mid,
                )

        p_pmap: dict[str, str] = {}
        c_pmap: dict[str, str] = {}
        fused_args: dict[str, Any] = {}
        binding_to_param: dict[str, str] = {}
        used_pnames: set[str] = {mid}

        def _alloc_param(orig_name: str, binding: Any, suffix: str) -> str:
            is_id = isinstance(binding, str) and binding.strip().isidentifier()
            if is_id:
                bkey = binding.strip()
                if bkey in binding_to_param:
                    return binding_to_param[bkey]
                cand = bkey if bkey not in used_pnames else f"{orig_name}_{suffix}"
            else:
                cand = (
                    orig_name
                    if orig_name not in used_pnames
                    else f"{orig_name}_{suffix}"
                )
            base, k_i = cand, 0
            while cand in used_pnames:
                k_i += 1
                cand = f"{base}_{k_i}"
            used_pnames.add(cand)
            if is_id:
                binding_to_param[binding.strip()] = cand
            fused_args[cand] = binding
            return cand

        for pn, _ in fa.term.params:
            if pn != p_buf_param:
                p_pmap[pn] = _alloc_param(pn, fa.resolved_args[pn], "p")
        for pn, _ in fb.term.params:
            if pn != c_buf_param:
                c_pmap[pn] = _alloc_param(pn, fb.resolved_args[pn], "c")

        fused_stage_name = name or f"{la}_{lb}_fused"
        if keep_mid:
            fused_args[mid] = mid
        fused_res = fuse_kernels(
            sa.schedule, sb.schedule, buffer=mid, name=fused_stage_name,
            producer_buffer=p_buf_param, consumer_buffer=c_buf_param,
            producer_param_map=p_pmap, consumer_param_map=c_pmap,
            contract_intermediate=contract_intermediates and not keep_mid,
            keep_intermediate=keep_mid,
        )
        fused_sched: Any = fused_res.kernel
        if isinstance(sa.schedule, Schedule):
            fused_sched = Schedule(fused_res.kernel, target=sa.schedule.target)
        elif isinstance(sb.schedule, Schedule):
            fused_sched = Schedule(fused_res.kernel, target=sb.schedule.target)
        fused_stage = Stage(fused_sched, args=fused_args, name=fused_stage_name)

        def _replace_in(nodes: Sequence[Stage | LoopStage]) -> list[Stage | LoopStage]:
            out: list[Stage | LoopStage] = []
            i = 0
            while i < len(nodes):
                node = nodes[i]
                if isinstance(node, LoopStage):
                    out.append(
                        LoopStage(
                            node.var, node.count, _replace_in(node.stages),
                            name=node.name,
                        )
                    )
                    i += 1
                elif node is sa and i + 1 < len(nodes) and nodes[i + 1] is sb:
                    out.append(fused_stage)
                    i += 2
                else:
                    out.append(node)
                    i += 1
            return out

        rem_bufs = (
            dict(self._scratch_specs)
            if keep_mid
            else {k: v for k, v in self._scratch_specs.items() if k != mid}
        )
        new_pipe = Pipeline(
            self.name, _replace_in(self.stages),
            inputs=dict(self._input_specs), outputs=dict(self._output_specs),
            buffers=rem_bufs, alignment=self.alignment,
            size_hints=dict(self.size_hints),
        )
        new_pipe._last_fused_stage_name = fused_stage_name  # type: ignore[attr-defined]
        return new_pipe

    def fit_budget(
        self,
        *,
        max_ms: float,
        max_mem_mb: float,
        device: str = "wasm_relaxed_simd",
        shape_hints: Mapping[str, int] | None = None,
        precision_candidates: Sequence[str] = ("Q8_0", "Q4_0"),
        output_demand: Mapping[str, Any] | None = None,
    ) -> Any:
        from loopty.perf.budget import fit_budget

        return fit_budget(
            self, max_ms=max_ms, max_mem_mb=max_mem_mb, device=device,
            shape_hints=shape_hints, precision_candidates=precision_candidates,
            output_demand=output_demand,
        )

    def precision(
        self,
        spec: Any = "fp32",
        *,
        accum: Any = None,
        bounds: Any = None,
        tol: float | None = None,
        reduction_len: int | None = None,
        cond_est: float = 1.0,
        sizes: Mapping[str, int] | None = None,
        per_block_scale: bool = False,
        strict: bool = True,
        error_model: str = "worst_case",
        allow_non_ieee: bool = False,
    ) -> Pipeline:
        """Transform every stage of this pipeline with checked precision refinement.

        Accepts uniform precision (``"fp64"``, ``"fp32"``, ``"fp16"``, ``"bf16"``),
        tolerance-driven auto-selection (``"auto"`` with ``tol=...``), or a
        per-stage mapping (e.g. ``{"mha": "fp32", "*": "fp16"}``). Propagates
        value-range intervals across stages and refuses unsafe lowerings with
        :class:`~loopty.verify.precision.PrecisionBudgetError` when ``strict=True``.
        """
        from loopty.verify.precision import transform_pipeline_precision

        return transform_pipeline_precision(
            self,
            spec,
            accum=accum,
            bounds=bounds,
            tol=tol,
            reduction_len=reduction_len,
            cond_est=cond_est,
            sizes=sizes,
            per_block_scale=per_block_scale,
            strict=strict,
            error_model=error_model,  # type: ignore[arg-type]
            allow_non_ieee=allow_non_ieee,
        )

    def precision_report(self) -> Any:
        """Return the :class:`~loopty.verify.precision.PrecisionReport` for this
        pipeline."""
        from loopty.verify.precision import pipeline_precision_report

        return pipeline_precision_report(self)

    def audit_conditioning(
        self,
        *,
        threshold: float = 1e8,
        magnitudes: Mapping[str, tuple[float, float]] | None = None,
        sizes: Mapping[str, int] | None = None,
    ) -> PipelineConditioning:
        """Look for tables of two stages whose scales fight each other.

        An edge is a cliff where the producer's table and the consumer's are more
        than ``threshold`` times apart. ``print`` of the result names both and the
        index. The tables of each stage are checked too, as
        :func:`~loopty.verify.check_conditioning` does.

        ``magnitudes={"x": (1e-6, 1.0)}`` says how small and how large the nonzero
        entries of an input are. Then the result also lists every product and sum
        that may overflow or be subnormal.
        """
        from loopty.pipeline.conditioning import audit

        return audit(self, threshold=threshold, magnitudes=magnitudes, sizes=sizes)

    def equilibrate_edges(
        self,
        *,
        threshold: float = 1e8,
        buffers: Sequence[str] | None = None,
        magnitudes: Mapping[str, tuple[float, float]] | None = None,
        sizes: Mapping[str, int] | None = None,
        radix2: bool = True,
    ) -> Pipeline:
        """Remove the scale cliffs that :meth:`audit_conditioning` finds.

        For each index the producer's table is multiplied by a power of two and
        the consumer's is divided by it, so the buffer between them holds numbers
        of an ordinary size. No operation is added. A power of two changes no
        digit, so the results are the same bits, as long as no product or sum
        overflows or is subnormal, before or after. Pass ``magnitudes`` to have
        that checked. Without them it is an assumption, which the report names.

        A cliff that cannot be moved is refused with the reason: a stage that is
        not linear in the buffer, a value that no table multiplies, a buffer that
        the caller sees. ``buffers=[...]`` picks the ones to scale.
        """
        from loopty.pipeline.conditioning import equilibrate

        return equilibrate(
            self, threshold=threshold, buffers=buffers, magnitudes=magnitudes,
            sizes=sizes, radix2=radix2,
        )

    def conditioning_report(self) -> PipelineConditioning:
        """What :meth:`equilibrate_edges` did, or an audit where it was not used."""
        return self._conditioning or self.audit_conditioning()

    def propagate_layouts(self, *, stages: Sequence[str] | None = None) -> Pipeline:
        """Leave out the stages that only copy a buffer into another layout.

        The stage that makes the buffer then writes the new layout at once. isl
        checks that the copy is one cell for one cell, and that each access of the
        new kernel is at the cell that the copy would have brought it to. A copy
        may fill a partial tile with zeros: the new buffer then starts as zeros.

        A copy that somebody needs is refused, with the stage that still reads the
        old layout. ``stages=[...]`` picks the copies to leave out. Without it these
        are all copies of what another stage made.
        """
        from loopty.pipeline.layouts import propagate

        return propagate(self, stages=stages)

    def _symbolic_arena_bytes(
        self, sizes: Mapping[str, int], alignment: int | None = None
    ) -> int:
        align = self.alignment if alignment is None else int(alignment)
        _colors, groups = self._symbolic_color_groups()
        total = 0
        for slot_names in groups.values():
            slot_max = 0
            for sname in slot_names:
                nbytes, _ = self._scratch_nbytes(self._scratch_specs[sname], sizes)
                slot_max = max(slot_max, align_up(max(nbytes, 1), align))
            total += slot_max
        return total

    def wasm_arena_layout(
        self,
        *,
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 16,
        weights: Sequence[str] | None = None,
    ) -> Any:
        """Plan a static 16-byte-aligned Wasm linear-memory workspace layout."""
        from loopty.pipeline.wasm_driver import plan_wasm_arena

        return plan_wasm_arena(
            self,
            shape_hints=shape_hints,
            alignment=alignment,
            weights=weights,
        )

    def compile_wasm(
        self,
        *,
        entry_name: str = "run_pipeline",
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 16,
        weights: Sequence[str] | None = None,
        weight_table_arg: bool = True,
        deduplicate_layers: bool = True,
        dim_hooks: Sequence[Any] = (),
        simd128: bool = True,
        relaxed_simd: bool = True,
        relaxed_dot_mode: str = "auto",
        opt_level: int = 3,
        fast_math: bool | None = None,
        stack_size: int = 65536,
    ) -> Any:
        """Compile this pipeline into a freestanding WebAssembly module."""
        from loopty.pipeline.wasm_driver import compile_pipeline_wasm

        return compile_pipeline_wasm(
            self,
            entry_name=entry_name,
            shape_hints=shape_hints,
            alignment=alignment,
            weights=weights,
            weight_table_arg=weight_table_arg,
            deduplicate_layers=deduplicate_layers,
            dim_hooks=dim_hooks,
            simd128=simd128,
            relaxed_simd=relaxed_simd,
            relaxed_dot_mode=relaxed_dot_mode,
            opt_level=opt_level,
            fast_math=fast_math,
            stack_size=stack_size,
        )

    def compile_c(
        self,
        *,
        shape_hints: Mapping[str, int] | None = None,
        sizes: Mapping[str, int] | None = None,
        alignment: int | None = None,
        opt_level: int = 3,
        fast_math: bool = False,
        math_policy: Any = None,
        native: bool | None = None,
    ) -> Any:
        """Compile this pipeline to native host C with a persistent static arena."""
        from loopty.pipeline.native_drivers import compile_pipeline_c

        return compile_pipeline_c(
            self,
            shape_hints=shape_hints,
            sizes=sizes,
            alignment=alignment,
            opt_level=opt_level,
            fast_math=fast_math,
            math_policy=math_policy,
            native=native,
        )

    def compile_opencl(
        self,
        queue: Any,
        *,
        shape_hints: Mapping[str, int] | None = None,
        sizes: Mapping[str, int] | None = None,
        alignment: int | None = None,
        checking_once: bool | Sequence[str] = True,
        deduplicate_stages: bool = True,
    ) -> Any:
        """Compile this pipeline to PyOpenCL with a single device arena."""
        from loopty.pipeline.native_drivers import compile_pipeline_opencl

        return compile_pipeline_opencl(
            self,
            queue,
            shape_hints=shape_hints,
            sizes=sizes,
            alignment=alignment,
            checking_once=checking_once,
            deduplicate_stages=deduplicate_stages,
        )

    def emit_cuda_driver(
        self,
        *,
        entry_name: str | None = None,
        arch: str | None = None,
        sizes: Mapping[str, int] | None = None,
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 256,
    ) -> Any:
        """Emit a self-contained CUDA ``.cu`` driver with a liveness-colored arena."""
        from loopty.pipeline.native_drivers import emit_cuda_driver

        return emit_cuda_driver(
            self,
            entry_name=entry_name,
            arch=arch,
            sizes=sizes,
            shape_hints=shape_hints,
            alignment=alignment,
        )

    def compile_cuda(
        self,
        *,
        entry_name: str | None = None,
        arch: str | None = None,
        sizes: Mapping[str, int] | None = None,
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 256,
    ) -> Any:
        """Compile/emit this pipeline for CUDA with a liveness-colored device arena."""
        from loopty.pipeline.native_drivers import compile_pipeline_cuda

        return compile_pipeline_cuda(
            self,
            entry_name=entry_name,
            arch=arch,
            sizes=sizes,
            shape_hints=shape_hints,
            alignment=alignment,
        )

    def overlap_mpi_halo(
        self,
        axis: int = 0,
        *,
        halo: int | tuple[int, int] = (0, 0),
        periodic: bool = False,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        reduce_op: str | None = None,
        compile_kwargs: Mapping[str, Any] | None = None,
        use_isl: bool = True,
    ) -> Any:
        """Wrap this compiled C pipeline in a 3-stage overlapped MPI halo runtime."""
        from loopty.pipeline.mpi import DistributedMPISchedule

        compiled_pipe = self.compile_c(**dict(compile_kwargs or {}))
        return DistributedMPISchedule(
            compiled_pipe,
            axis=axis,
            halo=halo,
            periodic=periodic,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            reduce_op=reduce_op,
            backend="native_c",
            use_isl=use_isl,
        )


def _rewrite_stage_to_static_inline(
    c_body: str, orig_name: str, inline_name: str
) -> str:
    pat = re.compile(
        rf"(?m)^(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+{re.escape(orig_name)}\s*\("
    )
    replaced, count = pat.subn(f"static inline void {inline_name}(", c_body, count=1)
    if count == 0:
        raise RuntimeError(
            f"failed to locate C function definition for stage kernel {orig_name!r}"
        )
    return replaced


def _format_c_literal(value: Any, dtype: Any) -> str:
    import numpy as np

    dt = _resolve_numpy_dtype(dtype)
    if dt == np.dtype(np.float32):
        return f"((float)({float(value)!r}))"
    if dt == np.dtype(np.float64):
        return f"((double)({float(value)!r}))"
    if dt == np.dtype(np.bool_):
        return "true" if bool(value) else "false"
    return f"(({_numpy_dtype_to_c(dt)})({int(value)}))"


def _emit_pipeline_c_bundle(
    pipeline: Pipeline,
    *,
    target: str = "c",
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    simd128: bool = True,
    relaxed_simd: bool = False,
    planned: bool = True,
) -> tuple[str, list[tuple[str, str, bool, Any]], ArenaPlan | None]:
    """Internal pipeline C emitter returning ``(c_source, sig_params, static_plan)``.

    ``planned=False`` computes the place of every buffer from the sizes of the call.
    """
    import loopy as lp
    import numpy as np

    from loopty.backends.wasm import (
        _build_math_preamble,
        _cached_loopy_device_code,
        _lower_simd128_dot_idioms,
        _resolve_stage_for_target,
        _split_helpers_and_body,
        _strip_headers_and_pragmas,
    )
    from loopty.backends.widths import argument_dtype
    from loopty.verify.isl_reading import declining

    if target not in ("c", "wasm"):
        raise ValueError(f"target must be 'c' or 'wasm', got {target!r}")
    if target == "wasm" and relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")

    align = pipeline.alignment if alignment is None else int(alignment)
    merged_sizes = {**pipeline.size_hints, **(sizes or {})}
    try:
        static_plan: ArenaPlan | None = pipeline.plan_arena(
            sizes=merged_sizes, alignment=align
        ) if planned else None
    except ValueError:
        static_plan = None

    seen_helpers: dict[str, str] = {}
    stage_fn_by_key: dict[str, tuple[str, Any, Any]] = {}
    stage_fn_defs: list[str] = []
    stage_call_meta: dict[int, tuple[str, Any, Any]] = {}
    needs_math_h = False
    use_simd = simd128 if target == "wasm" else False

    with declining():
        for flat in pipeline._flat_stages:
            _term, lp_kernel, lowering = _resolve_stage_for_target(
                flat.stage.schedule, target
            )
            fn_name = lp_kernel.default_entrypoint.name
            ckey = (id(lp_kernel), target, use_simd)
            cached_c = _STAGE_C_CACHE.get(ckey)
            if cached_c is not None and cached_c[0] is lp_kernel:
                _, st_math, helpers, main_fn, dedup_key = cached_c
            else:
                raw_c = _cached_loopy_device_code(lp_kernel, lowering)
                st_math = "#include <math.h>" in raw_c
                cleaned = _strip_headers_and_pragmas(
                    raw_c, simd128=use_simd, preserve_openmp=(target == "c")
                )
                helpers_list, main_fn = _split_helpers_and_body(cleaned, fn_name)
                helpers = tuple(helpers_list)
                arg_sig = tuple(
                    (a.name, isinstance(a, lp.ArrayArg), str(a.dtype.numpy_dtype))
                    for a in lp_kernel.default_entrypoint.args
                )
                dedup_key = hashlib.sha256(
                    f"{main_fn}\n{arg_sig!r}".encode()
                ).hexdigest()
                if len(_STAGE_C_CACHE) >= 256:
                    _STAGE_C_CACHE.clear()
                _STAGE_C_CACHE[ckey] = (lp_kernel, st_math, helpers, main_fn, dedup_key)

            if st_math:
                needs_math_h = True
            for sig_key, block in helpers:
                seen_helpers.setdefault(sig_key, block)

            if dedup_key not in stage_fn_by_key:
                safe_base = _NON_IDENT_RE.sub("_", fn_name)
                inline_name = f"__loopty_stage_{len(stage_fn_by_key)}_{safe_base}"
                stage_fn_by_key[dedup_key] = (inline_name, lp_kernel, lowering)
                stage_fn_defs.append(
                    _rewrite_stage_to_static_inline(main_fn, fn_name, inline_name)
                )
            stage_call_meta[flat.index] = stage_fn_by_key[dedup_key]

    sig_params: list[tuple[str, str, bool, Any]] = []
    c_params: list[str] = []
    seen_param_names: set[str] = set()

    for name in pipeline.inputs:
        if name in seen_param_names:
            continue
        seen_param_names.add(name)
        dt = pipeline._buffer_dtypes.get(name, np.dtype(np.float64))
        ctype = _numpy_dtype_to_c(dt)
        if pipeline._buffer_is_scalar.get(name, False):
            c_params.append(f"{ctype} const {name}")
            sig_params.append((name, "input", False, dt))
        elif name in pipeline._output_specs:
            c_params.append(f"{ctype} *__restrict__ {name}")
            sig_params.append((name, "output", True, dt))
        else:
            c_params.append(f"{ctype} const *__restrict__ {name}")
            sig_params.append((name, "input", True, dt))

    for name in pipeline.outputs:
        if name in seen_param_names:
            continue
        seen_param_names.add(name)
        dt = pipeline._buffer_dtypes.get(name, np.dtype(np.float64))
        c_params.append(f"{_numpy_dtype_to_c(dt)} *__restrict__ {name}")
        sig_params.append((name, "output", True, dt))

    c_params.append("uint8_t *__restrict__ arena")
    sig_params.append(("arena", "arena", True, np.dtype(np.uint8)))

    # as the stages declare them; WebAssembly addresses 32 bits
    wide_sizes = target == "c"
    for sname in pipeline.size_params:
        if sname not in seen_param_names:
            seen_param_names.add(sname)
            size_type = np.dtype(np.int64 if wide_sizes else np.int32)
            c_params.append(f"{size_type.name}_t const {sname}")
            sig_params.append((sname, "size", False, size_type))

    for lname in pipeline.loop_count_params:
        if lname not in seen_param_names:
            seen_param_names.add(lname)
            c_params.append(f"int64_t const {lname}")
            sig_params.append((lname, "loop_count", False, np.dtype(np.int64)))

    body_lines: list[str] = []
    if not pipeline._scratch_specs:
        body_lines.append("  (void)arena;")
    elif static_plan is not None:
        body_lines.append(
            f"  /* Liveness-colored scratch arena: {static_plan.arena_bytes} B "
            f"(naive {static_plan.naive_scratch_bytes} B, "
            f"alignment {static_plan.alignment} B) */"
        )
        body_lines += pipeline._stop_where_outgrown({
            name: (spec, static_plan.allocations[name].nbytes)
            for name, spec in pipeline._scratch_specs.items()
        })
        for name, spec in pipeline._scratch_specs.items():
            alloc = static_plan.allocations[name]
            ctype = _numpy_dtype_to_c(spec.dtype or np.float64)
            body_lines.append(
                f"  {ctype} *__restrict__ {name} = "
                f"({ctype} *)(arena + {alloc.offset}ULL);"
            )
            if spec.zero_init:
                body_lines.append(
                    f"  for (size_t _zi_{name} = 0; _zi_{name} < {alloc.nbytes}ULL; "
                    f"++_zi_{name}) {{ (arena + {alloc.offset}ULL)[_zi_{name}] = 0; }}"
                )
    else:
        colors, groups = pipeline._symbolic_color_groups()
        body_lines.append(
            f"  /* Symbolic liveness-colored scratch arena (alignment {align} B) */"
        )
        for color in sorted(groups):
            body_lines.append(f"  size_t _slot_{color}_bytes = 0ULL;")
            for sname in groups[color]:
                sz_expr = pipeline._scratch_nbytes_c(pipeline._scratch_specs[sname])
                body_lines.append(f"  size_t _sz_{sname} = {sz_expr};")
                body_lines.append(
                    f"  if (_sz_{sname} > _slot_{color}_bytes) "
                    f"_slot_{color}_bytes = _sz_{sname};"
                )
            body_lines.append(
                f"  _slot_{color}_bytes = "
                f"((_slot_{color}_bytes + {align - 1}ULL) & ~((size_t){align - 1}ULL));"
            )
        body_lines.append("  size_t _arena_cursor = 0ULL;")
        for color in sorted(groups):
            body_lines.append(f"  size_t _slot_{color}_off = _arena_cursor;")
            body_lines.append(f"  _arena_cursor += _slot_{color}_bytes;")
        for name, spec in pipeline._scratch_specs.items():
            c = colors[name]
            ctype = _numpy_dtype_to_c(spec.dtype or np.float64)
            body_lines.append(
                f"  {ctype} *__restrict__ {name} = "
                f"({ctype} *)(arena + _slot_{c}_off);"
            )
            if spec.zero_init:
                body_lines.append(
                    f"  for (size_t _zi_{name} = 0; _zi_{name} < _sz_{name}; "
                    f"++_zi_{name}) {{ (arena + _slot_{c}_off)[_zi_{name}] = 0; }}"
                )

    flat_cursor = [0]

    def emit_nodes(nodes: Sequence[Stage | LoopStage], indent: str) -> None:
        for node in nodes:
            if isinstance(node, LoopStage):
                body_lines.append(
                    f"{indent}for (int64_t {node.var} = 0; "
                    f"{node.var} < {node.count}; ++{node.var}) {{"
                )
                emit_nodes(node.stages, indent + "  ")
                body_lines.append(f"{indent}}}")
                continue
            flat = pipeline._flat_stages[flat_cursor[0]]
            flat_cursor[0] += 1
            inline_name, lp_kernel, lowering = stage_call_meta[flat.index]
            stage_smap = pipeline._stage_size_maps[flat.index]
            call_args: list[str] = []
            temp_set = set(lowering.temporaries)
            param_names = {p for p, _ in flat.term.params}
            for lp_arg in lp_kernel.default_entrypoint.args:
                aname = lp_arg.name
                is_ptr = isinstance(lp_arg, lp.ArrayArg)
                if aname in param_names:
                    target, off, lit = _resolve_binding_c_offset(
                        flat.resolved_args[aname], pipeline._buffer_shapes, stage_smap
                    )
                    if is_ptr and target is not None:
                        _check_pointer(pipeline, target, lp_arg, flat.stage)
                    if target is None and lit is not None:
                        call_args.append(
                            _format_c_literal(lit, lp_arg.dtype.numpy_dtype)
                        )
                    elif off is not None:
                        call_args.append(f"({target} + ({off}))")
                    elif is_ptr:
                        assert target is not None
                        call_args.append(target)
                    else:
                        ctype = _numpy_dtype_to_c(lp_arg.dtype.numpy_dtype)
                        call_args.append(f"({ctype})({target})")
                elif aname in temp_set and is_ptr:
                    ctype = _numpy_dtype_to_c(lp_arg.dtype.numpy_dtype)
                    dim_c_exprs = [
                        _shape_expr_to_c(d, stage_smap) for d in (lp_arg.shape or (1,))
                    ]
                    concrete_dims: list[int] = []
                    for expr_d in dim_c_exprs:
                        try:
                            concrete_dims.append(eval_dim_expr(expr_d, {}))
                        except ValueError:
                            concrete_dims = []
                            break
                    tmp_local = f"_tmp_s{flat.index}_{aname}"
                    if concrete_dims:
                        numel = 1
                        for d_val in concrete_dims:
                            numel *= max(d_val, 1)
                        body_lines.append(f"{indent}{ctype} {tmp_local}[{numel}];")
                    else:
                        numel_expr = " * ".join(f"(size_t)({e})" for e in dim_c_exprs)
                        body_lines.append(
                            f"{indent}size_t const {tmp_local}_n = {numel_expr};"
                        )
                        body_lines.append(
                            f"{indent}{ctype} {tmp_local}"
                            f"[{tmp_local}_n > 0 ? {tmp_local}_n : 1];"
                        )
                    call_args.append(tmp_local)
                else:
                    mapped = stage_smap.get(aname, aname)
                    ctype = _numpy_dtype_to_c(
                        argument_dtype(lp_arg, lp_kernel.default_entrypoint)
                    )
                    call_args.append(f"({ctype})({_shape_expr_to_c(mapped, {})})")
            body_lines.append(f"{indent}{inline_name}({', '.join(call_args)});")

    emit_nodes(pipeline.stages, "  ")
    export_attr = (
        f'__attribute__((export_name("{pipeline.name}")))\n'
        if target == "wasm"
        else ""
    )
    entrypoint_fn = (
        f"{export_attr}void {pipeline.name}({', '.join(c_params)})\n"
        f"{{\n" + "\n".join(body_lines) + "\n}"
    )
    combined_body = "\n\n".join(
        [*seen_helpers.values(), *stage_fn_defs, entrypoint_fn]
    )
    if target == "wasm":
        combined_body = _lower_simd128_dot_idioms(combined_body, simd128=simd128)
        preamble = _build_math_preamble(combined_body, relaxed_simd=relaxed_simd)
        full_c = f"{preamble}\n\n{combined_body}\n"
    else:
        headers = ["#include <stdint.h>", "#include <stddef.h>", "#include <stdbool.h>"]
        if needs_math_h or _MATH_CALL_RE.search(combined_body):
            headers.append("#include <math.h>")
        full_c = "\n".join(headers) + "\n\n" + combined_body + "\n"
    return full_c, sig_params, static_plan


def emit_pipeline_c(
    pipeline: Pipeline,
    *,
    target: str = "c",
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    simd128: bool = True,
    relaxed_simd: bool = False,
) -> str:
    """Emit one self-contained C99 or freestanding Wasm file for ``pipeline``."""
    c_source, _sig, _plan = _emit_pipeline_c_bundle(
        pipeline, target=target, sizes=sizes, alignment=alignment,
        simd128=simd128, relaxed_simd=relaxed_simd,
    )
    return c_source


@dataclass
class CompiledPipeline:
    """A compiled single-entrypoint :class:`Pipeline` executable on C or Wasm."""

    pipeline: Pipeline
    target: str
    c_source: str
    sig_params: tuple[tuple[str, str, bool, Any], ...]
    static_arena_plan: ArenaPlan | None = None
    _ctypes_fn: Any = field(default=None, repr=False)
    _lib_path: Path | None = field(default=None, repr=False)
    _wasm_module: Any = field(default=None, repr=False)
    _invocation_count: int = field(default=0, repr=False)
    compile_flags: tuple[str, ...] = ()
    _unplanned: Any = field(default=None, repr=False)
    _for_any_size: CompiledPipeline | None = field(default=None, repr=False)

    @property
    def entrypoint_name(self) -> str:
        return self.pipeline.name

    @property
    def stage_count(self) -> int:
        return self.pipeline.stage_count

    @property
    def invocation_count(self) -> int:
        return self._invocation_count

    @property
    def wasm_module(self) -> Any:
        return self._wasm_module

    def for_sizes(self, sizes: Mapping[str, int]) -> CompiledPipeline:
        """This pipeline, or one built without the planned sizes where they differ.

        A plan fixes the place of every buffer in the code. Where ``sizes`` need more
        memory than that, the pipeline is built once more, for any size.
        """
        _validate_views(self.pipeline, sizes)
        plan = self.static_arena_plan
        if plan is None or not self.pipeline._outgrown(plan, sizes):
            return self
        if self._for_any_size is None:
            self._for_any_size = self._unplanned()
        return self._for_any_size

    def run(
        self, *, arena: Any = None, runtime: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Execute the entire pipeline in ONE entrypoint call and return outputs."""
        import ctypes

        import numpy as np

        from loopty.ir.contract import argument_array, stored_number

        sizes = self.pipeline.call_sizes(kwargs)
        fitting = self.for_sizes(sizes)
        if fitting is not self:
            self._invocation_count += 1
            return fitting.run(arena=arena, runtime=runtime, **kwargs)
        plan = (
            self.static_arena_plan
            if self.static_arena_plan is not None
            else self.pipeline.plan_arena(sizes=sizes)
        )
        required_bytes = plan.arena_bytes
        if self.static_arena_plan is None and self.pipeline._scratch_specs:
            required_bytes = max(
                required_bytes, self.pipeline._symbolic_arena_bytes(sizes)
            )
        if arena is None:
            arena_buf = np.zeros(
                max(required_bytes, self.pipeline.alignment), dtype=np.uint8
            )
        else:
            arena_buf = np.ascontiguousarray(arena, dtype=np.uint8)
            if arena_buf.nbytes < required_bytes:
                raise ValueError(
                    f"supplied arena has {arena_buf.nbytes} bytes, "
                    f"but pipeline requires at least {required_bytes} bytes"
                )

        if self.target == "wasm":
            assert self._wasm_module is not None
            wasm_args = dict(kwargs)
            wasm_args["arena"] = arena_buf
            for sname in (*self.pipeline.size_params, *self.pipeline.loop_count_params):
                if sname not in wasm_args and sname in sizes:
                    wasm_args[sname] = sizes[sname]
            self._invocation_count += 1
            return self._wasm_module.run(
                self.pipeline.name, runtime=runtime, **wasm_args
            )

        c_args: list[Any] = []
        out_arrays: dict[str, np.ndarray] = {}
        orig_outputs: dict[str, Any] = {}
        for pname, role, is_ptr, dt in self.sig_params:
            if role == "arena":
                c_args.append(arena_buf.ctypes.data_as(ctypes.c_void_p))
            elif role in ("size", "loop_count"):
                if pname not in sizes:
                    raise ValueError(
                        f"missing required size/loop parameter {pname!r} for "
                        f"pipeline {self.pipeline.name!r}"
                    )
                c_args.append(_numpy_dtype_to_ctypes(dt)(int(sizes[pname])))
            elif is_ptr:
                if pname not in kwargs:
                    raise ValueError(
                        f"missing required array argument {pname!r} for "
                        f"pipeline {self.pipeline.name!r}"
                    )
                raw = kwargs[pname]
                orig = raw.numpy() if hasattr(raw, "numpy") else raw
                arr = argument_array(
                    self.pipeline.name, pname, orig, dt,
                    written=role == "output", copied_back=True,
                )
                if role == "output":
                    out_arrays[pname], orig_outputs[pname] = arr, orig
                c_args.append(arr.ctypes.data_as(ctypes.c_void_p))
            else:
                if pname not in kwargs:
                    raise ValueError(
                        f"missing required scalar argument {pname!r} for "
                        f"pipeline {self.pipeline.name!r}"
                    )
                ctype = _numpy_dtype_to_ctypes(dt)
                val = kwargs[pname]
                if dt.kind in "iu":
                    val = stored_number(pname, val, dt)
                c_args.append(
                    ctype(float(val))
                    if dt.kind == "f"
                    else ctype(bool(val) if dt == np.dtype(np.bool_) else int(val))
                )
        self._ctypes_fn(*c_args)
        self._invocation_count += 1
        for pname, arr in out_arrays.items():
            orig = orig_outputs[pname]
            if isinstance(orig, np.ndarray) and orig is not arr:
                orig[...] = arr
        return out_arrays

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return self.run(**kwargs)


def _find_c_compiler() -> str:
    import shutil

    for candidate in (os.environ.get("CC", ""), "cc", "gcc", "clang"):
        if candidate and shutil.which(candidate):
            return candidate
    raise RuntimeError(
        "no C compiler (CC/cc/gcc/clang) found to compile native pipeline"
    )


def _host_c_math_flags(
    *, fast_math: bool = False, math_policy: Any = None
) -> tuple[str, ...]:
    from loopty.backends.fast_math import MathPolicy, c_compiler_flags, math_policy_for

    if math_policy is not None:
        if not isinstance(math_policy, MathPolicy):
            raise TypeError(
                "math_policy must be a MathPolicy or None, "
                f"got {type(math_policy).__name__}"
            )
        policy = math_policy_for(math_policy, target="c")
    else:
        policy = math_policy_for("approx" if fast_math else "exact", target="c")
    return c_compiler_flags(policy)


def _pipeline_host_c_flags(
    pipeline: Pipeline,
    c_source: str,
    *,
    native: bool | None = None,
    fast_math: bool = False,
    math_policy: Any = None,
) -> tuple[str, ...]:
    """Resolve OpenMP, host-ISA, and math flags for host C pipeline compilation."""
    math_flags = _host_c_math_flags(fast_math=fast_math, math_policy=math_policy)
    stage_opts: list[str] = []

    def _walk_stages(stages: Sequence[Any]) -> None:
        for st in stages:
            if hasattr(st, "body") and isinstance(st.body, Sequence):
                _walk_stages(st.body)
            sched = getattr(st, "schedule", None)
            kernel = getattr(sched, "kernel", None)
            entry = getattr(kernel, "default_entrypoint", kernel)
            opts = getattr(getattr(entry, "options", None), "build_options", None) or ()
            for flag in opts:
                s = str(flag)
                if s not in stage_opts:
                    stage_opts.append(s)

    _walk_stages(getattr(pipeline, "stages", ()))
    want_native = ("-march=native" in stage_opts) if native is None else bool(native)

    flags: list[str] = []
    if any(
        tok in c_source
        for tok in ("#pragma omp parallel", "#pragma omp for", "#pragma omp atomic")
    ):
        flags.append("-fopenmp")
    elif "#pragma omp simd" in c_source or "#pragma omp" in c_source:
        flags.append("-fopenmp-simd")
    if want_native:
        flags += ["-march=native", "-fno-trapping-math"]
    if "-fno-trapping-math" in stage_opts and "-fno-trapping-math" not in flags:
        flags.append("-fno-trapping-math")
    for flag in math_flags:
        if flag not in flags:
            flags.append(flag)
    return tuple(flags)


def compile_pipeline(
    pipeline: Pipeline,
    *,
    target: str = "c",
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    opt_level: int = 3,
    simd128: bool = True,
    relaxed_simd: bool = False,
    fast_math: bool = False,
    math_policy: Any = None,
    native: bool | None = None,
) -> CompiledPipeline:
    """Compile a :class:`Pipeline` into a single-entrypoint C or Wasm binary.

    ``sizes`` and ``size_hints`` plan the memory ahead of the first call. They do not
    limit the calls: the arrays decide what is computed.
    """
    options = {
        "target": target, "alignment": alignment, "opt_level": opt_level,
        "simd128": simd128, "relaxed_simd": relaxed_simd, "fast_math": fast_math,
        "math_policy": math_policy, "native": native,
    }
    built = _build_pipeline(pipeline, sizes=sizes, **options)
    if built.static_arena_plan is not None:
        built._unplanned = functools.partial(
            _build_pipeline, pipeline, sizes=None, planned=False, **options
        )
    return built


def _build_pipeline(
    pipeline: Pipeline,
    *,
    target: str,
    sizes: Mapping[str, int] | None,
    alignment: int | None,
    opt_level: int,
    simd128: bool,
    relaxed_simd: bool,
    fast_math: bool,
    math_policy: Any,
    native: bool | None,
    planned: bool = True,
) -> CompiledPipeline:
    """:func:`compile_pipeline`, with the places of the buffers fixed or computed."""
    import ctypes
    import tempfile

    from loopty.backends.fast_math import refuse_fast_math

    fast = _host_c_math_flags(fast_math=fast_math, math_policy=math_policy)
    for flat in pipeline._flat_stages:
        refuse_fast_math(flat.stage.schedule, flat.term.name, fast)

    c_source, sig_params, static_plan = _emit_pipeline_c_bundle(
        pipeline, target=target, sizes=sizes, alignment=alignment,
        simd128=simd128, relaxed_simd=relaxed_simd, planned=planned,
    )

    if target == "wasm":
        from loopty.backends.wasm import (
            WasmKernelSig,
            WasmModule,
            WasmParam,
            _compile_c_to_wasm,
            inspect_wasm_binary,
        )

        if math_policy is not None:
            from loopty.backends.fast_math import MathPolicy

            if not isinstance(math_policy, MathPolicy):
                raise TypeError(
                    "math_policy must be a MathPolicy or None, "
                    f"got {type(math_policy).__name__}"
                )
            wasm_fast_math = math_policy.fast_transcendentals
        else:
            wasm_fast_math = fast_math

        wasm_bytes, tc_kind = _compile_c_to_wasm(
            c_source, simd128=simd128, relaxed_simd=relaxed_simd,
            opt_level=opt_level, fast_math=wasm_fast_math,
        )
        info = inspect_wasm_binary(wasm_bytes)
        wparams = tuple(
            WasmParam(
                name=p, dtype=dt, is_pointer=is_ptr, is_output=(role == "output"),
                is_temporary=False, alignment=pipeline.alignment,
            )
            for p, role, is_ptr, dt in sig_params
        )
        wsig = WasmKernelSig(
            name=pipeline.name, params=wparams,
            outputs=tuple(p for p, r, _, _ in sig_params if r == "output"),
            array_args=tuple(p for p, _, ptr, _ in sig_params if ptr),
            value_args=tuple(
                p for p, r, ptr, _ in sig_params if not ptr and r == "input"
            ),
            temporary_args=(),
            size_params=tuple(
                p for p, r, _, _ in sig_params if r in ("size", "loop_count")
            ),
        )
        wmod = WasmModule(
            wasm_bytes=wasm_bytes, c_source=c_source, exports={pipeline.name: wsig},
            simd128=simd128, simd_opcode_count=info["simd_opcode_count"],
            simd_opcode_breakdown=info["simd_opcode_breakdown"],
            toolchain=tc_kind, opt_level=opt_level,
            fast_math=wasm_fast_math, relaxed_simd=relaxed_simd,
        )
        return CompiledPipeline(
            pipeline=pipeline, target="wasm", c_source=c_source,
            sig_params=tuple(sig_params), static_arena_plan=static_plan,
            _wasm_module=wmod,
        )

    from loopty.backends.toolchain import build_flags

    cc = _find_c_compiler()
    extra_flags = (
        *build_flags(cc),
        *_pipeline_host_c_flags(
            pipeline,
            c_source,
            native=native,
            fast_math=fast_math,
            math_policy=math_policy,
        ),
    )
    from loopty.backends.disk_cache import (
        cache_root,
        get_native_lib,
        native_lib_key,
        put_native_lib,
    )

    cache_key = native_lib_key(
        cc=cc,
        c_source=c_source,
        cflags=("-std=c99", f"-O{int(opt_level)}", "-shared", "-fPIC", *extra_flags),
        libraries=("m",),
        fn_name=pipeline.name,
        kind="pipeline_c_so",
    )
    root = cache_root()
    so_path: Path | None = (
        get_native_lib(cache_key, suffix=".so") if root is not None else None
    )
    lib: Any = None
    if so_path is not None:
        try:
            lib = ctypes.CDLL(str(so_path))
            meta_path = so_path.with_suffix(".meta.json")
            if meta_path.is_file():
                import json as _json

                meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta.get("effective_flags"), list):
                    extra_flags = tuple(meta["effective_flags"])
        except OSError:
            try:
                so_path.unlink(missing_ok=True)
            except OSError:
                pass
            so_path = None
            lib = None

    if lib is None:
        with tempfile.TemporaryDirectory(prefix="loopty_pipeline_") as build_dir:
            bdir = Path(build_dir)
            c_path = bdir / f"{pipeline.name}.c"
            tmp_so = bdir / f"{pipeline.name}.so"
            c_path.write_text(c_source, encoding="utf-8")
            res = subprocess.run(
                [cc, "-std=c99", f"-O{int(opt_level)}", "-shared", "-fPIC",
                 *extra_flags, str(c_path), "-o", str(tmp_so), "-lm"],
                capture_output=True, text=True, check=False,
            )
            if res.returncode != 0 and "-fopenmp-simd" in extra_flags:
                fallback_flags = tuple(
                    "-fopenmp" if f == "-fopenmp-simd" else f for f in extra_flags
                )
                res = subprocess.run(
                    [cc, "-std=c99", f"-O{int(opt_level)}", "-shared", "-fPIC",
                     *fallback_flags, str(c_path), "-o", str(tmp_so), "-lm"],
                    capture_output=True, text=True, check=False,
                )
                if res.returncode == 0:
                    extra_flags = fallback_flags
            if res.returncode != 0:
                raise RuntimeError(
                    f"failed to compile pipeline {pipeline.name!r} with {cc}:\n"
                    f"{res.stderr}\n--- C source ---\n{c_source}"
                )
            stored = (
                put_native_lib(
                    cache_key,
                    tmp_so,
                    suffix=".so",
                    meta={
                        "fn_name": pipeline.name,
                        "cc": cc,
                        "effective_flags": list(extra_flags),
                    },
                )
                if root is not None
                else None
            )
            if stored is not None:
                so_path = stored
                lib = ctypes.CDLL(str(stored))
            else:
                so_path = tmp_so
                lib = ctypes.CDLL(str(tmp_so))
    fn = getattr(lib, pipeline.name)
    fn.restype = None
    fn.argtypes = [
        ctypes.c_void_p if is_ptr else _numpy_dtype_to_ctypes(dt)
        for _p, _r, is_ptr, dt in sig_params
    ]
    return CompiledPipeline(
        pipeline=pipeline, target="c", c_source=c_source,
        sig_params=tuple(sig_params), static_arena_plan=static_plan,
        _ctypes_fn=fn, _lib_path=so_path, compile_flags=extra_flags,
    )


def pipeline_from_program(
    prog: Any,
    *,
    name: str | None = None,
    schedules: Mapping[str, Any] | None = None,
    alignment: int = 64,
    size_hints: Mapping[str, int] | None = None,
) -> Pipeline:
    """Build a :class:`Pipeline` directly from an existing Loopty ``@program``."""
    from loopty.ir.compose import ProgramValue, _Call, _Made, _record_program_body
    from loopty.ir.term import ArrType

    term = prog.term
    recorder, _ = _record_program_body(prog)
    sched_map = dict(schedules or {})
    written_params: set[str] = set()
    param_types = dict(term.params)

    stages: list[Stage] = []
    made_zero: set[str] = set()
    for ev in recorder.events:
        if isinstance(ev, _Made):
            made_zero.add(ev.value.name)
            continue
        if not isinstance(ev, _Call):
            continue
        callee = ev.kernel
        callee_name = getattr(callee, "_base_name", callee.__name__)
        _r, w = _stage_rw_params(callee.term)
        stage_args: dict[str, Any] = {}
        for cparam, val in ev.bound.items():
            if isinstance(val, ProgramValue):
                stage_args[cparam] = val.name
                if cparam in w and val.name in param_types:
                    written_params.add(val.name)
            else:
                stage_args[cparam] = val
        stages.append(
            Stage(sched_map.get(callee_name, callee), args=stage_args, name=callee_name)
        )

    inputs: dict[str, BufferSpec] = {}
    outputs: dict[str, BufferSpec] = {}
    for pname, ptype in term.params:
        if isinstance(ptype, ArrType):
            spec = BufferSpec(
                name=pname, shape=tuple(ptype.axes),
                dtype=_resolve_numpy_dtype(ptype.dtype), is_scalar=False,
            )
            (outputs if pname in written_params else inputs)[pname] = spec
        else:
            inputs[pname] = BufferSpec(
                name=pname, dtype=_resolve_numpy_dtype(ptype), is_scalar=True
            )

    buffers = {
        tname: BufferSpec(
            name=tname, shape=tuple(ttype.axes),
            dtype=_resolve_numpy_dtype(ttype.dtype), zero_init=(tname in made_zero),
        )
        for tname, ttype in term.temporaries
    }
    return Pipeline(
        name or prog.__name__, stages, inputs=inputs, outputs=outputs,
        buffers=buffers, alignment=alignment, size_hints=size_hints,
    )
