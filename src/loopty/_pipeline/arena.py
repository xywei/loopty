"""Whole-pipeline single-entrypoint lowering and liveness-colored scratch arena.

Internal implementation module for :mod:`loopty.pipeline`. All public symbols
are re-exported by :mod:`loopty.pipeline`.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim
from pymbolic.mapper.substitutor import substitute

from loopty._pipeline.expr import align_up, eval_dim_expr

_eval_dim_expr = eval_dim_expr

if TYPE_CHECKING:
    from loopty._pipeline.slicing import SliceReport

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

# {{{ whole-pipeline single-entrypoint lowering & liveness-colored scratch arena


def _numpy_dtype_to_c(dtype: Any) -> str:
    """Map a NumPy dtype (or Loopty element sort) to its C99 scalar type."""
    import numpy as np

    dt = _resolve_numpy_dtype(dtype)
    table = {
        np.dtype("float32"): "float",
        np.dtype("float64"): "double",
        np.dtype("int8"): "int8_t",
        np.dtype("uint8"): "uint8_t",
        np.dtype("int16"): "int16_t",
        np.dtype("uint16"): "uint16_t",
        np.dtype("int32"): "int32_t",
        np.dtype("uint32"): "uint32_t",
        np.dtype("int64"): "int64_t",
        np.dtype("uint64"): "uint64_t",
        np.dtype("bool"): "bool",
    }
    if dt not in table:
        raise TypeError(f"unsupported C pipeline dtype: {dtype!r}")
    return table[dt]


def _numpy_dtype_to_ctypes(dtype: Any) -> Any:
    """Map a NumPy dtype to the corresponding :mod:`ctypes` scalar type."""
    import ctypes

    import numpy as np

    dt = _resolve_numpy_dtype(dtype)
    table = {
        np.dtype("float32"): ctypes.c_float,
        np.dtype("float64"): ctypes.c_double,
        np.dtype("int8"): ctypes.c_int8,
        np.dtype("uint8"): ctypes.c_uint8,
        np.dtype("int16"): ctypes.c_int16,
        np.dtype("uint16"): ctypes.c_uint16,
        np.dtype("int32"): ctypes.c_int32,
        np.dtype("uint32"): ctypes.c_uint32,
        np.dtype("int64"): ctypes.c_int64,
        np.dtype("uint64"): ctypes.c_uint64,
        np.dtype("bool"): ctypes.c_bool,
    }
    if dt not in table:
        raise TypeError(f"unsupported ctypes scalar dtype: {dtype!r}")
    return table[dt]


def _resolve_numpy_dtype(spec: Any) -> Any:
    """Coerce a Loopty sort, Python scalar type, or NumPy dtype to ``np.dtype``."""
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
    # Loopty / lanky sorts (Real, Int, Nat, Bool, Fin[n], etc.)
    try:
        from loopty.contract import native_storage

        return np.dtype(native_storage(spec))
    except Exception:  # noqa: BLE001
        pass
    return np.dtype(spec)


@dataclass(frozen=True)
class SliceRef:
    """Reference to an offset slice of a pipeline buffer inside a stage or loop.

    For example ``SliceRef("weights", "layer * n * n")`` passes
    ``(weights + (layer * n * n))`` to the stage kernel inside a counted loop
    over ``layer``.
    """

    buffer: str
    offset: str | int = 0


@dataclass(frozen=True)
class IndexView:
    """Zero-copy leading-axis slice into a stacked pipeline tensor.

    For a buffer of shape ``(n_layers, d1, d2, ...)``, ``IndexView("w", "l")``
    yields a zero-copy view of shape ``(d1, d2, ...)`` at element offset
    ``(l) * (d1 * d2 * ...)`` without manual stride arithmetic.
    """

    buffer: str
    index: int | str

    def __post_init__(self) -> None:
        if not isinstance(self.buffer, str) or not self.buffer.isidentifier():
            raise ValueError(
                f"IndexView buffer must be a valid identifier, got {self.buffer!r}"
            )
        if isinstance(self.index, bool):
            raise ValueError(f"IndexView index cannot be bool, got {self.index!r}")
        if isinstance(self.index, int):
            if self.index < 0:
                raise ValueError(
                    f"IndexView index must be non-negative, got {self.index}"
                )
        elif isinstance(self.index, str):
            if not self.index.strip():
                raise ValueError("IndexView index expression cannot be empty")
        else:
            raise TypeError(
                f"IndexView index must be int or str, got {type(self.index).__name__}"
            )


@dataclass(frozen=True)
class ReshapeView:
    """Zero-copy contiguous reinterpretation of a pipeline buffer under ``shape``.

    For example ``ReshapeView("qkv", (seq, 3, nh, hd))`` reinterprets a flat
    ``(seq, 3 * nh * hd)`` buffer as 4D without copying, checking total element
    conservation whenever concrete shapes are available.
    """

    buffer: str
    shape: tuple[Any, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.buffer, str) or not self.buffer.isidentifier():
            raise ValueError(
                f"ReshapeView buffer must be a valid identifier, got {self.buffer!r}"
            )
        if isinstance(self.shape, str | bytes) or not isinstance(self.shape, Sequence):
            raise TypeError(
                f"ReshapeView shape must be a sequence of dims, got {self.shape!r}"
            )
        norm = tuple(self.shape)
        if not norm:
            raise ValueError("ReshapeView shape must be non-empty")
        for dim in norm:
            c = _is_concrete_dim(dim)
            if c is not None and c <= 0:
                raise ValueError(
                    f"ReshapeView dimensions must be positive, got {dim!r} in {norm!r}"
                )
        object.__setattr__(self, "shape", norm)


@dataclass(frozen=True)
class SubView:
    """Zero-copy sub-tensor view at element ``offset`` with optional ``shape``.

    Validates at compile / arena-planning time that ``[offset, offset + numel)``
    stays within the underlying buffer's total element count.
    """

    buffer: str
    offset: int | str = 0
    shape: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.buffer, str) or not self.buffer.isidentifier():
            raise ValueError(
                f"SubView buffer must be a valid identifier, got {self.buffer!r}"
            )
        if isinstance(self.offset, bool):
            raise ValueError(f"SubView offset cannot be bool, got {self.offset!r}")
        if isinstance(self.offset, int) and self.offset < 0:
            raise ValueError(
                f"SubView offset must be non-negative, got {self.offset}"
            )
        if not isinstance(self.offset, int | str):
            raise TypeError(
                f"SubView offset must be int or str, got {type(self.offset).__name__}"
            )
        if self.shape is not None:
            if isinstance(self.shape, str | bytes) or not isinstance(
                self.shape, Sequence
            ):
                raise TypeError(
                    f"SubView shape must be a sequence of dims, got {self.shape!r}"
                )
            norm = tuple(self.shape)
            if not norm:
                raise ValueError("SubView shape must be non-empty when provided")
            for dim in norm:
                c = _is_concrete_dim(dim)
                if c is not None and c <= 0:
                    raise ValueError(
                        f"SubView dimensions must be positive, got {dim!r} in {norm!r}"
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
        if self.alignment is not None:
            if (
                isinstance(self.alignment, bool)
                or not isinstance(self.alignment, int)
                or self.alignment <= 0
                or (self.alignment & (self.alignment - 1)) != 0
            ):
                raise ValueError(
                    "alignment must be a positive power of two, "
                    f"got {self.alignment!r}"
                )
        if self.nbytes is not None:
            if (
                isinstance(self.nbytes, bool)
                or not isinstance(self.nbytes, int)
                or self.nbytes < 0
            ):
                raise ValueError(
                    f"nbytes must be a non-negative integer, got {self.nbytes!r}"
                )


@dataclass(frozen=True)
class Stage:
    """One kernel/schedule stage in a :class:`Pipeline`.

    ``schedule`` may be a Loopty ``@kernel``, ``Schedule``, or
    ``QuantizedSchedule``. ``args`` maps kernel parameter names to pipeline
    buffer/scalar names, literal numbers, or structured :data:`TensorView`
    bindings. Any kernel parameter omitted from ``args`` binds to the
    same-named pipeline buffer/scalar.
    """

    schedule: Any
    args: Mapping[str, Any] = field(default_factory=dict)
    name: str | None = None

    def __post_init__(self) -> None:
        # Transparently unwrap QuantizedSchedule -> Schedule so callers can
        # write Stage(Schedule(linear, target="wasm").quantize(...), ...).
        inner = getattr(self.schedule, "schedule", None)
        if inner is not None and not hasattr(self.schedule, "term"):
            object.__setattr__(self, "schedule", inner)


@dataclass(frozen=True)
class LoopStage:
    """A counted loop over pipeline stages emitted directly in the entrypoint.

    Emits ``for (int64_t <var> = 0; <var> < <count>; ++<var>) { ... }`` inside
    the single C / Wasm entrypoint with zero host round-trips between iterations.
    """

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
        return {name: alloc.offset for name, alloc in self.allocations.items()}

    @property
    def liveness(self) -> dict[str, tuple[int, int]]:
        return {
            name: (alloc.first_write, alloc.last_read)
            for name, alloc in self.allocations.items()
        }

    @property
    def colors(self) -> dict[str, int]:
        return {name: alloc.color for name, alloc in self.allocations.items()}

    @property
    def savings_bytes(self) -> int:
        return self.naive_scratch_bytes - self.arena_bytes

    @property
    def savings_ratio(self) -> float:
        if self.naive_scratch_bytes <= 0:
            return 0.0
        return self.savings_bytes / self.naive_scratch_bytes

    def verify_disjoint(self) -> bool:
        """Prove every simultaneously live buffer pair has disjoint byte ranges."""
        items = list(self.allocations.values())
        for alloc in items:
            if alloc.offset < 0:
                raise AssertionError(
                    f"negative offset for {alloc.name}: {alloc.offset}"
                )
            if alloc.offset % self.alignment != 0:
                raise AssertionError(
                    f"offset {alloc.offset} for {alloc.name} is not "
                    f"{self.alignment}-byte aligned"
                )
            if alloc.offset + alloc.nbytes > self.arena_bytes:
                raise AssertionError(
                    f"buffer {alloc.name} [{alloc.offset}, "
                    f"{alloc.offset + alloc.nbytes}) exceeds arena_bytes="
                    f"{self.arena_bytes}"
                )
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                live_overlap = (
                    a.first_write <= b.last_read and b.first_write <= a.last_read
                )
                if not live_overlap:
                    continue
                byte_disjoint = (
                    a.offset + a.nbytes <= b.offset or b.offset + b.nbytes <= a.offset
                )
                if not byte_disjoint:
                    raise AssertionError(
                        f"live scratch buffers {a.name} "
                        f"([{a.first_write},{a.last_read}] "
                        f"bytes [{a.offset},{a.offset + a.nbytes})) and {b.name} "
                        f"([{b.first_write},{b.last_read}] "
                        f"bytes [{b.offset},{b.offset + b.nbytes})) overlap in arena"
                    )
        return True


def _shape_expr_to_c(expr: Any, size_map: Mapping[str, str]) -> str:
    """Render a symbolic/integer extent expression as a C99 expression."""
    import numbers

    if isinstance(expr, numbers.Integral):
        return str(int(expr))
    if isinstance(expr, str):
        return size_map.get(expr, expr)
    if isinstance(expr, prim.Variable):
        return size_map.get(expr.name, expr.name)
    if isinstance(expr, prim.Sum):
        terms = " + ".join(_shape_expr_to_c(c, size_map) for c in expr.children)
        return f"({terms})"
    if isinstance(expr, prim.Product):
        terms = " * ".join(_shape_expr_to_c(c, size_map) for c in expr.children)
        return f"({terms})"
    if isinstance(expr, prim.FloorDiv):
        return (
            f"({_shape_expr_to_c(expr.numerator, size_map)} / "
            f"{_shape_expr_to_c(expr.denominator, size_map)})"
        )
    if isinstance(expr, prim.Remainder):
        return (
            f"({_shape_expr_to_c(expr.numerator, size_map)} % "
            f"{_shape_expr_to_c(expr.denominator, size_map)})"
        )
    # Fallback via pymbolic substitution
    from pymbolic.mapper.stringifier import StringifyMapper

    renamed = substitute(expr, {k: prim.Variable(v) for k, v in size_map.items()})
    return str(StringifyMapper()(renamed))


def _binding_target(value: Any) -> tuple[str | None, str | None, Any]:
    """Classify a stage argument binding.

    Returns ``(buffer_or_var_name, c_offset_expr, literal_value)``.
    """
    import numbers

    if isinstance(value, SliceRef):
        off = str(value.offset) if value.offset not in (0, "0", "") else None
        return value.buffer, off, None
    if isinstance(value, IndexView):
        # Exact stride-scaled offset is resolved via _resolve_binding_c_offset.
        return value.buffer, f"__index__:{value.index}", None
    if isinstance(value, ReshapeView):
        return value.buffer, None, None
    if isinstance(value, SubView):
        off = str(value.offset) if value.offset not in (0, "0", "") else None
        return value.buffer, off, None
    if isinstance(value, numbers.Number):
        return None, None, value
    if isinstance(value, str):
        text = value.strip()
        if text.isidentifier():
            return text, None, None
        # Support "buf + expr" shorthand for pointer slices
        if "+" in text:
            head, tail = text.split("+", 1)
            head = head.strip()
            if head.isidentifier():
                return head, tail.strip(), None
        return text, None, None
    raise TypeError(f"unsupported stage argument binding: {value!r}")


def _subst_c_expr(expr: str, stage_smap: Mapping[str, str]) -> str:
    """Substitute stage-local size variable names into a C offset expression."""
    import re

    if not stage_smap:
        return expr
    out = expr
    for k, v in stage_smap.items():
        if k != v:
            out = re.sub(rf"\b{re.escape(k)}\b", f"({v})", out)
    return out


def _resolve_binding_c_offset(
    value: Any,
    buffer_shapes: Mapping[str, tuple[Any, ...]],
    stage_smap: Mapping[str, str],
) -> tuple[str | None, str | None, Any]:
    """Resolve any stage binding (including structured views) to C offset expr."""
    if isinstance(value, IndexView):
        buf_shape = buffer_shapes.get(value.buffer, ())
        if len(buf_shape) < 2:
            raise ValueError(
                f"IndexView on buffer {value.buffer!r} requires rank >= 2, "
                f"got shape {buf_shape!r}"
            )
        trailing = buf_shape[1:]
        concrete_trailing = [_is_concrete_dim(ax) for ax in trailing]
        if all(c is not None for c in concrete_trailing):
            stride = 1
            for c in concrete_trailing:
                assert c is not None
                stride *= c
            if isinstance(value.index, int):
                off_val = value.index * stride
                return value.buffer, (None if off_val == 0 else str(off_val)), None
            idx_s = _subst_c_expr(value.index.strip(), stage_smap)
            if idx_s == "0":
                return value.buffer, None, None
            return value.buffer, f"(({idx_s}) * {stride})", None
        stride_c = " * ".join(
            f"({_shape_expr_to_c(ax, stage_smap)})" for ax in trailing
        )
        if value.index in (0, "0"):
            return value.buffer, None, None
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


def _try_eval_numel(
    shape: Sequence[Any], sizes: Mapping[str, int]
) -> int | None:
    """Evaluate total element count of ``shape`` if all dimensions resolve."""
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


def _validate_views(
    pipeline: Pipeline, sizes: Mapping[str, int]
) -> None:
    """Compile-time bounds & element-conservation checks for structured views."""
    from loopty.term import ArrType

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
                try:
                    dim0 = eval_dim_expr(buf_shape[0], sizes)
                except ValueError:
                    dim0 = None
                idx_val: int | None = None
                if isinstance(binding.index, int):
                    idx_val = binding.index
                elif isinstance(binding.index, str):
                    stripped = binding.index.strip()
                    if stripped not in loop_vars:
                        try:
                            idx_val = eval_dim_expr(stripped, sizes)
                        except ValueError:
                            idx_val = None
                    elif dim0 is not None:
                        for lp in flat.loop_stack:
                            if lp.var == stripped:
                                try:
                                    cnt = eval_dim_expr(lp.count, sizes)
                                except ValueError:
                                    cnt = None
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
                buf_numel = _try_eval_numel(buf_shape, sizes)
                view_numel = _try_eval_numel(binding.shape, sizes)
                if (
                    buf_numel is not None
                    and view_numel is not None
                    and buf_numel != view_numel
                ):
                    raise ValueError(
                        f"ReshapeView on buffer {binding.buffer!r} shape "
                        f"{binding.shape!r} has {view_numel} elements, expected "
                        f"{buf_numel} for buffer shape {buf_shape!r}"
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
                buf_numel = _try_eval_numel(buf_shape, sizes)
                view_shape = (
                    binding.shape
                    if binding.shape is not None
                    else tuple(_subst_axis(ax, stage_smap) for ax in ptype.axes)
                )
                view_numel = _try_eval_numel(view_shape, sizes)
                off_val: int | None = None
                if isinstance(binding.offset, int):
                    off_val = binding.offset
                elif isinstance(binding.offset, str):
                    stripped = binding.offset.strip()
                    if stripped not in loop_vars:
                        try:
                            off_val = eval_dim_expr(stripped, sizes)
                        except ValueError:
                            off_val = None
                if off_val is not None:
                    if off_val < 0:
                        raise ValueError(
                            f"SubView on buffer {binding.buffer!r} offset "
                            f"{off_val} must be non-negative"
                        )
                    if (
                        buf_numel is not None
                        and view_numel is not None
                        and off_val + view_numel > buf_numel
                    ):
                        raise ValueError(
                            f"SubView on buffer {binding.buffer!r} covers "
                            f"elements [{off_val}, {off_val + view_numel}), "
                            f"exceeding buffer size {buf_numel}"
                        )


def _stage_term(stage: Stage) -> Any:
    """Return the Loopty ``Term`` of a :class:`Stage`."""
    obj = stage.schedule
    if hasattr(obj, "term"):
        return obj.term
    if hasattr(obj, "trace"):
        return obj.trace()
    raise TypeError(f"stage schedule must be a Kernel or Schedule, got {obj!r}")


def _stage_rw_params(term: Any) -> tuple[set[str], set[str]]:
    """Return ``(read_params, written_params)`` for a Loopty ``Term``."""
    from loopty.flow import statement_accesses

    reads: set[str] = set()
    writes: set[str] = set()
    param_names = {name for name, _ in term.params}
    for stmt in term.stmts:
        for arr_name, _indices, kind, _inames, _dom in statement_accesses(stmt, term):
            if arr_name not in param_names:
                continue
            if kind == "write":
                writes.add(arr_name)
            elif kind == "acc":
                writes.add(arr_name)
                reads.add(arr_name)
            else:
                reads.add(arr_name)
    return reads, writes


def _normalize_buffer_specs(
    raw: Any,
    *,
    allow_nbytes: bool = False,
) -> dict[str, BufferSpec]:
    """Normalize ``inputs``, ``outputs``, or ``buffers`` into ``BufferSpec``s."""
    import numbers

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
                # Treated as a dtype (scalar or array; refined from stage terms)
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


def _is_concrete_dim(ax: Any) -> int | None:
    """Return concrete integer extent if ``ax`` is an integer or digit string."""
    import numbers

    if isinstance(ax, numbers.Integral) and not isinstance(ax, bool):
        return int(ax)
    if isinstance(ax, str):
        s = ax.strip()
        if s.isdigit():
            return int(s)
    return None


def _subst_axis(ax: Any, stage_smap: Mapping[str, str]) -> Any:
    """Substitute stage-local symbolic dimensions using ``stage_smap``."""
    import numbers

    if isinstance(ax, numbers.Integral) and not isinstance(ax, bool):
        return int(ax)
    if isinstance(ax, prim.Variable):
        mapped = stage_smap.get(ax.name)
        if mapped is None:
            return ax
        if mapped.isdigit():
            return int(mapped)
        if mapped.isidentifier():
            return prim.Variable(mapped)
        return mapped
    if isinstance(ax, str):
        s = ax.strip()
        if s.isdigit():
            return int(s)
        mapped = stage_smap.get(s)
        if mapped is None:
            return ax
        return int(mapped) if mapped.isdigit() else mapped
    if stage_smap:
        repl = {
            k: (int(v) if v.isdigit() else prim.Variable(v))
            for k, v in stage_smap.items()
            if v.isdigit() or v.isidentifier()
        }
        if repl:
            try:
                return substitute(ax, repl)
            except Exception:  # noqa: BLE001
                pass
    return ax


@dataclass
class _FlatStage:
    """One flattened stage call with its enclosing loop context."""

    index: int
    stage: Stage
    term: Any
    loop_stack: tuple[LoopStage, ...]
    resolved_args: dict[str, Any]
    read_buffers: set[str]
    written_buffers: set[str]


class Pipeline:
    """Whole-pipeline single-entrypoint specification with liveness-colored arena.

    A ``Pipeline`` holds an ordered sequence of :class:`Stage` and
    :class:`LoopStage` nodes sharing named inputs, outputs, and scratch buffers.
    Calling :meth:`plan_arena` computes exact liveness intervals
    ``[first_write_stage, last_read_stage]`` and packs non-overlapping scratch
    buffers into a single flat ``uint8_t *arena`` with configurable byte
    alignment (default 64 bytes for cache-line / SIMD alignment).
    :func:`emit_pipeline_c` emits one self-contained C99 or freestanding Wasm
    file containing all stage kernels as ``static inline`` functions plus ONE
    exported entrypoint, with zero host↔device round-trips between stages.
    """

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
        self._loop_spans: dict[int, tuple[int, int]] = {}
        self._loop_count_params: list[str] = []
        self._buffer_dtypes: dict[str, Any] = {}
        self._buffer_shapes: dict[str, tuple[Any, ...]] = {}
        self._buffer_is_scalar: dict[str, bool] = {}
        self._size_params: list[str] = []
        self._stage_size_maps: dict[int, dict[str, str]] = {}

        self._analyze()

    def _analyze(self) -> None:
        """Flatten stages, infer internal buffers, and unify dtypes/shapes/sizes."""
        from loopty.term import ArrType

        def flatten(
            nodes: Sequence[Stage | LoopStage], loop_stack: tuple[LoopStage, ...]
        ) -> None:
            for node in nodes:
                if isinstance(node, LoopStage):
                    if isinstance(node.count, str):
                        import re as _re

                        for tok in _re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.count):
                            if tok not in self._loop_count_params:
                                self._loop_count_params.append(tok)
                    start_idx = len(self._flat_stages)
                    flatten(node.stages, (*loop_stack, node))
                    end_idx = len(self._flat_stages) - 1
                    self._loop_spans[id(node)] = (start_idx, max(start_idx, end_idx))
                    continue

                stage = node
                term = _stage_term(stage)
                reads, writes = _stage_rw_params(term)
                resolved: dict[str, Any] = {}
                read_bufs: set[str] = set()
                write_bufs: set[str] = set()

                for pname, ptype in term.params:
                    binding = stage.args.get(pname, pname)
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
                    else:
                        if target not in self._input_specs and target not in {
                            lp.var for lp in loop_stack
                        }:
                            # Implicit scalar input
                            if target not in self._output_specs:
                                self._input_specs[target] = BufferSpec(
                                    name=target,
                                    dtype=_resolve_numpy_dtype(ptype),
                                    is_scalar=True,
                                )

                idx_ = len(self._flat_stages)
                self._flat_stages.append(
                    _FlatStage(
                        index=idx_,
                        stage=stage,
                        term=term,
                        loop_stack=loop_stack,
                        resolved_args=resolved,
                        read_buffers=read_bufs,
                        written_buffers=write_bufs,
                    )
                )

        flatten(self.stages, ())

        dtype_source: dict[str, str] = {}
        shape_source: dict[str, str] = {}

        # Seed dtypes and shapes from explicit specs first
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

        # Pass 1: discover internal buffers, infer & validate dtypes, classify scalars
        for flat in self._flat_stages:
            term = flat.term
            stage_label = flat.stage.name or term.name
            loop_vars = {lp.var for lp in flat.loop_stack}
            for pname, ptype in term.params:
                binding = flat.resolved_args[pname]
                target, _off, lit = _binding_target(binding)
                if target is None and lit is not None:
                    continue
                assert target is not None
                if target in loop_vars:
                    continue
                if isinstance(ptype, ArrType):
                    dt = _resolve_numpy_dtype(ptype.dtype)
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
                        dtype_source[target] = (
                            f"stage {stage_label!r} param {pname!r}"
                        )
                    self._buffer_is_scalar[target] = False
                    # Auto-discover any internal buffer not in inputs/outputs
                    if (
                        target not in self._input_specs
                        and target not in self._output_specs
                        and target not in self._scratch_specs
                    ):
                        self._scratch_specs[target] = BufferSpec(
                            name=target,
                            dtype=dt,
                        )
                else:
                    dt = _resolve_numpy_dtype(ptype)
                    self._buffer_dtypes.setdefault(target, dt)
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
        max_iters = max(4, len(self._flat_stages) * 2 + 2)
        for _ in range(max_iters):
            changed = False
            for flat in self._flat_stages:
                term = flat.term
                stage_label = flat.stage.name or term.name
                stage_smap = stage_smaps[flat.index]
                loop_vars = {lp.var for lp in flat.loop_stack}

                # 2a. Pull dim constraints from known buffer shapes into stage_smap
                for pname, ptype in term.params:
                    if not isinstance(ptype, ArrType) or not ptype.axes:
                        continue
                    binding = flat.resolved_args[pname]
                    target, off, lit = _binding_target(binding)
                    if target is None or target in loop_vars:
                        continue
                    if isinstance(binding, ReshapeView):
                        if len(binding.shape) != len(ptype.axes):
                            raise ValueError(
                                f"ReshapeView on buffer {target!r} shape "
                                f"{binding.shape!r} rank {len(binding.shape)} "
                                f"does not match stage {stage_label!r} param "
                                f"{pname!r} rank {len(ptype.axes)}"
                            )
                        aligned_existing: tuple[Any, ...] | None = binding.shape
                        existing_shape = self._buffer_shapes.get(target, binding.shape)
                    elif isinstance(binding, SubView) and binding.shape is not None:
                        if len(binding.shape) != len(ptype.axes):
                            raise ValueError(
                                f"SubView on buffer {target!r} shape "
                                f"{binding.shape!r} rank {len(binding.shape)} "
                                f"does not match stage {stage_label!r} param "
                                f"{pname!r} rank {len(ptype.axes)}"
                            )
                        aligned_existing = binding.shape
                        existing_shape = self._buffer_shapes.get(target, binding.shape)
                    elif target not in self._buffer_shapes:
                        continue
                    else:
                        existing_shape = self._buffer_shapes[target]
                        if isinstance(binding, IndexView):
                            if len(existing_shape) != len(ptype.axes) + 1:
                                raise ValueError(
                                    f"IndexView on buffer {target!r} (shape "
                                    f"{existing_shape!r}) yields rank "
                                    f"{len(existing_shape) - 1}, incompatible "
                                    f"with stage {stage_label!r} param "
                                    f"{pname!r} rank {len(ptype.axes)}"
                                )
                            aligned_existing = existing_shape[1:]
                        elif isinstance(binding, SubView):
                            aligned_existing = (
                                existing_shape[-len(ptype.axes) :]
                                if len(existing_shape) > len(ptype.axes)
                                else None
                            )
                        elif off is None:
                            if len(existing_shape) != len(ptype.axes):
                                raise ValueError(
                                    f"incompatible shape rank for buffer "
                                    f"{target!r}: {existing_shape!r} "
                                    f"(from {shape_source.get(target, 'spec')}) "
                                    f"vs {tuple(ptype.axes)!r} "
                                    f"(from stage {stage_label!r} "
                                    f"param {pname!r})"
                                )
                            aligned_existing = existing_shape
                        elif len(existing_shape) > len(ptype.axes):
                            # Stacked higher-rank buffer sliced along leading axis
                            aligned_existing = existing_shape[-len(ptype.axes) :]
                        else:
                            aligned_existing = None

                    if aligned_existing is None:
                        continue

                    for ex_ax, st_ax in zip(
                        aligned_existing, ptype.axes, strict=True
                    ):
                        ex_c = _is_concrete_dim(ex_ax)
                        st_c = _is_concrete_dim(st_ax)
                        if ex_c is not None and st_c is not None:
                            if ex_c != st_c:
                                raise ValueError(
                                    f"incompatible shape for buffer {target!r}: "
                                    f"{existing_shape!r} "
                                    f"(from {shape_source.get(target, 'spec')}) vs "
                                    f"{tuple(ptype.axes)!r} "
                                    f"(from stage {stage_label!r} param {pname!r})"
                                )
                            continue
                        if not isinstance(st_ax, prim.Variable):
                            continue
                        cand: str | None = None
                        if ex_c is not None:
                            cand = str(ex_c)
                        elif isinstance(ex_ax, prim.Variable):
                            cand = ex_ax.name
                        elif isinstance(ex_ax, str):
                            cand = ex_ax.strip()
                        if cand is None:
                            continue
                        prev = stage_smap.get(st_ax.name)
                        if prev is None:
                            stage_smap[st_ax.name] = cand
                            changed = True
                        elif prev.isdigit() and cand.isdigit():
                            if int(prev) != int(cand):
                                raise ValueError(
                                    f"incompatible shape for buffer {target!r}: "
                                    f"dimension {st_ax.name!r} resolves to both "
                                    f"{prev} and {cand} in stage {stage_label!r} "
                                    f"param {pname!r}"
                                )
                        elif not prev.isdigit() and cand.isdigit():
                            stage_smap[st_ax.name] = cand
                            changed = True

                # 2b. Propagate resolved stage_smap to infer/refine buffer shapes
                for pname, ptype in term.params:
                    if not isinstance(ptype, ArrType) or not ptype.axes:
                        continue
                    binding = flat.resolved_args[pname]
                    target, off, lit = _binding_target(binding)
                    if target is None or target in loop_vars or off is not None:
                        continue
                    if isinstance(binding, ReshapeView):
                        if target not in self._buffer_shapes:
                            self._buffer_shapes[target] = tuple(
                                _subst_axis(ax, stage_smap) for ax in binding.shape
                            )
                            shape_source[target] = (
                                f"ReshapeView in stage {stage_label!r} param {pname!r}"
                            )
                            changed = True
                        continue
                    if isinstance(binding, SubView):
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
                                f"SubView in stage {stage_label!r} param {pname!r}"
                            )
                            changed = True
                        continue
                    inferred_shape = tuple(
                        _subst_axis(ax, stage_smap) for ax in ptype.axes
                    )
                    if target not in self._buffer_shapes:
                        self._buffer_shapes[target] = inferred_shape
                        shape_source[target] = (
                            f"stage {stage_label!r} param {pname!r}"
                        )
                        changed = True
                    else:
                        existing_shape = self._buffer_shapes[target]
                        if len(existing_shape) != len(inferred_shape):
                            raise ValueError(
                                f"incompatible shape rank for buffer {target!r}: "
                                f"{existing_shape!r} "
                                f"(from {shape_source.get(target, 'spec')}) vs "
                                f"{inferred_shape!r} "
                                f"(from stage {stage_label!r} param {pname!r})"
                            )
                        refined: list[Any] = []
                        did_refine = False
                        for ex_ax, inf_ax in zip(
                            existing_shape, inferred_shape, strict=True
                        ):
                            ex_c = _is_concrete_dim(ex_ax)
                            inf_c = _is_concrete_dim(inf_ax)
                            if ex_c is not None and inf_c is not None:
                                if ex_c != inf_c:
                                    raise ValueError(
                                        f"incompatible shape for buffer {target!r}: "
                                        f"{existing_shape!r} "
                                        f"(from {shape_source.get(target, 'spec')}) vs "
                                        f"{inferred_shape!r} "
                                        f"(from stage {stage_label!r} param {pname!r})"
                                    )
                                refined.append(ex_ax)
                            elif ex_c is None and inf_c is not None:
                                refined.append(inf_c)
                                did_refine = True
                            else:
                                refined.append(ex_ax)
                        if did_refine:
                            self._buffer_shapes[target] = tuple(refined)
                            changed = True
            if not changed:
                break

        # Pass 3: register canonical size parameters deterministically
        canonical_sizes: list[str] = []

        def register_size(sname: str) -> None:
            if sname not in canonical_sizes:
                canonical_sizes.append(sname)

        for flat in self._flat_stages:
            term = flat.term
            stage_smap = stage_smaps[flat.index]
            loop_vars = {lp.var for lp in flat.loop_stack}
            for pname, ptype in term.params:
                if not isinstance(ptype, ArrType):
                    continue
                binding = flat.resolved_args[pname]
                target, off, lit = _binding_target(binding)
                if target is None or target in loop_vars:
                    continue
                if isinstance(binding, ReshapeView):
                    for ax in binding.shape:
                        if isinstance(ax, prim.Variable):
                            register_size(ax.name)
                        elif isinstance(ax, str) and ax.strip().isidentifier():
                            register_size(ax.strip())
                elif isinstance(binding, SubView) and binding.shape is not None:
                    for ax in binding.shape:
                        if isinstance(ax, prim.Variable):
                            register_size(ax.name)
                        elif isinstance(ax, str) and ax.strip().isidentifier():
                            register_size(ax.strip())
                elif off is not None and not isinstance(binding, IndexView):
                    continue
                if target in self._buffer_shapes:
                    for ax in self._buffer_shapes[target]:
                        if isinstance(ax, prim.Variable):
                            register_size(ax.name)
                        elif isinstance(ax, str) and ax.strip().isidentifier():
                            register_size(ax.strip())
            for sname in term.sizes:
                if sname not in stage_smap:
                    stage_smap[sname] = sname
                    register_size(sname)
                else:
                    mapped = stage_smap[sname]
                    if mapped.isidentifier():
                        register_size(mapped)
            self._stage_size_maps[flat.index] = stage_smap

        self._size_params = canonical_sizes

        # Backfill inferred shapes/dtypes into _scratch_specs as unified BufferSpecs
        for name, sspec in list(self._scratch_specs.items()):
            shape = self._buffer_shapes.get(name, sspec.shape) or sspec.shape
            dtype = (
                _resolve_numpy_dtype(sspec.dtype)
                if sspec.dtype is not None
                else self._buffer_dtypes.get(name)
            )
            self._scratch_specs[name] = BufferSpec(
                name=name,
                shape=shape,
                dtype=dtype,
                is_scalar=False,
                nbytes=sspec.nbytes,
                alignment=sspec.alignment,
                zero_init=sspec.zero_init,
            )

        _validate_views(self, self.size_hints)

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(self._input_specs.keys())

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(self._output_specs.keys())

    @property
    def internal_buffers(self) -> tuple[str, ...]:
        """Names of internal arena buffers (auto-inferred and explicit)."""
        return tuple(self._scratch_specs.keys())

    @property
    def scratch_buffers(self) -> tuple[str, ...]:
        """Alias for :attr:`internal_buffers`."""
        return tuple(self._scratch_specs.keys())

    @property
    def buffer_specs(self) -> dict[str, BufferSpec]:
        """Unified mapping of all pipeline buffers (inputs, outputs, internal)."""
        out: dict[str, BufferSpec] = {}
        for name, spec in self._input_specs.items():
            out[name] = BufferSpec(
                name=name,
                shape=self._buffer_shapes.get(name, spec.shape),
                dtype=self._buffer_dtypes.get(name, spec.dtype),
                is_scalar=self._buffer_is_scalar.get(name, spec.is_scalar),
                nbytes=spec.nbytes,
                alignment=spec.alignment,
                zero_init=spec.zero_init,
            )
        for name, spec in self._output_specs.items():
            out[name] = BufferSpec(
                name=name,
                shape=self._buffer_shapes.get(name, spec.shape),
                dtype=self._buffer_dtypes.get(name, spec.dtype),
                is_scalar=self._buffer_is_scalar.get(name, spec.is_scalar),
                nbytes=spec.nbytes,
                alignment=spec.alignment,
                zero_init=spec.zero_init,
            )
        for name, spec in self._scratch_specs.items():
            out[name] = spec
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
        """Compute ``[first_write_stage, last_read_stage]`` for every scratch buffer.

        For a buffer accessed inside a :class:`LoopStage`, if it is read before
        being written inside the loop (loop-carried state) or also accessed
        outside the loop, its interval is conservatively extended to cover the
        entire loop span so no other buffer can clobber it across iterations.
        """
        intervals: dict[str, tuple[int, int]] = {}
        for name in self._scratch_specs:
            first_write: int | None = None
            last_read: int | None = None
            first_use: int | None = None
            last_use: int | None = None
            touch_stages: list[_FlatStage] = []

            for flat in self._flat_stages:
                is_w = name in flat.written_buffers
                is_r = name in flat.read_buffers
                if not (is_w or is_r):
                    continue
                touch_stages.append(flat)
                idx_ = flat.index
                if first_use is None:
                    first_use = idx_
                last_use = idx_
                if is_w and first_write is None:
                    first_write = idx_
                if is_r:
                    last_read = idx_

            if first_use is None:
                # Declared scratch buffer unused by stages; keep degenerate [0, 0]
                intervals[name] = (0, 0)
                continue

            start = first_write if first_write is not None else first_use
            if first_use < start:
                start = first_use
            end = last_read if last_read is not None else (last_use or start)
            if last_use is not None and last_use > end:
                end = last_use

            # Check loop-carried liveness for every enclosing loop
            for flat in touch_stages:
                for loop in flat.loop_stack:
                    l_start, l_end = self._loop_spans[id(loop)]
                    outside = start < l_start or end > l_end
                    # Check if buffer is read before first write inside this loop
                    loop_first_w: int | None = None
                    loop_first_r: int | None = None
                    for sub in self._flat_stages[l_start : l_end + 1]:
                        if name in sub.written_buffers and loop_first_w is None:
                            loop_first_w = sub.index
                        if name in sub.read_buffers and loop_first_r is None:
                            loop_first_r = sub.index
                    loop_carried = (
                        loop_first_r is not None
                        and (loop_first_w is None or loop_first_r <= loop_first_w)
                        and (
                            loop_first_w is None
                            or loop_first_r < loop_first_w
                            or (
                                loop_first_r == loop_first_w
                                and name in self._flat_stages[loop_first_r].read_buffers
                            )
                        )
                    )
                    if outside or loop_carried:
                        start = min(start, l_start)
                        end = max(end, l_end)

            intervals[name] = (start, end)
        return intervals

    def _scratch_nbytes(
        self, spec: BufferSpec, sizes: Mapping[str, int]
    ) -> tuple[int, tuple[int, ...]]:
        """Evaluate concrete byte size and shape for an internal buffer."""
        if spec.nbytes is not None:
            return int(spec.nbytes), ()
        if not spec.shape:
            raise ValueError(
                f"internal buffer {spec.name!r} has neither nbytes nor shape"
            )
        if spec.dtype is None:
            raise ValueError(f"internal buffer {spec.name!r} has unknown dtype")
        dt = _resolve_numpy_dtype(spec.dtype)
        dims_concrete = tuple(eval_dim_expr(ax, sizes) for ax in spec.shape)
        numel = 1
        for d in dims_concrete:
            numel *= d
        return numel * int(dt.itemsize), dims_concrete

    def _scratch_nbytes_c(self, spec: BufferSpec) -> str:
        """Return a C99 ``size_t`` expression for the byte size of ``spec``."""
        if spec.nbytes is not None:
            return f"((size_t){int(spec.nbytes)}ULL)"
        if not spec.shape or spec.dtype is None:
            raise ValueError(
                f"internal buffer {spec.name!r} needs shape+dtype or nbytes"
            )
        dt = _resolve_numpy_dtype(spec.dtype)
        factors = [
            f"(size_t)({_shape_expr_to_c(ax, {})})" for ax in spec.shape
        ]
        factors.append(f"(size_t){int(dt.itemsize)}ULL")
        return "(" + " * ".join(factors) + ")"

    def plan_arena(
        self,
        *,
        sizes: Mapping[str, int] | None = None,
        alignment: int | None = None,
    ) -> ArenaPlan:
        """Run greedy interval-graph coloring & aligned offset packing.

        Packs all internal buffers into a single flat ``uint8_t`` byte arena so
        that buffers with non-overlapping liveness intervals reuse the same
        memory offsets. Formally verifies pairwise disjointness for every live
        pair via :meth:`ArenaPlan.verify_disjoint`.
        """
        align = self.alignment if alignment is None else int(alignment)
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {align}")
        merged_sizes = {**self.size_hints, **(sizes or {})}
        _validate_views(self, merged_sizes)
        intervals = self.liveness_intervals()

        # Evaluate sizes for every internal buffer
        entries: list[tuple[str, int, int, int, int, int, tuple[int, ...], Any]] = []
        naive_bytes = 0
        for name, spec in self._scratch_specs.items():
            nbytes, concrete_shape = self._scratch_nbytes(spec, merged_sizes)
            buf_align = max(align, spec.alignment or align)
            aligned_nbytes = align_up(max(nbytes, 1), buf_align)
            naive_bytes += aligned_nbytes
            fw, lr = intervals[name]
            entries.append(
                (
                    name,
                    fw,
                    lr,
                    nbytes,
                    aligned_nbytes,
                    buf_align,
                    concrete_shape,
                    spec.dtype,
                )
            )

        # Sort by (first_write, -aligned_nbytes, name) for tight interval packing
        entries.sort(key=lambda item: (item[1], -item[4], item[0]))

        # Assign both exact interval-graph colors and aligned byte offsets
        allocs: dict[str, ArenaAllocation] = {}
        arena_bytes = 0

        for name, fw, lr, nbytes, aligned_nbytes, buf_align, shape, dtype in entries:
            active = [
                other
                for other in allocs.values()
                if other.first_write <= lr and fw <= other.last_read
            ]
            # Greedy interval-graph color (lowest unused non-negative integer)
            used_colors = {other.color for other in active}
            color = 0
            while color in used_colors:
                color += 1

            # First-fit aligned byte offset avoiding all active byte intervals
            active_ranges = sorted(
                (other.offset, other.offset + other.aligned_nbytes)
                for other in active
            )
            candidate = 0
            for start_b, end_b in active_ranges:
                if candidate + aligned_nbytes <= start_b:
                    break
                if candidate < end_b:
                    candidate = align_up(end_b, buf_align)

            allocs[name] = ArenaAllocation(
                name=name,
                offset=candidate,
                nbytes=nbytes,
                aligned_nbytes=aligned_nbytes,
                first_write=fw,
                last_read=lr,
                color=color,
                dtype=dtype,
                shape=shape,
            )
            arena_bytes = max(
                arena_bytes, align_up(candidate + aligned_nbytes, align)
            )

        plan = ArenaPlan(
            allocations=allocs,
            alignment=align,
            naive_scratch_bytes=naive_bytes,
            arena_bytes=arena_bytes,
        )
        plan.verify_disjoint()
        return plan

    def _symbolic_color_groups(self) -> tuple[dict[str, int], dict[int, list[str]]]:
        """Compute interval-graph coloring independent of concrete buffer sizes."""
        intervals = self.liveness_intervals()
        ordered = sorted(
            intervals.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0])
        )
        colors: dict[str, int] = {}
        groups: dict[int, list[str]] = {}
        for name, (fw, lr) in ordered:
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

    def arena_plan(
        self,
        *,
        sizes: Mapping[str, int] | None = None,
        alignment: int | None = None,
    ) -> ArenaPlan:
        """Alias for :meth:`plan_arena`."""
        return self.plan_arena(sizes=sizes, alignment=alignment)

    def prune_dead_slices(
        self,
        output_demand: Mapping[str, Mapping[str | int, tuple[int, int] | int]],
        *,
        size_hints: Mapping[str, int] | None = None,
    ) -> tuple[Pipeline, SliceReport]:
        """ISL backward demand slicing across pipeline stages and ``LoopStage``s.

        Walks the pipeline in reverse order using exact ISL read/write access
        preimages to narrow every elementwise/row-independent stage to the
        exact demanded slice, narrows only the query axis of cross-token mixing
        stages (e.g. self-attention), and peels the final iteration of a
        :class:`LoopStage` when earlier layers still need full-sequence state.

        Returns ``(pruned_pipeline, SliceReport)`` with an ISL-decided
        :class:`~lanky.ledger.Fact` proving exact output equivalence on the
        demanded slice.
        """
        from loopty._pipeline.slicing import _prune_dead_slices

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
        """Fuse two (or a chain of) adjacent stages connected by an internal buffer.

        Verifies legality via :func:`~loopty.fusion.fuse_kernels` (ISL write
        injectivity, coverage ``R_C ⊆ W_P``, cross-iteration clobber freedom,
        and ``0 REFUTED`` obligations), contracts the intermediate buffer when
        ``contract_intermediates=True``, removes the eliminated buffer from the
        pipeline arena, and returns a new checked :class:`Pipeline`.
        """
        from loopty.fusion import FusionError, fuse_kernels
        from loopty.schedule import Schedule

        if stage_b is None:
            if isinstance(stage_a, str | bytes) or not isinstance(
                stage_a, Sequence
            ):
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
                is_last = idx_step == len(seq) - 2
                step_name = name if is_last else None
                cur = cur.fuse_stages(
                    cur_first,
                    nxt,
                    contract_intermediates=contract_intermediates,
                    keep_intermediates=keep_intermediates,
                    name=step_name,
                )
                # After fusing (cur_first, nxt) into one stage, track its name
                if step_name is not None:
                    cur_first = step_name
                else:
                    # Find the newly fused stage name (last fused label)
                    cur_first = cur._last_fused_stage_name  # type: ignore[attr-defined]
            return cur

        def _stage_label(st: Stage) -> str:
            return st.name or _stage_term(st).name

        flat_by_stage_id = {id(f.stage): f for f in self._flat_stages}

        def _matches(st: Stage, sel: str | int, local_idx: int) -> bool:
            if isinstance(sel, int) and not isinstance(sel, bool):
                flat = flat_by_stage_id.get(id(st))
                return (flat is not None and flat.index == sel) or local_idx == sel
            return _stage_label(st) == sel or _stage_term(st).name == sel

        # Locate adjacent (sa, sb) inside the same node sequence
        found_pair: tuple[Stage, Stage] | None = None

        def _find_in(nodes: Sequence[Stage | LoopStage]) -> None:
            nonlocal found_pair
            if found_pair is not None:
                return
            for i in range(len(nodes)):
                node = nodes[i]
                if isinstance(node, LoopStage):
                    _find_in(node.stages)
                    if found_pair is not None:
                        return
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
        fa = flat_by_stage_id[id(sa)]
        fb = flat_by_stage_id[id(sb)]

        # Identify the buffer connecting sa -> sb
        io_set = set(self._input_specs) | set(self._output_specs)
        shared_pool = (
            (fa.written_buffers & fb.read_buffers) - set(self._input_specs)
            if keep_intermediates
            else (fa.written_buffers & fb.read_buffers) - io_set
        )
        candidates = sorted(shared_pool)
        if not candidates:
            raise FusionError(
                f"stages {_stage_label(sa)!r} and {_stage_label(sb)!r} share no "
                "pipeline-internal intermediate buffer to fuse",
                producer=_stage_label(sa),
                consumer=_stage_label(sb),
            )
        if len(candidates) > 1:
            raise FusionError(
                f"stages {_stage_label(sa)!r} and {_stage_label(sb)!r} share "
                f"multiple internal buffers {candidates}; fuse one at a time",
                producer=_stage_label(sa),
                consumer=_stage_label(sb),
            )
        mid = candidates[0]

        # Ensure no other stage reads or writes `mid` when eliminating it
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
                producer=_stage_label(sa),
                consumer=_stage_label(sb),
                buffer=mid,
            )

        # Find exact kernel parameter names bound to `mid`
        p_mid_params = [
            pn
            for pn, _pt in fa.term.params
            if _binding_target(fa.resolved_args[pn])[0] == mid
        ]
        c_mid_params = [
            pn
            for pn, _pt in fb.term.params
            if _binding_target(fb.resolved_args[pn])[0] == mid
        ]
        if len(p_mid_params) != 1 or len(c_mid_params) != 1:
            raise FusionError(
                f"expected unique producer/consumer parameter binding for {mid!r}",
                producer=_stage_label(sa),
                consumer=_stage_label(sb),
                buffer=mid,
            )
        p_buf_param = p_mid_params[0]
        c_buf_param = c_mid_params[0]
        for label_s, bval in (
            (_stage_label(sa), fa.resolved_args[p_buf_param]),
            (_stage_label(sb), fb.resolved_args[c_buf_param]),
        ):
            if isinstance(bval, SliceRef | IndexView | SubView | ReshapeView):
                raise FusionError(
                    f"cannot fuse over viewed intermediate buffer {mid!r} in "
                    f"stage {label_s!r} ({bval!r})",
                    producer=_stage_label(sa),
                    consumer=_stage_label(sb),
                    buffer=mid,
                )

        # Build collision-free parameter rename maps & fused Stage.args
        p_pmap: dict[str, str] = {}
        c_pmap: dict[str, str] = {}
        fused_args: dict[str, Any] = {}
        binding_to_param: dict[str, str] = {}
        used_pnames: set[str] = {mid}

        def _alloc_param(orig_name: str, binding: Any, suffix: str) -> str:
            if isinstance(binding, str) and binding.strip().isidentifier():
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
            base = cand
            k_i = 0
            while cand in used_pnames:
                k_i += 1
                cand = f"{base}_{k_i}"
            used_pnames.add(cand)
            if isinstance(binding, str) and binding.strip().isidentifier():
                binding_to_param[binding.strip()] = cand
            fused_args[cand] = binding
            return cand

        for pn, _pt in fa.term.params:
            if pn == p_buf_param:
                continue
            p_pmap[pn] = _alloc_param(pn, fa.resolved_args[pn], "p")
        for pn, _pt in fb.term.params:
            if pn == c_buf_param:
                continue
            c_pmap[pn] = _alloc_param(pn, fb.resolved_args[pn], "c")

        prod_obj = sa.schedule
        cons_obj = sb.schedule
        fused_stage_name = name or f"{_stage_label(sa)}_{_stage_label(sb)}_fused"
        if keep_mid:
            fused_args[mid] = mid
        fused_res = fuse_kernels(
            prod_obj,
            cons_obj,
            buffer=mid,
            name=fused_stage_name,
            producer_buffer=p_buf_param,
            consumer_buffer=c_buf_param,
            producer_param_map=p_pmap,
            consumer_param_map=c_pmap,
            contract_intermediate=contract_intermediates and not keep_mid,
            keep_intermediate=keep_mid,
        )

        # Preserve explicit Schedule target when either stage used one
        fused_sched: Any = fused_res.kernel
        if isinstance(sa.schedule, Schedule):
            fused_sched = Schedule(fused_res.kernel, target=sa.schedule.target)
        elif isinstance(sb.schedule, Schedule):
            fused_sched = Schedule(fused_res.kernel, target=sb.schedule.target)

        fused_stage = Stage(fused_sched, args=fused_args, name=fused_stage_name)

        def _replace_in(
            nodes: Sequence[Stage | LoopStage],
        ) -> list[Stage | LoopStage]:
            out: list[Stage | LoopStage] = []
            i = 0
            while i < len(nodes):
                node = nodes[i]
                if isinstance(node, LoopStage):
                    out.append(
                        LoopStage(
                            node.var,
                            node.count,
                            _replace_in(node.stages),
                            name=node.name,
                        )
                    )
                    i += 1
                elif (
                    node is sa
                    and i + 1 < len(nodes)
                    and nodes[i + 1] is sb
                ):
                    out.append(fused_stage)
                    i += 2
                else:
                    out.append(node)
                    i += 1
            return out

        new_stages = _replace_in(self.stages)
        remaining_buffers = (
            dict(self._scratch_specs)
            if keep_mid
            else {k: v for k, v in self._scratch_specs.items() if k != mid}
        )
        new_pipe = Pipeline(
            self.name,
            new_stages,
            inputs=dict(self._input_specs),
            outputs=dict(self._output_specs),
            buffers=remaining_buffers,
            alignment=self.alignment,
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
        """Select a Pareto-optimal quantization, tiling, and slicing plan."""
        from loopty.budget import fit_budget

        return fit_budget(
            self,
            max_ms=max_ms,
            max_mem_mb=max_mem_mb,
            device=device,
            shape_hints=shape_hints,
            precision_candidates=precision_candidates,
            output_demand=output_demand,
        )

    def _symbolic_arena_bytes(
        self, sizes: Mapping[str, int], alignment: int | None = None
    ) -> int:
        """Total bytes required by the symbolic color-slot arena layout."""
        align = self.alignment if alignment is None else int(alignment)
        _colors, groups = self._symbolic_color_groups()
        total = 0
        for slot_names in groups.values():
            slot_max = 0
            for sname in slot_names:
                nbytes, _shape = self._scratch_nbytes(
                    self._scratch_specs[sname], sizes
                )
                slot_max = max(slot_max, align_up(max(nbytes, 1), align))
            total += slot_max
        return total


def _rewrite_stage_to_static_inline(
    c_body: str, orig_name: str, inline_name: str
) -> str:
    """Rewrite ``void <orig>(...)`` to ``static inline void <inline>(...)``."""
    import re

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
    """Format a Python/NumPy scalar literal as a C99 typed constant."""
    import numpy as np

    dt = _resolve_numpy_dtype(dtype)
    if dt == np.dtype(np.float32):
        return f"((float)({float(value)!r}))"
    if dt == np.dtype(np.float64):
        return f"((double)({float(value)!r}))"
    if dt == np.dtype(np.bool_):
        return "true" if bool(value) else "false"
    ctype = _numpy_dtype_to_c(dt)
    return f"(({ctype})({int(value)}))"


def _emit_pipeline_c_bundle(
    pipeline: Pipeline,
    *,
    target: str = "c",
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    simd128: bool = True,
    relaxed_simd: bool = False,
) -> tuple[str, list[tuple[str, str, bool, Any]], ArenaPlan | None]:
    """Internal pipeline C emitter returning ``(c_source, sig_params, static_plan)``.

    ``sig_params`` is a list of ``(name, role, is_pointer, dtype)`` in exact
    entrypoint C parameter order, where ``role`` is one of ``"input"``,
    ``"output"``, ``"arena"``, ``"size"``, or ``"loop_count"``.
    """
    import hashlib
    import re

    import loopy as lp
    import numpy as np

    from loopty.executor import _off_the_stack, _resolve
    from loopty.isl_reading import declining
    from loopty.refusal import naming_the_fix
    from loopty.schedule import Schedule
    from loopty.wasm import (
        _build_math_preamble,
        _lower_simd128_dot_idioms,
        _split_helpers_and_body,
        _strip_headers_and_pragmas,
    )

    if target not in ("c", "wasm"):
        raise ValueError(f"target must be 'c' or 'wasm', got {target!r}")
    if target == "wasm" and relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")

    align = pipeline.alignment if alignment is None else int(alignment)
    merged_sizes = {**pipeline.size_hints, **(sizes or {})}

    # Try to compute a static ArenaPlan if concrete sizes are available
    static_plan: ArenaPlan | None = None
    try:
        static_plan = pipeline.plan_arena(sizes=merged_sizes, alignment=align)
    except ValueError:
        static_plan = None

    seen_helpers: dict[str, str] = {}
    stage_fn_by_key: dict[str, tuple[str, Any, Any]] = {}
    stage_fn_defs: list[str] = []
    stage_call_meta: dict[int, tuple[str, Any, Any]] = {}
    needs_math_h = False

    with declining():
        for flat in pipeline._flat_stages:
            obj = flat.stage.schedule
            if isinstance(obj, Schedule):
                sched = obj if obj.target == target else obj.retarget(target)
                term, lp_kernel, lowering, _tgt = _resolve(sched, target, running=False)
            else:
                term, lp_kernel, lowering, _tgt = _resolve(obj, target, running=False)
            lp_kernel, _heap = _off_the_stack(lp_kernel, term)
            fn_name = lp_kernel.default_entrypoint.name
            with naming_the_fix(lowering):
                raw_c = lp.generate_code_v2(lp_kernel).device_code()

            if "#include <math.h>" in raw_c:
                needs_math_h = True

            cleaned = _strip_headers_and_pragmas(
                raw_c, simd128=(simd128 if target == "wasm" else False)
            )
            helpers, main_fn = _split_helpers_and_body(cleaned, fn_name)
            for sig_key, block in helpers:
                if sig_key not in seen_helpers:
                    seen_helpers[sig_key] = block

            # Deduplicate stage functions by canonical body + argument signature
            arg_sig = tuple(
                (a.name, isinstance(a, lp.ArrayArg), str(a.dtype.numpy_dtype))
                for a in lp_kernel.default_entrypoint.args
            )
            dedup_key = hashlib.sha256(
                f"{main_fn}\n{arg_sig!r}".encode()
            ).hexdigest()

            if dedup_key not in stage_fn_by_key:
                idx_num = len(stage_fn_by_key)
                safe_base = re.sub(r"[^A-Za-z0-9_]", "_", fn_name)
                inline_name = f"__loopty_stage_{idx_num}_{safe_base}"
                inline_def = _rewrite_stage_to_static_inline(
                    main_fn, fn_name, inline_name
                )
                stage_fn_by_key[dedup_key] = (inline_name, lp_kernel, lowering)
                stage_fn_defs.append(inline_def)
            inline_name, dedup_kernel, dedup_lowering = stage_fn_by_key[dedup_key]
            stage_call_meta[flat.index] = (inline_name, dedup_kernel, dedup_lowering)

    # Build entrypoint parameter list: inputs, outputs, arena, size_params, loop_counts
    sig_params: list[tuple[str, str, bool, Any]] = []
    c_params: list[str] = []
    seen_param_names: set[str] = set()

    for name in pipeline.inputs:
        if name in seen_param_names:
            continue
        seen_param_names.add(name)
        dt = pipeline._buffer_dtypes.get(name, np.dtype(np.float64))
        ctype = _numpy_dtype_to_c(dt)
        is_scalar = pipeline._buffer_is_scalar.get(name, False)
        is_also_out = name in pipeline._output_specs
        if is_scalar:
            c_params.append(f"{ctype} const {name}")
            sig_params.append((name, "input", False, dt))
        elif is_also_out:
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
        ctype = _numpy_dtype_to_c(dt)
        c_params.append(f"{ctype} *__restrict__ {name}")
        sig_params.append((name, "output", True, dt))

    # Flat byte arena pointer (always included for consistent ABI)
    c_params.append("uint8_t *__restrict__ arena")
    sig_params.append(("arena", "arena", True, np.dtype(np.uint8)))

    for sname in pipeline.size_params:
        if sname in seen_param_names:
            continue
        seen_param_names.add(sname)
        c_params.append(f"int32_t const {sname}")
        sig_params.append((sname, "size", False, np.dtype(np.int32)))

    for lname in pipeline.loop_count_params:
        if lname in seen_param_names:
            continue
        seen_param_names.add(lname)
        c_params.append(f"int64_t const {lname}")
        sig_params.append((lname, "loop_count", False, np.dtype(np.int64)))

    # Emit entrypoint body
    body_lines: list[str] = []
    if not pipeline._scratch_specs:
        body_lines.append("  (void)arena;")
    elif static_plan is not None:
        # Static liveness-colored arena offsets!
        body_lines.append(
            f"  /* Liveness-colored scratch arena: "
            f"{static_plan.arena_bytes} B (naive {static_plan.naive_scratch_bytes} B, "
            f"alignment {static_plan.alignment} B) */"
        )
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
        # Symbolic liveness-colored arena offsets computed in C from size params!
        colors, groups = pipeline._symbolic_color_groups()
        body_lines.append(
            f"  /* Symbolic liveness-colored scratch arena (alignment {align} B) */"
        )
        for color in sorted(groups):
            slot_names = groups[color]
            body_lines.append(f"  size_t _slot_{color}_bytes = 0ULL;")
            for sname in slot_names:
                spec = pipeline._scratch_specs[sname]
                sz_expr = pipeline._scratch_nbytes_c(spec)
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

    # Emit stage calls (including counted loops)
    flat_cursor = [0]

    def emit_nodes(nodes: Sequence[Stage | LoopStage], indent: str) -> None:
        for node in nodes:
            if isinstance(node, LoopStage):
                count_expr = (
                    str(node.count)
                    if isinstance(node.count, int)
                    else str(node.count)
                )
                body_lines.append(
                    f"{indent}for (int64_t {node.var} = 0; "
                    f"{node.var} < {count_expr}; ++{node.var}) {{"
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
                    binding = flat.resolved_args[aname]
                    target, off, lit = _resolve_binding_c_offset(
                        binding, pipeline._buffer_shapes, stage_smap
                    )
                    if target is None and lit is not None:
                        call_args.append(
                            _format_c_literal(lit, lp_arg.dtype.numpy_dtype)
                        )
                    elif off is not None:
                        call_args.append(f"({target} + ({off}))")
                    else:
                        assert target is not None
                        if is_ptr:
                            call_args.append(target)
                        else:
                            ctype = _numpy_dtype_to_c(lp_arg.dtype.numpy_dtype)
                            call_args.append(f"({ctype})({target})")
                elif aname in temp_set and is_ptr:
                    # Kernel-internal local temporary promoted off the stack
                    ctype = _numpy_dtype_to_c(lp_arg.dtype.numpy_dtype)
                    shape = lp_arg.shape or (1,)
                    dim_c_exprs = [
                        _shape_expr_to_c(d, stage_smap) for d in shape
                    ]
                    concrete_dims: list[int] = []
                    all_concrete = True
                    for expr_d in dim_c_exprs:
                        try:
                            concrete_dims.append(eval_dim_expr(expr_d, {}))
                        except ValueError:
                            all_concrete = False
                            break
                    tmp_local = f"_tmp_s{flat.index}_{aname}"
                    if all_concrete:
                        numel = 1
                        for d_val in concrete_dims:
                            numel *= max(d_val, 1)
                        body_lines.append(
                            f"{indent}{ctype} {tmp_local}[{numel}];"
                        )
                    else:
                        numel_expr = " * ".join(
                            f"(size_t)({e})" for e in dim_c_exprs
                        )
                        body_lines.append(
                            f"{indent}size_t const {tmp_local}_n = {numel_expr};"
                        )
                        body_lines.append(
                            f"{indent}{ctype} {tmp_local}"
                            f"[{tmp_local}_n > 0 ? {tmp_local}_n : 1];"
                        )
                    call_args.append(tmp_local)
                else:
                    # Size parameter
                    mapped = stage_smap.get(aname, aname)
                    ctype = _numpy_dtype_to_c(lp_arg.dtype.numpy_dtype)
                    call_args.append(f"({ctype})({mapped})")

            body_lines.append(
                f"{indent}{inline_name}({', '.join(call_args)});"
            )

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
        headers = [
            "#include <stdint.h>",
            "#include <stddef.h>",
            "#include <stdbool.h>",
        ]
        if needs_math_h or re.search(
            r"\b(?:sqrtf?|expf?|logf?|sinf?|cosf?|tanhf?|fabsf?|powf?|fmaxf?|fminf?)\s*\(",
            combined_body,
        ):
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
    """Emit one self-contained C99 or freestanding Wasm file for ``pipeline``.

    All stage kernels are emitted as deduplicated ``static inline`` functions
    followed by ONE exported entrypoint ``<pipeline.name>(...inputs, ...outputs,
    uint8_t *arena, ...sizes)`` with zero host↔device round-trips between stages.
    """
    c_source, _sig, _plan = _emit_pipeline_c_bundle(
        pipeline,
        target=target,
        sizes=sizes,
        alignment=alignment,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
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

    @property
    def entrypoint_name(self) -> str:
        return self.pipeline.name

    @property
    def stage_count(self) -> int:
        return self.pipeline.stage_count

    @property
    def invocation_count(self) -> int:
        """Total number of single-entrypoint native/Wasm calls made."""
        return self._invocation_count

    @property
    def wasm_module(self) -> Any:
        return self._wasm_module

    def _infer_sizes(self, kwargs: Mapping[str, Any]) -> dict[str, int]:
        """Infer symbolic size parameters from supplied NumPy arrays & kwargs."""
        import numpy as np

        inferred: dict[str, int] = dict(self.pipeline.size_hints)
        for sname in (*self.pipeline.size_params, *self.pipeline.loop_count_params):
            if sname in kwargs:
                inferred[sname] = int(kwargs[sname])
        for name, shape_exprs in self.pipeline._buffer_shapes.items():
            if name not in kwargs:
                continue
            arr = kwargs[name]
            if hasattr(arr, "numpy"):
                arr = arr.numpy()
            if not isinstance(arr, np.ndarray):
                continue
            if arr.ndim != len(shape_exprs):
                continue
            for ax_expr, dim_val in zip(shape_exprs, arr.shape, strict=True):
                if isinstance(ax_expr, prim.Variable):
                    inferred.setdefault(ax_expr.name, int(dim_val))
                elif isinstance(ax_expr, str) and ax_expr.isidentifier():
                    inferred.setdefault(ax_expr, int(dim_val))
        return inferred

    def run(
        self,
        *,
        arena: Any = None,
        runtime: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute the entire pipeline in ONE entrypoint call and return outputs."""
        import ctypes

        import numpy as np

        sizes = self._infer_sizes(kwargs)
        plan = (
            self.static_arena_plan
            if self.static_arena_plan is not None
            else self.pipeline.plan_arena(sizes=sizes)
        )

        # Allocate or validate single flat byte arena
        required_bytes = plan.arena_bytes
        if self.static_arena_plan is None and self.pipeline._scratch_specs:
            required_bytes = max(
                required_bytes, self.pipeline._symbolic_arena_bytes(sizes)
            )
        need_bytes = max(required_bytes, self.pipeline.alignment)
        if arena is None:
            arena_buf = np.zeros(need_bytes, dtype=np.uint8)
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

        # Native C target via ctypes: ONE C call for the entire pipeline!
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
                ctype = _numpy_dtype_to_ctypes(dt)
                c_args.append(ctype(int(sizes[pname])))
            elif is_ptr:
                if pname not in kwargs:
                    raise ValueError(
                        f"missing required array argument {pname!r} for "
                        f"pipeline {self.pipeline.name!r}"
                    )
                raw = kwargs[pname]
                orig = raw.numpy() if hasattr(raw, "numpy") else raw
                arr = np.ascontiguousarray(orig, dtype=dt)
                if role == "output":
                    out_arrays[pname] = arr
                    orig_outputs[pname] = orig
                c_args.append(arr.ctypes.data_as(ctypes.c_void_p))
            else:
                if pname not in kwargs:
                    raise ValueError(
                        f"missing required scalar argument {pname!r} for "
                        f"pipeline {self.pipeline.name!r}"
                    )
                ctype = _numpy_dtype_to_ctypes(dt)
                val = kwargs[pname]
                c_args.append(
                    ctype(float(val))
                    if dt.kind == "f"
                    else ctype(bool(val) if dt == np.dtype(np.bool_) else int(val))
                )

        self._ctypes_fn(*c_args)
        self._invocation_count += 1

        # Copy back to caller-supplied output arrays when a contiguous copy was made
        for pname, arr in out_arrays.items():
            orig = orig_outputs[pname]
            if isinstance(orig, np.ndarray) and orig is not arr:
                orig[...] = arr

        return out_arrays

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return self.run(**kwargs)


def _find_c_compiler() -> str:
    """Locate a C99 compiler for native ``target='c'`` pipeline builds."""
    import shutil

    for candidate in (
        os.environ.get("CC", ""),
        "cc",
        "gcc",
        "clang",
    ):
        if candidate and shutil.which(candidate):
            return candidate
    raise RuntimeError(
        "no C compiler (CC/cc/gcc/clang) found to compile native pipeline"
    )


def _host_c_math_flags(
    *,
    fast_math: bool = False,
    math_policy: Any = None,
) -> tuple[str, ...]:
    """Return host C compiler math flags via :mod:`loopty.fast_math`.

    Delegates to :func:`loopty.fast_math.c_compiler_flags` so ``fast_math=True``
    emits ``("-ffast-math", "-fno-finite-math-only")`` instead of raw
    ``"-ffast-math"``, preserving ``-INFINITY`` and ``NaN`` semantics for
    ``reduce_max`` and online softmax.
    """
    from loopty.fast_math import MathPolicy, c_compiler_flags, math_policy_for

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
) -> CompiledPipeline:
    """Compile a :class:`Pipeline` into a single-entrypoint C or Wasm binary.

    - ``target="c"`` compiles the single-entrypoint C99 file into a cached
      shared library loaded via :mod:`ctypes`.
    - ``target="wasm"`` compiles the freestanding Wasm C99 file via
      :mod:`loopty.wasm` into a single-export :class:`~loopty.wasm.WasmModule`.
    """
    import ctypes
    import hashlib
    import tempfile

    c_source, sig_params, static_plan = _emit_pipeline_c_bundle(
        pipeline,
        target=target,
        sizes=sizes,
        alignment=alignment,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
    )

    if target == "wasm":
        from loopty.wasm import (
            WasmKernelSig,
            WasmModule,
            WasmParam,
            _compile_c_to_wasm,
            inspect_wasm_binary,
        )

        if math_policy is not None:
            from loopty.fast_math import MathPolicy

            if not isinstance(math_policy, MathPolicy):
                raise TypeError(
                    "math_policy must be a MathPolicy or None, "
                    f"got {type(math_policy).__name__}"
                )
            wasm_fast_math = math_policy.fast_transcendentals
        else:
            wasm_fast_math = fast_math

        wasm_bytes, tc_kind = _compile_c_to_wasm(
            c_source,
            simd128=simd128,
            relaxed_simd=relaxed_simd,
            opt_level=opt_level,
            fast_math=wasm_fast_math,
        )
        info = inspect_wasm_binary(wasm_bytes)
        wparams = tuple(
            WasmParam(
                name=pname,
                dtype=dt,
                is_pointer=is_ptr,
                is_output=(role == "output"),
                is_temporary=False,
                alignment=pipeline.alignment,
            )
            for pname, role, is_ptr, dt in sig_params
        )
        wsig = WasmKernelSig(
            name=pipeline.name,
            params=wparams,
            outputs=tuple(
                pname for pname, role, _p, _d in sig_params if role == "output"
            ),
            array_args=tuple(
                pname for pname, _r, is_ptr, _d in sig_params if is_ptr
            ),
            value_args=tuple(
                pname
                for pname, role, is_ptr, _d in sig_params
                if not is_ptr and role == "input"
            ),
            temporary_args=(),
            size_params=tuple(
                pname
                for pname, role, _p, _d in sig_params
                if role in ("size", "loop_count")
            ),
        )
        wmod = WasmModule(
            wasm_bytes=wasm_bytes,
            c_source=c_source,
            exports={pipeline.name: wsig},
            simd128=simd128,
            simd_opcode_count=info["simd_opcode_count"],
            simd_opcode_breakdown=info["simd_opcode_breakdown"],
            toolchain=tc_kind,
            opt_level=opt_level,
            fast_math=wasm_fast_math,
            relaxed_simd=relaxed_simd,
        )
        return CompiledPipeline(
            pipeline=pipeline,
            target="wasm",
            c_source=c_source,
            sig_params=tuple(sig_params),
            static_arena_plan=static_plan,
            _wasm_module=wmod,
        )

    # Native C shared-library compilation (cached by source hash and math flags)
    math_flags = _host_c_math_flags(fast_math=fast_math, math_policy=math_policy)
    cc = _find_c_compiler()
    digest = hashlib.sha256(
        f"{c_source}\nO{opt_level}\n{' '.join(math_flags)}".encode()
    ).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "loopty_pipeline_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"{pipeline.name}_{digest}.so"
    if not so_path.exists():
        c_path = cache_dir / f"{pipeline.name}_{digest}.c"
        tmp_so = cache_dir / f"{pipeline.name}_{digest}.{os.getpid()}.so"
        c_path.write_text(c_source, encoding="utf-8")
        cmd = [
            cc,
            "-std=c99",
            f"-O{int(opt_level)}",
            "-shared",
            "-fPIC",
            *math_flags,
            str(c_path),
            "-o",
            str(tmp_so),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"failed to compile pipeline {pipeline.name!r} with {cc}:\n"
                f"{res.stderr}\n--- C source ---\n{c_source}"
            )
        tmp_so.replace(so_path)

    lib = ctypes.CDLL(str(so_path))
    fn = getattr(lib, pipeline.name)
    fn.restype = None
    fn.argtypes = [
        ctypes.c_void_p if is_ptr else _numpy_dtype_to_ctypes(dt)
        for _pname, _role, is_ptr, dt in sig_params
    ]
    return CompiledPipeline(
        pipeline=pipeline,
        target="c",
        c_source=c_source,
        sig_params=tuple(sig_params),
        static_arena_plan=static_plan,
        _ctypes_fn=fn,
        _lib_path=so_path,
    )


def pipeline_from_program(
    prog: Any,
    *,
    name: str | None = None,
    schedules: Mapping[str, Any] | None = None,
    alignment: int = 64,
    size_hints: Mapping[str, int] | None = None,
) -> Pipeline:
    """Build a :class:`Pipeline` directly from an existing Loopty ``@program``.

    Records the program's kernel calls and ``Arr.zeros_like`` temporaries via
    :mod:`loopty.compose`, turning every call into a :class:`Stage` and every
    program temporary into a liveness-colored :class:`BufferSpec`.
    """
    from loopty.compose import ProgramValue, _Call, _Made, _record_program_body
    from loopty.term import ArrType

    term = prog.term
    recorder, _returned = _record_program_body(prog)
    sched_map = dict(schedules or {})

    # Determine which program parameters are written (outputs) vs read-only (inputs)
    written_params: set[str] = set()
    param_types = dict(term.params)
    temp_types = dict(term.temporaries)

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
        sched = sched_map.get(callee_name, callee)
        callee_term = callee.term
        _r, w = _stage_rw_params(callee_term)
        stage_args: dict[str, Any] = {}
        for cparam, val in ev.bound.items():
            if isinstance(val, ProgramValue):
                stage_args[cparam] = val.name
                if cparam in w and val.name in param_types:
                    written_params.add(val.name)
            else:
                stage_args[cparam] = val
        stages.append(Stage(sched, args=stage_args, name=callee_name))

    inputs: dict[str, BufferSpec] = {}
    outputs: dict[str, BufferSpec] = {}
    for pname, ptype in term.params:
        if isinstance(ptype, ArrType):
            spec = BufferSpec(
                name=pname,
                shape=tuple(ptype.axes),
                dtype=_resolve_numpy_dtype(ptype.dtype),
                is_scalar=False,
            )
            if pname in written_params:
                outputs[pname] = spec
            else:
                inputs[pname] = spec
        else:
            inputs[pname] = BufferSpec(
                name=pname,
                dtype=_resolve_numpy_dtype(ptype),
                is_scalar=True,
            )

    buffers: dict[str, BufferSpec] = {}
    for tname, ttype in temp_types.items():
        buffers[tname] = BufferSpec(
            name=tname,
            shape=tuple(ttype.axes),
            dtype=_resolve_numpy_dtype(ttype.dtype),
            zero_init=(tname in made_zero),
        )

    return Pipeline(
        name or prog.__name__,
        stages,
        inputs=inputs,
        outputs=outputs,
        buffers=buffers,
        alignment=alignment,
        size_hints=size_hints,
    )


# }}}

# vim: foldmethod=marker
