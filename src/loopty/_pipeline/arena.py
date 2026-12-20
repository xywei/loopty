"""Whole-pipeline single-entrypoint lowering, scratch arena, and ISL slicing.

Internal implementation module for :mod:`loopty.pipeline`. All public and
backward-compatible symbols are re-exported by :mod:`loopty.pipeline`.
"""

from __future__ import annotations

import os
import subprocess
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status, fact_id
from pymbolic.mapper.substitutor import substitute

from loopty import idx

__all__ = [
    "ArenaAllocation",
    "ArenaPlan",
    "BufferSpec",
    "CompiledPipeline",
    "LoopStage",
    "Pipeline",
    "ScratchBuffer",
    "SliceRef",
    "SliceReport",
    "Stage",
    "compile_pipeline",
    "emit_pipeline_c",
    "pipeline_from_program",
]

# {{{ whole-pipeline single-entrypoint lowering & liveness-colored scratch arena


def _align_up_bytes(nbytes: int, alignment: int) -> int:
    """Round ``nbytes`` up to the next multiple of ``alignment``."""
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    return ((nbytes + alignment - 1) // alignment) * alignment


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


_SCRATCH_DEPRECATION_MSG = (
    "`ScratchBuffer` and `Pipeline(..., scratch=...)` are deprecated; "
    "internal buffers wired between stages are now inferred automatically "
    "(use `buffers=` with `BufferSpec` only when explicit overrides are needed)."
)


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
class ScratchBuffer:
    """Deprecated descriptor for an intermediate scratch buffer packed into the arena.

    .. deprecated::
        Internal buffers wired between stages are now inferred automatically.
        Use ``buffers=`` with :class:`BufferSpec` only when explicit overrides
        are needed.
    """

    name: str
    shape: tuple[Any, ...] = ()
    dtype: Any = None
    nbytes: int | None = None
    alignment: int | None = None
    zero_init: bool = False

    def __init__(
        self,
        name: str,
        shape: tuple[Any, ...] = (),
        dtype: Any = None,
        nbytes: int | None = None,
        alignment: int | None = None,
        zero_init: bool = False,
    ) -> None:
        warnings.warn(_SCRATCH_DEPRECATION_MSG, DeprecationWarning, stacklevel=2)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "nbytes", nbytes)
        object.__setattr__(self, "alignment", alignment)
        object.__setattr__(self, "zero_init", zero_init)


@dataclass(frozen=True)
class Stage:
    """One kernel/schedule stage in a :class:`Pipeline`.

    ``schedule`` may be a Loopty ``@kernel`` or ``Schedule``. ``args`` maps
    kernel parameter names to pipeline buffer/scalar names, literal numbers, or
    :class:`SliceRef` pointer offsets. Any kernel parameter omitted from
    ``args`` binds to the same-named pipeline buffer/scalar.
    """

    schedule: Any
    args: Mapping[str, Any] = field(default_factory=dict)
    name: str | None = None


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


def _eval_dim_expr(expr: Any, sizes: Mapping[str, int]) -> int:
    """Evaluate a symbolic or integer extent expression against ``sizes``."""
    import numbers

    if isinstance(expr, numbers.Integral):
        return int(expr)
    if isinstance(expr, str):
        if expr in sizes:
            return int(sizes[expr])
        try:
            return int(expr)
        except ValueError as exc:
            raise ValueError(
                f"cannot evaluate symbolic dimension {expr!r} without size binding"
            ) from exc
    from pymbolic import evaluate

    from loopty.lower import _plain

    try:
        val = evaluate(_plain(expr), dict(sizes))
    except Exception as exc:
        raise ValueError(
            f"cannot evaluate symbolic extent {expr!r} with sizes {dict(sizes)}"
        ) from exc
    return int(val)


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


def _scratch_to_buffer_spec(spec: ScratchBuffer, name: str | None = None) -> BufferSpec:
    """Convert a legacy :class:`ScratchBuffer` into a unified :class:`BufferSpec`."""
    return BufferSpec(
        name=name if name is not None else spec.name,
        shape=tuple(spec.shape),
        dtype=spec.dtype,
        is_scalar=False,
        nbytes=spec.nbytes,
        alignment=spec.alignment,
        zero_init=spec.zero_init,
    )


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
            elif isinstance(spec, ScratchBuffer):
                out[name] = _scratch_to_buffer_spec(spec, name=name)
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
            elif isinstance(item, ScratchBuffer):
                out[item.name] = _scratch_to_buffer_spec(item)
            elif isinstance(item, str):
                out[item] = BufferSpec(name=item)
            else:
                raise TypeError(f"unsupported buffer spec: {item!r}")
        return out
    raise TypeError(f"expected mapping or sequence of buffer specs, got {raw!r}")


def _normalize_scratch_specs(
    raw: Any,
) -> dict[str, BufferSpec]:
    """Normalize legacy ``scratch`` specs into unified :class:`BufferSpec`s."""
    return _normalize_buffer_specs(raw, allow_nbytes=True)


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
        scratch: Any = (),
        alignment: int = 64,
        size_hints: Mapping[str, int] | None = None,
    ) -> None:
        if scratch:
            warnings.warn(_SCRATCH_DEPRECATION_MSG, DeprecationWarning, stacklevel=2)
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
        legacy_scratch = _normalize_scratch_specs(scratch)

        overlap_bs = set(explicit_buffers) & set(legacy_scratch)
        if overlap_bs:
            raise ValueError(
                f"internal buffer(s) {sorted(overlap_bs)} specified in both "
                "buffers= and scratch="
            )
        io_overlap = set(explicit_buffers) & (
            set(self._input_specs) | set(self._output_specs)
        )
        if io_overlap:
            raise ValueError(
                f"buffer(s) {sorted(io_overlap)} are already declared in "
                "inputs=/outputs=; use buffers= only for internal arena buffers"
            )
        self._scratch_specs: dict[str, BufferSpec] = {
            **legacy_scratch,
            **explicit_buffers,
        }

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
                    if target not in self._buffer_shapes:
                        continue
                    existing_shape = self._buffer_shapes[target]
                    if off is None:
                        if len(existing_shape) != len(ptype.axes):
                            raise ValueError(
                                f"incompatible shape rank for buffer {target!r}: "
                                f"{existing_shape!r} "
                                f"(from {shape_source.get(target, 'spec')}) vs "
                                f"{tuple(ptype.axes)!r} "
                                f"(from stage {stage_label!r} param {pname!r})"
                            )
                        aligned_existing: tuple[Any, ...] | None = existing_shape
                    elif len(existing_shape) > len(ptype.axes):
                        # Stacked higher-rank buffer sliced along leading axis/axes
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
                if target is None or target in loop_vars or off is not None:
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
        dims_concrete = tuple(_eval_dim_expr(ax, sizes) for ax in spec.shape)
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
        intervals = self.liveness_intervals()

        # Evaluate sizes for every internal buffer
        entries: list[tuple[str, int, int, int, int, int, tuple[int, ...], Any]] = []
        naive_bytes = 0
        for name, spec in self._scratch_specs.items():
            nbytes, concrete_shape = self._scratch_nbytes(spec, merged_sizes)
            buf_align = max(align, spec.alignment or align)
            aligned_nbytes = _align_up_bytes(max(nbytes, 1), buf_align)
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
                    candidate = _align_up_bytes(end_b, buf_align)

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
                arena_bytes, _align_up_bytes(candidate + aligned_nbytes, align)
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
        return _prune_dead_slices(self, output_demand, size_hints=size_hints)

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
                slot_max = max(slot_max, _align_up_bytes(max(nbytes, 1), align))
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
                    target, off, lit = _binding_target(binding)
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
                    # Kernel-internal Scratch temporary promoted off the stack
                    ctype = _numpy_dtype_to_c(lp_arg.dtype.numpy_dtype)
                    shape = lp_arg.shape or (1,)
                    numel = 1
                    for d in shape:
                        numel *= int(d)
                    tmp_local = f"_tmp_s{flat.index}_{aname}"
                    body_lines.append(f"{indent}{ctype} {tmp_local}[{numel}];")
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
    program temporary into a liveness-colored :class:`ScratchBuffer`.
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


# {{{ Pass #1: ISL Backward Demand Slicing


@dataclass(frozen=True)
class SliceReport:
    """ISL backward demand-slicing report and formal equivalence certificate."""

    output_demand: dict[str, dict[str, tuple[int, int]]]
    pruned_stages: tuple[str, ...]
    peeled_loops: tuple[str, ...]
    preserved_stages: tuple[str, ...]
    stage_reductions: dict[str, float]
    flop_reduction_ratio: float
    facts: tuple[Fact, ...]

    @property
    def verified(self) -> bool:
        """True when every ISL equivalence fact is ``Status.DECIDED``."""
        return bool(self.facts) and all(f.status is Status.DECIDED for f in self.facts)

    def summary(self) -> str:
        """Compact summary of pruned stages, peeled loops, and FLOP reduction."""
        pct = 100.0 * self.flop_reduction_ratio
        peeled = (
            f", peeled=[{', '.join(self.peeled_loops)}]"
            if self.peeled_loops
            else ""
        )
        return (
            f"SliceReport(pruned={len(self.pruned_stages)}, "
            f"preserved={len(self.preserved_stages)}{peeled}, "
            f"flop_reduction={pct:.1f}%, verified={self.verified})"
        )


def _isl_param_prefix(params: Sequence[str]) -> str:
    return f"[{', '.join(params)}] -> " if params else ""


def _shape_dim_to_isl(expr: Any, size_map: Mapping[str, str]) -> str | None:
    import numbers

    if isinstance(expr, numbers.Integral) and not isinstance(expr, bool):
        return str(int(expr))
    if isinstance(expr, str):
        return size_map.get(expr, expr)
    if isinstance(expr, prim.Variable):
        return size_map.get(expr.name, expr.name)
    try:
        rendered = idx.isl_expr(expr)
    except Exception:  # noqa: BLE001
        return None
    if not size_map:
        return rendered
    import re

    for k, v in size_map.items():
        rendered = re.sub(rf"\b{re.escape(k)}\b", v, rendered)
    return rendered


def _full_buffer_isl_set(
    shape: tuple[Any, ...],
    params: Sequence[str],
    size_map: Mapping[str, str] | None = None,
) -> isl.Set:
    """Build the full ISL index set ``{ [c0, ..., c_{R-1}] : 0 <= c_i < dim_i }``."""
    smap = size_map or {}
    rank = len(shape)
    if rank == 0:
        return isl.Set(f"{_isl_param_prefix(params)}{{ [] }}")
    coords = [f"_c{i}" for i in range(rank)]
    conds: list[str] = []
    for i, dim_expr in enumerate(shape):
        conds.append(f"0 <= _c{i}")
        dim_s = _shape_dim_to_isl(dim_expr, smap)
        if dim_s is not None:
            conds.append(f"_c{i} < {dim_s}")
    return isl.Set(
        f"{_isl_param_prefix(params)}{{ [{', '.join(coords)}] : "
        f"{' and '.join(conds)} }}"
    )


def _empty_buffer_isl_set(rank: int, params: Sequence[str]) -> isl.Set:
    coords = ", ".join(f"_c{i}" for i in range(rank))
    return isl.Set(f"{_isl_param_prefix(params)}{{ [{coords}] : 1 = 0 }}")


def _align_sets(a: isl.Set, b: isl.Set) -> tuple[isl.Set, isl.Set]:
    a2 = a.align_params(b.get_space())
    b2 = b.align_params(a2.get_space())
    return a2, b2


def _union_demands(a: isl.Set | None, b: isl.Set) -> isl.Set:
    if a is None:
        return b
    a2, b2 = _align_sets(a, b)
    return a2.union(b2).coalesce()


def _resolve_demand_axis(
    pipeline: Pipeline,
    buf_name: str,
    axis_key: str | int,
) -> int:
    """Resolve an axis name (symbol or iname) or integer index on ``buf_name``."""
    shape = pipeline._buffer_shapes.get(buf_name, ())
    rank = len(shape)
    if isinstance(axis_key, int) and not isinstance(axis_key, bool):
        if 0 <= axis_key < rank:
            return axis_key
        raise ValueError(
            f"axis index {axis_key} out of range for buffer {buf_name!r} "
            f"(rank {rank})"
        )
    key = str(axis_key).strip()
    key_lo = key.lower()

    # 1. Exact or case-insensitive match on symbolic dimension name
    for i, dim_expr in enumerate(shape):
        dname = dim_expr.name if isinstance(dim_expr, prim.Variable) else str(dim_expr)
        if dname == key or dname.lower() == key_lo:
            return i

    # 2. Match against loop iname indexing that axis in stages writing buf_name
    for flat in pipeline._flat_stages:
        if buf_name not in flat.written_buffers:
            continue
        term = flat.term
        bound_params = {
            pname
            for pname, binding in flat.resolved_args.items()
            if _binding_target(binding)[0] == buf_name
        }
        for stmt in term.stmts:
            if stmt.assignee.array not in bound_params:
                continue
            for i, sub_expr in enumerate(stmt.assignee.indices):
                sname = (
                    sub_expr.name
                    if isinstance(sub_expr, prim.Variable)
                    else getattr(sub_expr, "name", str(sub_expr))
                )
                if sname == key or sname.lower() == key_lo:
                    return i

    # 3. Common token/sequence axis aliases map to axis 0 on >= 1D buffers
    if rank >= 1 and key_lo in ("t", "seq", "token", "row", "b", "batch"):
        return 0

    raise ValueError(
        f"cannot resolve demand axis {axis_key!r} on buffer {buf_name!r} "
        f"with shape {shape!r}"
    )


def _build_access_map(
    domain: isl.Set,
    inames: Sequence[str],
    indices: Sequence[Any],
    arr_shape: tuple[Any, ...],
    stage_size_map: Mapping[str, str],
    global_params: Sequence[str],
) -> isl.Map:
    """Build an exact ISL map ``{ [inames...] -> [_c0, ..., _c_{R-1}] }``.

    Non-affine index dimensions fall back conservatively to ``0 <= _c_k < dim_k``
    so backward demand propagation never under-approximates required cells.
    """
    import re

    dom_params = list(domain.get_var_names(isl.dim_type.param))
    mapped_dom = domain
    # Rename symbolic stage-local parameters into canonical pipeline names and
    # fix concrete integer-bound stage parameters (e.g. D -> 8) so ISL exact
    # overwrite/closure checks know the concrete extent.
    if stage_size_map:
        ctx = mapped_dom.get_ctx()
        to_fix: list[tuple[int, str]] = []
        for d_idx, pname in enumerate(dom_params):
            mapped = stage_size_map.get(pname, pname)
            if mapped != pname and mapped.isidentifier():
                if mapped not in dom_params:
                    mapped_dom = mapped_dom.set_dim_name(
                        isl.dim_type.param, d_idx, mapped
                    )
            elif mapped.isdigit():
                to_fix.append((d_idx, mapped))
        for d_idx, num_s in reversed(to_fix):
            mapped_dom = mapped_dom.fix_val(
                isl.dim_type.param, d_idx, isl.Val.read_from_str(ctx, num_s)
            ).project_out(isl.dim_type.param, d_idx, 1)

    all_params = list(dict.fromkeys([
        *global_params,
        *mapped_dom.get_var_names(isl.dim_type.param),
    ]))
    rank = len(indices)
    in_vars = ", ".join(inames)
    out_vars = ", ".join(f"_c{i}" for i in range(rank))
    conds: list[str] = []

    for i, idx_expr in enumerate(indices):
        affine_s: str | None = None
        try:
            affine_s = idx.isl_expr(idx_expr)
            if stage_size_map:
                for k, v in stage_size_map.items():
                    if k != v and k not in inames:
                        affine_s = re.sub(rf"\b{re.escape(k)}\b", v, affine_s)
        except Exception:  # noqa: BLE001
            affine_s = None

        if affine_s is not None:
            conds.append(f"_c{i} = ({affine_s})")
        else:
            conds.append(f"0 <= _c{i}")
            if i < len(arr_shape):
                dim_s = _shape_dim_to_isl(arr_shape[i], stage_size_map)
                if dim_s is not None:
                    conds.append(f"_c{i} < {dim_s}")

    cond_str = " and ".join(conds) if conds else "1 = 1"
    raw_map = isl.Map(
        f"{_isl_param_prefix(all_params)}{{ [{in_vars}] -> [{out_vars}] : "
        f"{cond_str} }}"
    )
    dom_aligned = mapped_dom.align_params(raw_map.get_space())
    raw_aligned = raw_map.align_params(dom_aligned.get_space())
    return raw_aligned.intersect_domain(dom_aligned).coalesce()


def _rename_domain_to_stage_params(
    dom: isl.Set,
    orig_domain: isl.Set,
    stage_size_map: Mapping[str, str],
) -> tuple[isl.Set, bool]:
    """Map canonical pipeline params back to ``orig_domain``'s parameter names.

    Returns ``(needed_stage, is_narrowed)`` where ``needed_stage`` is guaranteed
    to be a convex ``isl.Set`` subset of ``orig_domain`` and redundant concrete
    parameter bounds (e.g. ``d <= 7`` when ``D = 8``) are simplified away via
    ISL ``gist``.
    """
    rev_map: dict[str, str] = {}
    orig_params = list(orig_domain.get_var_names(isl.dim_type.param))
    orig_param_set = set(orig_params)
    concrete_eqs: list[str] = []
    for stage_p, canon_p in stage_size_map.items():
        if stage_p not in orig_param_set:
            continue
        if canon_p != stage_p and canon_p.isidentifier():
            rev_map[canon_p] = stage_p
        elif canon_p.isdigit():
            concrete_eqs.append(f"{stage_p} = {canon_p}")

    cur = dom
    if rev_map:
        cur_params = list(cur.get_var_names(isl.dim_type.param))
        for d_idx, pname in enumerate(cur_params):
            target = rev_map.get(pname)
            if target is not None and target not in cur_params:
                cur = cur.set_dim_name(isl.dim_type.param, d_idx, target)
    # Project out any extra pipeline parameters not present in orig_domain
    cur_params = list(cur.get_var_names(isl.dim_type.param))
    for d_idx in range(len(cur_params) - 1, -1, -1):
        if cur_params[d_idx] not in orig_param_set:
            cur = cur.project_out(isl.dim_type.param, d_idx, 1)
    cur = cur.align_params(orig_domain.get_space())
    orig_aligned = orig_domain.align_params(cur.get_space())
    raw_needed = orig_aligned.intersect(cur).coalesce()

    if concrete_eqs:
        inames = list(orig_aligned.get_var_names(isl.dim_type.set))
        p_list = list(orig_aligned.get_var_names(isl.dim_type.param))
        eq_ctx = isl.Set(
            f"{_isl_param_prefix(p_list)}{{ [{', '.join(inames)}] : "
            f"{' and '.join(concrete_eqs)} }}"
        )
        eq_ctx = eq_ctx.align_params(orig_aligned.get_space())
        base_under = orig_aligned.intersect(eq_ctx).coalesce()
        needed_under = raw_needed.intersect(eq_ctx).coalesce()
        if base_under.is_subset(needed_under):
            return orig_domain, False
        if needed_under.is_empty():
            return raw_needed.intersect(orig_aligned.complement()), True
        delta = needed_under.gist(base_under).coalesce()
        needed_stage = orig_aligned.intersect(delta).coalesce()
    else:
        if orig_aligned.is_subset(raw_needed):
            return orig_domain, False
        needed_stage = raw_needed

    # Loopy requires each statement domain to be a single convex BasicSet.
    # simple_hull() is an exact superset (preserving output equivalence).
    if not needed_stage.is_empty() and len(needed_stage.get_basic_sets()) > 1:
        hull = isl.Set.from_basic_set(needed_stage.simple_hull())
        needed_stage = orig_aligned.intersect(hull).coalesce()
        if orig_aligned.is_subset(needed_stage):
            return orig_domain, False

    return needed_stage, True


def _narrow_expr_reductions(
    expr: Any,
    stmt_inames: tuple[str, ...],
    needed_dom: isl.Set,
) -> Any:
    """Intersect outer dimensions of every :class:`Reduction` inside ``expr``."""
    from dataclasses import replace as dc_replace

    from loopty.term import Reduction

    n_outer = len(stmt_inames)

    def _visit(node: Any) -> Any:
        if node is None:
            return None
        if isinstance(node, Reduction):
            new_body = _visit(node.body)
            rdom = node.domain
            n_total = rdom.dim(isl.dim_type.set)
            n_red = n_total - n_outer
            if n_red >= 0:
                ext = needed_dom
                if n_red > 0:
                    ext = ext.insert_dims(isl.dim_type.set, n_outer, n_red)
                    rnames = list(rdom.get_var_names(isl.dim_type.set))
                    for idx_d in range(n_total):
                        ext = ext.set_dim_name(isl.dim_type.set, idx_d, rnames[idx_d])
                ext, rdom_a = _align_sets(ext, rdom)
                new_rdom = rdom_a.intersect(ext).coalesce()
            else:
                new_rdom = rdom
            new_outer = node.outer
            if new_outer is not None and new_outer.dim(isl.dim_type.set) == n_outer:
                o_a, n_a = _align_sets(new_outer, needed_dom)
                new_outer = o_a.intersect(n_a).coalesce()
            return dc_replace(
                node, domain=new_rdom, outer=new_outer, body=new_body
            )
        if hasattr(node, "children"):
            new_children = tuple(_visit(c) for c in node.children)
            if any(
                nc is not oc
                for nc, oc in zip(new_children, node.children, strict=True)
            ):
                return type(node)(new_children)
            return node
        if isinstance(node, prim.Call):
            new_params = tuple(_visit(p) for p in node.parameters)
            if any(
                np_ is not op_
                for np_, op_ in zip(new_params, node.parameters, strict=True)
            ):
                return prim.Call(node.function, new_params)
            return node
        if isinstance(node, prim.Quotient | prim.FloorDiv | prim.Remainder):
            n = _visit(node.numerator)
            d = _visit(node.denominator)
            if n is not node.numerator or d is not node.denominator:
                return type(node)(n, d)
            return node
        if isinstance(node, prim.Power):
            b = _visit(node.base)
            e = _visit(node.exponent)
            if b is not node.base or e is not node.exponent:
                return prim.Power(b, e)
            return node
        if isinstance(node, prim.If):
            c = _visit(node.condition)
            t = _visit(node.then)
            e = _visit(node.else_)
            if c is not node.condition or t is not node.then or e is not node.else_:
                return prim.If(c, t, e)
            return node
        return node

    return _visit(expr)


def _estimate_domain_points(
    dom: isl.Set,
    hints: Mapping[str, int],
    *,
    default_sym: int = 16,
) -> float:
    """Estimate the integer point count of an ISL set using ``hints``."""
    if dom.is_empty():
        return 0.0
    s = dom
    ctx = s.get_ctx()
    pnames = list(s.get_var_names(isl.dim_type.param))
    for p_idx, pname in enumerate(pnames):
        val = hints.get(pname, default_sym)
        s = s.fix_val(
            isl.dim_type.param, p_idx, isl.Val.read_from_str(ctx, str(int(val)))
        )
    if s.is_empty():
        return 0.0
    total = 1.0
    for d in range(s.dim(isl.dim_type.set)):
        lo_v = s.dim_min_val(d)
        hi_v = s.dim_max_val(d)
        if lo_v.is_int() and hi_v.is_int():
            ext = max(0, int(hi_v.to_python()) - int(lo_v.to_python()) + 1)
            total *= float(ext)
        else:
            total *= float(default_sym)
    return total


def _estimate_term_work(
    term: Any,
    hints: Mapping[str, int],
    stage_size_map: Mapping[str, str],
) -> float:
    """Estimate total iteration-weighted work of ``term`` under ``hints``."""
    from loopty.term import Reduction

    eff_hints: dict[str, int] = dict(hints)
    for stage_p, canon_p in stage_size_map.items():
        if canon_p in hints:
            eff_hints[stage_p] = hints[canon_p]
        elif canon_p.isdigit():
            eff_hints[stage_p] = int(canon_p)

    total = 0.0
    for stmt in term.stmts:
        pts = _estimate_domain_points(stmt.domain, eff_hints)
        if pts <= 0.0:
            continue
        # Multiply by any reduction inner volume
        red_vol = 0.0
        stack = [stmt.expr]
        while stack:
            cur = stack.pop()
            if cur is None or isinstance(cur, int | float | bool | str):
                continue
            if isinstance(cur, Reduction):
                rpts = _estimate_domain_points(cur.domain, eff_hints)
                red_vol += rpts
                continue
            if hasattr(cur, "children"):
                stack.extend(cur.children)
            elif isinstance(cur, prim.Call):
                stack.extend(cur.parameters)
            elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
                stack.append(cur.numerator)
                stack.append(cur.denominator)
        total += red_vol if red_vol > 0.0 else pts
    return total


def _substitute_loop_var_in_stage(
    stage: Stage,
    var: str,
    replacement: str,
) -> Stage:
    """Replace ``var`` in ``SliceRef`` offsets of ``stage`` with ``replacement``."""
    import re

    pat = re.compile(rf"\b{re.escape(var)}\b")
    new_args: dict[str, Any] = {}
    for pname, val in stage.args.items():
        if isinstance(val, SliceRef):
            off_s = str(val.offset)
            new_off = pat.sub(f"({replacement})", off_s)
            new_args[pname] = SliceRef(val.buffer, new_off)
        elif isinstance(val, str) and pat.search(val):
            new_args[pname] = pat.sub(f"({replacement})", val)
        else:
            new_args[pname] = val
    return Stage(stage.schedule, args=new_args, name=stage.name)


def _substitute_loop_var_in_nodes(
    nodes: Sequence[Stage | LoopStage],
    var: str,
    replacement: str,
) -> tuple[Stage | LoopStage, ...]:
    out: list[Stage | LoopStage] = []
    for node in nodes:
        if isinstance(node, LoopStage):
            out.append(
                LoopStage(
                    node.var,
                    node.count,
                    _substitute_loop_var_in_nodes(node.stages, var, replacement),
                    name=node.name,
                )
            )
        else:
            out.append(_substitute_loop_var_in_stage(node, var, replacement))
    return tuple(out)


def _slice_single_stage(
    stage: Stage,
    demands: dict[str, isl.Set],
    *,
    stage_size_map: Mapping[str, str],
    buffer_shapes: Mapping[str, tuple[Any, ...]],
    global_params: Sequence[str],
    hints: Mapping[str, int],
    slice_tag: str,
) -> tuple[Stage, dict[str, isl.Set], bool, bool, float, float]:
    """Apply exact ISL backward demand slicing to one ``Stage``.

    Returns ``(new_stage, new_demands, was_pruned, equiv_verified, orig_work,
    new_work)``.
    """
    from dataclasses import replace as dc_replace

    from loopty.flow import statement_accesses
    from loopty.schedule import Schedule
    from loopty.term import ArrType

    term = _stage_term(stage)
    param_to_buf: dict[str, tuple[str, bool]] = {}
    for pname, ptype in term.params:
        if not isinstance(ptype, ArrType):
            continue
        binding = stage.args.get(pname, pname)
        target, off, lit = _binding_target(binding)
        if target is not None and lit is None:
            param_to_buf[pname] = (target, off is not None)

    orig_work = _estimate_term_work(term, hints, stage_size_map)
    new_demands = dict(demands)

    # Track kernel-local temporary demands (backward across statements in term)
    local_temp_names = {tname for tname, _ in term.temporaries}
    local_temp_demands: dict[str, isl.Set] = {}

    new_stmts_rev: list[Any] = []
    any_narrowed = False
    all_equiv = True
    stage_read_demands: dict[str, isl.Set] = {}
    stage_overwritten: dict[str, isl.Set] = {}

    for stmt in reversed(term.stmts):
        assignee_arr = stmt.assignee.array
        arr_type = term.array_types.get(assignee_arr)
        arr_shape = tuple(arr_type.axes) if isinstance(arr_type, ArrType) else ()

        # Determine demanded cells on stmt.assignee.array
        is_local = assignee_arr in local_temp_names
        if is_local:
            dem = local_temp_demands.get(assignee_arr)
            if dem is None:
                dem = _empty_buffer_isl_set(len(stmt.assignee.indices), global_params)
            pipe_buf = None
            has_offset = False
        elif assignee_arr in param_to_buf:
            pipe_buf, has_offset = param_to_buf[assignee_arr]
            if has_offset:
                dem = _full_buffer_isl_set(arr_shape, global_params, stage_size_map)
            else:
                dem = new_demands.get(pipe_buf)
                if dem is None:
                    # Buffer not demanded downstream -> empty demand
                    dem = _empty_buffer_isl_set(
                        len(stmt.assignee.indices), global_params
                    )
        else:
            pipe_buf = None
            has_offset = False
            dem = _full_buffer_isl_set(arr_shape, global_params, stage_size_map)

        w_map = _build_access_map(
            stmt.domain,
            stmt.inames,
            stmt.assignee.indices,
            arr_shape,
            stage_size_map,
            global_params,
        )
        dem_aligned = dem.align_params(w_map.get_space())
        w_aligned = w_map.align_params(dem_aligned.get_space())
        w_demanded = w_aligned.intersect_range(dem_aligned)
        needed_canon = w_demanded.domain().coalesce()

        needed_stage, stmt_narrowed = _rename_domain_to_stage_params(
            needed_canon, stmt.domain, stage_size_map
        )

        # Formal ISL equivalence check on the demanded output cells:
        # W_narrow.intersect_range(D) == W_orig.intersect_range(D)
        w_narrow = w_aligned.intersect_domain(
            needed_canon.align_params(w_aligned.get_space())
        )
        if not w_narrow.intersect_range(dem_aligned).is_equal(w_demanded):
            all_equiv = False

        if stmt_narrowed:
            any_narrowed = True
            new_loop_dom = None
            if stmt.loop_domain is not None:
                a_ld, a_ns = _align_sets(stmt.loop_domain, needed_stage)
                new_loop_dom = a_ld.intersect(a_ns).coalesce()
            new_expr = _narrow_expr_reductions(stmt.expr, stmt.inames, needed_stage)
            new_stmt = dc_replace(
                stmt,
                domain=needed_stage,
                loop_domain=new_loop_dom,
                expr=new_expr,
            )
        else:
            new_stmt = stmt

        new_stmts_rev.append(new_stmt)

        # Track cells cleanly overwritten (kind == "write") vs accumulated ("acc")
        if pipe_buf is not None and not has_offset and stmt.kind == "assign":
            stage_overwritten[pipe_buf] = _union_demands(
                stage_overwritten.get(pipe_buf), w_narrow.range()
            )
        elif is_local and stmt.kind == "assign":
            cur_ld = local_temp_demands.get(assignee_arr)
            if cur_ld is not None:
                a_c, a_w = _align_sets(cur_ld, w_narrow.range())
                local_temp_demands[assignee_arr] = a_c.subtract(a_w).coalesce()

        # Propagate read demands backward through ISL read relations
        if needed_stage.is_empty():
            continue

        for acc_arr, acc_indices, acc_kind, acc_inames, acc_dom in statement_accesses(
            stmt, term
        ):
            if acc_kind == "write":
                continue
            r_type = term.array_types.get(acc_arr)
            r_shape = tuple(r_type.axes) if isinstance(r_type, ArrType) else ()
            # Restrict acc_dom's prefix (stmt.inames) to needed_stage
            n_outer = len(stmt.inames)
            n_total = acc_dom.dim(isl.dim_type.set)
            n_extra = n_total - n_outer
            if n_extra >= 0:
                ext = needed_stage
                if n_extra > 0:
                    ext = ext.insert_dims(isl.dim_type.set, n_outer, n_extra)
                    anames = list(acc_dom.get_var_names(isl.dim_type.set))
                    for d_i in range(n_total):
                        ext = ext.set_dim_name(isl.dim_type.set, d_i, anames[d_i])
                ext_a, adom_a = _align_sets(ext, acc_dom)
                restricted_dom = adom_a.intersect(ext_a).coalesce()
            else:
                restricted_dom = acc_dom

            r_map = _build_access_map(
                restricted_dom,
                acc_inames,
                acc_indices,
                r_shape,
                stage_size_map,
                global_params,
            )
            r_cells = r_map.range().coalesce()

            if acc_arr in local_temp_names:
                local_temp_demands[acc_arr] = _union_demands(
                    local_temp_demands.get(acc_arr), r_cells
                )
            elif acc_arr in param_to_buf:
                r_buf, r_off = param_to_buf[acc_arr]
                if r_off:
                    full_r = _full_buffer_isl_set(
                        buffer_shapes.get(r_buf, r_shape), global_params
                    )
                    stage_read_demands[r_buf] = _union_demands(
                        stage_read_demands.get(r_buf), full_r
                    )
                else:
                    stage_read_demands[r_buf] = _union_demands(
                        stage_read_demands.get(r_buf), r_cells
                    )

    # Update live demands before this stage: (D \ overwritten) U reads
    for buf_name, written_cells in stage_overwritten.items():
        prev = new_demands.get(buf_name)
        if prev is not None:
            a_p, a_w = _align_sets(prev, written_cells)
            rem = a_p.subtract(a_w).coalesce()
            if rem.is_empty():
                new_demands.pop(buf_name, None)
            else:
                new_demands[buf_name] = rem

    for buf_name, read_cells in stage_read_demands.items():
        if not read_cells.is_empty():
            new_demands[buf_name] = _union_demands(
                new_demands.get(buf_name), read_cells
            )

    if not any_narrowed:
        return stage, new_demands, False, all_equiv, orig_work, orig_work

    new_stmts = tuple(reversed(new_stmts_rev))
    new_term = dc_replace(
        term,
        name=f"{term.name}_{slice_tag}",
        stmts=new_stmts,
    )
    new_work = _estimate_term_work(new_term, hints, stage_size_map)
    orig_target = getattr(stage.schedule, "target", "c")
    new_sched = Schedule(new_term, target=orig_target)
    new_stage = Stage(
        new_sched,
        args=dict(stage.args),
        name=stage.name or term.name,
    )
    return new_stage, new_demands, True, all_equiv, orig_work, new_work


def _demands_subset(
    sub: Mapping[str, isl.Set],
    sup: Mapping[str, isl.Set],
) -> bool:
    for buf, s_set in sub.items():
        if s_set.is_empty():
            continue
        p_set = sup.get(buf)
        if p_set is None:
            return False
        a_s, a_p = _align_sets(s_set, p_set)
        if not a_s.is_subset(a_p):
            return False
    return True


def _prune_dead_slices(
    pipeline: Pipeline,
    output_demand: Mapping[str, Mapping[str | int, tuple[int, int] | int]],
    *,
    size_hints: Mapping[str, int] | None = None,
) -> tuple[Pipeline, SliceReport]:
    """Core ISL backward demand-slicing driver for :class:`Pipeline`."""
    hints = {**pipeline.size_hints, **(size_hints or {})}
    global_params = list(pipeline.size_params)

    # Normalize output_demand and construct initial ISL demand sets
    normalized_demand: dict[str, dict[str, tuple[int, int]]] = {}
    demands: dict[str, isl.Set] = {}

    # Seed unmentioned outputs as full-domain demanded
    for out_name in pipeline.outputs:
        shape = pipeline._buffer_shapes.get(out_name, ())
        demands[out_name] = _full_buffer_isl_set(shape, global_params)

    for buf_name, axis_map in output_demand.items():
        if buf_name not in pipeline._buffer_shapes:
            raise ValueError(
                f"output_demand references unknown pipeline buffer {buf_name!r}"
            )
        shape = pipeline._buffer_shapes[buf_name]
        rank = len(shape)
        base_set = _full_buffer_isl_set(shape, global_params)
        norm_axes: dict[str, tuple[int, int]] = {}
        for ax_key, spec_val in axis_map.items():
            ax_idx = _resolve_demand_axis(pipeline, buf_name, ax_key)
            if isinstance(spec_val, int) and not isinstance(spec_val, bool):
                lo, hi = int(spec_val), int(spec_val) + 1
            elif (
                isinstance(spec_val, tuple | list)
                and len(spec_val) == 2
                and all(
                    isinstance(v, int) and not isinstance(v, bool) for v in spec_val
                )
            ):
                lo, hi = int(spec_val[0]), int(spec_val[1])
            else:
                raise ValueError(
                    f"invalid slice spec {spec_val!r} for {buf_name}[{ax_key!r}]; "
                    "expected int or (lo, hi)"
                )
            if lo < 0 or hi <= lo:
                raise ValueError(
                    f"invalid slice bounds ({lo}, {hi}) for {buf_name}[{ax_key!r}]"
                )
            norm_axes[str(ax_key)] = (lo, hi)
            coords = ", ".join(f"_c{i}" for i in range(rank))
            slice_set = isl.Set(
                f"{_isl_param_prefix(global_params)}{{ [{coords}] : "
                f"{lo} <= _c{ax_idx} < {hi} }}"
            )
            base_set, slice_set = _align_sets(base_set, slice_set)
            base_set = base_set.intersect(slice_set).coalesce()
        normalized_demand[buf_name] = norm_axes
        demands[buf_name] = base_set

    # Map each Stage object id to its stage_size_map from pipeline analysis
    stage_smap_by_id: dict[int, dict[str, str]] = {}
    for flat in pipeline._flat_stages:
        stage_smap_by_id[id(flat.stage)] = pipeline._stage_size_maps[flat.index]

    pruned_stages: list[str] = []
    preserved_stages: list[str] = []
    peeled_loops: list[str] = []
    stage_reductions: dict[str, float] = {}
    total_orig_work = 0.0
    total_new_work = 0.0
    all_verified = True
    slice_counter = [0]

    def _stage_label(st: Stage) -> str:
        return st.name or _stage_term(st).name

    def _walk_seq(
        nodes: Sequence[Stage | LoopStage],
        cur_demands: dict[str, isl.Set],
        *,
        multiplier: float = 1.0,
    ) -> tuple[list[Stage | LoopStage], dict[str, isl.Set]]:
        nonlocal total_orig_work, total_new_work, all_verified
        out_rev: list[Stage | LoopStage] = []
        d = dict(cur_demands)

        for node in reversed(nodes):
            if isinstance(node, LoopStage):
                loop_count = (
                    int(node.count)
                    if isinstance(node.count, int)
                    else int(hints.get(str(node.count), 4))
                )
                loop_label = node.name or f"loop:{node.var}"
                if loop_count <= 0:
                    out_rev.append(node)
                    continue

                # Try slicing the final iteration of the loop
                last_expr = (
                    str(node.count - 1)
                    if isinstance(node.count, int)
                    else f"{node.count} - 1"
                )
                peeled_body = _substitute_loop_var_in_nodes(
                    node.stages, node.var, last_expr
                )
                # Preserve size maps for peeled copies
                for orig_s, peeled_s in zip(node.stages, peeled_body, strict=True):
                    if isinstance(orig_s, Stage) and isinstance(peeled_s, Stage):
                        stage_smap_by_id[id(peeled_s)] = stage_smap_by_id.get(
                            id(orig_s), {}
                        )

                snap_pruned = len(pruned_stages)
                snap_orig = total_orig_work
                snap_new = total_new_work
                peeled_nodes, d_before_last = _walk_seq(
                    peeled_body, d, multiplier=multiplier
                )
                peeled_any = len(pruned_stages) > snap_pruned

                if not peeled_any:
                    # Nothing inside the loop could be narrowed; keep whole loop intact
                    # Account for remaining (loop_count - 1) iterations
                    iter_work = total_orig_work - snap_orig
                    total_orig_work += iter_work * max(0, loop_count - 1)
                    total_new_work += iter_work * max(0, loop_count - 1)
                    out_rev.append(node)
                    d = d_before_last
                    continue

                # Check if backward demand on loop-carried (written) buffers
                # stayed closed (d_before_last[b] <= d[b]): read-only inputs
                # like weight tensors do not break iteration-level closure.
                loop_written: set[str] = set()
                _lstack: list[Stage | LoopStage] = list(node.stages)
                while _lstack:
                    _ln = _lstack.pop()
                    if isinstance(_ln, LoopStage):
                        _lstack.extend(_ln.stages)
                    else:
                        _lt = _stage_term(_ln)
                        _, _lw = _stage_rw_params(_lt)
                        for _wp in _lw:
                            _bt, _, _ = _binding_target(_ln.args.get(_wp, _wp))
                            if _bt is not None:
                                loop_written.add(_bt)
                loop_carried_before = {
                    b: s for b, s in d_before_last.items() if b in loop_written
                }
                if _demands_subset(loop_carried_before, d):
                    # Re-slice original body (keeping node.var in SliceRefs!)
                    pruned_stages[snap_pruned:] = []
                    total_orig_work = snap_orig
                    total_new_work = snap_new
                    narrowed_body, d_all = _walk_seq(
                        node.stages, d, multiplier=multiplier * loop_count
                    )
                    out_rev.append(
                        LoopStage(
                            node.var,
                            node.count,
                            narrowed_body,
                            name=node.name,
                        )
                    )
                    d = d_all
                    continue

                # Cross-token mixing inside loop! Peel ONLY the final iteration
                # and keep earlier 0 .. count-2 iterations running full-sequence!
                peeled_loops.append(loop_label)
                # Append peeled final iteration first (since out_rev is reversed)
                for pn in reversed(peeled_nodes):
                    out_rev.append(pn)

                if isinstance(node.count, int):
                    if node.count > 1:
                        earlier_loop = LoopStage(
                            node.var,
                            node.count - 1,
                            node.stages,
                            name=node.name,
                        )
                        out_rev.append(earlier_loop)
                        # Account for earlier full iterations' work
                        iter_orig = total_orig_work - snap_orig
                        total_orig_work += iter_orig * (node.count - 1)
                        total_new_work += iter_orig * (node.count - 1)
                else:
                    earlier_loop = LoopStage(
                        node.var,
                        f"{node.count} - 1",
                        node.stages,
                        name=node.name,
                    )
                    out_rev.append(earlier_loop)
                    iter_orig = total_orig_work - snap_orig
                    rem = max(0, loop_count - 1)
                    total_orig_work += iter_orig * rem
                    total_new_work += iter_orig * rem

                # Propagate full demand from earlier iterations backward
                d_prev = dict(d_before_last)
                for st in reversed(node.stages):
                    if isinstance(st, Stage):
                        smap = stage_smap_by_id.get(id(st), {})
                        _st_t = _stage_term(st)
                        r_p, _w_p = _stage_rw_params(_st_t)
                        for rp in r_p:
                            b_t, _off, _lit = _binding_target(st.args.get(rp, rp))
                            if b_t is not None and b_t in pipeline._buffer_shapes:
                                d_prev[b_t] = _union_demands(
                                    d_prev.get(b_t),
                                    _full_buffer_isl_set(
                                        pipeline._buffer_shapes[b_t],
                                        global_params,
                                        smap,
                                    ),
                                )
                d = d_prev
                continue

            # Regular Stage
            smap = stage_smap_by_id.get(id(node), {})
            tag = f"s{slice_counter[0]}"
            slice_counter[0] += 1
            new_stage, d_next, was_pruned, eq_ok, ow, nw = _slice_single_stage(
                node,
                d,
                stage_size_map=smap,
                buffer_shapes=pipeline._buffer_shapes,
                global_params=global_params,
                hints=hints,
                slice_tag=tag,
            )
            all_verified = all_verified and eq_ok
            total_orig_work += ow * multiplier
            total_new_work += nw * multiplier
            lbl = _stage_label(node)
            if was_pruned:
                pruned_stages.append(lbl)
                stage_reductions[lbl] = (1.0 - nw / ow) if ow > 0.0 else 0.0
            else:
                preserved_stages.append(lbl)
                stage_reductions.setdefault(lbl, 0.0)
            out_rev.append(new_stage)
            d = d_next

        out_rev.reverse()
        return out_rev, d

    new_stages, _final_demands = _walk_seq(pipeline.stages, demands)

    # Preserve input, output, and internal buffer declarations on the sliced pipeline
    pruned_pipeline = Pipeline(
        f"{pipeline.name}_sliced",
        new_stages,
        inputs=dict(pipeline._input_specs),
        outputs=dict(pipeline._output_specs),
        buffers=dict(pipeline._scratch_specs),
        alignment=pipeline.alignment,
        size_hints=dict(hints),
    )

    flop_red = (
        max(0.0, min(1.0, 1.0 - total_new_work / total_orig_work))
        if total_orig_work > 0.0
        else 0.0
    )

    demand_desc = ", ".join(
        f"{buf}[{', '.join(f'{ax}={lo}:{hi}' for ax, (lo, hi) in axes.items())}]"
        for buf, axes in normalized_demand.items()
    )
    fact = Fact(
        id=fact_id("demand-slice", pipeline.name, detail=demand_desc or "full"),
        kind="demand-slice",
        statement=(
            f"pipeline {pipeline.name!r} backward demand slice on {demand_desc} "
            f"preserves exact output equivalence on every demanded cell "
            f"(pruned {len(pruned_stages)} stage(s), "
            f"FLOP reduction {100.0 * flop_red:.1f}%)"
        ),
        term=None,
        status=Status.DECIDED if all_verified else Status.REFUTED,
        decided_by="isl",
        provenance={
            "pipeline": pipeline.name,
            "output_demand": normalized_demand,
            "pruned_stages": list(reversed(pruned_stages)),
            "peeled_loops": list(reversed(peeled_loops)),
            "preserved_stages": list(reversed(preserved_stages)),
            "flop_reduction_ratio": flop_red,
            "orig_work": total_orig_work,
            "pruned_work": total_new_work,
        },
        owner=pipeline.name,
    )

    report = SliceReport(
        output_demand=normalized_demand,
        pruned_stages=tuple(reversed(pruned_stages)),
        peeled_loops=tuple(reversed(peeled_loops)),
        preserved_stages=tuple(reversed(preserved_stages)),
        stage_reductions=stage_reductions,
        flop_reduction_ratio=flop_red,
        facts=(fact,),
    )
    return pruned_pipeline, report


# }}}

# vim: foldmethod=marker
