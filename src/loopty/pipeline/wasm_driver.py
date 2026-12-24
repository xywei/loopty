"""Freestanding WebAssembly pipeline driver and static workspace arena compiler.

Synthesizes a freestanding ``wasm32`` entrypoint driver from a verified
:class:`~loopty.pipeline.Pipeline` IR with static liveness-colored arena
layout, layer kernel deduplication, loop rolling, and dynamic dim hooks.
Imports only stdlib at module load time.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopty.pipeline.expr import (
    DTYPE_TO_JS_TYPED_ARRAY as _DTYPE_TO_JS_TYPED_ARRAY,
)
from loopty.pipeline.expr import (
    align_up as _align_up_impl,
)
from loopty.pipeline.expr import (
    eval_dim_expr as _eval_extent,
)

if TYPE_CHECKING:
    from loopty.pipeline.arena import ArenaPlan, LoopStage, Pipeline, Stage

__all__ = [
    "DynamicDimHook",
    "WasmArenaLayout",
    "WasmBufferSlot",
    "WasmPipelineModule",
    "compile_pipeline_wasm",
    "emit_wasm_pipeline_driver",
    "plan_wasm_arena",
]

_VALID_ROLES = frozenset({"input", "output", "weight", "scratch"})
_WEIGHT_EXACT_NAMES = frozenset(
    {"w", "weight", "weights", "bias", "biases", "gamma", "beta", "scale", "scales"}
)
_WEIGHT_PREFIXES = (
    "w_", "weight_", "weights_", "bias_", "ln", "norm_", "emb_",
    "pos_emb", "tok_", "pool_", "cls_", "gamma_", "beta_",
)
_WEIGHT_SUFFIXES = (
    "_w", "_weight", "_weights", "_bias", "_g", "_gamma",
    "_beta", "_s", "_q", "_wu7", "_wu4", "_wq", "_b",
)
_DTYPE_TO_C: dict[str, str] = {
    "float32": "float", "float64": "double", "int8": "int8_t",
    "uint8": "uint8_t", "int16": "int16_t", "uint16": "uint16_t",
    "int32": "int32_t", "uint32": "uint32_t", "int64": "int64_t",
    "uint64": "uint64_t", "bool": "bool",
}
_DTYPE_ITEMSIZE: dict[str, int] = {
    "float32": 4, "float64": 8, "int8": 1, "uint8": 1, "int16": 2,
    "uint16": 2, "int32": 4, "uint32": 4, "int64": 8, "uint64": 8, "bool": 1,
}
_CONST_WORD_RE = re.compile(r"\bconst\b")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")


def _align_up(nbytes: int, alignment: int) -> int:
    return _align_up_impl(nbytes, alignment, power_of_two=True)


def _dtype_name(dtype: Any) -> str:
    if isinstance(dtype, str) and dtype in _DTYPE_ITEMSIZE:
        return dtype
    from loopty.pipeline.arena import _resolve_numpy_dtype

    return str(_resolve_numpy_dtype(dtype).name)


def _slots_overlap(a: WasmBufferSlot, b: WasmBufferSlot) -> bool:
    return a.offset < b.offset + b.nbytes and b.offset < a.offset + a.nbytes


@dataclass(frozen=True)
class WasmBufferSlot:
    """Static linear-memory slot descriptor for one pipeline buffer."""

    name: str
    offset: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]
    role: str
    first_write: int | None = None
    last_read: int | None = None

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(
                f"role must be one of {sorted(_VALID_ROLES)}, got {self.role!r}"
            )
        if self.offset < 0:
            raise ValueError(
                f"offset for {self.name!r} must be non-negative, got {self.offset}"
            )
        if self.nbytes < 0:
            raise ValueError(
                f"nbytes for {self.name!r} must be non-negative, got {self.nbytes}"
            )

    @property
    def numel(self) -> int:
        if self.shape:
            total = 1
            for d in self.shape:
                total *= int(d)
            return total
        itemsize = _DTYPE_ITEMSIZE.get(self.dtype, 1)
        return self.nbytes // itemsize if itemsize > 0 else self.nbytes

    @property
    def js_typed_array(self) -> str:
        return _DTYPE_TO_JS_TYPED_ARRAY.get(self.dtype, "Uint8Array")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name, "offset": int(self.offset), "nbytes": int(self.nbytes),
            "dtype": str(self.dtype), "arrayType": self.js_typed_array,
            "shape": [int(d) for d in self.shape], "role": str(self.role),
        }
        if self.first_write is not None and self.last_read is not None:
            out["liveness"] = [int(self.first_write), int(self.last_read)]
        return out


@dataclass(frozen=True)
class WasmArenaLayout:
    """Static aligned linear-memory workspace layout for a Wasm pipeline."""

    total_bytes: int
    alignment: int
    slots: tuple[WasmBufferSlot, ...]
    input_slots: tuple[WasmBufferSlot, ...]
    output_slots: tuple[WasmBufferSlot, ...]
    weight_slots: tuple[WasmBufferSlot, ...]
    scratch_slots: tuple[WasmBufferSlot, ...]
    scratch_base_offset: int = 0
    scratch_bytes: int = 0
    naive_scratch_bytes: int = 0
    _by_name: dict[str, WasmBufferSlot] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        by_name: dict[str, WasmBufferSlot] = {}
        for slot in self.slots:
            if slot.name in by_name:
                raise ValueError(f"duplicate buffer slot name {slot.name!r}")
            by_name[slot.name] = slot
        object.__setattr__(self, "_by_name", by_name)

    def slot_of(self, name: str) -> WasmBufferSlot:
        if name not in self._by_name:
            raise KeyError(
                f"unknown arena buffer {name!r}; available: {sorted(self._by_name)}"
            )
        return self._by_name[name]

    def offset_of(self, name: str) -> int:
        return self.slot_of(name).offset

    @property
    def offsets(self) -> dict[str, int]:
        return {slot.name: slot.offset for slot in self.slots}

    @property
    def weight_table_names(self) -> tuple[str, ...]:
        return tuple(slot.name for slot in self.weight_slots)

    def verify(self) -> bool:
        """Verify alignment, bounds, and pairwise non-overlap of live slots."""
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            raise AssertionError(
                f"alignment must be a positive power of two, got {self.alignment}"
            )
        if self.total_bytes < 0 or self.total_bytes % self.alignment != 0:
            raise AssertionError(
                f"total_bytes={self.total_bytes} is not aligned to {self.alignment}"
            )
        for slot in self.slots:
            if slot.offset < 0 or slot.offset % self.alignment != 0:
                raise AssertionError(
                    f"slot {slot.name!r} offset {slot.offset} is not "
                    f"{self.alignment}-byte aligned"
                )
            if slot.offset + slot.nbytes > self.total_bytes:
                raise AssertionError(
                    f"slot {slot.name!r} [{slot.offset}, "
                    f"{slot.offset + slot.nbytes}) exceeds total_bytes="
                    f"{self.total_bytes}"
                )

        persistent = (*self.input_slots, *self.weight_slots, *self.output_slots)
        for i, a in enumerate(persistent):
            for b in persistent[i + 1 :]:
                if _slots_overlap(a, b):
                    raise AssertionError(
                        f"persistent slots {a.name!r} and {b.name!r} overlap"
                    )
            for s in self.scratch_slots:
                if _slots_overlap(a, s):
                    raise AssertionError(
                        f"persistent slot {a.name!r} overlaps scratch slot {s.name!r}"
                    )

        for i, a in enumerate(self.scratch_slots):
            for b in self.scratch_slots[i + 1 :]:
                if (
                    a.first_write is not None
                    and a.last_read is not None
                    and b.first_write is not None
                    and b.last_read is not None
                    and not (
                        a.first_write <= b.last_read and b.first_write <= a.last_read
                    )
                ):
                    continue
                if _slots_overlap(a, b):
                    raise AssertionError(
                        f"live scratch slots {a.name!r} "
                        f"[{a.offset},{a.offset + a.nbytes}) and {b.name!r} "
                        f"[{b.offset},{b.offset + b.nbytes}) overlap"
                    )
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_bytes": int(self.total_bytes),
            "alignment": int(self.alignment),
            "scratch_base_offset": int(self.scratch_base_offset),
            "scratch_bytes": int(self.scratch_bytes),
            "naive_scratch_bytes": int(self.naive_scratch_bytes),
            "offsets": {s.name: int(s.offset) for s in self.slots},
            "slots": {s.name: s.to_dict() for s in self.slots},
            "inputs": [s.name for s in self.input_slots],
            "outputs": [s.name for s in self.output_slots],
            "weights": [s.name for s in self.weight_slots],
            "scratch": [s.name for s in self.scratch_slots],
            "weight_table": [s.name for s in self.weight_slots],
        }


@dataclass(frozen=True)
class DynamicDimHook:
    """Optional runtime dimension update hook for token pruning / compaction."""

    dim_name: str
    after_stage: str | int
    update_expr: str
    condition: str | None = None
    helper_c: str | None = None

    def __post_init__(self) -> None:
        if not self.dim_name.isidentifier():
            raise ValueError(
                f"dim_name must be a valid identifier, got {self.dim_name!r}"
            )
        if not self.update_expr or not self.update_expr.strip():
            raise ValueError("update_expr must be a non-empty C expression")


@dataclass
class WasmPipelineModule:
    """Compiled freestanding WebAssembly pipeline module with static arena."""

    wasm_bytes: bytes
    c_source: str
    driver_c_source: str
    arena_layout: WasmArenaLayout
    entry_name: str
    exports: dict[str, Any]
    unique_schedules: dict[str, Any]
    weight_table_arg: bool
    module: Any = field(repr=False)
    pipeline_name: str = ""
    scalar_params: tuple[tuple[str, str], ...] = ()
    size_params: tuple[str, ...] = ()
    loop_count_params: tuple[str, ...] = ()
    _size_hints: dict[str, int] = field(default_factory=dict, repr=False)
    _pipeline: Any = field(default=None, repr=False)

    @property
    def size_bytes(self) -> int:
        return len(self.wasm_bytes)

    @property
    def simd128(self) -> bool:
        return bool(self.module.simd128)

    @property
    def relaxed_simd(self) -> bool:
        return bool(self.module.relaxed_simd)

    @property
    def fast_math(self) -> bool:
        return bool(self.module.fast_math)

    @property
    def simd_opcode_count(self) -> int:
        return int(self.module.simd_opcode_count)

    @property
    def simd_opcode_breakdown(self) -> dict[str, int]:
        return dict(self.module.simd_opcode_breakdown)

    @property
    def toolchain(self) -> str:
        return str(self.module.toolchain)

    @property
    def opt_level(self) -> int:
        return int(self.module.opt_level)

    def verify_layout(self) -> bool:
        from loopty.backends.wasm import inspect_wasm_binary

        self.arena_layout.verify()
        exported = set(inspect_wasm_binary(self.wasm_bytes)["exports"])
        if self.entry_name not in exported:
            raise AssertionError(
                f"entrypoint {self.entry_name!r} missing from Wasm binary "
                f"exports: {sorted(exported)}"
            )
        if "memory" not in exported:
            raise AssertionError(
                f"linear memory export missing from Wasm binary: {sorted(exported)}"
            )
        return True

    def emit_mjs(self, wasm_filename: str = "pipeline.wasm") -> str:
        return str(self.module.emit_mjs(wasm_filename=wasm_filename))

    def emit_worker_js(self, wasm_filename: str = "pipeline.wasm") -> str:
        return str(self.module.emit_worker_js(wasm_filename=wasm_filename))

    def emit_wrangler_toml(
        self, *, name: str = "loopty-wasm-pipeline", main: str = "pipeline.worker.js"
    ) -> str:
        return str(self.module.emit_wrangler_toml(name=name, main=main))

    def save(
        self, dir_path: str | Path, *, name: str | None = None
    ) -> dict[str, Path]:
        out_name = name or self.entry_name
        saved = dict(self.module.save(dir_path, name=out_name))
        layout_path = Path(dir_path) / f"{out_name}.layout.json"
        payload = self.arena_layout.to_dict()
        payload["entry_name"] = self.entry_name
        payload["weight_table_arg"] = self.weight_table_arg
        payload["entry_params"] = [
            {
                "name": p.name, "dtype": p.dtype.name,
                "isPointer": p.is_pointer, "wasmType": p.wasm_type,
            }
            for p in self.exports[self.entry_name].params
        ]
        layout_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        saved["layout"] = layout_path
        return saved

    def _coerce_slot_array(self, slot: WasmBufferSlot, raw: Any) -> Any:
        from loopty.ir.contract import argument_array

        return argument_array(
            self.entry_name, slot.name, raw, slot.dtype,
            written=slot in self.arena_layout.output_slots, copied_back=True,
        )

    def _collect_scalars_and_sizes(
        self, kwargs: Mapping[str, Any], inferred: Mapping[str, int]
    ) -> list[tuple[str, int | float, str]]:
        import numpy as np

        from loopty.ir.contract import stored_number

        items: list[tuple[str, int | float, str]] = []
        for pname, dt_name in self.scalar_params:
            if pname not in kwargs:
                raise KeyError(
                    f"pipeline {self.entry_name!r} missing scalar argument {pname!r}"
                )
            val = kwargs[pname]
            if np.dtype(dt_name).kind in "iu":
                val = stored_number(pname, val, dt_name)
            wtype = "i64" if dt_name in ("int64", "uint64") else "num"
            cval = float(val) if np.dtype(dt_name).kind == "f" else int(val)
            items.append((pname, cval, wtype))
        for sname in (*self.size_params, *self.loop_count_params):
            if sname not in inferred:
                raise KeyError(
                    f"pipeline {self.entry_name!r} missing size argument {sname!r}"
                )
            items.append((sname, int(inferred[sname]), "num"))
        return items

    def _shapes_at(self, sizes: Mapping[str, int]) -> dict[str, tuple[int, ...]]:
        """The shape of every buffer at ``sizes``, refused where its slot is smaller.

        The module's memory is laid out when it is compiled, for ``size_hints``.
        """
        pipeline = self._pipeline
        shapes = {
            name: tuple(_eval_extent(ax, sizes) for ax in declared)
            for name, declared in pipeline._buffer_shapes.items()
        }
        shapes.update(
            (name, shape)
            for name, _nbytes, _dtype, shape, _stage
            in _pipeline_kernel_temp_specs(pipeline, sizes)
        )
        for slot in self.arena_layout.slots:
            shape = shapes.get(slot.name)
            need = math.prod(shape or ()) * _DTYPE_ITEMSIZE.get(slot.dtype, 1)
            if slot.shape and shape and need > slot.nbytes:
                hints = self._size_hints
                planned = {n: hints[n] for n in sizes if n in hints}
                now = {n: sizes[n] for n in planned}
                raise ValueError(
                    f"{self.pipeline_name}: this module was compiled for {planned}, "
                    f"where {slot.name} has {slot.nbytes} bytes. The arrays of this "
                    f"call give {now}, where it needs {need}. Compile the pipeline "
                    f"with size_hints={now}"
                )
        return shapes

    def _writeback_outputs(
        self, outputs: Mapping[str, Any], kwargs: Mapping[str, Any]
    ) -> None:
        import numpy as np

        for slot in self.arena_layout.output_slots:
            if slot.name not in outputs:
                continue
            arr = outputs[slot.name]
            supplied = kwargs.get(slot.name)
            if isinstance(supplied, np.ndarray) and supplied.shape == arr.shape:
                supplied[...] = arr
            elif supplied is not None and hasattr(supplied, "numpy"):
                supplied.numpy()[...] = arr

    def run(
        self,
        *,
        runtime: str | None = None,
        use_weight_table: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute the compiled pipeline live in WebAssembly and return outputs."""
        import numpy as np

        from loopty.backends.wasm import _run_wasm_invocation

        sig = self.exports[self.entry_name]
        layout = self.arena_layout
        sizes = self._pipeline.call_sizes(kwargs, self._size_hints)
        shapes = self._shapes_at(sizes)
        scalar_and_size_args = self._collect_scalars_and_sizes(kwargs, sizes)

        if not self.weight_table_arg:
            bound: dict[str, Any] = {
                "arena": np.zeros(
                    max(layout.scratch_bytes, layout.alignment), dtype=np.uint8
                )
            }
            for slot in (*layout.input_slots, *layout.weight_slots):
                if slot.name not in kwargs:
                    raise KeyError(
                        f"pipeline {self.entry_name!r} missing buffer argument "
                        f"{slot.name!r}"
                    )
                bound[slot.name] = self._coerce_slot_array(slot, kwargs[slot.name])
            for slot in layout.output_slots:
                bound[slot.name] = (
                    self._coerce_slot_array(slot, kwargs[slot.name])
                    if slot.name in kwargs
                    else np.zeros(shapes[slot.name], dtype=np.dtype(slot.dtype))
                )
            for name, val, _wt in scalar_and_size_args:
                bound[name] = val
            results = _run_wasm_invocation(self.module, sig, bound, runtime=runtime)
            self._writeback_outputs(results, kwargs)
            return results

        arena_buf = np.zeros(max(layout.total_bytes, layout.alignment), dtype=np.uint8)
        for slot in (*layout.input_slots, *layout.weight_slots):
            if slot.name not in kwargs:
                raise KeyError(
                    f"pipeline {self.entry_name!r} missing buffer argument "
                    f"{slot.name!r}"
                )
            raw_b = self._coerce_slot_array(slot, kwargs[slot.name]).tobytes(order="C")
            arena_buf[slot.offset : slot.offset + len(raw_b)] = np.frombuffer(
                raw_b, dtype=np.uint8
            )
        for slot in layout.output_slots:
            if slot.name in kwargs:
                raw_b = self._coerce_slot_array(slot, kwargs[slot.name]).tobytes(
                    order="C"
                )
                arena_buf[slot.offset : slot.offset + len(raw_b)] = np.frombuffer(
                    raw_b, dtype=np.uint8
                )

        out_arena = _run_pipeline_arena_wasm(
            self.module, self.entry_name, arena_buf, layout=layout,
            scalar_and_size_args=scalar_and_size_args,
            use_weight_table=use_weight_table, runtime=runtime,
        )
        outputs: dict[str, Any] = {
            slot.name: np.frombuffer(
                out_arena.tobytes(), dtype=np.dtype(slot.dtype),
                count=math.prod(shapes[slot.name]), offset=slot.offset,
            ).reshape(shapes[slot.name]).copy()
            for slot in layout.output_slots
        }
        self._writeback_outputs(outputs, kwargs)
        return outputs


def _classify_weight_names(
    pipeline: Pipeline, *, weights: Sequence[str] | None = None
) -> set[str]:
    from loopty.pipeline.arena import IndexView, SliceRef, SubView

    output_set = set(pipeline.outputs)
    if weights is not None:
        explicit = set(weights)
        unknown = explicit - set(pipeline.inputs)
        if unknown:
            raise ValueError(
                f"weights contains unknown pipeline inputs: {sorted(unknown)}"
            )
        return explicit - output_set

    sliced_in_loop = {
        b.buffer
        for flat in pipeline._flat_stages
        if flat.loop_stack
        for b in flat.resolved_args.values()
        if isinstance(b, SliceRef | IndexView | SubView)
    }
    return {
        name
        for name in pipeline.inputs
        if name not in output_set
        and not pipeline._buffer_is_scalar.get(name, False)
        and (
            name in sliced_in_loop
            or name.lower() in _WEIGHT_EXACT_NAMES
            or name.lower().startswith(_WEIGHT_PREFIXES)
            or name.lower().endswith(_WEIGHT_SUFFIXES)
        )
    }


def _pipeline_kernel_temp_specs(
    pipeline: Pipeline, sizes: Mapping[str, int]
) -> list[tuple[str, int, str, tuple[int, ...], int]]:
    from loopty.pipeline.arena import _sizes_at

    out: list[tuple[str, int, str, tuple[int, ...], int]] = []
    for flat in pipeline._flat_stages:
        if not getattr(flat.term, "temporaries", ()):
            continue
        smap = pipeline._stage_size_maps.get(flat.index, {})
        local_sizes = {**sizes, **_sizes_at(smap, sizes)}
        for tname, ttype in flat.term.temporaries:
            dt_name = _dtype_name(ttype.dtype)
            shape = tuple(_eval_extent(ax, local_sizes) for ax in ttype.axes)
            numel = 1
            for d in shape:
                numel *= d
            out.append((
                f"__stage{flat.index}_{tname}", numel * _DTYPE_ITEMSIZE[dt_name],
                dt_name, shape, flat.index,
            ))
    return out


def plan_wasm_arena(
    pipeline: Pipeline,
    *,
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
) -> WasmArenaLayout:
    """Plan a static aligned linear-memory workspace for ``pipeline``."""
    align = int(alignment)
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")

    merged_sizes = {
        **pipeline.size_hints,
        **{k: int(v) for k, v in (shape_hints or {}).items()},
    }
    weight_set = _classify_weight_names(pipeline, weights=weights)
    output_set = set(pipeline.outputs)

    def _buf_info(name: str) -> tuple[tuple[int, ...], int, str]:
        shape_exprs = pipeline._buffer_shapes.get(name, ())
        if not shape_exprs:
            raise ValueError(
                f"buffer {name!r} has unknown shape; declare a BufferSpec "
                "with explicit shape on Pipeline"
            )
        dt_raw = pipeline._buffer_dtypes.get(name)
        if dt_raw is None:
            raise ValueError(f"buffer {name!r} has unknown dtype")
        dt_name = _dtype_name(dt_raw)
        shape = tuple(_eval_extent(ax, merged_sizes) for ax in shape_exprs)
        numel = 1
        for d in shape:
            if d < 0:
                raise ValueError(
                    f"buffer {name!r} has negative dimension {d} in {shape}"
                )
            numel *= d
        return shape, numel * _DTYPE_ITEMSIZE[dt_name], dt_name

    cursor = 0

    def _place(
        names: Sequence[str],
        role: str,
        *,
        skip: frozenset[str] | set[str] = frozenset(),
    ) -> list[WasmBufferSlot]:
        nonlocal cursor
        placed: list[WasmBufferSlot] = []
        for name in names:
            if name in skip or pipeline._buffer_is_scalar.get(name, False):
                continue
            shape, nbytes, dt_name = _buf_info(name)
            offset = _align_up(cursor, align)
            placed.append(
                WasmBufferSlot(
                    name=name, offset=offset, nbytes=nbytes,
                    dtype=dt_name, shape=shape, role=role,
                )
            )
            cursor = _align_up(offset + max(nbytes, 1), align)
        return placed

    input_slots = _place(pipeline.inputs, "input", skip=output_set | weight_set)
    weight_slots = _place([n for n in pipeline.inputs if n in weight_set], "weight")
    output_slots = _place(pipeline.outputs, "output")

    max_scratch_align = max(
        (int(s.alignment) for s in pipeline._scratch_specs.values() if s.alignment),
        default=align,
    )
    scratch_base = _align_up(cursor, max(align, max_scratch_align))
    arena_plan: ArenaPlan = pipeline.plan_arena(sizes=merged_sizes, alignment=align)
    scratch_slots = [
        WasmBufferSlot(
            name=name, offset=scratch_base + alloc.offset, nbytes=alloc.nbytes,
            dtype=_dtype_name(alloc.dtype if alloc.dtype is not None else "uint8"),
            shape=tuple(int(d) for d in alloc.shape), role="scratch",
            first_write=alloc.first_write, last_read=alloc.last_read,
        )
        for name in pipeline.internal_buffers
        for alloc in (arena_plan.allocations[name],)
    ]
    scratch_region_bytes = arena_plan.arena_bytes
    naive_scratch_bytes = arena_plan.naive_scratch_bytes

    for tslot_name, tnbytes, tdt_name, tshape, stage_idx in _pipeline_kernel_temp_specs(
        pipeline, merged_sizes
    ):
        aligned_t = _align_up(max(tnbytes, 1), align)
        naive_scratch_bytes += aligned_t
        active_ranges = sorted(
            (
                s.offset - scratch_base,
                s.offset - scratch_base + _align_up(max(s.nbytes, 1), align),
            )
            for s in scratch_slots
            if s.first_write is not None
            and s.last_read is not None
            and s.first_write <= stage_idx <= s.last_read
        )
        cand = 0
        for s_start, s_end in active_ranges:
            if cand + aligned_t <= s_start:
                break
            if cand < s_end:
                cand = _align_up(s_end, align)
        scratch_slots.append(
            WasmBufferSlot(
                name=tslot_name, offset=scratch_base + cand, nbytes=tnbytes,
                dtype=tdt_name, shape=tshape, role="scratch",
                first_write=stage_idx, last_read=stage_idx,
            )
        )
        scratch_region_bytes = max(
            scratch_region_bytes, _align_up(cand + aligned_t, align)
        )

    layout = WasmArenaLayout(
        total_bytes=_align_up(scratch_base + scratch_region_bytes, align),
        alignment=align,
        slots=(*input_slots, *weight_slots, *output_slots, *scratch_slots),
        input_slots=tuple(input_slots), output_slots=tuple(output_slots),
        weight_slots=tuple(weight_slots), scratch_slots=tuple(scratch_slots),
        scratch_base_offset=scratch_base, scratch_bytes=scratch_region_bytes,
        naive_scratch_bytes=naive_scratch_bytes,
    )
    layout.verify()
    return layout


@dataclass(frozen=True)
class _LoweredStageInfo:
    flat_index: int
    export_name: str
    schedule: Any
    lp_kernel: Any
    lowering: Any
    const_param_names: frozenset[str]


def _parse_const_pointer_params(main_fn_c: str, fn_name: str) -> frozenset[str]:
    m = re.search(
        rf"(?m)^(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+{re.escape(fn_name)}\s*\(([^)]*)\)",
        main_fn_c,
    )
    if m is None:
        return frozenset()
    const_names: set[str] = set()
    for part in m.group(1).split(","):
        p = part.strip()
        if "*" in p and _CONST_WORD_RE.search(p.split("*", 1)[0]):
            tokens = _IDENT_RE.findall(p)
            if tokens:
                const_names.add(tokens[-1])
    return frozenset(const_names)


def _normalize_fn_body_for_dedup(main_fn: str, fn_name: str) -> str:
    return re.sub(
        rf"(?m)^((?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+){re.escape(fn_name)}(\s*\()",
        r"\1__LOOPTY_STAGE_FN__\2",
        main_fn,
        count=1,
    )


def _prepare_unique_stage_schedules(
    pipeline: Pipeline, *, entry_name: str, deduplicate_layers: bool
) -> tuple[dict[str, Any], dict[int, _LoweredStageInfo]]:
    import loopy as lp

    from loopty.backends.wasm import (
        _cached_loopy_device_code,
        _resolve_for_wasm,
        _split_helpers_and_body,
        _strip_headers_and_pragmas,
    )
    from loopty.schedule import Schedule
    from loopty.verify.isl_reading import declining

    unique_schedules: dict[str, Any] = {}
    dedup_cache: dict[str, tuple[str, Any, Any, Any, frozenset[str]]] = {}
    stage_infos: dict[int, _LoweredStageInfo] = {}
    used_names: set[str] = {entry_name}
    bare_sched_cache: dict[int, Any] = {}

    def _alloc_export_name(base_raw: str, stage_idx: int) -> str:
        base = _NON_IDENT_RE.sub("_", base_raw) or f"stage_{stage_idx}"
        if not base[0].isalpha() and base[0] != "_":
            base = f"k_{base}"
        if deduplicate_layers and base not in used_names:
            used_names.add(base)
            return base
        cand, suffix = f"{base}_s{stage_idx}", 0
        while cand in used_names:
            suffix += 1
            cand = f"{base}_s{stage_idx}_{suffix}"
        used_names.add(cand)
        return cand

    with declining():
        for flat in pipeline._flat_stages:
            obj = flat.stage.schedule
            term, lp_kernel, lowering = _resolve_for_wasm(obj)
            fn_name = lp_kernel.default_entrypoint.name
            raw_c = _cached_loopy_device_code(lp_kernel, lowering)
            cleaned = _strip_headers_and_pragmas(raw_c, simd128=True)
            _helpers, main_fn = _split_helpers_and_body(cleaned, fn_name)
            const_params = _parse_const_pointer_params(main_fn, fn_name)
            arg_sig = tuple(
                (a.name, isinstance(a, lp.ArrayArg), str(a.dtype.numpy_dtype))
                for a in lp_kernel.default_entrypoint.args
            )
            norm_fn = _normalize_fn_body_for_dedup(main_fn, fn_name)
            dedup_key = hashlib.sha256(f"{norm_fn}\n{arg_sig!r}".encode()).hexdigest()

            if deduplicate_layers and dedup_key in dedup_cache:
                exp_name, d_sched, d_k, d_low, d_const = dedup_cache[dedup_key]
            else:
                if isinstance(obj, Schedule):
                    sched = obj if obj.target == "wasm" else obj.retarget("wasm")
                else:
                    sched = bare_sched_cache.get(id(term))
                    if sched is None:
                        sched = bare_sched_cache[id(term)] = Schedule(
                            obj, target="wasm"
                        )
                exp_name = _alloc_export_name(fn_name, flat.index)
                unique_schedules[exp_name] = sched
                d_sched, d_k, d_low, d_const = sched, lp_kernel, lowering, const_params
                if deduplicate_layers:
                    dedup_cache[dedup_key] = (exp_name, d_sched, d_k, d_low, d_const)

            stage_infos[flat.index] = _LoweredStageInfo(
                flat_index=flat.index, export_name=exp_name, schedule=d_sched,
                lp_kernel=d_k, lowering=d_low, const_param_names=d_const,
            )
    return unique_schedules, stage_infos


@dataclass(frozen=True)
class _RenderedArg:
    expr: str
    is_pointer: bool
    ctype: str
    is_const_ptr: bool
    buffer_name: str | None = None
    slice_offset: str | None = None
    is_weight: bool = False
    weight_index: int | None = None
    arena_offset: int | None = None


def _resolve_stage_call_args(
    pipeline: Pipeline,
    flat: Any,
    info: _LoweredStageInfo,
    layout: WasmArenaLayout,
    *,
    weight_table_arg: bool,
    weight_index_by_name: Mapping[str, int],
) -> list[_RenderedArg]:
    import loopy as lp

    from loopty.pipeline.arena import (
        _check_pointer,
        _format_c_literal,
        _resolve_binding_c_offset,
        _shape_expr_to_c,
    )

    stage_smap = pipeline._stage_size_maps[flat.index]
    temp_set = set(info.lowering.temporaries)
    param_names = {p for p, _ in flat.term.params}
    rendered: list[_RenderedArg] = []
    for lp_arg in info.lp_kernel.default_entrypoint.args:
        aname = lp_arg.name
        is_ptr = isinstance(lp_arg, lp.ArrayArg)
        ctype = _DTYPE_TO_C[str(lp_arg.dtype.numpy_dtype.name)]
        is_const = aname in info.const_param_names
        ptr_qual = f"{ctype} const *" if is_const else f"{ctype} *"

        if aname in param_names:
            target, off, lit = _resolve_binding_c_offset(
                flat.resolved_args[aname], pipeline._buffer_shapes, stage_smap
            )
            if target is None and lit is not None:
                rendered.append(
                    _RenderedArg(
                        _format_c_literal(lit, lp_arg.dtype.numpy_dtype),
                        False, ctype, False,
                    )
                )
                continue
            assert target is not None
            if is_ptr:
                _check_pointer(pipeline, target, lp_arg, flat.stage)
                slot = layout.slot_of(target)
                arena_off = (
                    slot.offset
                    if weight_table_arg
                    else (
                        slot.offset - layout.scratch_base_offset
                        if slot.role == "scratch"
                        else None
                    )
                )
                full_expr = (
                    f"({ptr_qual})(({target}) + ({off}))"
                    if off is not None
                    else f"({ptr_qual})({target})"
                )
                rendered.append(
                    _RenderedArg(
                        full_expr, True, ctype, is_const,
                        buffer_name=target, slice_offset=off,
                        is_weight=(target in weight_index_by_name),
                        weight_index=weight_index_by_name.get(target),
                        arena_offset=arena_off,
                    )
                )
            else:
                rendered.append(
                    _RenderedArg(f"({ctype})({target})", False, ctype, False)
                )
        elif aname in temp_set and is_ptr:
            tslot_name = f"__stage{flat.index}_{aname}"
            slot = layout.slot_of(tslot_name)
            rel_off = (
                slot.offset
                if weight_table_arg
                else slot.offset - layout.scratch_base_offset
            )
            rendered.append(
                _RenderedArg(
                    f"({ptr_qual})(arena + {rel_off}U)", True, ctype, is_const,
                    buffer_name=tslot_name, arena_offset=rel_off,
                )
            )
        else:
            mapped = _shape_expr_to_c(stage_smap.get(aname, aname), {})
            rendered.append(_RenderedArg(f"({ctype})({mapped})", False, ctype, False))
    return rendered


def _is_arithmetic_progression(vals: Sequence[int]) -> tuple[bool, int, int]:
    if not vals:
        return False, 0, 0
    if len(vals) == 1:
        return True, vals[0], 0
    stride = vals[1] - vals[0]
    ok = all(vals[i] == vals[0] + i * stride for i in range(len(vals)))
    return ok, vals[0], stride


def _match_repeated_flat_block(
    stage_indices: Sequence[int],
    start_pos: int,
    stage_infos: Mapping[int, _LoweredStageInfo],
    stage_args: Mapping[int, list[_RenderedArg]],
    hooked_indices: set[int],
) -> tuple[int, int] | None:
    n = len(stage_indices)
    max_k = (n - start_pos) // 2
    if max_k < 1:
        return None
    best: tuple[int, int] | None = None
    best_covered = 0

    def _sig(
        fids: Sequence[int],
    ) -> tuple[list[str], list[list[tuple[bool, str, bool]]]]:
        return (
            [stage_infos[f].export_name for f in fids],
            [
                [(a.is_pointer, a.ctype, a.is_const_ptr) for a in stage_args[f]]
                for f in fids
            ],
        )

    for k in range(1, max_k + 1):
        base_fids = stage_indices[start_pos : start_pos + k]
        if any(f in hooked_indices for f in base_fids):
            continue
        base_sig = _sig(base_fids)
        repeats = 1
        while start_pos + (repeats + 1) * k <= n:
            lo = start_pos + repeats * k
            cand = stage_indices[lo : lo + k]
            if any(f in hooked_indices for f in cand) or _sig(cand) != base_sig:
                break
            repeats += 1
        if repeats >= 2 and k * repeats > best_covered:
            best_covered, best = k * repeats, (k, repeats)
    return best


def _emit_rolled_block_c(
    *,
    block_id: int,
    block_fids: Sequence[Sequence[int]],
    stage_infos: Mapping[int, _LoweredStageInfo],
    stage_args: Mapping[int, list[_RenderedArg]],
    weight_table_arg: bool,
    indent: str,
) -> list[str]:
    n_layers, block_len = len(block_fids), len(block_fids[0])
    loop_var = f"_layer_{block_id}"
    pre_lines: list[str] = []
    call_lines: list[str] = []

    for j in range(block_len):
        info = stage_infos[block_fids[0][j]]
        call_arg_exprs: list[str] = []
        for a_idx in range(len(stage_args[block_fids[0][j]])):
            per_layer = [stage_args[block_fids[li][j]][a_idx] for li in range(n_layers)]
            first = per_layer[0]
            if all(a.expr == first.expr for a in per_layer):
                call_arg_exprs.append(first.expr)
                continue
            ptr_qual = (
                f"{first.ctype} const *" if first.is_const_ptr else f"{first.ctype} *"
            )
            if (
                weight_table_arg
                and first.is_pointer
                and all(
                    not a.is_weight
                    and a.arena_offset is not None
                    and a.slice_offset is None
                    for a in per_layer
                )
            ):
                offs = [int(a.arena_offset) for a in per_layer]  # type: ignore[arg-type]
                if all(o == offs[0] for o in offs):
                    call_arg_exprs.append(f"({ptr_qual})(arena + {offs[0]}U)")
                else:
                    arr_name = f"_blk{block_id}_s{j}_a{a_idx}_off"
                    pre_lines.append(
                        f"{indent}uint32_t const {arr_name}[{n_layers}] = "
                        f"{{ {', '.join(f'{o}U' for o in offs)} }};"
                    )
                    call_arg_exprs.append(
                        f"({ptr_qual})(arena + {arr_name}[{loop_var}])"
                    )
                continue
            if (
                weight_table_arg
                and first.is_pointer
                and all(
                    a.is_weight
                    and a.weight_index is not None
                    and a.arena_offset is not None
                    and a.slice_offset is None
                    for a in per_layer
                )
            ):
                w_idx = [int(a.weight_index) for a in per_layer]  # type: ignore[arg-type]
                offs = [int(a.arena_offset) for a in per_layer]  # type: ignore[arg-type]
                off_arr = f"_blk{block_id}_s{j}_a{a_idx}_off"
                pre_lines.append(
                    f"{indent}uint32_t const {off_arr}[{n_layers}] = "
                    f"{{ {', '.join(f'{o}U' for o in offs)} }};"
                )
                is_ap, start_i, stride_i = _is_arithmetic_progression(w_idx)
                if is_ap:
                    wt_idx_expr = (
                        f"{start_i} + {loop_var} * {stride_i}"
                        if stride_i != 1
                        else (f"{start_i} + {loop_var}" if start_i else loop_var)
                    )
                else:
                    wt_arr = f"_blk{block_id}_s{j}_a{a_idx}_widx"
                    pre_lines.append(
                        f"{indent}int32_t const {wt_arr}[{n_layers}] = "
                        f"{{ {', '.join(str(i) for i in w_idx)} }};"
                    )
                    wt_idx_expr = f"{wt_arr}[{loop_var}]"
                call_arg_exprs.append(
                    f"(weights_table ? ({ptr_qual})(uintptr_t)"
                    f"weights_table[{wt_idx_expr}] : "
                    f"({ptr_qual})(arena + {off_arr}[{loop_var}]))"
                )
                continue
            tbl_name = f"_blk{block_id}_s{j}_a{a_idx}"
            ptr_decl = (
                f"{first.ctype} const *const"
                if first.is_const_ptr
                else f"{first.ctype} *const"
            )
            decl = ptr_decl if first.is_pointer else f"{first.ctype} const"
            pre_lines.append(
                f"{indent}{decl} {tbl_name}[{n_layers}] = "
                f"{{ {', '.join(a.expr for a in per_layer)} }};"
            )
            call_arg_exprs.append(f"{tbl_name}[{loop_var}]")
        call_lines.append(f"{indent}  {info.export_name}({', '.join(call_arg_exprs)});")

    return [
        *pre_lines,
        f"{indent}for (int32_t {loop_var} = 0; "
        f"{loop_var} < {n_layers}; ++{loop_var}) {{",
        *call_lines,
        f"{indent}}}",
    ]


def _resolve_hooks_by_stage(
    pipeline: Pipeline, dim_hooks: Sequence[DynamicDimHook]
) -> tuple[dict[int, list[DynamicDimHook]], set[str]]:
    hooks_by_idx: dict[int, list[DynamicDimHook]] = {}
    mutated_dims: set[str] = set()
    valid_dims = set(pipeline.size_params) | set(pipeline.loop_count_params)
    for hook in dim_hooks:
        if hook.dim_name not in valid_dims:
            raise ValueError(
                f"DynamicDimHook dim_name {hook.dim_name!r} is not a pipeline "
                f"dimension parameter (available: {sorted(valid_dims)})"
            )
        mutated_dims.add(hook.dim_name)
        if isinstance(hook.after_stage, int) and not isinstance(hook.after_stage, bool):
            if not (0 <= hook.after_stage < len(pipeline._flat_stages)):
                raise ValueError(
                    f"DynamicDimHook after_stage index {hook.after_stage} out "
                    f"of range [0, {len(pipeline._flat_stages)})"
                )
            hooks_by_idx.setdefault(hook.after_stage, []).append(hook)
        else:
            tname = str(hook.after_stage)
            matched = [
                f.index
                for f in pipeline._flat_stages
                if f.stage.name == tname or f.term.name == tname
            ]
            if not matched:
                raise ValueError(
                    f"DynamicDimHook after_stage {tname!r} matched no "
                    f"stage in pipeline {pipeline.name!r}"
                )
            for idx_m in matched:
                hooks_by_idx.setdefault(idx_m, []).append(hook)
    return hooks_by_idx, mutated_dims


def _emit_driver_internal(
    pipeline: Pipeline,
    *,
    entry_name: str = "run_pipeline",
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
    weight_table_arg: bool = True,
    deduplicate_layers: bool = True,
    dim_hooks: Sequence[DynamicDimHook] = (),
) -> tuple[
    dict[str, Any],
    str,
    WasmArenaLayout,
    list[tuple[str, str, bool, bool]],
    tuple[tuple[str, str], ...],
    tuple[str, ...],
    tuple[str, ...],
    dict[str, int],
]:
    import numpy as np

    from loopty.pipeline.arena import BufferSpec, LoopStage

    if not entry_name.isidentifier():
        raise ValueError(
            f"entry_name must be a valid C identifier, got {entry_name!r}"
        )
    merged_sizes = {
        **pipeline.size_hints,
        **{k: int(v) for k, v in (shape_hints or {}).items()},
    }
    layout = plan_wasm_arena(
        pipeline, shape_hints=shape_hints, alignment=alignment, weights=weights
    )
    unique_schedules, stage_infos = _prepare_unique_stage_schedules(
        pipeline, entry_name=entry_name, deduplicate_layers=deduplicate_layers
    )
    hooks_by_idx, mutated_dims = _resolve_hooks_by_stage(pipeline, dim_hooks)
    weight_index_by_name = {s.name: i for i, s in enumerate(layout.weight_slots)}
    stage_args = {
        flat.index: _resolve_stage_call_args(
            pipeline, flat, stage_infos[flat.index], layout,
            weight_table_arg=weight_table_arg,
            weight_index_by_name=weight_index_by_name,
        )
        for flat in pipeline._flat_stages
    }

    entry_c_params: list[str] = []
    abi_params: list[tuple[str, str, bool, bool]] = []
    scalar_params: list[tuple[str, str]] = []
    seen_params: set[str] = set()

    if weight_table_arg:
        entry_c_params.extend([
            "uint8_t *__restrict__ arena",
            "int32_t const *__restrict__ weights_table",
        ])
        abi_params.extend([
            ("arena", "uint8", True, True),
            ("weights_table", "int32", True, False),
        ])
        seen_params.update(("arena", "weights_table"))
    else:
        for slot in (*layout.input_slots, *layout.weight_slots):
            entry_c_params.append(
                f"{_DTYPE_TO_C[slot.dtype]} const *__restrict__ {slot.name}"
            )
            abi_params.append((slot.name, slot.dtype, True, False))
            seen_params.add(slot.name)
        for slot in layout.output_slots:
            entry_c_params.append(
                f"{_DTYPE_TO_C[slot.dtype]} *__restrict__ {slot.name}"
            )
            abi_params.append((slot.name, slot.dtype, True, True))
            seen_params.add(slot.name)
        entry_c_params.append("uint8_t *__restrict__ arena")
        abi_params.append(("arena", "uint8", True, False))
        seen_params.add("arena")

    for name in pipeline.inputs:
        if name in seen_params or not pipeline._buffer_is_scalar.get(name, False):
            continue
        dt_name = _dtype_name(pipeline._buffer_dtypes.get(name, "float64"))
        qual = "" if name in mutated_dims else "const "
        entry_c_params.append(f"{_DTYPE_TO_C[dt_name]} {qual}{name}")
        abi_params.append((name, dt_name, False, False))
        scalar_params.append((name, dt_name))
        seen_params.add(name)

    size_params_out: list[str] = []
    loop_count_params_out: list[str] = []
    for names_src, target_list in (
        (pipeline.size_params, size_params_out),
        (pipeline.loop_count_params, loop_count_params_out),
    ):
        for sname in names_src:
            if sname in seen_params:
                continue
            qual = "" if sname in mutated_dims else "const "
            entry_c_params.append(f"int32_t {qual}{sname}")
            abi_params.append((sname, "int32", False, False))
            target_list.append(sname)
            seen_params.add(sname)

    helper_blocks = list(
        dict.fromkeys(
            h.helper_c.strip()
            for h in dim_hooks
            if h.helper_c and h.helper_c.strip()
        )
    )
    body_lines: list[str] = [
        f"  /* Static {layout.alignment}-byte-aligned Wasm arena: "
        f"{layout.total_bytes} B total (scratch {layout.scratch_bytes} B vs naive "
        f"{layout.naive_scratch_bytes} B) */",
        *pipeline._stop_where_outgrown({
            slot.name: (
                BufferSpec(
                    slot.name, pipeline._buffer_shapes[slot.name], np.dtype(slot.dtype)
                ),
                slot.nbytes,
            )
            for slot in layout.slots
            if slot.shape and slot.name in pipeline._buffer_shapes
        }),
    ]

    def _emit_scratch_decls(base_subtract: int) -> None:
        for slot in layout.scratch_slots:
            if slot.name.startswith("__stage"):
                continue
            ctype = _DTYPE_TO_C[slot.dtype]
            off = slot.offset - base_subtract
            body_lines.append(
                f"  {ctype} *__restrict__ {slot.name} = ({ctype} *)(arena + {off}U);"
            )
            sspec = pipeline._scratch_specs.get(slot.name)
            if sspec is not None and sspec.zero_init:
                body_lines.append(
                    f"  for (size_t _zi_{slot.name} = 0; "
                    f"_zi_{slot.name} < {slot.nbytes}U; ++_zi_{slot.name}) "
                    f"{{ (arena + {off}U)[_zi_{slot.name}] = 0; }}"
                )

    if weight_table_arg:
        if not layout.slots:
            body_lines.append("  (void)arena;")
        if not layout.weight_slots:
            body_lines.append("  (void)weights_table;")
        for slot in layout.input_slots:
            ctype = _DTYPE_TO_C[slot.dtype]
            body_lines.append(
                f"  {ctype} const *__restrict__ {slot.name} = "
                f"({ctype} const *)(arena + {slot.offset}U);"
            )
        for w_idx, slot in enumerate(layout.weight_slots):
            ctype = _DTYPE_TO_C[slot.dtype]
            body_lines.append(
                f"  {ctype} const *__restrict__ {slot.name} = "
                f"weights_table ? ({ctype} const *)(uintptr_t)weights_table[{w_idx}] : "
                f"({ctype} const *)(arena + {slot.offset}U);"
            )
        for slot in layout.output_slots:
            ctype = _DTYPE_TO_C[slot.dtype]
            body_lines.append(
                f"  {ctype} *__restrict__ {slot.name} = "
                f"({ctype} *)(arena + {slot.offset}U);"
            )
        _emit_scratch_decls(0)
    else:
        if not layout.scratch_slots:
            body_lines.append("  (void)arena;")
        _emit_scratch_decls(layout.scratch_base_offset)

    flat_cursor, rolled_counter = [0], [0]
    hooked_indices = set(hooks_by_idx)

    def _emit_hook_lines(flat_idx: int, indent: str) -> None:
        for hook in hooks_by_idx.get(flat_idx, ()):
            stmt = f"{hook.dim_name} = (int32_t)({hook.update_expr});"
            if hook.condition:
                body_lines.extend([
                    f"{indent}if ({hook.condition}) {{",
                    f"{indent}  {stmt}",
                    f"{indent}}}",
                ])
            else:
                body_lines.append(f"{indent}{stmt}")

    def _emit_flat_run(fids: list[int], indent: str) -> None:
        pos, n = 0, len(fids)
        while pos < n:
            matched = (
                _match_repeated_flat_block(
                    fids, pos, stage_infos, stage_args, hooked_indices
                )
                if deduplicate_layers
                else None
            )
            if matched is not None:
                block_len, repeats = matched
                block_fids = [
                    fids[pos + b * block_len : pos + (b + 1) * block_len]
                    for b in range(repeats)
                ]
                bid = rolled_counter[0]
                rolled_counter[0] += 1
                body_lines.extend(
                    _emit_rolled_block_c(
                        block_id=bid, block_fids=block_fids, stage_infos=stage_infos,
                        stage_args=stage_args, weight_table_arg=weight_table_arg,
                        indent=indent,
                    )
                )
                pos += block_len * repeats
                continue
            fid = fids[pos]
            args_str = ", ".join(a.expr for a in stage_args[fid])
            body_lines.append(f"{indent}{stage_infos[fid].export_name}({args_str});")
            _emit_hook_lines(fid, indent)
            pos += 1

    def _emit_nodes(nodes: Sequence[Stage | LoopStage], indent: str) -> None:
        pending: list[int] = []

        def _flush() -> None:
            if pending:
                _emit_flat_run(pending, indent)
                pending.clear()

        for node in nodes:
            if isinstance(node, LoopStage):
                _flush()
                body_lines.append(
                    f"{indent}for (int32_t {node.var} = 0; "
                    f"{node.var} < (int32_t)({node.count}); ++{node.var}) {{"
                )
                _emit_nodes(node.stages, indent + "  ")
                body_lines.append(f"{indent}}}")
            else:
                pending.append(pipeline._flat_stages[flat_cursor[0]].index)
                flat_cursor[0] += 1
        _flush()

    _emit_nodes(pipeline.stages, "  ")
    fn_block = "\n".join([
        f'__attribute__((export_name("{entry_name}")))',
        f"void {entry_name}({', '.join(entry_c_params)}) {{",
        *body_lines,
        "}",
    ])
    driver_c_source = "\n\n".join([*helper_blocks, fn_block]) + "\n"
    return (
        unique_schedules, driver_c_source, layout, abi_params,
        tuple(scalar_params), tuple(size_params_out),
        tuple(loop_count_params_out), merged_sizes,
    )


def emit_wasm_pipeline_driver(
    pipeline: Pipeline,
    *,
    entry_name: str = "run_pipeline",
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
    weight_table_arg: bool = True,
    deduplicate_layers: bool = True,
    dim_hooks: Sequence[DynamicDimHook] = (),
) -> tuple[dict[str, Any], str, WasmArenaLayout]:
    """Synthesize deduplicated schedules, Wasm C driver, and static arena layout."""
    unique_schedules, driver_c_source, layout, *_ = _emit_driver_internal(
        pipeline, entry_name=entry_name, shape_hints=shape_hints,
        alignment=alignment, weights=weights, weight_table_arg=weight_table_arg,
        deduplicate_layers=deduplicate_layers, dim_hooks=dim_hooks,
    )
    return unique_schedules, driver_c_source, layout


def compile_pipeline_wasm(
    pipeline: Pipeline,
    *,
    entry_name: str = "run_pipeline",
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
    weight_table_arg: bool = True,
    deduplicate_layers: bool = True,
    dim_hooks: Sequence[DynamicDimHook] = (),
    simd128: bool = True,
    relaxed_simd: bool = True,
    relaxed_dot_mode: str = "auto",
    opt_level: int = 3,
    fast_math: bool | None = None,
    stack_size: int = 65536,
) -> WasmPipelineModule:
    """Compile a Loopty :class:`~loopty.pipeline.Pipeline` to freestanding ``.wasm``."""
    import numpy as np

    from loopty.backends.fast_math import rounding_step
    from loopty.backends.wasm import WasmKernelSig, WasmParam, compile_wasm_module

    (
        unique_schedules, driver_c_source, layout, abi_params,
        scalar_params, size_params, loop_count_params, merged_sizes,
    ) = _emit_driver_internal(
        pipeline, entry_name=entry_name, shape_hints=shape_hints,
        alignment=alignment, weights=weights, weight_table_arg=weight_table_arg,
        deduplicate_layers=deduplicate_layers, dim_hooks=dim_hooks,
    )
    if fast_math is None and not any(map(rounding_step, unique_schedules.values())):
        fast_math = True
    wmod = compile_wasm_module(
        unique_schedules, simd128=simd128, relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode, opt_level=opt_level,
        fast_math=fast_math, stack_size=stack_size, entry_glue=driver_c_source,
    )
    wparams = tuple(
        WasmParam(
            name=p, dtype=np.dtype(dt_n), is_pointer=ptr, is_output=out,
            is_temporary=False, alignment=layout.alignment,
        )
        for p, dt_n, ptr, out in abi_params
    )
    entry_sig = WasmKernelSig(
        name=entry_name, params=wparams,
        outputs=tuple(p for p, _, _, out in abi_params if out),
        array_args=tuple(p for p, _, ptr, _ in abi_params if ptr),
        value_args=tuple(p for p, _ in scalar_params),
        temporary_args=(), size_params=(*size_params, *loop_count_params),
    )
    all_exports: dict[str, Any] = {entry_name: entry_sig, **wmod.exports}
    wmod.exports[entry_name] = entry_sig
    return WasmPipelineModule(
        wasm_bytes=wmod.wasm_bytes, c_source=wmod.c_source,
        driver_c_source=driver_c_source, arena_layout=layout,
        entry_name=entry_name, exports=all_exports,
        unique_schedules=unique_schedules, weight_table_arg=weight_table_arg,
        module=wmod, pipeline_name=pipeline.name, scalar_params=scalar_params,
        size_params=size_params, loop_count_params=loop_count_params,
        _size_hints=merged_sizes, _pipeline=pipeline,
    )


_NODE_ARENA_RUNNER = r"""
const fs = require("fs");
const meta = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const wasmBytes = fs.readFileSync(meta.wasmPath);
const arenaIn = fs.readFileSync(meta.arenaInPath);

(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const exports = instance.exports;
  const memory = exports.memory;
  const fn = exports[meta.entryName];
  if (typeof fn !== "function") {
    throw new Error("Missing Wasm export: " + meta.entryName);
  }
  const align = meta.alignment || 16;
  const alignUp = (x) => (x + align - 1) & ~(align - 1);
  const heapBase = exports.__heap_base ? Number(exports.__heap_base.value) : 65536;
  const arenaPtr = alignUp(heapBase);
  const arenaEnd = alignUp(arenaPtr + Math.max(arenaIn.length, align));

  let wtPtr = 0;
  let totalEnd = arenaEnd;
  const wtOffsets = meta.weightOffsets || [];
  if (meta.useWeightTable && wtOffsets.length > 0) {
    wtPtr = arenaEnd;
    totalEnd = alignUp(wtPtr + wtOffsets.length * 4);
  }

  if (totalEnd > memory.buffer.byteLength) {
    memory.grow(Math.ceil((totalEnd - memory.buffer.byteLength) / 65536));
  }
  const memU8 = new Uint8Array(memory.buffer);
  memU8.set(arenaIn, arenaPtr);

  if (wtPtr !== 0) {
    const wtView = new Int32Array(memory.buffer, wtPtr, wtOffsets.length);
    for (let i = 0; i < wtOffsets.length; i++) {
      wtView[i] = arenaPtr + wtOffsets[i];
    }
  }

  const callArgs = [arenaPtr, wtPtr];
  for (const sc of meta.scalars) {
    callArgs.push(sc.wasmType === "i64" ? BigInt(sc.value) : Number(sc.value));
  }
  fn(...callArgs);

  const outView = new Uint8Array(memory.buffer, arenaPtr, arenaIn.length);
  fs.writeFileSync(meta.arenaOutPath, Buffer.from(outView));
})().catch((err) => {
  process.stderr.write(String(err && err.stack || err) + "\n");
  process.exit(1);
});
"""


def _run_pipeline_arena_wasm(
    wmod: Any,
    entry_name: str,
    arena_in: Any,
    *,
    layout: WasmArenaLayout,
    scalar_and_size_args: Sequence[tuple[str, int | float, str]],
    use_weight_table: bool = False,
    runtime: str | None = None,
) -> Any:
    import shutil
    import tempfile

    import numpy as np

    from loopty.backends.wasm import (
        _grow_wasmtime_memory,
        _instantiate_wasmtime,
        _run_js_runner_script,
        detect_wasm_runtime,
    )

    rt = detect_wasm_runtime(runtime)
    if rt is None:
        raise RuntimeError(
            "no WebAssembly runtime found; install 'wasmtime', 'node', or 'bun'"
        )
    align = layout.alignment
    wt_offsets = [slot.offset for slot in layout.weight_slots]

    if rt == "wasmtime":
        import ctypes

        store, exports, mem, heap_base = _instantiate_wasmtime(
            wmod.wasm_bytes, relaxed_simd=wmod.relaxed_simd
        )
        fn = exports[entry_name]
        arena_ptr = _align_up(heap_base, align)
        arena_nbytes = int(arena_in.nbytes)
        arena_end = _align_up(arena_ptr + max(arena_nbytes, align), align)
        wt_ptr = arena_end if (use_weight_table and wt_offsets) else 0
        total_end = (
            _align_up(wt_ptr + len(wt_offsets) * 4, align) if wt_ptr else arena_end
        )
        base_addr = _grow_wasmtime_memory(mem, store, total_end)
        if arena_nbytes > 0:
            ctypes.memmove(base_addr + arena_ptr, arena_in.ctypes.data, arena_nbytes)
        if wt_ptr:
            wt_arr = np.array([arena_ptr + off for off in wt_offsets], dtype=np.int32)
            ctypes.memmove(base_addr + wt_ptr, wt_arr.ctypes.data, wt_arr.nbytes)
        fn(store, arena_ptr, wt_ptr, *(v for _k, v, _wt in scalar_and_size_args))
        return np.frombuffer(
            ctypes.string_at(base_addr + arena_ptr, arena_nbytes), dtype=np.uint8
        ).copy()

    rt_bin = shutil.which(rt)
    assert rt_bin is not None
    wasm_path = wmod._ensure_wasm_file()
    with tempfile.TemporaryDirectory(prefix="loopty_pipe_wasm_") as tmpdir:
        tmp = Path(tmpdir)
        in_path, out_path = tmp / "arena_in.bin", tmp / "arena_out.bin"
        in_path.write_bytes(arena_in.tobytes())
        meta = {
            "wasmPath": str(wasm_path), "arenaInPath": str(in_path),
            "arenaOutPath": str(out_path), "entryName": entry_name,
            "alignment": align, "useWeightTable": bool(use_weight_table),
            "weightOffsets": wt_offsets,
            "scalars": [
                {"name": k, "value": str(v) if wt == "i64" else v, "wasmType": wt}
                for k, v, wt in scalar_and_size_args
            ],
        }
        _run_js_runner_script(
            rt_bin, _NODE_ARENA_RUNNER, meta, tmp_dir=tmp,
            error_label="WebAssembly pipeline execution",
        )
        return np.frombuffer(out_path.read_bytes(), dtype=np.uint8).copy()
