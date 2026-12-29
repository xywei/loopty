"""Static aligned WebAssembly linear-memory arena layout and planning."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
    from loopty.pipeline.arena import ArenaPlan, Pipeline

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
