"""Freestanding WebAssembly pipeline driver and static workspace arena compiler.

Synthesizes a zero-hand-written-C freestanding ``wasm32`` entrypoint driver from
a verified :class:`~loopty.pipeline.Pipeline` IR:

1. Plans a static 16-byte-aligned linear-memory workspace arena
   (:class:`WasmArenaLayout`) using liveness-based scratch buffer reuse from
   :mod:`loopty._pipeline.arena`.
2. Deduplicates identical stage kernels across layers and rolls consecutive
   repeated flat layer blocks into compact C loops to keep ``.wasm`` code size
   minimal.
3. Supports compact ``int32_t const *weights_table`` pointer binding (with
   automatic fallback to static arena offsets when ``weights_table == NULL``) as
   well as explicit typed pointer arguments (``weight_table_arg=False``).
4. Automatically dispatches ISL-pruned tail stages (e.g. after
   :meth:`~loopty.pipeline.Pipeline.prune_dead_slices`) to their narrowed
   schedules and supports optional dynamic runtime dimension update hooks
   (:class:`DynamicDimHook`) for token pruning.
5. Compiles the deduplicated stage schedules plus generated driver via
   :func:`~loopty.wasm.compile_wasm_module`.

This module imports only Python standard library modules at import time so
``import loopty`` and lazy package boundaries stay completely lightweight.
"""

from __future__ import annotations

import hashlib
import json
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty._pipeline.arena import ArenaPlan, LoopStage, Pipeline, Stage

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
    {
        "w",
        "weight",
        "weights",
        "bias",
        "biases",
        "gamma",
        "beta",
        "scale",
        "scales",
    }
)
_WEIGHT_PREFIXES = (
    "w_",
    "weight_",
    "weights_",
    "bias_",
    "ln",
    "norm_",
    "emb_",
    "pos_emb",
    "tok_",
    "pool_",
    "cls_",
    "gamma_",
    "beta_",
)
_WEIGHT_SUFFIXES = (
    "_w",
    "_weight",
    "_weights",
    "_bias",
    "_g",
    "_gamma",
    "_beta",
    "_s",
    "_q",
    "_wu7",
    "_wu4",
    "_wq",
    "_b",
)

_DTYPE_TO_C: dict[str, str] = {
    "float32": "float",
    "float64": "double",
    "int8": "int8_t",
    "uint8": "uint8_t",
    "int16": "int16_t",
    "uint16": "uint16_t",
    "int32": "int32_t",
    "uint32": "uint32_t",
    "int64": "int64_t",
    "uint64": "uint64_t",
    "bool": "bool",
}

_DTYPE_ITEMSIZE: dict[str, int] = {
    "float32": 4,
    "float64": 8,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "int32": 4,
    "uint32": 4,
    "int64": 8,
    "uint64": 8,
    "bool": 1,
}

_DTYPE_TO_JS_TYPED_ARRAY: dict[str, str] = {
    "float32": "Float32Array",
    "float64": "Float64Array",
    "int8": "Int8Array",
    "uint8": "Uint8Array",
    "int16": "Int16Array",
    "uint16": "Uint16Array",
    "int32": "Int32Array",
    "uint32": "Uint32Array",
    "int64": "BigInt64Array",
    "uint64": "BigUint64Array",
    "bool": "Uint8Array",
}


def _align_up(nbytes: int, alignment: int) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(
            f"alignment must be a positive power of two, got {alignment}"
        )
    return (nbytes + alignment - 1) & ~(alignment - 1)


def _dtype_name(dtype: Any) -> str:
    """Return canonical NumPy dtype name string (e.g. ``'float32'``)."""
    if isinstance(dtype, str) and dtype in _DTYPE_ITEMSIZE:
        return dtype
    from loopty._pipeline.arena import _resolve_numpy_dtype

    return str(_resolve_numpy_dtype(dtype).name)


def _eval_extent(expr: Any, sizes: Mapping[str, int]) -> int:
    """Evaluate a concrete or symbolic extent expression against ``sizes``."""
    if isinstance(expr, numbers.Integral) and not isinstance(expr, bool):
        return int(expr)
    if isinstance(expr, str):
        stripped = expr.strip()
        if stripped in sizes:
            return int(sizes[stripped])
        try:
            return int(stripped)
        except ValueError:
            pass
        # Try parsing arithmetic string expressions such as "2 * D".
        try:
            from pymbolic import evaluate, parse

            return int(evaluate(parse(stripped), dict(sizes)))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"cannot evaluate symbolic dimension {expr!r} without "
                f"shape_hints binding (have: {sorted(sizes)})"
            ) from exc

    from loopty._pipeline.arena import _eval_dim_expr

    return _eval_dim_expr(expr, sizes)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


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
        """Return a JSON-serializable dict for JS / Cloudflare Worker hosts."""
        out: dict[str, Any] = {
            "name": self.name,
            "offset": int(self.offset),
            "nbytes": int(self.nbytes),
            "dtype": str(self.dtype),
            "arrayType": self.js_typed_array,
            "shape": [int(d) for d in self.shape],
            "role": str(self.role),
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

    def offset_of(self, name: str) -> int:
        """Return the aligned byte offset of buffer ``name`` in the arena."""
        if name not in self._by_name:
            raise KeyError(
                f"unknown arena buffer {name!r}; available: {sorted(self._by_name)}"
            )
        return self._by_name[name].offset

    def slot_of(self, name: str) -> WasmBufferSlot:
        """Return the :class:`WasmBufferSlot` for buffer ``name``."""
        if name not in self._by_name:
            raise KeyError(
                f"unknown arena buffer {name!r}; available: {sorted(self._by_name)}"
            )
        return self._by_name[name]

    @property
    def offsets(self) -> dict[str, int]:
        """Mapping from buffer name to byte offset."""
        return {slot.name: slot.offset for slot in self.slots}

    @property
    def weight_table_names(self) -> tuple[str, ...]:
        """Ordered weight buffer names matching ``weights_table[i]`` indices."""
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

        # Persistent slots (inputs, weights, outputs) must be mutually disjoint
        # and disjoint from every scratch slot.
        persistent = (*self.input_slots, *self.weight_slots, *self.output_slots)
        for i, a in enumerate(persistent):
            for b in persistent[i + 1 :]:
                if (
                    a.offset < b.offset + b.nbytes
                    and b.offset < a.offset + a.nbytes
                ):
                    raise AssertionError(
                        f"persistent slots {a.name!r} and {b.name!r} overlap"
                    )
            for s in self.scratch_slots:
                if (
                    a.offset < s.offset + s.nbytes
                    and s.offset < a.offset + a.nbytes
                ):
                    raise AssertionError(
                        f"persistent slot {a.name!r} overlaps scratch slot "
                        f"{s.name!r}"
                    )

        # Simultaneously live scratch slots must be byte-disjoint.
        for i, a in enumerate(self.scratch_slots):
            for b in self.scratch_slots[i + 1 :]:
                if (
                    a.first_write is not None
                    and a.last_read is not None
                    and b.first_write is not None
                    and b.last_read is not None
                ):
                    live_overlap = (
                        a.first_write <= b.last_read
                        and b.first_write <= a.last_read
                    )
                    if not live_overlap:
                        continue
                if (
                    a.offset < b.offset + b.nbytes
                    and b.offset < a.offset + a.nbytes
                ):
                    raise AssertionError(
                        f"live scratch slots {a.name!r} "
                        f"[{a.offset},{a.offset + a.nbytes}) and {b.name!r} "
                        f"[{b.offset},{b.offset + b.nbytes}) overlap"
                    )
        return True

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation for JS / Worker hosts."""
        return {
            "total_bytes": int(self.total_bytes),
            "alignment": int(self.alignment),
            "scratch_base_offset": int(self.scratch_base_offset),
            "scratch_bytes": int(self.scratch_bytes),
            "naive_scratch_bytes": int(self.naive_scratch_bytes),
            "offsets": {slot.name: int(slot.offset) for slot in self.slots},
            "slots": {slot.name: slot.to_dict() for slot in self.slots},
            "inputs": [slot.name for slot in self.input_slots],
            "outputs": [slot.name for slot in self.output_slots],
            "weights": [slot.name for slot in self.weight_slots],
            "scratch": [slot.name for slot in self.scratch_slots],
            "weight_table": [slot.name for slot in self.weight_slots],
        }


@dataclass(frozen=True)
class DynamicDimHook:
    """Optional runtime dimension update hook for token pruning / compaction.

    Emitted immediately after ``after_stage`` in the generated Wasm driver so a
    mutable dimension variable (e.g. ``T`` / ``cur_seq``) is updated in-place
    and automatically propagated to every subsequent stage and loop iteration.
    """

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
        """Verify static arena layout invariants and compiled Wasm exports."""
        from loopty.wasm import inspect_wasm_binary

        self.arena_layout.verify()
        info = inspect_wasm_binary(self.wasm_bytes)
        exported = set(info["exports"])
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
        """Emit an ES module wrapper via the underlying :class:`WasmModule`."""
        return str(self.module.emit_mjs(wasm_filename=wasm_filename))

    def emit_worker_js(self, wasm_filename: str = "pipeline.wasm") -> str:
        """Emit a Cloudflare Worker script via the underlying ``WasmModule``."""
        return str(self.module.emit_worker_js(wasm_filename=wasm_filename))

    def emit_wrangler_toml(
        self,
        *,
        name: str = "loopty-wasm-pipeline",
        main: str = "pipeline.worker.js",
    ) -> str:
        """Emit a ``wrangler.toml`` for Cloudflare Workers deployment."""
        return str(self.module.emit_wrangler_toml(name=name, main=main))

    def save(
        self,
        dir_path: str | Path,
        *,
        name: str | None = None,
    ) -> dict[str, Path]:
        """Write ``.wasm``, ``.layout.json``, ``.mjs``, ``.worker.js``, and config."""
        out_name = name or self.entry_name
        saved = dict(self.module.save(dir_path, name=out_name))
        layout_path = Path(dir_path) / f"{out_name}.layout.json"
        layout_payload = self.arena_layout.to_dict()
        layout_payload["entry_name"] = self.entry_name
        layout_payload["weight_table_arg"] = self.weight_table_arg
        layout_payload["entry_params"] = [
            {
                "name": p.name,
                "dtype": p.dtype.name,
                "isPointer": p.is_pointer,
                "wasmType": p.wasm_type,
            }
            for p in self.exports[self.entry_name].params
        ]
        layout_path.write_text(
            json.dumps(layout_payload, indent=2) + "\n", encoding="utf-8"
        )
        saved["layout"] = layout_path
        return saved

    def run(
        self,
        *,
        runtime: str | None = None,
        use_weight_table: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute the compiled pipeline live in WebAssembly and return outputs.

        Automatically packs supplied inputs/weights into linear memory using
        :attr:`arena_layout`, invokes :attr:`entry_name`, and extracts every
        output tensor as a NumPy array (also updating caller-supplied output
        arrays in-place).
        """
        import numpy as np

        from loopty.wasm import _run_wasm_invocation

        sig = self.exports[self.entry_name]
        layout = self.arena_layout

        # Infer missing size / loop count parameters from hints & supplied arrays.
        inferred_sizes: dict[str, int] = dict(self._size_hints)
        for sname in (*self.size_params, *self.loop_count_params):
            if sname in kwargs:
                inferred_sizes[sname] = int(kwargs[sname])

        if not self.weight_table_arg:
            bound: dict[str, Any] = {}
            scratch_bytes = max(layout.scratch_bytes, layout.alignment)
            bound["arena"] = np.zeros(scratch_bytes, dtype=np.uint8)
            for slot in (*layout.input_slots, *layout.weight_slots):
                if slot.name not in kwargs:
                    raise KeyError(
                        f"pipeline {self.entry_name!r} missing buffer argument "
                        f"{slot.name!r}"
                    )
                raw = kwargs[slot.name]
                if hasattr(raw, "numpy"):
                    raw = raw.numpy()
                bound[slot.name] = np.ascontiguousarray(
                    np.asarray(raw, dtype=np.dtype(slot.dtype))
                )
            for slot in layout.output_slots:
                if slot.name in kwargs:
                    raw = kwargs[slot.name]
                    if hasattr(raw, "numpy"):
                        raw = raw.numpy()
                    bound[slot.name] = np.ascontiguousarray(
                        np.asarray(raw, dtype=np.dtype(slot.dtype))
                    )
                else:
                    bound[slot.name] = np.zeros(
                        slot.shape, dtype=np.dtype(slot.dtype)
                    )
            for pname, dt_name in self.scalar_params:
                if pname not in kwargs:
                    raise KeyError(
                        f"pipeline {self.entry_name!r} missing scalar argument "
                        f"{pname!r}"
                    )
                val = kwargs[pname]
                bound[pname] = (
                    float(val)
                    if np.dtype(dt_name).kind == "f"
                    else int(val)
                )
            for sname in (*self.size_params, *self.loop_count_params):
                if sname not in inferred_sizes:
                    raise KeyError(
                        f"pipeline {self.entry_name!r} missing size argument "
                        f"{sname!r}"
                    )
                bound[sname] = int(inferred_sizes[sname])

            results = _run_wasm_invocation(
                self.module, sig, bound, runtime=runtime
            )
            for slot in layout.output_slots:
                supplied = kwargs.get(slot.name)
                if (
                    isinstance(supplied, np.ndarray)
                    and slot.name in results
                    and supplied.shape == results[slot.name].shape
                ):
                    supplied[...] = results[slot.name]
            return results

        # Workspace-arena ABI (weight_table_arg=True):
        # Pack inputs, weights, and any initial output contents into one flat
        # byte buffer laid out according to ``layout``.
        arena_buf = np.zeros(
            max(layout.total_bytes, layout.alignment), dtype=np.uint8
        )
        for slot in (*layout.input_slots, *layout.weight_slots):
            if slot.name not in kwargs:
                raise KeyError(
                    f"pipeline {self.entry_name!r} missing buffer argument "
                    f"{slot.name!r}"
                )
            raw = kwargs[slot.name]
            if hasattr(raw, "numpy"):
                raw = raw.numpy()
            arr = np.ascontiguousarray(
                np.asarray(raw, dtype=np.dtype(slot.dtype))
            )
            raw_bytes = arr.tobytes(order="C")
            if len(raw_bytes) > slot.nbytes:
                raise ValueError(
                    f"argument {slot.name!r} has {len(raw_bytes)} bytes, "
                    f"exceeding static slot size {slot.nbytes} bytes"
                )
            arena_buf[slot.offset : slot.offset + len(raw_bytes)] = (
                np.frombuffer(raw_bytes, dtype=np.uint8)
            )
        for slot in layout.output_slots:
            if slot.name in kwargs:
                raw = kwargs[slot.name]
                if hasattr(raw, "numpy"):
                    raw = raw.numpy()
                arr = np.ascontiguousarray(
                    np.asarray(raw, dtype=np.dtype(slot.dtype))
                )
                raw_bytes = arr.tobytes(order="C")
                if len(raw_bytes) <= slot.nbytes:
                    arena_buf[slot.offset : slot.offset + len(raw_bytes)] = (
                        np.frombuffer(raw_bytes, dtype=np.uint8)
                    )

        scalar_and_size_args: list[tuple[str, int | float, str]] = []
        for pname, dt_name in self.scalar_params:
            if pname not in kwargs:
                raise KeyError(
                    f"pipeline {self.entry_name!r} missing scalar argument "
                    f"{pname!r}"
                )
            val = kwargs[pname]
            wtype = "i64" if dt_name in ("int64", "uint64") else "num"
            scalar_and_size_args.append(
                (
                    pname,
                    float(val) if np.dtype(dt_name).kind == "f" else int(val),
                    wtype,
                )
            )
        for sname in (*self.size_params, *self.loop_count_params):
            if sname not in inferred_sizes:
                raise KeyError(
                    f"pipeline {self.entry_name!r} missing size argument {sname!r}"
                )
            scalar_and_size_args.append((sname, int(inferred_sizes[sname]), "num"))

        out_arena = _run_pipeline_arena_wasm(
            self.module,
            self.entry_name,
            arena_buf,
            layout=layout,
            scalar_and_size_args=scalar_and_size_args,
            use_weight_table=use_weight_table,
            runtime=runtime,
        )

        outputs: dict[str, Any] = {}
        for slot in layout.output_slots:
            chunk = out_arena[slot.offset : slot.offset + slot.nbytes].tobytes()
            arr = (
                np.frombuffer(chunk, dtype=np.dtype(slot.dtype))
                .reshape(slot.shape)
                .copy()
            )
            outputs[slot.name] = arr
            supplied = kwargs.get(slot.name)
            if isinstance(supplied, np.ndarray) and supplied.shape == arr.shape:
                supplied[...] = arr
            elif supplied is not None and hasattr(supplied, "numpy"):
                supplied.numpy()[...] = arr
        return outputs


# ---------------------------------------------------------------------------
# Buffer role classification & static arena layout planning
# ---------------------------------------------------------------------------


def _classify_weight_names(
    pipeline: Pipeline,
    *,
    weights: Sequence[str] | None = None,
) -> set[str]:
    """Identify which read-only pipeline inputs are weights vs activations."""
    from loopty._pipeline.arena import SliceRef

    output_set = set(pipeline.outputs)
    if weights is not None:
        known_inputs = set(pipeline.inputs)
        explicit = set(weights)
        unknown = explicit - known_inputs
        if unknown:
            raise ValueError(
                f"weights contains unknown pipeline inputs: {sorted(unknown)}"
            )
        return explicit - output_set

    sliced_in_loop: set[str] = set()
    for flat in pipeline._flat_stages:
        if not flat.loop_stack:
            continue
        for binding in flat.resolved_args.values():
            if isinstance(binding, SliceRef):
                sliced_in_loop.add(binding.buffer)

    weight_names: set[str] = set()
    for name in pipeline.inputs:
        if name in output_set:
            continue
        if pipeline._buffer_is_scalar.get(name, False):
            continue
        low = name.lower()
        if (
            name in sliced_in_loop
            or low in _WEIGHT_EXACT_NAMES
            or low.startswith(_WEIGHT_PREFIXES)
            or low.endswith(_WEIGHT_SUFFIXES)
        ):
            weight_names.add(name)
    return weight_names


def _pipeline_kernel_temp_specs(
    pipeline: Pipeline,
    sizes: Mapping[str, int],
) -> list[tuple[str, int, str, tuple[int, ...], int]]:
    """Discover kernel-internal ``Scratch`` temporaries across pipeline stages.

    Returns ``(slot_name, nbytes, dtype_name, shape, stage_index)`` tuples.
    """
    out: list[tuple[str, int, str, tuple[int, ...], int]] = []
    for flat in pipeline._flat_stages:
        if not getattr(flat.term, "temporaries", ()):
            continue
        smap = pipeline._stage_size_maps.get(flat.index, {})
        local_sizes = dict(sizes)
        for stage_p, canon_p in smap.items():
            if canon_p in sizes:
                local_sizes[stage_p] = sizes[canon_p]
            elif canon_p.isdigit():
                local_sizes[stage_p] = int(canon_p)
        for tname, ttype in flat.term.temporaries:
            dt_name = _dtype_name(ttype.dtype)
            shape = tuple(_eval_extent(ax, local_sizes) for ax in ttype.axes)
            numel = 1
            for d in shape:
                numel *= d
            nbytes = numel * _DTYPE_ITEMSIZE[dt_name]
            out.append(
                (f"__stage{flat.index}_{tname}", nbytes, dt_name, shape, flat.index)
            )
    return out


def plan_wasm_arena(
    pipeline: Pipeline,
    *,
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
) -> WasmArenaLayout:
    """Plan a static 16-byte-aligned linear-memory workspace for ``pipeline``.

    Uses :meth:`~loopty.pipeline.Pipeline.plan_arena` liveness coloring to pack
    intermediate scratch buffers with non-overlapping lifetimes into minimal
    peak Wasm linear memory, while placing inputs, weights, and outputs in
    strictly disjoint aligned slots.
    """
    align = int(alignment)
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(
            f"alignment must be a positive power of two, got {alignment}"
        )

    merged_sizes: dict[str, int] = {
        **pipeline.size_hints,
        **{k: int(v) for k, v in (shape_hints or {}).items()},
    }
    weight_set = _classify_weight_names(pipeline, weights=weights)
    output_set = set(pipeline.outputs)

    def _buffer_shape_nbytes_dtype(name: str) -> tuple[tuple[int, ...], int, str]:
        shape_exprs = pipeline._buffer_shapes.get(name, ())
        if not shape_exprs:
            raise ValueError(
                f"buffer {name!r} has unknown shape; declare a BufferSpec "
                f"with explicit shape on Pipeline"
            )
        dt_raw = pipeline._buffer_dtypes.get(name)
        if dt_raw is None:
            raise ValueError(f"buffer {name!r} has unknown dtype")
        dt_name = _dtype_name(dt_raw)
        concrete_shape = tuple(
            _eval_extent(ax, merged_sizes) for ax in shape_exprs
        )
        numel = 1
        for d in concrete_shape:
            if d < 0:
                raise ValueError(
                    f"buffer {name!r} has negative dimension {d} in {concrete_shape}"
                )
            numel *= d
        nbytes = numel * _DTYPE_ITEMSIZE[dt_name]
        return concrete_shape, nbytes, dt_name

    cursor = 0
    input_slots: list[WasmBufferSlot] = []
    weight_slots: list[WasmBufferSlot] = []
    output_slots: list[WasmBufferSlot] = []

    # 1. Input activation slots (read-only inputs not classified as weights).
    for name in pipeline.inputs:
        if name in output_set or name in weight_set:
            continue
        if pipeline._buffer_is_scalar.get(name, False):
            continue
        shape, nbytes, dt_name = _buffer_shape_nbytes_dtype(name)
        offset = _align_up(cursor, align)
        input_slots.append(
            WasmBufferSlot(
                name=name,
                offset=offset,
                nbytes=nbytes,
                dtype=dt_name,
                shape=shape,
                role="input",
            )
        )
        cursor = _align_up(offset + max(nbytes, 1), align)

    # 2. Weight slots (ordered deterministically in pipeline input order).
    for name in pipeline.inputs:
        if name not in weight_set:
            continue
        if pipeline._buffer_is_scalar.get(name, False):
            continue
        shape, nbytes, dt_name = _buffer_shape_nbytes_dtype(name)
        offset = _align_up(cursor, align)
        weight_slots.append(
            WasmBufferSlot(
                name=name,
                offset=offset,
                nbytes=nbytes,
                dtype=dt_name,
                shape=shape,
                role="weight",
            )
        )
        cursor = _align_up(offset + max(nbytes, 1), align)

    # 3. Output slots (including in-place input/output buffers once).
    for name in pipeline.outputs:
        if pipeline._buffer_is_scalar.get(name, False):
            continue
        shape, nbytes, dt_name = _buffer_shape_nbytes_dtype(name)
        offset = _align_up(cursor, align)
        output_slots.append(
            WasmBufferSlot(
                name=name,
                offset=offset,
                nbytes=nbytes,
                dtype=dt_name,
                shape=shape,
                role="output",
            )
        )
        cursor = _align_up(offset + max(nbytes, 1), align)

    # 4. Internal arena buffer slots packed via liveness-colored ArenaPlan.
    max_scratch_align = align
    for sspec in pipeline._scratch_specs.values():
        if sspec.alignment is not None:
            max_scratch_align = max(max_scratch_align, int(sspec.alignment))
    scratch_base = _align_up(cursor, max_scratch_align)
    arena_plan: ArenaPlan = pipeline.plan_arena(
        sizes=merged_sizes, alignment=align
    )
    scratch_slots: list[WasmBufferSlot] = []
    for name in pipeline.internal_buffers:
        alloc = arena_plan.allocations[name]
        dt_name = _dtype_name(alloc.dtype if alloc.dtype is not None else "uint8")
        scratch_slots.append(
            WasmBufferSlot(
                name=name,
                offset=scratch_base + alloc.offset,
                nbytes=alloc.nbytes,
                dtype=dt_name,
                shape=tuple(int(d) for d in alloc.shape),
                role="scratch",
                first_write=alloc.first_write,
                last_read=alloc.last_read,
            )
        )

    scratch_region_bytes = arena_plan.arena_bytes
    naive_scratch_bytes = arena_plan.naive_scratch_bytes

    # 5. Kernel-internal Scratch temporaries (live only during their own stage).
    ktmps = _pipeline_kernel_temp_specs(pipeline, merged_sizes)
    for tslot_name, tnbytes, tdt_name, tshape, stage_idx in ktmps:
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
                name=tslot_name,
                offset=scratch_base + cand,
                nbytes=tnbytes,
                dtype=tdt_name,
                shape=tshape,
                role="scratch",
                first_write=stage_idx,
                last_read=stage_idx,
            )
        )
        scratch_region_bytes = max(
            scratch_region_bytes, _align_up(cand + aligned_t, align)
        )

    total_bytes = _align_up(scratch_base + scratch_region_bytes, align)
    all_slots = tuple(
        [*input_slots, *weight_slots, *output_slots, *scratch_slots]
    )
    layout = WasmArenaLayout(
        total_bytes=total_bytes,
        alignment=align,
        slots=all_slots,
        input_slots=tuple(input_slots),
        output_slots=tuple(output_slots),
        weight_slots=tuple(weight_slots),
        scratch_slots=tuple(scratch_slots),
        scratch_base_offset=scratch_base,
        scratch_bytes=scratch_region_bytes,
        naive_scratch_bytes=naive_scratch_bytes,
    )
    layout.verify()
    return layout


# ---------------------------------------------------------------------------
# Stage lowering, kernel deduplication, and C driver synthesis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoweredStageInfo:
    flat_index: int
    export_name: str
    schedule: Any
    lp_kernel: Any
    lowering: Any
    const_param_names: frozenset[str]


def _parse_const_pointer_params(main_fn_c: str, fn_name: str) -> frozenset[str]:
    """Extract pointer parameter names marked ``const`` in Loopy's C header."""
    pat = re.compile(
        rf"(?m)^(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+{re.escape(fn_name)}\s*\(([^)]*)\)"
    )
    m = pat.search(main_fn_c)
    if m is None:
        return frozenset()
    const_names: set[str] = set()
    for part in m.group(1).split(","):
        p = part.strip()
        if "*" not in p:
            continue
        before_star = p.split("*", 1)[0]
        if re.search(r"\bconst\b", before_star):
            tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", p)
            if tokens:
                const_names.add(tokens[-1])
    return frozenset(const_names)


def _normalize_fn_body_for_dedup(main_fn: str, fn_name: str) -> str:
    """Replace the function definition name with a canonical placeholder."""
    pat = re.compile(
        rf"(?m)^((?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+){re.escape(fn_name)}(\s*\()"
    )
    return pat.sub(r"\1__LOOPTY_STAGE_FN__\2", main_fn, count=1)


def _prepare_unique_stage_schedules(
    pipeline: Pipeline,
    *,
    entry_name: str,
    deduplicate_layers: bool,
) -> tuple[dict[str, Any], dict[int, _LoweredStageInfo]]:
    """Validate every stage for ``target='wasm'`` and deduplicate identical kernels."""
    import loopy as lp

    from loopty.isl_reading import declining
    from loopty.refusal import naming_the_fix
    from loopty.schedule import Schedule
    from loopty.wasm import (
        _resolve_for_wasm,
        _split_helpers_and_body,
        _strip_headers_and_pragmas,
    )

    unique_schedules: dict[str, Any] = {}
    dedup_cache: dict[str, tuple[str, Any, Any, Any, frozenset[str]]] = {}
    stage_infos: dict[int, _LoweredStageInfo] = {}
    used_names: set[str] = {entry_name}

    def _alloc_export_name(base_raw: str, stage_idx: int) -> str:
        base = re.sub(r"[^A-Za-z0-9_]", "_", base_raw) or f"stage_{stage_idx}"
        if not base[0].isalpha() and base[0] != "_":
            base = f"k_{base}"
        if deduplicate_layers and base not in used_names:
            used_names.add(base)
            return base
        candidate = f"{base}_s{stage_idx}"
        suffix = 0
        while candidate in used_names:
            suffix += 1
            candidate = f"{base}_s{stage_idx}_{suffix}"
        used_names.add(candidate)
        return candidate

    with declining():
        for flat in pipeline._flat_stages:
            obj = flat.stage.schedule
            if isinstance(obj, Schedule):
                sched = obj if obj.target == "wasm" else obj.retarget("wasm")
            else:
                sched = Schedule(obj, target="wasm")

            term, lp_kernel, lowering = _resolve_for_wasm(sched)
            fn_name = lp_kernel.default_entrypoint.name
            with naming_the_fix(lowering):
                raw_c = lp.generate_code_v2(lp_kernel).device_code()

            cleaned = _strip_headers_and_pragmas(raw_c, simd128=True)
            _helpers, main_fn = _split_helpers_and_body(cleaned, fn_name)
            const_params = _parse_const_pointer_params(main_fn, fn_name)

            arg_sig = tuple(
                (a.name, isinstance(a, lp.ArrayArg), str(a.dtype.numpy_dtype))
                for a in lp_kernel.default_entrypoint.args
            )
            norm_fn = _normalize_fn_body_for_dedup(main_fn, fn_name)
            dedup_key = hashlib.sha256(
                f"{norm_fn}\n{arg_sig!r}".encode()
            ).hexdigest()

            if deduplicate_layers and dedup_key in dedup_cache:
                exp_name, d_sched, d_k, d_low, d_const = dedup_cache[dedup_key]
            else:
                exp_name = _alloc_export_name(fn_name, flat.index)
                unique_schedules[exp_name] = sched
                d_sched, d_k, d_low, d_const = (
                    sched,
                    lp_kernel,
                    lowering,
                    const_params,
                )
                if deduplicate_layers:
                    dedup_cache[dedup_key] = (
                        exp_name,
                        d_sched,
                        d_k,
                        d_low,
                        d_const,
                    )

            stage_infos[flat.index] = _LoweredStageInfo(
                flat_index=flat.index,
                export_name=exp_name,
                schedule=d_sched,
                lp_kernel=d_k,
                lowering=d_low,
                const_param_names=d_const,
            )

    return unique_schedules, stage_infos


@dataclass(frozen=True)
class _RenderedArg:
    """Resolved C argument descriptor for one stage parameter."""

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
    """Build exact C call args matching ``info.lp_kernel.default_entrypoint.args``."""
    import loopy as lp

    from loopty._pipeline.arena import _binding_target, _format_c_literal

    stage_smap = pipeline._stage_size_maps[flat.index]
    temp_set = set(info.lowering.temporaries)
    param_names = {p for p, _ in flat.term.params}

    rendered: list[_RenderedArg] = []
    for lp_arg in info.lp_kernel.default_entrypoint.args:
        aname = lp_arg.name
        is_ptr = isinstance(lp_arg, lp.ArrayArg)
        dt_name = str(lp_arg.dtype.numpy_dtype.name)
        ctype = _DTYPE_TO_C[dt_name]
        is_const = aname in info.const_param_names
        ptr_qual = f"{ctype} const *" if is_const else f"{ctype} *"

        if aname in param_names:
            binding = flat.resolved_args[aname]
            target, off, lit = _binding_target(binding)
            if target is None and lit is not None:
                rendered.append(
                    _RenderedArg(
                        expr=_format_c_literal(lit, lp_arg.dtype.numpy_dtype),
                        is_pointer=False,
                        ctype=ctype,
                        is_const_ptr=False,
                    )
                )
                continue
            assert target is not None
            if is_ptr:
                slot = layout.slot_of(target)
                is_w = target in weight_index_by_name
                w_idx = weight_index_by_name.get(target)
                if weight_table_arg:
                    base_expr = target
                    arena_off = slot.offset
                else:
                    base_expr = target
                    arena_off = (
                        slot.offset - layout.scratch_base_offset
                        if slot.role == "scratch"
                        else None
                    )
                if off is not None:
                    full_expr = f"({ptr_qual})(({base_expr}) + ({off}))"
                else:
                    full_expr = f"({ptr_qual})({base_expr})"
                rendered.append(
                    _RenderedArg(
                        expr=full_expr,
                        is_pointer=True,
                        ctype=ctype,
                        is_const_ptr=is_const,
                        buffer_name=target,
                        slice_offset=off,
                        is_weight=is_w,
                        weight_index=w_idx,
                        arena_offset=arena_off,
                    )
                )
            else:
                rendered.append(
                    _RenderedArg(
                        expr=f"({ctype})({target})",
                        is_pointer=False,
                        ctype=ctype,
                        is_const_ptr=False,
                    )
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
                    expr=f"({ptr_qual})(arena + {rel_off}U)",
                    is_pointer=True,
                    ctype=ctype,
                    is_const_ptr=is_const,
                    buffer_name=tslot_name,
                    arena_offset=rel_off,
                )
            )
        else:
            mapped = stage_smap.get(aname, aname)
            rendered.append(
                _RenderedArg(
                    expr=f"({ctype})({mapped})",
                    is_pointer=False,
                    ctype=ctype,
                    is_const_ptr=False,
                )
            )
    return rendered


def _is_arithmetic_progression(vals: Sequence[int]) -> tuple[bool, int, int]:
    """Return ``(ok, start, stride)`` if ``vals[i] == start + i * stride``."""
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
    """Find best ``(block_len, repeat_count)`` starting at ``start_pos``."""
    n = len(stage_indices)
    max_k = (n - start_pos) // 2
    if max_k < 1:
        return None

    best: tuple[int, int] | None = None
    best_covered = 0

    for k in range(1, max_k + 1):
        base_fids = stage_indices[start_pos : start_pos + k]
        if any(fid in hooked_indices for fid in base_fids):
            continue
        base_kernels = [stage_infos[fid].export_name for fid in base_fids]
        base_arg_shapes = [
            [(a.is_pointer, a.ctype, a.is_const_ptr) for a in stage_args[fid]]
            for fid in base_fids
        ]

        repeats = 1
        while start_pos + (repeats + 1) * k <= n:
            cand_fids = stage_indices[
                start_pos + repeats * k : start_pos + (repeats + 1) * k
            ]
            if any(fid in hooked_indices for fid in cand_fids):
                break
            cand_kernels = [stage_infos[fid].export_name for fid in cand_fids]
            if cand_kernels != base_kernels:
                break
            cand_arg_shapes = [
                [(a.is_pointer, a.ctype, a.is_const_ptr) for a in stage_args[fid]]
                for fid in cand_fids
            ]
            if cand_arg_shapes != base_arg_shapes:
                break
            repeats += 1

        if repeats >= 2:
            covered = k * repeats
            if covered > best_covered:
                best_covered = covered
                best = (k, repeats)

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
    """Emit a compact C ``for`` loop over ``L`` consecutive identical blocks."""
    n_layers = len(block_fids)
    block_len = len(block_fids[0])
    loop_var = f"_layer_{block_id}"

    pre_lines: list[str] = []
    call_lines: list[str] = []

    for j in range(block_len):
        info = stage_infos[block_fids[0][j]]
        n_args = len(stage_args[block_fids[0][j]])
        call_arg_exprs: list[str] = []

        for a_idx in range(n_args):
            per_layer = [
                stage_args[block_fids[layer_i][j]][a_idx]
                for layer_i in range(n_layers)
            ]
            first = per_layer[0]

            # 1. All expressions textually identical -> loop-invariant!
            if all(a.expr == first.expr for a in per_layer):
                call_arg_exprs.append(first.expr)
                continue

            # 2. All non-weight arena pointers with identical static byte offset
            #    and no dynamic slice offset (e.g. arena-reused scratch slots)!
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
                ptr_qual = (
                    f"{first.ctype} const *"
                    if first.is_const_ptr
                    else f"{first.ctype} *"
                )
                if all(o == offs[0] for o in offs):
                    call_arg_exprs.append(f"({ptr_qual})(arena + {offs[0]}U)")
                else:
                    arr_name = f"_blk{block_id}_s{j}_a{a_idx}_off"
                    vals_s = ", ".join(f"{o}U" for o in offs)
                    pre_lines.append(
                        f"{indent}uint32_t const {arr_name}[{n_layers}] = "
                        f"{{ {vals_s} }};"
                    )
                    call_arg_exprs.append(
                        f"({ptr_qual})(arena + {arr_name}[{loop_var}])"
                    )
                continue

            # 3. Per-layer weight pointers with weight_table_arg=True!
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
                w_indices = [int(a.weight_index) for a in per_layer]  # type: ignore[arg-type]
                offs = [int(a.arena_offset) for a in per_layer]  # type: ignore[arg-type]
                ptr_qual = (
                    f"{first.ctype} const *"
                    if first.is_const_ptr
                    else f"{first.ctype} *"
                )
                off_arr = f"_blk{block_id}_s{j}_a{a_idx}_off"
                pre_lines.append(
                    f"{indent}uint32_t const {off_arr}[{n_layers}] = "
                    f"{{ {', '.join(f'{o}U' for o in offs)} }};"
                )
                is_ap, start_i, stride_i = _is_arithmetic_progression(w_indices)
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
                        f"{{ {', '.join(str(i) for i in w_indices)} }};"
                    )
                    wt_idx_expr = f"{wt_arr}[{loop_var}]"
                call_arg_exprs.append(
                    f"(weights_table ? ({ptr_qual})(uintptr_t)"
                    f"weights_table[{wt_idx_expr}] : "
                    f"({ptr_qual})(arena + {off_arr}[{loop_var}]))"
                )
                continue

            # 4. General pointer or scalar table fallback
            tbl_name = f"_blk{block_id}_s{j}_a{a_idx}"
            if first.is_pointer:
                ptr_decl = (
                    f"{first.ctype} const *const"
                    if first.is_const_ptr
                    else f"{first.ctype} *const"
                )
                pre_lines.append(
                    f"{indent}{ptr_decl} {tbl_name}[{n_layers}] = "
                    f"{{ {', '.join(a.expr for a in per_layer)} }};"
                )
            else:
                pre_lines.append(
                    f"{indent}{first.ctype} const {tbl_name}[{n_layers}] = "
                    f"{{ {', '.join(a.expr for a in per_layer)} }};"
                )
            call_arg_exprs.append(f"{tbl_name}[{loop_var}]")

        call_lines.append(
            f"{indent}  {info.export_name}({', '.join(call_arg_exprs)});"
        )

    lines = list(pre_lines)
    lines.append(
        f"{indent}for (int32_t {loop_var} = 0; {loop_var} < {n_layers}; "
        f"++{loop_var}) {{"
    )
    lines.extend(call_lines)
    lines.append(f"{indent}}}")
    return lines


def _resolve_hooks_by_stage(
    pipeline: Pipeline,
    dim_hooks: Sequence[DynamicDimHook],
) -> tuple[dict[int, list[DynamicDimHook]], set[str]]:
    """Map each :class:`DynamicDimHook` to its target flat stage index."""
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

        if isinstance(hook.after_stage, int) and not isinstance(
            hook.after_stage, bool
        ):
            if not (0 <= hook.after_stage < len(pipeline._flat_stages)):
                raise ValueError(
                    f"DynamicDimHook after_stage index {hook.after_stage} out "
                    f"of range [0, {len(pipeline._flat_stages)})"
                )
            hooks_by_idx.setdefault(hook.after_stage, []).append(hook)
        else:
            target_name = str(hook.after_stage)
            matched = [
                f.index
                for f in pipeline._flat_stages
                if f.stage.name == target_name or f.term.name == target_name
            ]
            if not matched:
                raise ValueError(
                    f"DynamicDimHook after_stage {target_name!r} matched no "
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
    """Internal driver synthesizer returning schedules, C source, layout, and ABI."""
    from loopty._pipeline.arena import LoopStage

    if not entry_name.isidentifier():
        raise ValueError(
            f"entry_name must be a valid C identifier, got {entry_name!r}"
        )

    merged_sizes = {
        **pipeline.size_hints,
        **{k: int(v) for k, v in (shape_hints or {}).items()},
    }
    layout = plan_wasm_arena(
        pipeline,
        shape_hints=shape_hints,
        alignment=alignment,
        weights=weights,
    )
    unique_schedules, stage_infos = _prepare_unique_stage_schedules(
        pipeline,
        entry_name=entry_name,
        deduplicate_layers=deduplicate_layers,
    )
    hooks_by_idx, mutated_dims = _resolve_hooks_by_stage(pipeline, dim_hooks)

    weight_index_by_name = {
        slot.name: i for i, slot in enumerate(layout.weight_slots)
    }
    stage_args: dict[int, list[_RenderedArg]] = {
        flat.index: _resolve_stage_call_args(
            pipeline,
            flat,
            stage_infos[flat.index],
            layout,
            weight_table_arg=weight_table_arg,
            weight_index_by_name=weight_index_by_name,
        )
        for flat in pipeline._flat_stages
    }

    # Build entrypoint C parameter list and ABI metadata:
    # each entry is (name, dtype_name, is_pointer, is_output).
    entry_c_params: list[str] = []
    abi_params: list[tuple[str, str, bool, bool]] = []
    scalar_params: list[tuple[str, str]] = []
    seen_params: set[str] = set()

    if weight_table_arg:
        entry_c_params.append("uint8_t *__restrict__ arena")
        abi_params.append(("arena", "uint8", True, True))
        seen_params.add("arena")
        entry_c_params.append("int32_t const *__restrict__ weights_table")
        abi_params.append(("weights_table", "int32", True, False))
        seen_params.add("weights_table")
    else:
        for slot in (*layout.input_slots, *layout.weight_slots):
            ctype = _DTYPE_TO_C[slot.dtype]
            entry_c_params.append(f"{ctype} const *__restrict__ {slot.name}")
            abi_params.append((slot.name, slot.dtype, True, False))
            seen_params.add(slot.name)
        for slot in layout.output_slots:
            ctype = _DTYPE_TO_C[slot.dtype]
            entry_c_params.append(f"{ctype} *__restrict__ {slot.name}")
            abi_params.append((slot.name, slot.dtype, True, True))
            seen_params.add(slot.name)
        entry_c_params.append("uint8_t *__restrict__ arena")
        abi_params.append(("arena", "uint8", True, False))
        seen_params.add("arena")

    # Scalar pipeline inputs
    for name in pipeline.inputs:
        if name in seen_params or not pipeline._buffer_is_scalar.get(name, False):
            continue
        dt_name = _dtype_name(pipeline._buffer_dtypes.get(name, "float64"))
        ctype = _DTYPE_TO_C[dt_name]
        qual = "" if name in mutated_dims else "const "
        entry_c_params.append(f"{ctype} {qual}{name}")
        abi_params.append((name, dt_name, False, False))
        scalar_params.append((name, dt_name))
        seen_params.add(name)

    # Symbolic size parameters (native Wasm32 int32_t for zero BigInt friction)
    size_params_out: list[str] = []
    for sname in pipeline.size_params:
        if sname in seen_params:
            continue
        qual = "" if sname in mutated_dims else "const "
        entry_c_params.append(f"int32_t {qual}{sname}")
        abi_params.append((sname, "int32", False, False))
        size_params_out.append(sname)
        seen_params.add(sname)

    loop_count_params_out: list[str] = []
    for lname in pipeline.loop_count_params:
        if lname in seen_params:
            continue
        qual = "" if lname in mutated_dims else "const "
        entry_c_params.append(f"int32_t {qual}{lname}")
        abi_params.append((lname, "int32", False, False))
        loop_count_params_out.append(lname)
        seen_params.add(lname)

    # Emit helper C functions attached to dynamic dimension hooks
    helper_blocks: list[str] = []
    seen_helpers: set[str] = set()
    for hook in dim_hooks:
        if hook.helper_c:
            hc = hook.helper_c.strip()
            if hc and hc not in seen_helpers:
                seen_helpers.add(hc)
                helper_blocks.append(hc)

    # Emit entrypoint body
    body_lines: list[str] = [
        f"  /* Static {layout.alignment}-byte-aligned Wasm arena: "
        f"{layout.total_bytes} B total "
        f"(scratch {layout.scratch_bytes} B vs naive "
        f"{layout.naive_scratch_bytes} B) */",
    ]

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
                f"weights_table ? ({ctype} const *)(uintptr_t)"
                f"weights_table[{w_idx}] : "
                f"({ctype} const *)(arena + {slot.offset}U);"
            )
        for slot in layout.output_slots:
            ctype = _DTYPE_TO_C[slot.dtype]
            body_lines.append(
                f"  {ctype} *__restrict__ {slot.name} = "
                f"({ctype} *)(arena + {slot.offset}U);"
            )
        for slot in layout.scratch_slots:
            if slot.name.startswith("__stage"):
                continue
            ctype = _DTYPE_TO_C[slot.dtype]
            body_lines.append(
                f"  {ctype} *__restrict__ {slot.name} = "
                f"({ctype} *)(arena + {slot.offset}U);"
            )
            sspec = pipeline._scratch_specs.get(slot.name)
            if sspec is not None and sspec.zero_init:
                body_lines.append(
                    f"  for (size_t _zi_{slot.name} = 0; "
                    f"_zi_{slot.name} < {slot.nbytes}U; ++_zi_{slot.name}) "
                    f"{{ (arena + {slot.offset}U)[_zi_{slot.name}] = 0; }}"
                )
    else:
        if not layout.scratch_slots:
            body_lines.append("  (void)arena;")
        for slot in layout.scratch_slots:
            if slot.name.startswith("__stage"):
                continue
            ctype = _DTYPE_TO_C[slot.dtype]
            rel_off = slot.offset - layout.scratch_base_offset
            body_lines.append(
                f"  {ctype} *__restrict__ {slot.name} = "
                f"({ctype} *)(arena + {rel_off}U);"
            )
            sspec = pipeline._scratch_specs.get(slot.name)
            if sspec is not None and sspec.zero_init:
                body_lines.append(
                    f"  for (size_t _zi_{slot.name} = 0; "
                    f"_zi_{slot.name} < {slot.nbytes}U; ++_zi_{slot.name}) "
                    f"{{ (arena + {rel_off}U)[_zi_{slot.name}] = 0; }}"
                )

    flat_cursor = [0]
    rolled_counter = [0]
    hooked_indices = set(hooks_by_idx)

    def _emit_hook_lines(flat_idx: int, indent: str) -> None:
        for hook in hooks_by_idx.get(flat_idx, ()):
            if hook.condition:
                body_lines.append(f"{indent}if ({hook.condition}) {{")
                body_lines.append(
                    f"{indent}  {hook.dim_name} = (int32_t)({hook.update_expr});"
                )
                body_lines.append(f"{indent}}}")
            else:
                body_lines.append(
                    f"{indent}{hook.dim_name} = (int32_t)({hook.update_expr});"
                )

    def _emit_flat_run(fids: list[int], indent: str) -> None:
        pos = 0
        n = len(fids)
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
                        block_id=bid,
                        block_fids=block_fids,
                        stage_infos=stage_infos,
                        stage_args=stage_args,
                        weight_table_arg=weight_table_arg,
                        indent=indent,
                    )
                )
                pos += block_len * repeats
                continue

            fid = fids[pos]
            info = stage_infos[fid]
            args_str = ", ".join(a.expr for a in stage_args[fid])
            body_lines.append(f"{indent}{info.export_name}({args_str});")
            _emit_hook_lines(fid, indent)
            pos += 1

    def _emit_nodes(nodes: Sequence[Stage | LoopStage], indent: str) -> None:
        pending_fids: list[int] = []

        def _flush() -> None:
            if pending_fids:
                _emit_flat_run(pending_fids, indent)
                pending_fids.clear()

        for node in nodes:
            if isinstance(node, LoopStage):
                _flush()
                count_expr = str(node.count)
                body_lines.append(
                    f"{indent}for (int32_t {node.var} = 0; "
                    f"{node.var} < (int32_t)({count_expr}); ++{node.var}) {{"
                )
                _emit_nodes(node.stages, indent + "  ")
                body_lines.append(f"{indent}}}")
            else:
                fid = pipeline._flat_stages[flat_cursor[0]].index
                flat_cursor[0] += 1
                pending_fids.append(fid)
        _flush()

    _emit_nodes(pipeline.stages, "  ")

    fn_lines = [
        f'__attribute__((export_name("{entry_name}")))',
        f"void {entry_name}({', '.join(entry_c_params)}) {{",
        *body_lines,
        "}",
    ]
    driver_parts = [*helper_blocks, "\n".join(fn_lines)]
    driver_c_source = "\n\n".join(driver_parts) + "\n"

    return (
        unique_schedules,
        driver_c_source,
        layout,
        abi_params,
        tuple(scalar_params),
        tuple(size_params_out),
        tuple(loop_count_params_out),
        merged_sizes,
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
    """Synthesize deduplicated schedules, freestanding Wasm C driver, and arena layout.

    Returns ``(unique_schedules, driver_c_source, arena_layout)`` ready to pass
    to ``compile_wasm_module(unique_schedules, entry_glue=driver_c_source)``.
    """
    unique_schedules, driver_c_source, layout, *_rest = _emit_driver_internal(
        pipeline,
        entry_name=entry_name,
        shape_hints=shape_hints,
        alignment=alignment,
        weights=weights,
        weight_table_arg=weight_table_arg,
        deduplicate_layers=deduplicate_layers,
        dim_hooks=dim_hooks,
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
    fast_math: bool = True,
    stack_size: int = 65536,
) -> WasmPipelineModule:
    """Compile a Loopty :class:`~loopty.pipeline.Pipeline` to freestanding ``.wasm``.

    Zero hand-written C required: deduplicates stage kernels, plans a static
    16-byte-aligned linear-memory arena, synthesizes the C99 Wasm driver, and
    compiles everything in one freestanding module via
    :func:`~loopty.wasm.compile_wasm_module`.
    """
    import numpy as np

    from loopty.wasm import WasmKernelSig, WasmParam, compile_wasm_module

    (
        unique_schedules,
        driver_c_source,
        layout,
        abi_params,
        scalar_params,
        size_params,
        loop_count_params,
        merged_sizes,
    ) = _emit_driver_internal(
        pipeline,
        entry_name=entry_name,
        shape_hints=shape_hints,
        alignment=alignment,
        weights=weights,
        weight_table_arg=weight_table_arg,
        deduplicate_layers=deduplicate_layers,
        dim_hooks=dim_hooks,
    )

    wmod = compile_wasm_module(
        unique_schedules,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode,
        opt_level=opt_level,
        fast_math=fast_math,
        stack_size=stack_size,
        entry_glue=driver_c_source,
    )

    wparams = tuple(
        WasmParam(
            name=pname,
            dtype=np.dtype(dt_name),
            is_pointer=is_ptr,
            is_output=is_out,
            is_temporary=False,
            alignment=layout.alignment,
        )
        for pname, dt_name, is_ptr, is_out in abi_params
    )
    entry_sig = WasmKernelSig(
        name=entry_name,
        params=wparams,
        outputs=tuple(
            pname
            for pname, _dt, _ptr, is_out in abi_params
            if is_out
        ),
        array_args=tuple(
            pname for pname, _dt, is_ptr, _out in abi_params if is_ptr
        ),
        value_args=tuple(pname for pname, _dt in scalar_params),
        temporary_args=(),
        size_params=tuple([*size_params, *loop_count_params]),
    )

    # Register entrypoint signature on both WasmPipelineModule and WasmModule
    # so ``.exports[entry_name]`` and ``.emit_mjs()`` expose the driver cleanly.
    all_exports: dict[str, Any] = {entry_name: entry_sig, **wmod.exports}
    wmod.exports[entry_name] = entry_sig

    return WasmPipelineModule(
        wasm_bytes=wmod.wasm_bytes,
        c_source=wmod.c_source,
        driver_c_source=driver_c_source,
        arena_layout=layout,
        entry_name=entry_name,
        exports=all_exports,
        unique_schedules=unique_schedules,
        weight_table_arg=weight_table_arg,
        module=wmod,
        pipeline_name=pipeline.name,
        scalar_params=scalar_params,
        size_params=size_params,
        loop_count_params=loop_count_params,
        _size_hints=merged_sizes,
    )


# ---------------------------------------------------------------------------
# Live arena execution helper (wasmtime / node / bun)
# ---------------------------------------------------------------------------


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
    """Run an arena-ABI Wasm pipeline entrypoint via wasmtime, node, or bun."""
    import shutil
    import subprocess
    import tempfile

    import numpy as np

    from loopty.wasm import detect_wasm_runtime

    rt = detect_wasm_runtime(runtime)
    if rt is None:
        raise RuntimeError(
            "no WebAssembly runtime found; install 'wasmtime', 'node', or 'bun'"
        )

    align = layout.alignment
    wt_offsets = [slot.offset for slot in layout.weight_slots]

    if rt == "wasmtime":
        import ctypes

        import wasmtime

        config = wasmtime.Config()
        config.wasm_simd = True
        if wmod.relaxed_simd and hasattr(config, "wasm_relaxed_simd"):
            config.wasm_relaxed_simd = True
        engine = wasmtime.Engine(config)
        store = wasmtime.Store(engine)
        module = wasmtime.Module(engine, wmod.wasm_bytes)
        instance = wasmtime.Instance(store, module, [])
        exports = instance.exports(store)
        mem = exports["memory"]
        fn = exports[entry_name]

        heap_base = 65536
        if "__heap_base" in exports:
            heap_base = int(exports["__heap_base"].value(store))
        arena_ptr = _align_up(heap_base, align)
        arena_nbytes = int(arena_in.nbytes)
        arena_end = _align_up(arena_ptr + max(arena_nbytes, align), align)

        wt_ptr = 0
        total_end = arena_end
        if use_weight_table and wt_offsets:
            wt_ptr = arena_end
            total_end = _align_up(wt_ptr + len(wt_offsets) * 4, align)

        cur_bytes = mem.data_len(store)
        if total_end > cur_bytes:
            mem.grow(store, (total_end - cur_bytes + 65535) // 65536)

        base_addr = ctypes.addressof(mem.data_ptr(store).contents)
        if arena_nbytes > 0:
            ctypes.memmove(base_addr + arena_ptr, arena_in.ctypes.data, arena_nbytes)
        if wt_ptr != 0:
            wt_arr = np.array(
                [arena_ptr + off for off in wt_offsets], dtype=np.int32
            )
            ctypes.memmove(base_addr + wt_ptr, wt_arr.ctypes.data, wt_arr.nbytes)

        call_args = [arena_ptr, wt_ptr, *(v for _k, v, _wt in scalar_and_size_args)]
        fn(store, *call_args)

        out_bytes = ctypes.string_at(base_addr + arena_ptr, arena_nbytes)
        return np.frombuffer(out_bytes, dtype=np.uint8).copy()

    rt_bin = shutil.which(rt)
    assert rt_bin is not None
    wasm_path = wmod._ensure_wasm_file()
    with tempfile.TemporaryDirectory(prefix="loopty_pipe_wasm_") as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "arena_in.bin"
        out_path = tmp / "arena_out.bin"
        meta_path = tmp / "meta.json"
        runner_path = tmp / "runner.cjs"
        in_path.write_bytes(arena_in.tobytes())
        runner_path.write_text(_NODE_ARENA_RUNNER, encoding="utf-8")
        meta = {
            "wasmPath": str(wasm_path),
            "arenaInPath": str(in_path),
            "arenaOutPath": str(out_path),
            "entryName": entry_name,
            "alignment": align,
            "useWeightTable": bool(use_weight_table),
            "weightOffsets": wt_offsets,
            "scalars": [
                {
                    "name": k,
                    "value": str(v) if wt == "i64" else v,
                    "wasmType": wt,
                }
                for k, v, wt in scalar_and_size_args
            ],
        }
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        proc = subprocess.run(
            [rt_bin, str(runner_path), str(meta_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"WebAssembly pipeline execution via {rt_bin!r} failed:\n"
                f"{proc.stderr}"
            )
        return np.frombuffer(out_path.read_bytes(), dtype=np.uint8).copy()
