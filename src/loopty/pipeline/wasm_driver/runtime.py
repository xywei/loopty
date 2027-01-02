"""Compiled Wasm pipeline module wrapper and arena runtime execution."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loopty.pipeline.expr import eval_dim_expr as _eval_extent
from loopty.pipeline.wasm_driver.layout import (
    _DTYPE_ITEMSIZE,
    WasmArenaLayout,
    WasmBufferSlot,
    _align_up,
    _pipeline_kernel_temp_specs,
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
    #: Whether each call is checked against what the stages need of it.
    check_contract: bool = True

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
        self, dir_path: str | Path, *, name: str | None = None, verdict: bool = True
    ) -> dict[str, Path]:
        out_name = name or self.entry_name
        saved = dict(self.module.save(dir_path, name=out_name, verdict=False))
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
        if verdict:
            from loopty.backends.verdict.gather import verdict_of, write_beside

            files = [saved["wasm"], saved["mjs"], layout_path]
            _, path = write_beside(
                lambda: verdict_of(self), dir_path, out_name, files
            )
            if path is not None:
                saved["verdict"] = path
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
        if self.check_contract:
            from loopty.pipeline.call_checks import check_pipeline_call

            check_pipeline_call(self._pipeline, kwargs, sizes)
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
