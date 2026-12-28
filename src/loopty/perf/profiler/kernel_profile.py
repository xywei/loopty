"""Differential kernel timing, bottleneck classification, and ``profile_kernel``."""

from __future__ import annotations

import ctypes
import json
import shutil
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from loopty.perf.profiler.calibrate_gpu import (
    calibrate_device,
)
from loopty.perf.profiler.calibrate_wasm import (
    _wasmtime_ensure_mem,
    _wasmtime_instantiate,
)
from loopty.perf.profiler.compiler_feedback import (
    CompilerFeedback,
    _is_wasm_compiled,
    _is_wasm_module,
    inspect_compiler_feedback,
)
from loopty.perf.profiler.device import (
    CalibratedDevice,
    _is_wasm_relaxed,
    _normalize_target,
    _wasm_raw_target,
)


@dataclass(frozen=True)
class ProfileReport:
    """Empirical timing, calibrated roofline utilization, and ablation diagnosis."""

    name: str
    target: str
    median_ms: float
    p10_ms: float
    p90_ms: float
    achieved_gbs: float | None
    achieved_gflops: float | None
    bw_roofline_pct: float | None
    compute_roofline_pct: float | None
    roofline_fraction: float | None
    ablation_ratio: float | None
    diagnosis: str
    device: CalibratedDevice
    compiler_feedback: CompilerFeedback | None = None

    def summary(self) -> str:
        """Render a concise Markdown summary of profiling and roofline results."""
        gbs = (
            f"{self.achieved_gbs:.2f} GB/s" if self.achieved_gbs is not None else "n/a"
        )
        gf = (
            f"{self.achieved_gflops:.2f} GFLOP/s"
            if self.achieved_gflops is not None
            else "n/a"
        )
        bw_p = (
            f"{self.bw_roofline_pct:.1f}%"
            if self.bw_roofline_pct is not None
            else "n/a"
        )
        cm_p = (
            f"{self.compute_roofline_pct:.1f}%"
            if self.compute_roofline_pct is not None
            else "n/a"
        )
        lines = [
            f"### Profile Report: `{self.name}` (`{self.target}` on "
            f"`{self.device.device_label}`)",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Median / p10 / p90 | {self.median_ms:.3f} / "
            f"{self.p10_ms:.3f} / {self.p90_ms:.3f} ms |",
            f"| Achieved Bandwidth | {gbs} ({bw_p} of "
            f"{self.device.dram_bw_gbs:.1f} GB/s STREAM) |",
            f"| Achieved Compute | {gf} ({cm_p} of "
            f"{self.device.compute_gflops:.1f} GFLOP/s) |",
        ]
        if self.ablation_ratio is not None:
            lines.append(f"| Dtype-Width Ablation Ratio | {self.ablation_ratio:.2f}x |")
        lines.append(f"| Diagnosis | **{self.diagnosis}** |")
        if self.compiler_feedback is not None:
            lines.extend(["", self.compiler_feedback.summary()])
        return "\n".join(lines)


def _infer_bytes_moved(inputs: Mapping[str, Any]) -> int:
    return sum(
        int(v.nbytes) if hasattr(v, "nbytes") else int(v.numpy().nbytes)
        for v in inputs.values()
        if hasattr(v, "nbytes") or hasattr(v, "numpy")
    )


def _copy_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    from loopty.ir.arr import Arr

    return {
        k: (
            Arr.from_numpy(v.numpy().copy())
            if isinstance(v, Arr)
            else (v.copy() if isinstance(v, np.ndarray) else v)
        )
        for k, v in inputs.items()
    }


def _cuda_sync_fn() -> Callable[[], None] | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except ImportError:
        pass
    return None


def _resolve_runner_and_sync(
    sched_or_compiled: Any, *, target: str, queue: Any
) -> tuple[Callable[..., Any], Callable[[], None] | None, str]:
    name = _object_display_name(sched_or_compiled)
    if hasattr(sched_or_compiled, "compiled") and not callable(sched_or_compiled):
        norm = _normalize_target(getattr(sched_or_compiled, "target", target))
        if norm == "opencl":
            sync = queue.finish if queue is not None else None
            return sched_or_compiled.compiled(queue), sync, name
        sync = _cuda_sync_fn() if norm == "cuda" else None
        return sched_or_compiled.compiled(), sync, name
    norm = _normalize_target(target)
    sync = (
        queue.finish
        if (norm == "opencl" and queue is not None)
        else (_cuda_sync_fn() if norm == "cuda" else None)
    )
    return sched_or_compiled, sync, name


_WASM_PROFILE_JS_SCRIPT = r"""
const fs = require("fs");
const meta = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const wasmBytes = fs.readFileSync(meta.wasmPath), inBuf = fs.readFileSync(meta.inPath);
(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports, mem = ex.memory, fn = ex[meta.kernel];
  if (typeof fn !== "function") throw new Error("Missing Wasm export: " + meta.kernel);
  const a16 = (x) => (x + 15) & ~15;
  let cur = a16(ex.__heap_base ? Number(ex.__heap_base.value) : 65536);
  const ptrMap = {}, callArgs = [];
  for (const p of meta.params) {
    if (p.isPointer) {
      ptrMap[p.name] = { ptr: cur, nbytes: p.nbytes };
      callArgs.push(cur);
      cur = a16(cur + Math.max(p.nbytes, 16));
    } else callArgs.push(p.wasmType === "i64" ? BigInt(p.value) : Number(p.value));
  }
  if (cur > mem.buffer.byteLength)
    mem.grow(Math.ceil((cur - mem.buffer.byteLength) / 65536));
  const memU8 = new Uint8Array(mem.buffer);
  for (const p of meta.params)
    if (p.isPointer && p.nbytes > 0)
      memU8.set(inBuf.subarray(p.inOffset, p.inOffset + p.nbytes), ptrMap[p.name].ptr);
  for (let w = 0; w < (meta.warmup || 0); w++) fn(...callArgs);
  const samplesMs = [], reps = Math.max(1, meta.repeats || 1);
  for (let r = 0; r < reps; r++) {
    const t0 = process.hrtime.bigint(); fn(...callArgs);
    samplesMs.push(Number(process.hrtime.bigint() - t0) / 1e6);
  }
  process.stdout.write(JSON.stringify({ samplesMs }));
})().catch((e) => {
  process.stderr.write(String((e && e.stack) || e) + "\n"); process.exit(1);
});
"""


def _summarize_samples_ms(samples_ms: list[float]) -> tuple[float, float, float]:
    ordered = sorted(float(s) for s in samples_ms)
    n = len(ordered) - 1
    p10 = ordered[max(0, int(0.1 * n))]
    p90 = ordered[min(n, int(0.9 * n))]
    return float(statistics.median(ordered)), float(p10), float(p90)


def _time_wasm_module(
    mod: Any,
    kernel_name: str,
    inputs: Mapping[str, Any],
    *,
    warmup: int,
    repeats: int,
    runtime: str | None = None,
) -> tuple[float, float, float]:
    """Time a compiled :class:`~loopty.backends.wasm.WasmModule` in-process per
    iteration."""
    from loopty.backends.wasm import (
        _align_up,
        _bind_wasm_arguments,
        detect_wasm_runtime,
    )

    rt = detect_wasm_runtime(runtime)
    if rt is None:
        raise RuntimeError(
            "no WebAssembly runtime found; install 'wasmtime', 'node', or 'bun'"
        )
    sig = mod.exports[kernel_name]
    bound = _bind_wasm_arguments(
        sig,
        getattr(mod, "_terms", {}).get(kernel_name),
        getattr(mod, "_lowerings", {}).get(kernel_name),
        inputs,
    )
    n_warmup, n_repeats = max(0, warmup), max(1, repeats)

    if rt == "wasmtime":
        store, exports, mem, hb = _wasmtime_instantiate(
            mod.wasm_bytes, relaxed_simd=bool(getattr(mod, "relaxed_simd", False))
        )
        fn = exports[sig.name]
        cursor = _align_up(hb, 16)
        offsets: dict[str, tuple[int, int]] = {}
        call_args: list[Any] = []
        for p in sig.params:
            if p.is_pointer:
                arr: np.ndarray = bound[p.name]
                offsets[p.name] = (cursor, arr.nbytes)
                call_args.append(cursor)
                cursor = _align_up(cursor + max(arr.nbytes, 16), 16)
            else:
                call_args.append(bound[p.name])
        base_addr = _wasmtime_ensure_mem(mem, store, cursor)
        for name, (ptr, nbytes) in offsets.items():
            if nbytes > 0:
                ctypes.memmove(base_addr + ptr, bound[name].ctypes.data, nbytes)
        for _ in range(n_warmup):
            fn(store, *call_args)
        samples_ms: list[float] = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            fn(store, *call_args)
            samples_ms.append((time.perf_counter() - t0) * 1e3)
        return _summarize_samples_ms(samples_ms)

    rt_bin = shutil.which(rt)
    assert rt_bin is not None
    wasm_path = mod._ensure_wasm_file()
    with tempfile.TemporaryDirectory(prefix="loopty_wasm_prof_") as td:
        tmp = Path(td)
        in_p, meta_p, run_p = tmp / "in.bin", tmp / "meta.json", tmp / "prof.cjs"
        run_p.write_text(_WASM_PROFILE_JS_SCRIPT)
        chunks: list[bytes] = []
        in_off = 0
        pmeta: list[dict[str, Any]] = []
        for p in sig.params:
            if p.is_pointer:
                raw = bound[p.name].tobytes(order="C")
                pmeta.append(
                    {
                        "name": p.name,
                        "isPointer": True,
                        "wasmType": "i32",
                        "nbytes": len(raw),
                        "inOffset": in_off,
                    }
                )
                chunks.append(raw)
                in_off += len(raw)
            else:
                val = bound[p.name]
                pmeta.append(
                    {
                        "name": p.name,
                        "isPointer": False,
                        "wasmType": p.wasm_type,
                        "value": str(val) if p.wasm_type == "i64" else val,
                    }
                )
        in_p.write_bytes(b"".join(chunks))
        meta_p.write_text(
            json.dumps(
                {
                    "wasmPath": str(wasm_path),
                    "inPath": str(in_p),
                    "kernel": sig.name,
                    "params": pmeta,
                    "warmup": n_warmup,
                    "repeats": n_repeats,
                }
            )
        )
        done = subprocess.run(
            [rt_bin, str(run_p), str(meta_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"WebAssembly profiling via {rt_bin!r} failed:\n{done.stderr}"
            )
        return _summarize_samples_ms(json.loads(done.stdout.strip())["samplesMs"])


def _object_display_name(obj: Any) -> str:
    if _is_wasm_compiled(obj):
        return str(obj.kernel_name)
    if _is_wasm_module(obj) and (exports := getattr(obj, "exports", {}) or {}):
        return str(next(iter(exports)))
    name = getattr(obj, "name", None)
    if name is None and hasattr(obj, "term"):
        name = getattr(obj.term, "name", None)
    return str(
        name if name is not None else getattr(obj, "__name__", type(obj).__name__)
    )


def _measure_target_object(
    obj: Any,
    inputs: Mapping[str, Any],
    *,
    raw_target: str,
    eff_target: str,
    queue: Any,
    warmup: int,
    repeats: int,
) -> tuple[str, tuple[float, float, float] | None, str | None]:
    """Measure ``obj`` on ``eff_target``, degrading gracefully on absent Wasm tools."""
    name = _object_display_name(obj)
    if eff_target == "wasm":
        if _is_wasm_compiled(obj) or _is_wasm_module(obj):
            from loopty.backends.wasm import detect_wasm_runtime

            req_rt = getattr(obj, "runtime", None) if _is_wasm_compiled(obj) else None
            rt = detect_wasm_runtime(req_rt)
            if rt is None:
                return name, None, "no wasm runtime (wasmtime/node/bun) found on PATH"
            mod = obj.module if _is_wasm_compiled(obj) else obj
            kn = obj.kernel_name if _is_wasm_compiled(obj) else next(iter(obj.exports))
            t = _time_wasm_module(
                mod, kn, inputs, warmup=warmup, repeats=repeats, runtime=rt
            )
            return kn, t, None
        if (
            hasattr(obj, "lowering")
            or hasattr(obj, "term")
            or (hasattr(obj, "compiled") and not callable(obj))
        ):
            from loopty.backends.wasm import (
                compile_wasm,
                detect_wasm_runtime,
                detect_wasm_toolchain,
            )

            tc, rt = detect_wasm_toolchain(), detect_wasm_runtime()
            missing = [
                msg
                for present, msg in (
                    (
                        tc is not None,
                        "wasm32 compiler toolchain (clang+wasm-ld/zig/emcc)",
                    ),
                    (rt is not None, "wasm runtime (wasmtime/node/bun)"),
                )
                if not present
            ]
            if missing:
                return name, None, "missing " + " and ".join(missing)
            mod = compile_wasm(
                obj, simd128=True, relaxed_simd=_is_wasm_relaxed(raw_target)
            )
            kn = next(iter(mod.exports))
            t = _time_wasm_module(
                mod, kn, inputs, warmup=warmup, repeats=repeats, runtime=rt
            )
            return kn, t, None

    runner, sync, rname = _resolve_runner_and_sync(obj, target=eff_target, queue=queue)
    return (
        rname,
        _time_runner(runner, inputs, sync=sync, warmup=warmup, repeats=repeats),
        None,
    )


def _time_runner(
    runner: Callable[..., Any],
    inputs: Mapping[str, Any],
    *,
    sync: Callable[[], None] | None,
    warmup: int,
    repeats: int,
) -> tuple[float, float, float]:
    run_args = _copy_inputs(inputs)
    for _ in range(max(0, warmup)):
        runner(**run_args)
    if sync is not None:
        sync()
    samples_ms: list[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        runner(**run_args)
        if sync is not None:
            sync()
        samples_ms.append((time.perf_counter() - t0) * 1e3)
    return _summarize_samples_ms(samples_ms)


def _classify_bottleneck(
    *,
    bw_pct: float | None,
    compute_pct: float | None,
    ablation_ratio: float | None,
) -> str:
    if ablation_ratio is not None and ablation_ratio < 1.15:
        return "latency/barrier/issue-bound (dtype-width invariant)"
    if bw_pct is not None and bw_pct >= 45.0:
        return "near hardware bandwidth floor"
    if compute_pct is not None and compute_pct >= 45.0:
        return "near hardware compute ceiling"
    if bw_pct is not None and compute_pct is not None and compute_pct > bw_pct:
        return "compute-bound (below ceiling; check SIMD/FMA/occupancy)"
    return "memory-latency/cache-bound (below STREAM ceiling)"


def profile_kernel(
    sched_or_compiled: Any,
    inputs: Mapping[str, Any],
    *,
    target: str | None = None,
    queue: Any = None,
    device_profile: CalibratedDevice | None = None,
    flops: float | None = None,
    bytes_moved: float | None = None,
    dtype_ablation_fn: Callable[[], Any] | None = None,
    warmup: int = 2,
    repeats: int = 7,
    collect_compiler_feedback: bool = False,
) -> ProfileReport:
    """Profile a Schedule/Compiled/WasmModule kernel against calibrated ceilings."""
    if target is not None:
        raw_target = target
    elif _is_wasm_compiled(sched_or_compiled):
        raw_target = _wasm_raw_target(sched_or_compiled.module)
    elif _is_wasm_module(sched_or_compiled):
        raw_target = _wasm_raw_target(sched_or_compiled)
    else:
        raw_target = str(getattr(sched_or_compiled, "target", "c"))

    eff_target = _normalize_target(raw_target)
    dev = (
        device_profile
        if device_profile is not None
        else calibrate_device(raw_target, device=queue)
    )
    can_fb = (
        hasattr(sched_or_compiled, "lowering")
        or hasattr(sched_or_compiled, "term")
        or _is_wasm_module(sched_or_compiled)
        or _is_wasm_compiled(sched_or_compiled)
    )
    feedback = (
        inspect_compiler_feedback(sched_or_compiled, target=raw_target)
        if (collect_compiler_feedback and can_fb)
        else None
    )

    name, timings, degraded = _measure_target_object(
        sched_or_compiled,
        inputs,
        raw_target=raw_target,
        eff_target=eff_target,
        queue=queue,
        warmup=warmup,
        repeats=repeats,
    )
    if timings is None:
        return ProfileReport(
            name=name,
            target=eff_target,
            median_ms=0.0,
            p10_ms=0.0,
            p90_ms=0.0,
            achieved_gbs=None,
            achieved_gflops=None,
            bw_roofline_pct=None,
            compute_roofline_pct=None,
            roofline_fraction=None,
            ablation_ratio=None,
            diagnosis=f"wasm profiling unavailable ({degraded})",
            device=dev,
            compiler_feedback=feedback,
        )

    median_ms, p10_ms, p90_ms = timings
    sec = max(median_ms / 1e3, 1e-12)
    nb = (
        float(bytes_moved)
        if bytes_moved is not None
        else float(_infer_bytes_moved(inputs))
    )
    gbs = (nb / (sec * 1e9)) if nb > 0 else None
    gflops = (float(flops) / (sec * 1e9)) if flops is not None and flops > 0 else None
    bw_p = (
        (100.0 * gbs / dev.dram_bw_gbs)
        if gbs is not None and dev.dram_bw_gbs > 0
        else None
    )
    cm_p = (
        (100.0 * gflops / dev.compute_gflops)
        if gflops is not None and dev.compute_gflops > 0
        else None
    )
    fracs = [p / 100.0 for p in (bw_p, cm_p) if p is not None]

    ablation_ratio: float | None = None
    if dtype_ablation_fn is not None:
        alt = dtype_ablation_fn()
        if isinstance(alt, int | float):
            alt_ms = float(alt)
        elif isinstance(alt, tuple) and len(alt) == 2:
            _, alt_t, _ = _measure_target_object(
                alt[0],
                alt[1],
                raw_target=raw_target,
                eff_target=eff_target,
                queue=queue,
                warmup=warmup,
                repeats=repeats,
            )
            alt_ms = alt_t[0] if alt_t is not None else 0.0
        else:
            raise TypeError(
                "dtype_ablation_fn must return (sched_or_compiled, inputs) or float ms"
            )
        if alt_ms > 0:
            ablation_ratio = median_ms / alt_ms

    diag = _classify_bottleneck(
        bw_pct=bw_p, compute_pct=cm_p, ablation_ratio=ablation_ratio
    )
    return ProfileReport(
        name=name,
        target=eff_target,
        median_ms=median_ms,
        p10_ms=p10_ms,
        p90_ms=p90_ms,
        achieved_gbs=gbs,
        achieved_gflops=gflops,
        bw_roofline_pct=bw_p,
        compute_roofline_pct=cm_p,
        roofline_fraction=max(fracs) if fracs else None,
        ablation_ratio=ablation_ratio,
        diagnosis=diag,
        device=dev,
        compiler_feedback=feedback,
    )
