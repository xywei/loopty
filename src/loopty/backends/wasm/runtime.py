"""WebAssembly module wrappers, compilation entry points, and live execution."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from loopty.backends.hooks import align_up as _align_up
from loopty.backends.hooks import cross_check_asked
from loopty.backends.wasm.js import (
    _NODE_RUNNER_SCRIPT as _NODE_RUNNER_SCRIPT,
)
from loopty.backends.wasm.js import (
    _generate_mjs as _generate_mjs,
)
from loopty.backends.wasm.js import (
    _generate_worker_js as _generate_worker_js,
)
from loopty.backends.wasm.js import (
    _js_array_ctor as _js_array_ctor,
)
from loopty.backends.wasm.js import (
    _run_js_runner_script as _run_js_runner_script,
)
from loopty.backends.wasm.js import (
    _run_with_js_runtime as _run_with_js_runtime,
)
from loopty.backends.wasm.math import (
    _FAST_MATH_DELEGATED as _FAST_MATH_DELEGATED,
)
from loopty.backends.wasm.math import (
    _MATH_DEPS as _MATH_DEPS,
)
from loopty.backends.wasm.math import (
    _MATH_IMPLS as _MATH_IMPLS,
)
from loopty.backends.wasm.math import (
    _build_math_preamble as _build_math_preamble,
)
from loopty.backends.wasm.math import (
    _needed_math_symbols as _needed_math_symbols,
)
from loopty.backends.wasm.recognize import (
    WasmLoweringMatch as WasmLoweringMatch,
)
from loopty.backends.wasm.recognize import (
    recognize_wasm_lowering as recognize_wasm_lowering,
)
from loopty.backends.wasm.w7a8 import (
    _detect_template_kind as _detect_template_kind,
)
from loopty.backends.wasm.w7a8 import (
    _expr_contains_tanh as _expr_contains_tanh,
)
from loopty.backends.wasm.w7a8 import (
    _lower_simd128_dot_idioms as _lower_simd128_dot_idioms,
)

from .binary import inspect_wasm_binary
from .codegen import (
    _cached_loopy_device_code,
    _extract_signature,
    _fast_math_for,
    _generate_bundle_c,
    _normalize_bundle,
    _unwrap_sched_or_kernel,
    postprocess_wasm_c,
)
from .toolchain import (
    _compile_c_to_wasm,
    _compile_cached_c,
    _contraction_flags,
    detect_wasm_runtime,
    detect_wasm_toolchain,
)
from .types import WasmKernelSig, _pkg_attr


@dataclass
class WasmModule:
    """Compiled standalone WebAssembly module with metadata and live runner."""

    wasm_bytes: bytes
    c_source: str
    exports: dict[str, WasmKernelSig]
    simd128: bool
    simd_opcode_count: int
    simd_opcode_breakdown: dict[str, int] = field(default_factory=dict)
    toolchain: str = ""
    opt_level: int = 3
    fast_math: bool = False
    relaxed_simd: bool = False
    #: Why fast math is off although the types of the outputs allow it.
    fast_math_note: str = ""
    #: Specialized SIMD128 lowering taken for each exported kernel (#921).
    specialized_lowerings: dict[str, str] = field(default_factory=dict)
    _terms: dict[str, Any] = field(default_factory=dict, repr=False)
    _lowerings: dict[str, Any] = field(default_factory=dict, repr=False)
    _kernels: dict[str, Any] = field(default_factory=dict, repr=False)
    _wasm_cache_path: Path | None = field(default=None, repr=False)
    #: What ``LOOPTY_CROSS_CHECK=1`` runs before the first call, by kernel.
    _before_first: dict[str, Any] = field(default_factory=dict, repr=False)
    #: What :meth:`run` checks of a call, by kernel. Empty with check_contract=False.
    _call_checks: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def size_bytes(self) -> int:
        return len(self.wasm_bytes)

    def _ensure_wasm_file(self) -> Path:
        if self._wasm_cache_path is not None and self._wasm_cache_path.exists():
            return self._wasm_cache_path
        from loopty.backends.disk_cache import own_directory

        digest = hashlib.sha256(self.wasm_bytes).hexdigest()[:16]
        path = own_directory() / f"mod_{digest}.wasm"
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(self.wasm_bytes)
            tmp.replace(path)
        self._wasm_cache_path = path
        return path

    def _prepare_call(
        self, kernel_name: str, arrays_and_scalars: Mapping[str, Any]
    ) -> tuple[WasmKernelSig, dict[str, Any]]:
        if kernel_name not in self.exports:
            raise KeyError(
                f"unknown exported kernel {kernel_name!r}; "
                f"available: {sorted(self.exports)}"
            )
        if (before := self._before_first.pop(kernel_name, None)) is not None:
            before()
        sig = self.exports[kernel_name]
        bound = _bind_wasm_arguments(
            sig,
            self._terms.get(kernel_name),
            self._lowerings.get(kernel_name),
            arrays_and_scalars,
        )
        if (checks := self._call_checks.get(kernel_name)) is not None:
            checks.check(arrays_and_scalars)
        return sig, bound

    def run(
        self, kernel_name: str, *, runtime: str | None = None, **arrays_and_scalars: Any
    ) -> dict[str, np.ndarray]:
        """Execute ``kernel_name`` live in WebAssembly and return output arrays."""
        sig, bound = self._prepare_call(kernel_name, arrays_and_scalars)
        results = _run_wasm_invocation(self, sig, bound, runtime=runtime)
        for name, arr in results.items():
            supplied = arrays_and_scalars.get(name)
            if isinstance(supplied, np.ndarray) and supplied.shape == arr.shape:
                supplied[...] = arr
            elif supplied is not None and hasattr(supplied, "numpy"):
                supplied.numpy()[...] = arr
        return results

    def benchmark(
        self,
        kernel_name: str,
        *,
        warmup: int = 5,
        iters: int = 50,
        runtime: str | None = None,
        **arrays_and_scalars: Any,
    ) -> tuple[dict[str, np.ndarray], float]:
        """Run ``kernel_name`` in V8/Bun/Wasmtime and return ``(out, ms)``."""
        sig, bound = self._prepare_call(kernel_name, arrays_and_scalars)
        return _run_wasm_invocation_timed(
            self, sig, bound, warmup=warmup, iters=iters, runtime=runtime
        )

    def emit_mjs(self, wasm_filename: str = "kernel.wasm") -> str:
        """Emit a zero-dependency ES module wrapper for Browser, Node, and Bun."""
        return _generate_mjs(self, wasm_filename=wasm_filename)

    def emit_worker_js(self, wasm_filename: str = "kernel.wasm") -> str:
        """Emit a Cloudflare ``workerd`` CompiledWasm Worker script."""
        return _generate_worker_js(self, wasm_filename=wasm_filename)

    def emit_wrangler_toml(
        self, *, name: str = "loopty-wasm-worker", main: str = "kernel.worker.js"
    ) -> str:
        """Emit a ``wrangler.toml`` with ``CompiledWasm`` for Cloudflare Workers."""
        return (
            f'name = "{name}"\nmain = "{main}"\ncompatibility_date = "2025-01-01"\n\n'
            '[[rules]]\ntype = "CompiledWasm"\n'
            'globs = ["**/*.wasm"]\nfallthrough = true\n'
        )

    def save(
        self, dir_path: str | Path, *, name: str | None = None, verdict: bool = True
    ) -> dict[str, Path]:
        """Write ``<name>.wasm``, ``.mjs``, ``.worker.js``, and ``wrangler.toml``.

        ``<name>.verdict.json`` is written with them, unless ``verdict`` is ``False``.
        """
        out_dir = Path(dir_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        if name is None:
            name = (
                next(iter(self.exports)) if len(self.exports) == 1 else "loopty_kernels"
            )
        wasm_path, mjs_path = out_dir / f"{name}.wasm", out_dir / f"{name}.mjs"
        worker_path, wrangler_path = (
            out_dir / f"{name}.worker.js",
            out_dir / "wrangler.toml",
        )
        wasm_path.write_bytes(self.wasm_bytes)
        mjs_path.write_text(self.emit_mjs(wasm_filename=wasm_path.name))
        worker_path.write_text(self.emit_worker_js(wasm_filename=wasm_path.name))
        wrangler_path.write_text(
            self.emit_wrangler_toml(name=name.replace("_", "-"), main=worker_path.name)
        )
        saved = {
            "wasm": wasm_path,
            "mjs": mjs_path,
            "worker": worker_path,
            "wrangler": wrangler_path,
        }
        if verdict:
            from loopty.backends.verdict.gather import verdict_of, write_beside

            _, path = write_beside(
                lambda: verdict_of(self), out_dir, name, [wasm_path, mjs_path]
            )
            if path is not None:
                saved["verdict"] = path
        return saved


class WasmCompiled:
    """Callable wrapper around a single Loopty kernel or schedule compiled to Wasm."""

    def __init__(
        self,
        schedule_or_kernel: Any,
        *,
        simd128: bool = True,
        relaxed_simd: bool = False,
        opt_level: int = 3,
        fast_math: bool | None = None,
        name: str | None = None,
        runtime: str | None = None,
    ) -> None:
        self.module = compile_wasm(
            schedule_or_kernel,
            simd128=simd128,
            relaxed_simd=relaxed_simd,
            opt_level=opt_level,
            fast_math=fast_math,
            name=name,
        )
        self.kernel_name = next(iter(self.module.exports))
        self.runtime = runtime

    def __call__(self, **arrays_and_scalars: Any) -> dict[str, np.ndarray]:
        return self.module.run(
            self.kernel_name, runtime=self.runtime, **arrays_and_scalars
        )



def compile_wasm(
    sched_or_list: Any,
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
    opt_level: int = 3,
    fast_math: bool | None = None,
    name: str | None = None,
    stack_size: int = 65536,
    entry_glue: str | None = None,
    check_contract: bool = True,
) -> WasmModule:
    """Compile Loopty kernel(s)/schedule(s) into a standalone ``.wasm`` module.

    ``module.run`` checks each call against what the kernel needs: its ``assume``
    conditions, the values of index arrays, and written arrays that share no storage
    with another one. ``check_contract=False`` turns this off, for a caller who proved
    it. ``assumptions_of(schedule)`` lists what that is.
    """
    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")
    items = _normalize_bundle(sched_or_list, name=name)
    c_source, exports, terms, lowerings, kernels, specialized = _generate_bundle_c(
        items,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode,
        fast_math=fast_math,
        entry_glue=entry_glue,
    )
    use_fast_math, note = _fast_math_for(items, terms, fast_math)
    wasm_bytes, tc_kind = _compile_c_to_wasm(
        c_source,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        opt_level=opt_level,
        fast_math=use_fast_math,
        stack_size=stack_size,
    )
    info = inspect_wasm_binary(wasm_bytes)
    calls = {}
    if check_contract:
        from loopty.backends.call_assumptions import CallCheck

        calls = {
            name: CallCheck.of(_unwrap_sched_or_kernel(obj)) for name, obj in items
        }
    before = {}
    if cross_check_asked():
        flags = (f"-O{opt_level}", *(["-ffast-math"] * use_fast_math))
        flags += ("-mrelaxed-simd",) * relaxed_simd
        before = _cross_checks(items, flags)
    from loopty.backends.verdict.gather import remember

    made = WasmModule(
        wasm_bytes=wasm_bytes,
        c_source=c_source,
        exports=exports,
        simd128=simd128,
        simd_opcode_count=info["simd_opcode_count"],
        simd_opcode_breakdown=info["simd_opcode_breakdown"],
        toolchain=tc_kind,
        opt_level=opt_level,
        fast_math=use_fast_math,
        relaxed_simd=relaxed_simd,
        fast_math_note=note,
        specialized_lowerings=specialized,
        _terms=terms,
        _lowerings=lowerings,
        _kernels=kernels,
        _before_first=before,
        _call_checks=calls,
    )
    return remember(made, *(_unwrap_sched_or_kernel(obj) for _, obj in items))


def _cross_checks(
    items: Sequence[tuple[str, Any]], flags: tuple[str, ...]
) -> dict[str, Any]:
    """What to run before the first call of each kernel of a module."""
    from loopty.backends.cross_check import InUse, at_first_call
    from loopty.schedule import Schedule

    here = _pkg_attr("detect_wasm_toolchain", detect_wasm_toolchain)()
    if here is not None and {"-ffast-math", "-mrelaxed-simd"} <= set(flags):
        flags += tuple(_pkg_attr("_contraction_flags", _contraction_flags)(here))
    out = {}
    for name, obj in items:
        obj = _unwrap_sched_or_kernel(obj)
        if not isinstance(obj, Schedule):
            obj = Schedule(obj, target="wasm")
        out[name] = at_first_call(obj, InUse("wasm", "", flags))
    return out


def compile_wasm_module(
    schedules: Sequence[Any] | Mapping[str, Any],
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
    opt_level: int = 3,
    fast_math: bool | None = None,
    stack_size: int = 65536,
    entry_glue: str | None = None,
    check_contract: bool = True,
) -> WasmModule:
    """Bundle multiple checked Loopty kernels/schedules into ONE ``.wasm`` binary."""
    return compile_wasm(
        schedules,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode,
        opt_level=opt_level,
        fast_math=fast_math,
        stack_size=stack_size,
        entry_glue=entry_glue,
        check_contract=check_contract,
    )



def _coerce_scalar(value: Any, dtype: np.dtype) -> int | float:
    return float(value) if dtype.kind == "f" else int(value)


def _bind_wasm_arguments(
    sig: WasmKernelSig, term: Any, lowering: Any, supplied: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind caller arrays/scalars + inferred dimension sizes + scratch buffers."""
    from loopty.backends.executor import require_cells
    from loopty.ir.contract import (
        argument_array,
        given_sizes,
        resolve_sizes,
        shape_checks,
        stored_number,
    )
    from loopty.ir.expr import eval_expr

    for p in sig.params:
        if p.is_pointer and p.name in supplied:
            value = supplied[p.name]
            array = value.numpy() if hasattr(value, "numpy") else value
            require_cells(p.name, np.size(array), "WebAssembly")
    bound: dict[str, Any] = {}
    sizes: dict[str, int] = (
        dict(resolve_sizes(dict(term.params), supplied)) if term is not None else {}
    )
    if term is not None:
        sizes.update(given_sizes(supplied))
        shape_checks(dict(term.params), supplied, sizes)
    if term is not None and term.size_conditions:
        from loopty.ir.size_conditions import check_size_conditions

        check_size_conditions(term.name, term.size_conditions, sizes)
    for p in sig.params:
        if not p.is_pointer and p.name in supplied:
            val = supplied[p.name]
            if p.dtype.kind in "iu":
                val = stored_number(p.name, val, p.dtype)
            bound[p.name] = _coerce_scalar(val, p.dtype)
            if p.dtype.kind in "iu":
                sizes[p.name] = int(val)
    for p in sig.params:
        if not p.is_pointer and p.name not in bound:
            if p.name not in sizes:
                raise KeyError(
                    f"kernel {sig.name!r} missing scalar/size parameter {p.name!r}"
                )
            bound[p.name] = _coerce_scalar(sizes[p.name], p.dtype)
    for p in sig.params:
        if not p.is_pointer:
            continue
        if p.name in supplied:
            bound[p.name] = argument_array(
                sig.name, p.name, supplied[p.name], p.dtype,
                written=p.is_output, copied_back=True,
            )
        elif p.is_temporary or p.is_output:
            if not p.shape_exprs:
                raise KeyError(f"kernel {sig.name!r} missing array argument {p.name!r}")
            bound[p.name] = np.zeros(
                tuple(int(eval_expr(ext, dict(sizes))) for ext in p.shape_exprs),
                dtype=p.dtype,
            )
        else:
            raise KeyError(
                f"kernel {sig.name!r} missing input array argument {p.name!r}"
            )
    return bound


def _instantiate_wasmtime(
    wasm_bytes: bytes, *, relaxed_simd: bool = False
) -> tuple[Any, Any, Any, int]:
    """Instantiate ``wasm_bytes`` in ``wasmtime`` -> ``(store, exports, mem, base)``."""
    import wasmtime

    config = wasmtime.Config()
    config.wasm_simd = True
    if relaxed_simd and hasattr(config, "wasm_relaxed_simd"):
        config.wasm_relaxed_simd = True
    engine = wasmtime.Engine(config)
    store = wasmtime.Store(engine)
    exports = wasmtime.Instance(store, wasmtime.Module(engine, wasm_bytes), []).exports(
        store
    )
    heap_base = (
        int(exports["__heap_base"].value(store)) if "__heap_base" in exports else 65536
    )
    return store, exports, exports["memory"], heap_base


def _grow_wasmtime_memory(mem: Any, store: Any, required_end: int) -> int:
    """Grow linear memory to ``required_end`` bytes and return its host address."""
    import ctypes

    current_bytes = mem.data_len(store)
    if required_end > current_bytes:
        mem.grow(store, (required_end - current_bytes + 65535) // 65536)
    return ctypes.addressof(mem.data_ptr(store).contents)


def _run_with_wasmtime(
    mod: WasmModule,
    sig: WasmKernelSig,
    bound: Mapping[str, Any],
    *,
    warmup: int = 0,
    iters: int = 1,
) -> tuple[dict[str, np.ndarray], float]:
    import ctypes
    import time

    store, exports, mem, heap_base = _instantiate_wasmtime(
        mod.wasm_bytes, relaxed_simd=mod.relaxed_simd
    )
    fn = exports[sig.name]
    cursor = _align_up(heap_base, 16)
    offsets: dict[str, tuple[int, int, tuple[int, ...], np.dtype]] = {}
    call_args: list[Any] = []
    for p in sig.params:
        if p.is_pointer:
            arr: np.ndarray = bound[p.name]
            ptr = cursor
            cursor = _align_up(cursor + max(arr.nbytes, 16), 16)
            offsets[p.name] = (ptr, arr.nbytes, arr.shape, arr.dtype)
            call_args.append(ptr)
        else:
            call_args.append(bound[p.name])
    base_addr = _grow_wasmtime_memory(mem, store, cursor)
    for p in sig.params:
        if p.is_pointer and (nbytes := offsets[p.name][1]) > 0:
            ctypes.memmove(
                base_addr + offsets[p.name][0], bound[p.name].ctypes.data, nbytes
            )
    for _ in range(warmup):
        fn(store, *call_args)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(store, *call_args)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)
    outputs = {
        out_name: np.frombuffer(ctypes.string_at(base_addr + ptr, nbytes), dtype=dt)
        .reshape(shape)
        .copy()
        for out_name in sig.outputs
        for ptr, nbytes, shape, dt in (offsets[out_name],)
    }
    return outputs, elapsed_ms


def _run_wasm_invocation_timed(
    mod: WasmModule,
    sig: WasmKernelSig,
    bound: Mapping[str, Any],
    *,
    warmup: int = 0,
    iters: int = 1,
    runtime: str | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    rt = _pkg_attr("detect_wasm_runtime", detect_wasm_runtime)(runtime)
    if rt is None:
        raise RuntimeError(
            "no WebAssembly runtime found; install 'wasmtime' "
            "(pip install 'loopty[wasm]'), 'node', or 'bun'"
        )
    if rt == "wasmtime":
        return _run_with_wasmtime(mod, sig, bound, warmup=warmup, iters=iters)
    rt_bin = shutil.which(rt)
    assert rt_bin is not None
    return _run_with_js_runtime(rt_bin, mod, sig, bound, warmup=warmup, iters=iters)


def _run_wasm_invocation(
    mod: WasmModule,
    sig: WasmKernelSig,
    bound: Mapping[str, Any],
    *,
    runtime: str | None = None,
) -> dict[str, np.ndarray]:
    return _run_wasm_invocation_timed(
        mod, sig, bound, warmup=0, iters=1, runtime=runtime
    )[0]



def _execute_lowered_wasm(
    lp_kernel: Any, lowering: Any, call: Mapping[str, Any]
) -> tuple[np.ndarray, ...]:
    """Compile and run a lowered Loopy kernel for ``LoopyExecutor(target='wasm')``."""
    from loopty.verify.isl_reading import declining

    with declining():
        raw_c = _cached_loopy_device_code(lp_kernel, lowering)
    fn_name = lp_kernel.default_entrypoint.name
    c_source = postprocess_wasm_c(raw_c, kernel=lp_kernel, lowering=lowering)
    wasm_bytes = _compile_cached_c(c_source, True)
    info = inspect_wasm_binary(wasm_bytes)
    sig = _extract_signature(lp_kernel, lowering.term, lowering, fn_name)
    mod = WasmModule(
        wasm_bytes=wasm_bytes,
        c_source=c_source,
        exports={fn_name: sig},
        simd128=True,
        simd_opcode_count=info["simd_opcode_count"],
        simd_opcode_breakdown=info["simd_opcode_breakdown"],
    )
    out_dict = _run_wasm_invocation(
        mod, sig, _bind_wasm_arguments(sig, lowering.term, lowering, call)
    )
    return tuple(out_dict[name] for name in lowering.outputs)

