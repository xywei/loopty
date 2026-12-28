"""Standalone WebAssembly + SIMD128 backend for Loopty kernels and schedules.

Compiles checked Loopty ``@kernel``s and ``Schedule``s (single kernels or
multi-kernel bundles) into freestanding ``wasm32`` binaries with optional
Wasm SIMD128 (``v128``) vectorization, plus zero-dependency ES module
(``.mjs``) and Cloudflare Worker (``.worker.js``) emitters and live execution
via ``wasmtime``, ``node`` (V8), or ``bun`` (JavaScriptCore).

This module imports no ``loopy``, ``islpy``, ``wasmtime``, or ``ziglang`` at
module import time so ``import loopty`` remains lightweight.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import weakref
from collections.abc import Callable, Mapping, Sequence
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

__all__ = [
    "WasmCompiled",
    "WasmKernelSig",
    "WasmLoweringMatch",
    "WasmModule",
    "WasmParam",
    "WasmToolchain",
    "compile_wasm",
    "compile_wasm_module",
    "detect_wasm_runtime",
    "detect_wasm_toolchain",
    "emit_wasm_c",
    "inspect_wasm_binary",
    "postprocess_wasm_c",
    "recognize_wasm_lowering",
]

_STRIPPED_HEADERS = frozenset(
    {
        "stdlib.h",
        "stdio.h",
        "math.h",
        "omp.h",
        "stdint.h",
        "stdbool.h",
        "stddef.h",
        "float.h",
        "limits.h",
    }
)
_INCLUDE_RE = re.compile(r"^#\s*include\s*<([^>]+)>")
_OMP_SIMD_RE = re.compile(r"^#\s*pragma\s+omp\s+simd\b")
_OMP_ANY_RE = re.compile(r"^#\s*pragma\s+omp\b")
_VOID_FN_RE = re.compile(r"(?m)^void\s+([A-Za-z_]\w*)\s*\(")

# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WasmToolchain:
    """Detected WebAssembly compilation toolchain."""

    kind: str  # "clang+wasm-ld" | "zig" | "emcc"
    compiler: str
    linker: str | None = None


@dataclass(frozen=True)
class WasmParam:
    """ABI descriptor for a single WebAssembly kernel parameter."""

    name: str
    dtype: np.dtype
    is_pointer: bool
    is_output: bool = False
    is_temporary: bool = False
    alignment: int = 16
    shape_exprs: tuple[Any, ...] = ()

    @property
    def wasm_type(self) -> str:
        if self.is_pointer:
            return "i32"
        kind = self.dtype.name
        if kind == "float32":
            return "f32"
        if kind == "float64":
            return "f64"
        return "i64" if kind in ("int64", "uint64") else "i32"


@dataclass(frozen=True)
class WasmKernelSig:
    """Exported kernel signature and Loopty argument mapping."""

    name: str
    params: tuple[WasmParam, ...]
    outputs: tuple[str, ...]
    array_args: tuple[str, ...]
    value_args: tuple[str, ...]
    temporary_args: tuple[str, ...]
    size_params: tuple[str, ...]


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

    @property
    def size_bytes(self) -> int:
        return len(self.wasm_bytes)

    def _ensure_wasm_file(self) -> Path:
        if self._wasm_cache_path is not None and self._wasm_cache_path.exists():
            return self._wasm_cache_path
        digest = hashlib.sha256(self.wasm_bytes).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "loopty_wasm_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"mod_{digest}.wasm"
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

    def save(self, dir_path: str | Path, *, name: str | None = None) -> dict[str, Path]:
        """Write ``<name>.wasm``, ``.mjs``, ``.worker.js``, and ``wrangler.toml``."""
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
        return {
            "wasm": wasm_path,
            "mjs": mjs_path,
            "worker": worker_path,
            "wrangler": wrangler_path,
        }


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


# ---------------------------------------------------------------------------
# Toolchain & runtime auto-discovery
# ---------------------------------------------------------------------------


def _find_zig_binary() -> str | None:
    for candidate in (shutil.which("zig"), shutil.which("python-zig")):
        if candidate:
            return candidate
    venv_zig = Path(sys.executable).parent / "python-zig"
    if venv_zig.exists():
        return str(venv_zig)
    spec = importlib.util.find_spec("ziglang")
    if spec is not None and spec.origin is not None:
        candidate = Path(spec.origin).parent / "zig"
        if candidate.exists():
            return str(candidate)
    return None


def detect_wasm_toolchain() -> WasmToolchain | None:
    """Auto-detect an installed C-to-wasm32 freestanding toolchain."""
    search_dirs: list[str] = []
    for env_var in ("LLVM_PATH", "LLVM_BIN"):
        if val := os.environ.get(env_var):
            search_dirs.append(val)
            if os.path.isdir(bin_sub := os.path.join(val, "bin")):
                search_dirs.append(bin_sub)
    path_str = os.pathsep.join([*search_dirs, os.environ.get("PATH", "")])
    clang, wasm_ld = (
        shutil.which("clang", path=path_str),
        shutil.which("wasm-ld", path=path_str),
    )
    if clang and wasm_ld:
        return WasmToolchain(kind="clang+wasm-ld", compiler=clang, linker=wasm_ld)
    if zig := _find_zig_binary():
        return WasmToolchain(kind="zig", compiler=zig)
    if emcc := shutil.which("emcc"):
        return WasmToolchain(kind="emcc", compiler=emcc)
    return None


def detect_wasm_runtime(preferred: str | None = None) -> str | None:
    """Auto-detect a WebAssembly + SIMD128 execution runtime (wasmtime / node / bun)."""
    for candidate in (
        (preferred,) if preferred is not None else ("wasmtime", "node", "bun")
    ):
        if candidate == "wasmtime":
            if importlib.util.find_spec("wasmtime") is not None:
                return "wasmtime"
        elif candidate in ("node", "bun"):
            if shutil.which(candidate):
                return candidate
        else:
            raise ValueError(
                f"unknown wasm runtime {candidate!r}; "
                "expected 'wasmtime', 'node', or 'bun'"
            )
    return None


# ---------------------------------------------------------------------------
# Freestanding Wasm C99 post-processor
# ---------------------------------------------------------------------------


def _strip_headers_and_pragmas(
    c_source: str, *, simd128: bool = True, preserve_openmp: bool = False
) -> str:
    lines: list[str] = []
    for line in c_source.splitlines():
        stripped = line.strip()
        if (inc := _INCLUDE_RE.match(stripped)) and inc.group(1) in _STRIPPED_HEADERS:
            continue
        if stripped.startswith("#pragma GCC"):
            continue
        if not preserve_openmp:
            if _OMP_SIMD_RE.match(stripped):
                if simd128:
                    indent = line[: len(line) - len(line.lstrip())]
                    lines.append(f"{indent}#pragma clang loop vectorize(enable)")
                continue
            if _OMP_ANY_RE.match(stripped):
                continue
        lines.append(line)
    return "\n".join(lines).strip()


def _annotate_entrypoint(
    c_body: str, fn_name: str, export_name: str, *, noinline: bool = False
) -> str:
    """Attach ``__attribute__((export_name(...)))`` and ensure ``__restrict__``."""
    match = re.search(rf"(?m)^(void\s+{re.escape(fn_name)}\s*\(([^)]*)\))", c_body)
    if match is None:
        return c_body
    new_params = [
        p.replace("*", "*__restrict__ ", 1) if ("*" in p and "restrict" not in p) else p
        for part in match.group(2).split(",")
        if (p := part.strip()) is not None
    ]
    c_fn_name = export_name if export_name != fn_name else fn_name
    attr = (
        f'noinline, export_name("{export_name}")'
        if noinline
        else f'export_name("{export_name}")'
    )
    hdr = f"__attribute__(({attr}))\nvoid {c_fn_name}({', '.join(new_params)})"
    return f"{c_body[: match.start()]}{hdr}{c_body[match.end() :]}"


def _split_helpers_and_body(
    c_body: str, fn_name: str
) -> tuple[list[tuple[str, str]], str]:
    """Separate Loopy's ``static inline`` helpers from the main kernel function."""
    match = re.search(
        rf"(?m)^(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+{re.escape(fn_name)}\s*\(",
        c_body,
    )
    if match is None:
        return [], c_body
    prefix, main = c_body[: match.start()].strip(), c_body[match.start() :].strip()
    if not prefix:
        return [], main
    blocks: list[tuple[str, str]] = []
    buf: list[str] = []
    depth = 0
    for line in prefix.splitlines():
        buf.append(line)
        depth += line.count("{") - line.count("}")
        stripped = line.strip()
        if (
            depth <= 0
            and stripped
            and not stripped.endswith("\\")
            and (stripped.endswith(("}", ";", ")")) or stripped.startswith("#"))
        ):
            if text := "\n".join(buf).strip():
                blocks.append((text.splitlines()[0].strip(), text))
            buf, depth = [], 0
    if buf and (text := "\n".join(buf).strip()):
        blocks.append((text.splitlines()[0].strip(), text))
    return blocks, main


def postprocess_wasm_c(
    c_source: str,
    *,
    kernel: Any = None,
    lowering: Any = None,
    term: Any = None,
    export_name: str | None = None,
    simd128: bool = True,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
    fast_math: bool = False,
) -> str:
    """Transform Loopy-generated C99 into standalone freestanding Wasm32 C99."""
    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")
    fn_name: str | None = (
        kernel.default_entrypoint.name
        if kernel is not None
        else (lowering.name if lowering is not None else None)
    )
    if fn_name is None:
        m = _VOID_FN_RE.search(c_source)
        fn_name = m.group(1) if m else "kernel"
    exp_name = export_name or fn_name
    eff_term = term if term is not None else getattr(lowering, "term", None)
    body = _annotate_entrypoint(
        _strip_headers_and_pragmas(c_source, simd128=simd128), fn_name, exp_name
    )
    body = _lower_simd128_dot_idioms(
        body, simd128=simd128, fast_math=fast_math, term=eff_term, export_name=exp_name
    )
    preamble = _build_math_preamble(
        body, relaxed_simd=relaxed_simd, relaxed_dot_mode=relaxed_dot_mode
    )
    return f"{preamble}\n\n{body}\n"


# ---------------------------------------------------------------------------
# Shared stage-lowering & C-generation cache
# ---------------------------------------------------------------------------

_MAX_STAGE_CACHE = 256
_TERM_STAGE_CACHE: dict[tuple[int, str], tuple[Any, Any, Any]] = {}
_SCHED_STAGE_CACHE: weakref.WeakKeyDictionary[Any, dict[str, tuple[Any, Any, Any]]] = (
    weakref.WeakKeyDictionary()
)
_RAW_C_CACHE: dict[int, tuple[Any, str]] = {}
_WASM_ITEM_CACHE: dict[
    tuple[int, str, bool, bool, bool], tuple[Any, list[tuple[str, str]], str]
] = {}


def _is_identity_schedule(sched: Any) -> bool:
    """Return True iff ``sched`` has no schedule transforms over its traced term."""
    return (
        getattr(sched, "_term", None) is getattr(sched, "_traced", object())
        and not getattr(sched, "_steps", ())
        and not getattr(sched, "_history", ())
        and not getattr(sched, "_tags", None)
        and not getattr(sched, "_precomputes", None)
        and not getattr(sched, "_rewrites", None)
        and not getattr(sched, "_substituted", None)
        and not getattr(sched, "_tabulates", None)
        and not getattr(sched, "_layouts", None)
        and not getattr(sched, "_strides", None)
        and not getattr(sched, "_assumptions", None)
        and not getattr(sched, "_windows", None)
        and not getattr(sched, "_reassoc", None)
        and not getattr(sched, "_atomic", None)
        and not getattr(sched, "_implementations", None)
        and not getattr(sched, "_scoped_memory", None)
        and not getattr(sched, "_data_dependent", None)
        and not getattr(sched, "_records", None)
    )


def _unwrap_sched_or_kernel(obj: Any) -> Any:
    from loopty.schedule import Schedule

    if not isinstance(obj, Schedule) and hasattr(obj, "schedule"):
        return obj.schedule
    if (
        not isinstance(obj, Schedule)
        and hasattr(obj, "kernel")
        and not hasattr(obj, "term")
    ):
        return obj.kernel
    return obj


def _resolve_stage_for_target(obj: Any, target: str) -> tuple[Any, Any, Any]:
    """Resolve and cache ``(term, lp_kernel, lowering)`` for ``obj`` on ``target``."""
    from loopty.backends.executor import _off_the_stack, _resolve
    from loopty.schedule import Schedule
    from loopty.verify.decided import check_basis

    obj = _unwrap_sched_or_kernel(obj)
    is_sched = isinstance(obj, Schedule)
    identity_term: Any = None
    if is_sched:
        if _is_identity_schedule(obj):
            identity_term = obj._traced
        else:
            by_tgt = _SCHED_STAGE_CACHE.get(obj)
            if by_tgt is not None and target in by_tgt:
                check_basis(obj, checked_by_calls=False)
                return by_tgt[target]
    elif hasattr(obj, "term"):
        identity_term = obj.term

    if identity_term is not None:
        tkey = (id(identity_term), target)
        cached = _TERM_STAGE_CACHE.get(tkey)
        if cached is not None and cached[0] is identity_term:
            check_basis(identity_term, checked_by_calls=False)
            return cached

    if is_sched:
        sched = obj if obj.target == target else obj.retarget(target)
        term, lp_kernel, lowering, _t = _resolve(sched, target, running=False)
    else:
        term, lp_kernel, lowering, _t = _resolve(obj, target, running=False)
    lp_kernel, _heap = _off_the_stack(lp_kernel, term)
    res = (term, lp_kernel, lowering)

    if identity_term is not None and term is identity_term:
        if len(_TERM_STAGE_CACHE) >= _MAX_STAGE_CACHE:
            _TERM_STAGE_CACHE.clear()
        _TERM_STAGE_CACHE[(id(identity_term), target)] = res
    elif is_sched:
        _SCHED_STAGE_CACHE.setdefault(obj, {})[target] = res
    return res


def _cached_loopy_device_code(lp_kernel: Any, lowering: Any) -> str:
    """Return cached Loopy C device code for an immutable ``lp_kernel``."""
    key = id(lp_kernel)
    cached = _RAW_C_CACHE.get(key)
    if cached is not None and cached[0] is lp_kernel:
        return cached[1]
    import loopy as lp

    from loopty.verify.refusal import naming_the_fix

    with naming_the_fix(lowering):
        raw_c = lp.generate_code_v2(lp_kernel).device_code()
    if len(_RAW_C_CACHE) >= _MAX_STAGE_CACHE:
        _RAW_C_CACHE.clear()
    _RAW_C_CACHE[key] = (lp_kernel, raw_c)
    return raw_c


def _resolve_for_wasm(obj: Any) -> tuple[Any, Any, Any]:
    """Resolve a Loopty ``Kernel``, ``Schedule``, or quantized/fused wrapper."""
    return _resolve_stage_for_target(obj, "wasm")


def _extract_signature(
    lp_kernel: Any, term: Any, lowering: Any, export_name: str
) -> WasmKernelSig:
    """Build exact ABI metadata from a lowered Loopy kernel."""
    import loopy as lp

    entry = lp_kernel.default_entrypoint
    outputs = tuple(lowering.outputs)
    output_set, temp_set = set(outputs), set(lowering.temporaries)
    array_arg_set, value_arg_set = set(lowering.array_args), set(lowering.value_args)
    param_names = {name for name, _ in term.params}
    params: list[WasmParam] = []
    size_params: list[str] = []
    for arg in entry.args:
        is_ptr = isinstance(arg, lp.ArrayArg)
        params.append(
            WasmParam(
                name=arg.name,
                dtype=np.dtype(arg.dtype.numpy_dtype),
                is_pointer=is_ptr,
                is_output=arg.name in output_set,
                is_temporary=arg.name in temp_set,
                alignment=16,
                shape_exprs=tuple(arg.shape) if (is_ptr and arg.shape) else (),
            )
        )
        if not is_ptr and arg.name not in param_names:
            size_params.append(arg.name)
    return WasmKernelSig(
        name=export_name,
        params=tuple(params),
        outputs=outputs,
        array_args=tuple(
            p.name for p in params if p.is_pointer and p.name in array_arg_set
        ),
        value_args=tuple(
            p.name for p in params if not p.is_pointer and p.name in value_arg_set
        ),
        temporary_args=tuple(p.name for p in params if p.is_temporary),
        size_params=tuple(size_params),
    )


def _generate_bundle_c(
    items: Sequence[tuple[str, Any]],
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
    fast_math: bool | None = False,
    entry_glue: str | None = None,
) -> tuple[
    str,
    dict[str, WasmKernelSig],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, str],
]:
    """Generate one freestanding Wasm C99 translation unit for one or more kernels."""
    from loopty.verify.isl_reading import declining

    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")

    exports: dict[str, WasmKernelSig] = {}
    terms: dict[str, Any] = {}
    lowerings: dict[str, Any] = {}
    kernels: dict[str, Any] = {}
    seen_helpers: dict[str, str] = {}
    resolved_items: list[tuple[str, Any, Any, Any, Any]] = []
    specialized_lowerings: dict[str, str] = {}

    with declining():
        for export_name, obj in items:
            if export_name in exports:
                raise ValueError(f"duplicate Wasm export name {export_name!r}")
            term, lp_kernel, lowering = _resolve_for_wasm(obj)
            exports[export_name] = _extract_signature(
                lp_kernel, term, lowering, export_name
            )
            terms[export_name] = term
            lowerings[export_name] = lowering
            kernels[export_name] = lp_kernel
            unwrapped = _unwrap_sched_or_kernel(obj)
            sched_obj = unwrapped if hasattr(unwrapped, "_layouts") else None
            resolved_items.append((export_name, term, lp_kernel, lowering, sched_obj))

        use_fast_math, _ = _fast_math_for(items, terms, fast_math)
        noinline = bool(entry_glue)
        kernel_bodies: list[str] = []
        for export_name, term, lp_kernel, lowering, sched_obj in resolved_items:
            ikey = (id(lp_kernel), export_name, simd128, use_fast_math, noinline)
            cached = _WASM_ITEM_CACHE.get(ikey)
            if cached is not None and cached[0] is lp_kernel:
                helpers, lowered_body = cached[1], cached[2]
                if simd128:
                    match = recognize_wasm_lowering(
                        sched_obj if sched_obj is not None else term,
                        simd128=simd128,
                        fast_math=use_fast_math,
                    )
                    if match is not None:
                        specialized_lowerings[export_name] = match.kind
                    elif "loopty_wasm_" in lowered_body:
                        specialized_lowerings[export_name] = _detect_template_kind(
                            lowered_body
                        )
            else:
                fn_name = lp_kernel.default_entrypoint.name
                raw_c = _cached_loopy_device_code(lp_kernel, lowering)
                cleaned = _strip_headers_and_pragmas(raw_c, simd128=simd128)
                helpers, main_fn = _split_helpers_and_body(cleaned, fn_name)
                annotated = _annotate_entrypoint(
                    main_fn, fn_name, export_name, noinline=noinline
                )
                lowered_body = _lower_simd128_dot_idioms(
                    annotated,
                    simd128=simd128,
                    fast_math=use_fast_math,
                    term=term,
                    export_name=export_name,
                    schedule=sched_obj,
                )
                if simd128 and lowered_body != annotated:
                    match = recognize_wasm_lowering(
                        sched_obj if sched_obj is not None else term,
                        simd128=simd128,
                        fast_math=use_fast_math,
                    )
                    specialized_lowerings[export_name] = (
                        match.kind
                        if match is not None
                        else _detect_template_kind(lowered_body)
                    )
                if len(_WASM_ITEM_CACHE) >= _MAX_STAGE_CACHE:
                    _WASM_ITEM_CACHE.clear()
                _WASM_ITEM_CACHE[ikey] = (lp_kernel, helpers, lowered_body)
            for sig_key, block in helpers:
                seen_helpers.setdefault(sig_key, block)
            kernel_bodies.append(lowered_body)

    combined_body = "\n\n".join([*seen_helpers.values(), *kernel_bodies])
    if entry_glue and (glue_clean := entry_glue.strip()):
        combined_body = (
            f"{combined_body}\n\n"
            f"/* Caller-supplied in-Wasm pipeline entrypoints */\n{glue_clean}"
        )
    preamble = _build_math_preamble(
        combined_body, relaxed_simd=relaxed_simd, relaxed_dot_mode=relaxed_dot_mode
    )
    return (
        f"{preamble}\n\n{combined_body}\n",
        exports,
        terms,
        lowerings,
        kernels,
        specialized_lowerings,
    )


def _normalize_bundle(obj: Any, *, name: str | None = None) -> list[tuple[str, Any]]:
    """Normalize a kernel, schedule, sequence, or mapping into ``(name, obj)`` pairs."""
    if isinstance(obj, Mapping):
        return [(str(k), v) for k, v in obj.items()]
    if isinstance(obj, Sequence) and not isinstance(obj, str | bytes):
        return [(_default_export_name(item), item) for item in obj]
    return [(name or _default_export_name(obj), obj)]


def _default_export_name(obj: Any) -> str:
    obj = _unwrap_sched_or_kernel(obj)
    if hasattr(obj, "term"):
        return str(obj.term.name)
    if hasattr(obj, "__name__"):
        return str(obj.__name__)
    return "kernel"


def emit_wasm_c(
    sched_or_list: Any,
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
    fast_math: bool = False,
    entry_glue: str | None = None,
    name: str | None = None,
) -> str:
    """Emit standalone freestanding Wasm32 C99 source (no Wasm compiler required)."""
    c_source, *_ = _generate_bundle_c(
        _normalize_bundle(sched_or_list, name=name),
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode,
        fast_math=fast_math,
        entry_glue=entry_glue,
    )
    return c_source


# ---------------------------------------------------------------------------
# WebAssembly binary parser & exact SIMD128 (0xFD) instruction analyzer
# ---------------------------------------------------------------------------

_SIMD_MNEMONICS_SPEC = """
00:v128.load 01:v128.load8x8_s 02:v128.load8x8_u 03:v128.load16x4_s 04:v128.load16x4_u
05:v128.load32x2_s 06:v128.load32x2_u 07:v128.load8_splat 08:v128.load16_splat
09:v128.load32_splat 0a:v128.load64_splat 0b:v128.store 0c:v128.const 0d:i8x16.shuffle
0e:i8x16.swizzle 0f:i8x16.splat 10:i16x8.splat 11:i32x4.splat 12:i64x2.splat
13:f32x4.splat 14:f64x2.splat 1b:i32x4.extract_lane 1c:i32x4.replace_lane
1f:f32x4.extract_lane 20:f32x4.replace_lane 21:f64x2.extract_lane
22:f64x2.replace_lane 41:f32x4.eq 42:f32x4.ne 43:f32x4.lt 44:f32x4.gt 45:f32x4.le
46:f32x4.ge 4e:v128.and 50:v128.or 51:v128.xor 52:v128.bitselect 54:v128.load8_lane
55:v128.load16_lane 56:v128.load32_lane 57:v128.load64_lane 58:v128.store8_lane
59:v128.store16_lane 5a:v128.store32_lane 5b:v128.store64_lane 5c:v128.load32_zero
5d:v128.load64_zero 60:i8x16.abs 61:i8x16.neg 65:i8x16.narrow_i16x8_s
66:i8x16.narrow_i16x8_u 67:f32x4.ceil 68:f32x4.floor 69:f32x4.trunc 6a:f32x4.nearest
6b:i8x16.shl 6c:i8x16.shr_s 6d:i8x16.shr_u 6e:i8x16.add 71:i8x16.sub 76:i8x16.min_s
78:i8x16.max_s 7c:i16x8.extadd_pairwise_i8x16_s 7d:i16x8.extadd_pairwise_i8x16_u
7e:i32x4.extadd_pairwise_i16x8_s 7f:i32x4.extadd_pairwise_i16x8_u
85:i16x8.narrow_i32x4_s 86:i16x8.narrow_i32x4_u 87:i16x8.extend_low_i8x16_s
88:i16x8.extend_high_i8x16_s 89:i16x8.extend_low_i8x16_u 8a:i16x8.extend_high_i8x16_u
8e:i16x8.add 91:i16x8.sub 95:i16x8.mul 9c:i16x8.extmul_low_i8x16_s
9d:i16x8.extmul_high_i8x16_s a7:i32x4.extend_low_i16x8_s a8:i32x4.extend_high_i16x8_s
a9:i32x4.extend_low_i16x8_u aa:i32x4.extend_high_i16x8_u ab:i32x4.shl ac:i32x4.shr_s
ad:i32x4.shr_u ae:i32x4.add b1:i32x4.sub b5:i32x4.mul ba:i32x4.dot_i16x8_s
bc:i32x4.extmul_low_i16x8_s bd:i32x4.extmul_high_i16x8_s e0:f32x4.abs e1:f32x4.neg
e3:f32x4.sqrt e4:f32x4.add e5:f32x4.sub e6:f32x4.mul e7:f32x4.div e8:f32x4.min
e9:f32x4.max ea:f32x4.pmin eb:f32x4.pmax ec:f64x2.abs ed:f64x2.neg ef:f64x2.sqrt
f0:f64x2.add f1:f64x2.sub f2:f64x2.mul f3:f64x2.div f8:i32x4.trunc_sat_f32x4_s
f9:i32x4.trunc_sat_f32x4_u fa:f32x4.convert_i32x4_s fb:f32x4.convert_i32x4_u
100:i8x16.relaxed_swizzle 101:i32x4.relaxed_trunc_f32x4_s
102:i32x4.relaxed_trunc_f32x4_u 105:f32x4.relaxed_madd 106:f32x4.relaxed_nmadd
107:f64x2.relaxed_madd 108:f64x2.relaxed_nmadd 109:i8x16.relaxed_laneselect
10a:i16x8.relaxed_laneselect 10b:i32x4.relaxed_laneselect
10c:i64x2.relaxed_laneselect 10d:f32x4.relaxed_min 10e:f32x4.relaxed_max
111:i16x8.relaxed_q15mulr_s 112:i16x8.relaxed_dot_i8x16_i7x16_s
113:i32x4.relaxed_dot_i8x16_i7x16_add_s
"""

_SIMD_MNEMONICS: dict[int, str] = {
    int(k, 16): v for tok in _SIMD_MNEMONICS_SPEC.split() for k, v in (tok.split(":"),)
}


def _read_u32_leb(data: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7


def _skip_sleb(data: bytes, pos: int) -> int:
    while data[pos] & 0x80:
        pos += 1
    return pos + 1


def _scan_code_body_simd(
    data: bytes, start: int, end: int, counts: dict[str, int]
) -> int:
    """Decode one Wasm function body and count exact ``0xFD`` SIMD128 instructions."""
    local_groups, pos = _read_u32_leb(data, start)
    for _ in range(local_groups):
        _, pos = _read_u32_leb(data, pos)
        pos += 1
    total = 0
    while pos < end:
        op = data[pos]
        pos += 1
        if op in (0x02, 0x03, 0x04, 0x41, 0x42):
            pos = _skip_sleb(data, pos)
        elif op in (
            0x0C,
            0x0D,
            0x10,
            0x20,
            0x21,
            0x22,
            0x23,
            0x24,
            0x25,
            0x26,
            0x3F,
            0x40,
        ):
            _, pos = _read_u32_leb(data, pos)
        elif op == 0x0E:
            n_targets, pos = _read_u32_leb(data, pos)
            for _ in range(n_targets + 1):
                _, pos = _read_u32_leb(data, pos)
        elif op == 0x11 or 0x28 <= op <= 0x3E:
            _, pos = _read_u32_leb(data, pos)
            _, pos = _read_u32_leb(data, pos)
        elif op == 0x1C:
            n_types, pos = _read_u32_leb(data, pos)
            pos += n_types
        elif op == 0x43:
            pos += 4
        elif op == 0x44:
            pos += 8
        elif op == 0xFC:
            sub, pos = _read_u32_leb(data, pos)
            if sub in (8, 10, 12, 14):
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
            elif sub in (9, 11, 13, 15, 16, 17):
                _, pos = _read_u32_leb(data, pos)
        elif op == 0xFD:
            sub, pos = _read_u32_leb(data, pos)
            total += 1
            mnem = _SIMD_MNEMONICS.get(sub, f"simd_0x{sub:02x}")
            counts[mnem] = counts.get(mnem, 0) + 1
            if sub <= 0x0B or sub in (0x5C, 0x5D):
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
            elif sub in (0x0C, 0x0D):
                pos += 16
            elif 0x15 <= sub <= 0x22:
                pos += 1
            elif 0x54 <= sub <= 0x5B:
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
                pos += 1
        elif op == 0xFE:
            sub, pos = _read_u32_leb(data, pos)
            if sub == 0x03:
                pos += 1
            else:
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
    return total


def inspect_wasm_binary(wasm_bytes: bytes) -> dict[str, Any]:
    """Parse a compiled ``.wasm`` binary and return exports and SIMD128 stats."""
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise ValueError("invalid WebAssembly binary (missing \\x00asm magic)")
    pos, exported_names, simd_count, simd_breakdown, code_bytes = 8, [], 0, {}, 0
    while pos < len(wasm_bytes):
        sec_id = wasm_bytes[pos]
        sec_size, pos = _read_u32_leb(wasm_bytes, pos + 1)
        sec_end = pos + sec_size
        if sec_id == 7:
            n_exp, cur = _read_u32_leb(wasm_bytes, pos)
            for _ in range(n_exp):
                name_len, cur = _read_u32_leb(wasm_bytes, cur)
                exported_names.append(
                    wasm_bytes[cur : cur + name_len].decode("utf-8", "replace")
                )
                _, cur = _read_u32_leb(wasm_bytes, cur + name_len + 1)
        elif sec_id == 10:
            code_bytes = sec_size
            n_funcs, cur = _read_u32_leb(wasm_bytes, pos)
            for _ in range(n_funcs):
                body_size, cur = _read_u32_leb(wasm_bytes, cur)
                simd_count += _scan_code_body_simd(
                    wasm_bytes, cur, cur + body_size, simd_breakdown
                )
                cur += body_size
        pos = sec_end
    return {
        "size_bytes": len(wasm_bytes),
        "code_bytes": code_bytes,
        "exports": tuple(exported_names),
        "simd_opcode_count": simd_count,
        "simd_opcode_breakdown": dict(
            sorted(simd_breakdown.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
    }


# ---------------------------------------------------------------------------
# Compilation to standalone .wasm binary
# ---------------------------------------------------------------------------


#: Seconds for one build of a known fault. zig fills its cache at the first one.
_CHECK_BUILD_LIMIT = 120.0


def _contraction_flags(toolchain: WasmToolchain) -> tuple[str, ...]:
    """The flags that keep a relaxed module with fast math from known faults.

    clang 21 makes ``relaxed_madd(acc, x, w)``, which is ``acc * x + w``, of
    ``acc + x * w`` there (:mod:`loopty.backends.known_faults`).
    """
    from loopty.backends.known_faults import flags_that_avoid

    name, found = examine_wasm_toolchain(toolchain)
    return flags_that_avoid(found, name)


def examine_wasm_toolchain(
    toolchain: WasmToolchain, *, again: bool = False
) -> tuple[str, tuple[Any, ...]]:
    """What a message calls ``toolchain``, and the known faults tried on it."""
    from loopty.backends import known_faults as known
    from loopty.backends.disk_cache import compiler_identity
    from loopty.backends.toolchain import compiler_kind

    path, version, *stat = compiler_identity(toolchain.compiler)

    def run(fault: known.KnownFault, flags: tuple[str, ...]) -> known.Outcome:
        def limited(command: Sequence[str], **_: Any) -> Any:
            return known.limited_run(command, timeout=_CHECK_BUILD_LIMIT)

        try:
            wasm, _ = _compile_c_to_wasm(
                fault.code,
                relaxed_simd=True,
                fast_math=True,
                toolchain=toolchain,
                check_flags=flags,
                run=limited,
            )
        except subprocess.TimeoutExpired:
            return known.Outcome("timed out")
        except RuntimeError:
            return known.Outcome("not built")
        outcome = _run_check(wasm, fault)
        if outcome is None:
            assert fault.reads_right is not None
            outcome = known.Outcome("right" if fault.reads_right(wasm) else "wrong")
        return outcome

    if toolchain.kind == "zig":
        name, kind = "zig", "clang"
    else:
        name = f"{path} ({version})" if version else path
        kind = compiler_kind(version)
    identity = (toolchain.kind, toolchain.linker, path, version, *stat)
    return name, known.examine("wasm", name, kind, identity, run, again=again)


_EXPORT_MJS = """
const [bytes, name, count] = [Buffer.from(process.argv[1], "base64"),
  process.argv[2], +process.argv[3]];
const { instance } = await WebAssembly.instantiate(bytes);
for (let i = 0; i < count; ++i) console.log(String(instance.exports[name](i)));
"""


def run_export(wasm: bytes, name: str, count: int) -> tuple[str, list[int]]:
    """How the calls ``name(0)`` to ``name(count - 1)`` ended, and their numbers.

    The state is ``"done"``, ``"crashed"``, ``"timed out"``, or ``"not run"`` where
    nothing here runs such a module.
    """
    from loopty.backends import known_faults as known

    runtime = detect_wasm_runtime()
    if runtime == "wasmtime":
        import wasmtime

        config = wasmtime.Config()
        config.consume_fuel = True
        try:
            store = wasmtime.Store(wasmtime.Engine(config))
            store.set_fuel(10**8)
            module = wasmtime.Module(store.engine, wasm)
            exports = wasmtime.Instance(store, module, []).exports(store)
        except wasmtime.WasmtimeError:
            return "not run", []  # a runtime without the relaxed operations
        function: Any = exports[name]
        try:
            return "done", [function(store, i) for i in range(count)]
        except (wasmtime.Trap, wasmtime.WasmtimeError):
            return "crashed", []
    if runtime is None:
        return "not run", []
    program = shutil.which(runtime) or runtime
    text = base64.b64encode(wasm).decode()
    kind = ["--input-type=module"] if runtime == "node" else []
    try:
        done = known.limited_run(
            [program, *kind, "-e", _EXPORT_MJS, text, name, str(count)],
            timeout=known.RUN_LIMIT,
        )
    except subprocess.TimeoutExpired:
        return "timed out", []
    if done.returncode != 0:
        return "not run", []
    return "done", [int(line) for line in done.stdout.split()]


def _run_check(wasm: bytes, fault: Any) -> Any:
    """What ``check`` of a known fault gives, or ``None`` with nothing to run it."""
    from loopty.backends import known_faults as known

    state, numbers = run_export(wasm, "check", len(fault.terms))
    if state == "not run":
        return None
    return known.judged(numbers, fault) if state == "done" else known.Outcome(state)


def _compile_c_to_wasm(
    c_source: str,
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    opt_level: int = 3,
    fast_math: bool = False,
    stack_size: int = 65536,
    toolchain: WasmToolchain | None = None,
    check_flags: Sequence[str] | None = None,
    run: Callable[..., Any] | None = None,
) -> tuple[bytes, str]:
    """The module of ``c_source`` and the kind of the toolchain that made it.

    ``check_flags`` and ``run`` are for a check of the toolchain itself: its flags
    in place of the workarounds, and what runs a command.
    """
    run = run or subprocess.run
    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")
    tc = toolchain or detect_wasm_toolchain()
    if tc is None:
        raise RuntimeError(
            "no WebAssembly C toolchain found; install 'ziglang' "
            "(pip install 'loopty[wasm]'), 'clang' + 'wasm-ld', or 'emcc'"
        )
    if opt_level not in (0, 1, 2, 3):
        raise ValueError(f"opt_level must be 0, 1, 2, or 3, got {opt_level!r}")

    from loopty.backends.fast_math import MathPolicy, c_compiler_flags
    from loopty.backends.toolchain import C_FLAGS

    math_flags = [
        *C_FLAGS,
        *c_compiler_flags(
            MathPolicy(
                exactness="approx" if fast_math else "exact",
                target="wasm",
                allow_fma=fast_math,
                fast_transcendentals=fast_math,
                max_ulp_bound=4.0 if fast_math else 0.5,
            )
        ),
    ]
    if check_flags is not None:
        math_flags.extend(check_flags)
    elif relaxed_simd and fast_math:
        # After -ffast-math, which they override.  The relaxed operations that
        # loopty writes itself stay as they are.
        math_flags.extend(_contraction_flags(tc))
    clang_feats = (
        [
            "-msimd128",
            *(["-mrelaxed-simd"] if relaxed_simd else []),
            "-mnontrapping-fptoint",
            "-mbulk-memory",
            "-msign-ext",
        ]
        if simd128
        else ["-mno-simd128", "-mnontrapping-fptoint", "-mbulk-memory", "-msign-ext"]
    )

    from loopty.backends.disk_cache import (
        cache_root,
        get_wasm_bytes,
        native_lib_key,
        put_wasm_bytes,
    )

    wasm_cache_key: str | None = None
    if cache_root() is not None:
        wasm_cache_key = native_lib_key(
            cc=tc.compiler,
            c_source=c_source,
            cflags=(f"-O{opt_level}", *clang_feats, *math_flags),
            extra={
                "tc_kind": tc.kind,
                "linker": tc.linker,
                "stack_size": stack_size,
                "simd128": simd128,
                "relaxed_simd": relaxed_simd,
            },
            kind="wasm_bin",
        )
        cached_wasm = get_wasm_bytes(wasm_cache_key)
        if cached_wasm is not None:
            return cached_wasm

    with tempfile.TemporaryDirectory(prefix="loopty_wasm_") as tmpdir:
        tmp = Path(tmpdir)
        src_path, wasm_path = tmp / "kernels.c", tmp / "kernels.wasm"
        src_path.write_text(c_source)
        if tc.kind == "clang+wasm-ld":
            assert tc.linker is not None
            obj_path = tmp / "kernels.o"
            r1 = run(
                [
                    tc.compiler,
                    "--target=wasm32",
                    f"-O{opt_level}",
                    *clang_feats,
                    "-ffreestanding",
                    *math_flags,
                    "-c",
                    "-o",
                    str(obj_path),
                    str(src_path),
                ],
                capture_output=True,
                text=True,
            )
            if r1.returncode != 0:
                raise RuntimeError(
                    f"clang wasm32 compilation failed:\n{r1.stderr}\n"
                    f"--- C source ---\n{c_source}"
                )
            r2 = run(
                [
                    tc.linker,
                    "--no-entry",
                    "--export-dynamic",
                    "--export=__heap_base",
                    "--strip-all",
                    "-z",
                    f"stack-size={stack_size}",
                    "-o",
                    str(wasm_path),
                    str(obj_path),
                ],
                capture_output=True,
                text=True,
            )
            if r2.returncode != 0:
                raise RuntimeError(f"wasm-ld linking failed:\n{r2.stderr}")
        elif tc.kind == "zig":
            rel = "+relaxed_simd" if relaxed_simd else ""
            tail = "+nontrapping_fptoint+bulk_memory+sign_ext"
            mcpu = (
                f"generic+simd128{rel}{tail}"
                if simd128
                else f"generic-simd128{tail}"
            )
            r = run(
                [
                    tc.compiler,
                    "cc",
                    "-target",
                    "wasm32-freestanding",
                    f"-mcpu={mcpu}",
                    f"-O{opt_level}",
                    *math_flags,
                    "-Wl,--no-entry",
                    "-Wl,--export-dynamic",
                    "-Wl,--export=__heap_base",
                    "-Wl,--strip-all",
                    f"-Wl,-z,stack-size={stack_size}",
                    "-o",
                    str(wasm_path),
                    str(src_path),
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(
                    f"zig cc wasm32 compilation failed:\n{r.stderr}\n"
                    f"--- C source ---\n{c_source}"
                )
        elif tc.kind == "emcc":
            r = run(
                [
                    tc.compiler,
                    f"-O{opt_level}",
                    *clang_feats,
                    *math_flags,
                    "-sSTANDALONE_WASM=1",
                    "--no-entry",
                    "-Wl,--export-dynamic",
                    "-Wl,--export=__heap_base",
                    "-o",
                    str(wasm_path),
                    str(src_path),
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"emcc wasm32 compilation failed:\n{r.stderr}")
        else:
            raise RuntimeError(f"unsupported toolchain kind: {tc.kind!r}")
        wasm_bytes = wasm_path.read_bytes()
        if wasm_cache_key is not None:
            put_wasm_bytes(wasm_cache_key, wasm_bytes, tc.kind)
        return wasm_bytes, tc.kind


def _fast_math_for(
    items: Sequence[tuple[str, Any]], terms: Mapping[str, Any], asked: bool | None
) -> tuple[bool, str]:
    """Whether a module of ``items`` gets ``-ffast-math``, and why not.

    Without a choice of the caller it does where every output permits rounding that is
    not exact. A kernel that corrects how operations round never gets it.
    """
    from loopty.backends.fast_math import _off_because, refuse_fast_math, rounding_step
    from loopty.backends.lower import allows_contraction

    if asked is not None:
        if asked:
            for name, obj in items:
                refuse_fast_math(obj, name)
        return bool(asked), ""
    if not terms or not all(allows_contraction(t) for t in terms.values()):
        return False, ""
    for name, obj in items:
        if step := rounding_step(obj):
            return False, f"Fast math is off: {_off_because(step, name)}."
    return True, ""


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
) -> WasmModule:
    """Compile Loopty kernel(s)/schedule(s) into a standalone ``.wasm`` module."""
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
    before = {}
    if cross_check_asked():
        flags = (f"-O{opt_level}", *(["-ffast-math"] * use_fast_math))
        flags += ("-mrelaxed-simd",) * relaxed_simd
        before = _cross_checks(items, flags)
    return WasmModule(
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
    )


def _cross_checks(
    items: Sequence[tuple[str, Any]], flags: tuple[str, ...]
) -> dict[str, Any]:
    """What to run before the first call of each kernel of a module."""
    from loopty.backends.cross_check import InUse, at_first_call
    from loopty.schedule import Schedule

    here = detect_wasm_toolchain()
    if here is not None and {"-ffast-math", "-mrelaxed-simd"} <= set(flags):
        flags += tuple(_contraction_flags(here))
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
    )


# ---------------------------------------------------------------------------
# Argument binding & live WebAssembly execution (wasmtime / node / bun)
# ---------------------------------------------------------------------------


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
    rt = detect_wasm_runtime(runtime)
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


@functools.lru_cache(maxsize=64)
def _compile_cached_c(c_source: str, simd128: bool) -> bytes:
    return _compile_c_to_wasm(c_source, simd128=simd128)[0]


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
