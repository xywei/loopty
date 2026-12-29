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

from loopty.backends.hooks import align_up as _align_up  # noqa: F401
from loopty.backends.hooks import cross_check_asked  # noqa: F401

from .binary import (  # noqa: F401
    _SIMD_MNEMONICS,
    _SIMD_MNEMONICS_SPEC,
    _read_u32_leb,
    _scan_code_body_simd,
    _skip_sleb,
    inspect_wasm_binary,
)
from .codegen import (  # noqa: F401
    _INCLUDE_RE,
    _MAX_STAGE_CACHE,
    _OMP_ANY_RE,
    _OMP_SIMD_RE,
    _RAW_C_CACHE,
    _SCHED_STAGE_CACHE,
    _STRIPPED_HEADERS,
    _TERM_STAGE_CACHE,
    _VOID_FN_RE,
    _WASM_ITEM_CACHE,
    _annotate_entrypoint,
    _cached_loopy_device_code,
    _default_export_name,
    _extract_signature,
    _fast_math_for,
    _generate_bundle_c,
    _is_identity_schedule,
    _normalize_bundle,
    _resolve_for_wasm,
    _resolve_stage_for_target,
    _split_helpers_and_body,
    _strip_headers_and_pragmas,
    _unwrap_sched_or_kernel,
    emit_wasm_c,
    postprocess_wasm_c,
)
from .js import (  # noqa: F401
    _NODE_RUNNER_SCRIPT,
    _generate_mjs,
    _generate_worker_js,
    _js_array_ctor,
    _run_js_runner_script,
    _run_with_js_runtime,
)
from .math import (  # noqa: F401
    _FAST_MATH_DELEGATED,
    _MATH_DEPS,
    _MATH_IMPLS,
    _build_math_preamble,
    _needed_math_symbols,
)
from .recognize import (  # noqa: F401
    WasmLoweringMatch,
    recognize_wasm_lowering,
)
from .runtime import (  # noqa: F401
    WasmCompiled,
    WasmModule,
    _bind_wasm_arguments,
    _coerce_scalar,
    _cross_checks,
    _execute_lowered_wasm,
    _grow_wasmtime_memory,
    _instantiate_wasmtime,
    _run_wasm_invocation,
    _run_wasm_invocation_timed,
    _run_with_wasmtime,
    compile_wasm,
    compile_wasm_module,
)
from .toolchain import (  # noqa: F401
    _CHECK_BUILD_LIMIT,
    _EXPORT_MJS,
    _compile_c_to_wasm,
    _compile_cached_c,
    _contraction_flags,
    _find_zig_binary,
    _run_check,
    detect_wasm_runtime,
    detect_wasm_toolchain,
    examine_wasm_toolchain,
    run_export,
)
from .types import (  # noqa: F401
    WasmKernelSig,
    WasmParam,
    WasmToolchain,
)
from .w7a8 import (  # noqa: F401
    _detect_template_kind,
    _expr_contains_tanh,
    _lower_simd128_dot_idioms,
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
