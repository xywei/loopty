"""Loopty backends: lowering, compilation, caching, native C, OpenCL, CUDA, and
WebAssembly."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset(
    {
        "aot",
        "backend",
        "build_cache",
        "c_bundle",
        "c_cache",
        "c_isa_simd",
        "compiled",
        "cuda",
        "device_contract",
        "disk_cache",
        "dot_isa",
        "executor",
        "exprs",
        "fast_math",
        "hooks",
        "kernel_key",
        "lir_emitters",
        "lir_lower",
        "loopy_outline",
        "lower",
        "native_c",
        "opencl_vec",
        "protocol",
        "targets",
        "toolchain",
        "verdict",
        "wasm",
    }
)

_AOT_EXPORTS = frozenset(
    {
        "AOTArena",
        "AOTBuildArtifact",
        "AOTBuildManifest",
        "AOTCompilationError",
        "AOTError",
        "AOTExternalCFunc",
        "AOTExternalCModule",
        "AOTExternalFuncEvidence",
        "AOTExternalFuncHandle",
        "AOTExternalModuleEvidence",
        "AOTKernelEvidence",
        "AOTKernelHandle",
        "AOTKernelSpec",
        "AOTLibrary",
        "AOTParamSpec",
        "AOTVerificationError",
        "build_binary",
        "build_library",
    }
)

_PROTOCOL_EXPORTS = frozenset(
    {
        "Backend",
        "BackendRegistry",
        "DEFAULT_REGISTRY",
        "LIRBackend",
        "LoopyBackend",
        "LoweringBackend",
        "TargetCaps",
        "get_backend",
        "get_lowering_backend",
        "get_target_caps",
        "is_target_available",
        "list_lowering_backends",
        "list_targets",
        "register_backend",
        "register_lowering_backend",
    }
)

_C_CACHE_EXPORTS = frozenset(
    {
        "CachedCSharedLib",
        "CachedLIRCKernel",
        "LIRCFallbackNeeded",
        "c_cache_dir",
        "c_cache_key",
        "c_cache_stats",
        "clear_c_cache",
        "compile_c_source_cached",
        "compile_lir_c_cached",
    }
)

__all__ = sorted(_SUBMODULES | _PROTOCOL_EXPORTS | _AOT_EXPORTS | _C_CACHE_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.backends.{name}")
        globals()[name] = mod
        return mod
    if name in _AOT_EXPORTS:
        mod = importlib.import_module("loopty.backends.aot")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _PROTOCOL_EXPORTS:
        mod = importlib.import_module("loopty.backends.protocol")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _C_CACHE_EXPORTS:
        mod = importlib.import_module("loopty.backends.c_cache")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
