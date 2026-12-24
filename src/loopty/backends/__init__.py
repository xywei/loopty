"""Loopty backends: lowering, compilation, caching, native C, OpenCL, CUDA, and
WebAssembly."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset(
    {
        "backend",
        "build_cache",
        "c_bundle",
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
        "lower",
        "native_c",
        "opencl_vec",
        "targets",
        "toolchain",
        "wasm",
    }
)

__all__ = sorted(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.backends.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
