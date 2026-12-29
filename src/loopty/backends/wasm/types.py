"""Public ABI dataclasses and package hook lookup for the WebAssembly backend."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import numpy as np


def _pkg_attr(name: str, default: Any) -> Any:
    """Resolve a hook on ``loopty.backends.wasm`` so monkeypatches take effect."""
    pkg = sys.modules.get("loopty.backends.wasm")
    return getattr(pkg, name, default) if pkg is not None else default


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


