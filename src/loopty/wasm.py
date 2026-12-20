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

import functools
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "WasmCompiled",
    "WasmKernelSig",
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
]

# ---------------------------------------------------------------------------
# Freestanding Wasm32 math implementations
# ---------------------------------------------------------------------------
# Builtins like __builtin_sqrtf / __builtin_fabsf lower directly to single
# Wasm32 / SIMD128 opcodes (f32.sqrt, f32x4.sqrt, f32.abs, etc.).
# Transcendentals (expf, logf, sinf, cosf, tanhf, powf, and f64 variants) are
# branchless or minimal-branch minimax approximations verified < 1e-6 (f32)
# and < 1e-12 (f64) against libm, with zero libc/libm dependency.

_MATH_DEPS: dict[str, tuple[str, ...]] = {
    "sqrtf": (),
    "sqrt": (),
    "fabsf": (),
    "fabs": (),
    "floorf": (),
    "floor": (),
    "ceilf": (),
    "ceil": (),
    "truncf": (),
    "trunc": (),
    "rintf": (),
    "rint": (),
    "copysignf": (),
    "copysign": (),
    "fmaxf": (),
    "fminf": (),
    "fmax": (),
    "fmin": (),
    "expf": (),
    "exp2f": ("expf",),
    "expm1f": ("expf", "fabsf"),
    "exp": (),
    "exp2": ("exp",),
    "expm1": ("exp", "fabs"),
    "logf": (),
    "log2f": ("logf",),
    "log10f": ("logf",),
    "log1pf": ("logf", "fabsf"),
    "log": (),
    "log2": ("log",),
    "log10": ("log",),
    "log1p": ("log", "fabs"),
    "sinf": (),
    "cosf": (),
    "tanf": ("sinf", "cosf"),
    "sin": (),
    "cos": (),
    "tan": ("sin", "cos"),
    "tanhf": ("expf", "fabsf"),
    "tanh": ("exp", "fabs"),
    "sinhf": ("expf",),
    "sinh": ("exp",),
    "coshf": ("expf",),
    "cosh": ("exp",),
    "powf": ("expf", "logf", "floorf", "fabsf"),
    "pow": ("exp", "log", "floor", "fabs"),
    "hypotf": ("sqrtf", "fabsf"),
    "hypot": ("sqrt", "fabs"),
    "atanf": ("fabsf",),
    "atan": ("fabs",),
    "atan2f": ("atanf", "fabsf"),
    "atan2": ("atan", "fabs"),
    "asinf": ("atan2f", "sqrtf"),
    "asin": ("atan2", "sqrt"),
    "acosf": ("atan2f", "sqrtf"),
    "acos": ("atan2", "sqrt"),
}

_MATH_IMPLS: dict[str, str] = {
    "sqrtf": "static inline float sqrtf(float x) { return __builtin_sqrtf(x); }",
    "sqrt": "static inline double sqrt(double x) { return __builtin_sqrt(x); }",
    "fabsf": "static inline float fabsf(float x) { return __builtin_fabsf(x); }",
    "fabs": "static inline double fabs(double x) { return __builtin_fabs(x); }",
    "floorf": "static inline float floorf(float x) { return __builtin_floorf(x); }",
    "floor": "static inline double floor(double x) { return __builtin_floor(x); }",
    "ceilf": "static inline float ceilf(float x) { return __builtin_ceilf(x); }",
    "ceil": "static inline double ceil(double x) { return __builtin_ceil(x); }",
    "truncf": "static inline float truncf(float x) { return __builtin_truncf(x); }",
    "trunc": "static inline double trunc(double x) { return __builtin_trunc(x); }",
    "rintf": "static inline float rintf(float x) { return __builtin_rintf(x); }",
    "rint": "static inline double rint(double x) { return __builtin_rint(x); }",
    "copysignf": (
        "static inline float copysignf(float x, float y) "
        "{ return __builtin_copysignf(x, y); }"
    ),
    "copysign": (
        "static inline double copysign(double x, double y) "
        "{ return __builtin_copysign(x, y); }"
    ),
    "fmaxf": (
        "static inline float fmaxf(float a, float b) "
        "{ return (a >= b || b != b) ? a : b; }"
    ),
    "fminf": (
        "static inline float fminf(float a, float b) "
        "{ return (a <= b || b != b) ? a : b; }"
    ),
    "fmax": (
        "static inline double fmax(double a, double b) "
        "{ return (a >= b || b != b) ? a : b; }"
    ),
    "fmin": (
        "static inline double fmin(double a, double b) "
        "{ return (a <= b || b != b) ? a : b; }"
    ),
    "expm1f": """\
static inline float expm1f(float x) {
  if (fabsf(x) < 1e-4f) return x + 0.5f * x * x;
  return expf(x) - 1.0f;
}""",
    "exp": """\
static inline double exp(double x) {
  if (x > 709.782712893384) return __builtin_inf();
  if (x < -708.3964185322641) return 0.0;
  double kf = __builtin_rint(x * 1.44269504088896340736);
  int64_t k = (int64_t)kf;
  double r = (x - kf * 0.69314718036912381649) - kf * 1.90821492927058770002e-10;
  double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0
      + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0
      + r * (1.0 / 40320.0 + r * (1.0 / 362880.0 + r * (1.0 / 3628800.0
      + r * (1.0 / 39916800.0)))))))))));
  union { uint64_t u; double d; } scale;
  scale.u = (uint64_t)(k + 1023) << 52;
  return p * scale.d;
}""",
    "exp2": (
        "static inline double exp2(double x) "
        "{ return exp(x * 0.693147180559945309417); }"
    ),
    "expm1": """\
static inline double expm1(double x) {
  if (fabs(x) < 1e-5) return x + 0.5 * x * x + (1.0 / 6.0) * x * x * x;
  return exp(x) - 1.0;
}""",
    "logf": """\
static inline float logf(float x) {
  if (x <= 0.0f) return x == 0.0f ? -__builtin_inff() : __builtin_nanf("");
  union { float f; uint32_t u; } v;
  v.f = x;
  int32_t e = (int32_t)((v.u >> 23) & 0xFFu) - 127;
  v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
  float m = v.f;
  if (m > 1.4142135623730951f) { m *= 0.5f; e += 1; }
  float u = (m - 1.0f) / (m + 1.0f);
  float u2 = u * u;
  float p = 2.0f * u * (1.0f + u2 * (0.33333334f + u2 * (0.2f
      + u2 * (0.14285715f + u2 * 0.11111111f))));
  return p + (float)e * 0.6931471805599453f;
}""",
    "log2f": (
        "static inline float log2f(float x) { return logf(x) * 1.4426950408889634f; }"
    ),
    "log10f": (
        "static inline float log10f(float x) { return logf(x) * 0.4342944819032518f; }"
    ),
    "log1pf": """\
static inline float log1pf(float x) {
  if (fabsf(x) < 1e-4f) return x - 0.5f * x * x;
  return logf(1.0f + x);
}""",
    "log": """\
static inline double log(double x) {
  if (x <= 0.0) return x == 0.0 ? -__builtin_inf() : __builtin_nan("");
  union { double d; uint64_t u; } v;
  v.d = x;
  int64_t e = (int64_t)((v.u >> 52) & 0x7FFull) - 1023;
  v.u = (v.u & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
  double m = v.d;
  if (m > 1.4142135623730950488) { m *= 0.5; e += 1; }
  double u = (m - 1.0) / (m + 1.0);
  double u2 = u * u;
  double p = 2.0 * u * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0
      + u2 * (1.0 / 7.0 + u2 * (1.0 / 9.0 + u2 * (1.0 / 11.0
      + u2 * (1.0 / 13.0 + u2 * (1.0 / 15.0 + u2 * (1.0 / 17.0)))))))));
  return p + (double)e * 0.693147180559945309417;
}""",
    "log2": (
        "static inline double log2(double x) "
        "{ return log(x) * 1.44269504088896340736; }"
    ),
    "log10": (
        "static inline double log10(double x) "
        "{ return log(x) * 0.434294481903251827651; }"
    ),
    "log1p": """\
static inline double log1p(double x) {
  if (fabs(x) < 1e-5) return x - 0.5 * x * x + (1.0 / 3.0) * x * x * x;
  return log(1.0 + x);
}""",
    "sinf": """\
static inline float sinf(float x) {
  float qf = __builtin_rintf(x * 0.6366197723675814f);
  int32_t q = (int32_t)qf;
  float r = (x - qf * 1.570796012878418f) - qf * 3.1391647326017846e-7f;
  float r2 = r * r;
  float s = r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333338f
      + r2 * (-0.0001984127f + r2 * 2.7557319e-6f))));
  float c = 1.0f + r2 * (-0.5f + r2 * (0.041666668f
      + r2 * (-0.0013888889f + r2 * 2.4801587e-5f)));
  float v = (q & 1) ? c : s;
  return (q & 2) ? -v : v;
}""",
    "cosf": """\
static inline float cosf(float x) {
  float qf = __builtin_rintf(x * 0.6366197723675814f);
  int32_t q = (int32_t)qf;
  float r = (x - qf * 1.570796012878418f) - qf * 3.1391647326017846e-7f;
  float r2 = r * r;
  float s = r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333338f
      + r2 * (-0.0001984127f + r2 * 2.7557319e-6f))));
  float c = 1.0f + r2 * (-0.5f + r2 * (0.041666668f
      + r2 * (-0.0013888889f + r2 * 2.4801587e-5f)));
  int32_t q1 = q + 1;
  float v = (q1 & 1) ? c : s;
  return (q1 & 2) ? -v : v;
}""",
    "tanf": "static inline float tanf(float x) { return sinf(x) / cosf(x); }",
    "sin": """\
static inline double sin(double x) {
  double qf = __builtin_rint(x * 0.636619772367581343076);
  int64_t q = (int64_t)qf;
  double r = (x - qf * 1.57079632673412561417) - qf * 6.07710050650619224932e-11;
  double r2 = r * r;
  double s = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0
      + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0
      + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0)))))));
  double c = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0
      + r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0
      + r2 * (1.0 / 479001600.0))))));
  double v = (q & 1) ? c : s;
  return (q & 2) ? -v : v;
}""",
    "cos": """\
static inline double cos(double x) {
  double qf = __builtin_rint(x * 0.636619772367581343076);
  int64_t q = (int64_t)qf;
  double r = (x - qf * 1.57079632673412561417) - qf * 6.07710050650619224932e-11;
  double r2 = r * r;
  double s = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0
      + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0
      + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0)))))));
  double c = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0
      + r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0
      + r2 * (1.0 / 479001600.0))))));
  int64_t q1 = q + 1;
  double v = (q1 & 1) ? c : s;
  return (q1 & 2) ? -v : v;
}""",
    "tan": "static inline double tan(double x) { return sin(x) / cos(x); }",
    "tanh": """\
static inline double tanh(double x) {
  double ax = fabs(x);
  double e = exp(-2.0 * ax);
  double r = (1.0 - e) / (1.0 + e);
  return x < 0.0 ? -r : r;
}""",
    "sinhf": (
        "static inline float sinhf(float x) "
        "{ return 0.5f * (expf(x) - expf(-x)); }"
    ),
    "sinh": (
        "static inline double sinh(double x) "
        "{ return 0.5 * (exp(x) - exp(-x)); }"
    ),
    "coshf": (
        "static inline float coshf(float x) "
        "{ return 0.5f * (expf(x) + expf(-x)); }"
    ),
    "cosh": (
        "static inline double cosh(double x) "
        "{ return 0.5 * (exp(x) + exp(-x)); }"
    ),
    "powf": """\
static inline float powf(float a, float b) {
  if (b == 0.0f) return 1.0f;
  if (a == 0.0f) return b > 0.0f ? 0.0f : __builtin_inff();
  if (a < 0.0f) {
    float bi = floorf(b);
    if (bi == b) {
      float r = expf(b * logf(fabsf(a)));
      return (((int64_t)bi) & 1) ? -r : r;
    }
    return __builtin_nanf("");
  }
  return expf(b * logf(a));
}""",
    "pow": """\
static inline double pow(double a, double b) {
  if (b == 0.0) return 1.0;
  if (a == 0.0) return b > 0.0 ? 0.0 : __builtin_inf();
  if (a < 0.0) {
    double bi = floor(b);
    if (bi == b) {
      double r = exp(b * log(fabs(a)));
      return (((int64_t)bi) & 1) ? -r : r;
    }
    return __builtin_nan("");
  }
  return exp(b * log(a));
}""",
    "hypotf": """\
static inline float hypotf(float x, float y) {
  float ax = fabsf(x), ay = fabsf(y);
  float hi = ax > ay ? ax : ay;
  float lo = ax > ay ? ay : ax;
  if (hi == 0.0f) return 0.0f;
  float r = lo / hi;
  return hi * sqrtf(1.0f + r * r);
}""",
    "hypot": """\
static inline double hypot(double x, double y) {
  double ax = fabs(x), ay = fabs(y);
  double hi = ax > ay ? ax : ay;
  double lo = ax > ay ? ay : ax;
  if (hi == 0.0) return 0.0;
  double r = lo / hi;
  return hi * sqrt(1.0 + r * r);
}""",
    "atanf": """\
static inline float atanf(float x) {
  float ax = fabsf(x);
  int inv = ax > 1.0f;
  float t = inv ? (1.0f / ax) : ax;
  float t2 = t * t;
  float r = t * (0.99999902f + t2 * (-0.33329856f + t2 * (0.19946536f
      + t2 * (-0.13908534f + t2 * (0.09642004f + t2 * (-0.055909886f
      + t2 * (0.021861229f - t2 * 0.004054058f)))))));
  if (inv) r = 1.5707963267948966f - r;
  return x < 0.0f ? -r : r;
}""",
    "atan": """\
static inline double atan(double x) {
  double ax = fabs(x);
  int inv = ax > 1.0;
  double t = inv ? (1.0 / ax) : ax;
  double t2 = t * t;
  double r = t * (0.999999999999998 + t2 * (-0.3333333333332993
      + t2 * (0.19999999998764832 + t2 * (-0.14285714102825545
      + t2 * (0.11111109789805105 + t2 * (-0.09090887133436507
      + t2 * (0.07692295383718723 + t2 * (-0.06666318089169392
      + t2 * (0.058772703698290475 + t2 * (-0.0521707038968274
      + t2 * (0.044895863157820366 - t2 * 0.03300055320055794)))))))))));
  if (inv) r = 1.57079632679489661923 - r;
  return x < 0.0 ? -r : r;
}""",
    "atan2f": """\
static inline float atan2f(float y, float x) {
  if (x > 0.0f) return atanf(y / x);
  if (x < 0.0f) return y >= 0.0f ? atanf(y / x) + 3.1415926535897932f
                                 : atanf(y / x) - 3.1415926535897932f;
  if (y > 0.0f) return 1.5707963267948966f;
  if (y < 0.0f) return -1.5707963267948966f;
  return 0.0f;
}""",
    "atan2": """\
static inline double atan2(double y, double x) {
  if (x > 0.0) return atan(y / x);
  if (x < 0.0) return y >= 0.0 ? atan(y / x) + 3.14159265358979323846
                               : atan(y / x) - 3.14159265358979323846;
  if (y > 0.0) return 1.57079632679489661923;
  if (y < 0.0) return -1.57079632679489661923;
  return 0.0;
}""",
    "asinf": (
        "static inline float asinf(float x) "
        "{ return atan2f(x, sqrtf(1.0f - x * x)); }"
    ),
    "asin": (
        "static inline double asin(double x) "
        "{ return atan2(x, sqrt(1.0 - x * x)); }"
    ),
    "acosf": (
        "static inline float acosf(float x) "
        "{ return atan2f(sqrtf(1.0f - x * x), x); }"
    ),
    "acos": (
        "static inline double acos(double x) "
        "{ return atan2(sqrt(1.0 - x * x), x); }"
    ),
}

_FAST_MATH_DELEGATED = frozenset({"expf", "exp2f", "tanhf"})

_STRIPPED_HEADERS = frozenset({"stdlib.h", "stdio.h", "math.h", "omp.h"})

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
        if kind in ("int64", "uint64"):
            return "i64"
        return "i32"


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
    _terms: dict[str, Any] = field(default_factory=dict, repr=False)
    _lowerings: dict[str, Any] = field(default_factory=dict, repr=False)
    _kernels: dict[str, Any] = field(default_factory=dict, repr=False)
    _wasm_cache_path: Path | None = field(default=None, repr=False)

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

    def run(
        self,
        kernel_name: str,
        *,
        runtime: str | None = None,
        **arrays_and_scalars: Any,
    ) -> dict[str, np.ndarray]:
        """Execute ``kernel_name`` live in WebAssembly and return output arrays.

        Dimension parameters (e.g. ``n``, ``m``, ``k``) and Loopty ``Scratch``
        heap temporaries are inferred and allocated automatically.
        Output arrays passed by the caller are updated in-place as well as
        returned in the result dict.
        """
        if kernel_name not in self.exports:
            raise KeyError(
                f"unknown exported kernel {kernel_name!r}; "
                f"available: {sorted(self.exports)}"
            )
        sig = self.exports[kernel_name]
        term = self._terms.get(kernel_name)
        lowering = self._lowerings.get(kernel_name)
        bound = _bind_wasm_arguments(sig, term, lowering, arrays_and_scalars)
        results = _run_wasm_invocation(
            self,
            sig,
            bound,
            runtime=runtime,
        )
        # Copy outputs back into caller-supplied buffers when provided.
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
        """Run ``kernel_name`` in-process in V8/Bun/Wasmtime and return ``(out, ms)``.

        Measures pure WebAssembly execution time (excluding process launch and
        marshalling overhead) averaged over ``iters`` iterations after ``warmup``.
        """
        if kernel_name not in self.exports:
            raise KeyError(
                f"unknown exported kernel {kernel_name!r}; "
                f"available: {sorted(self.exports)}"
            )
        sig = self.exports[kernel_name]
        term = self._terms.get(kernel_name)
        lowering = self._lowerings.get(kernel_name)
        bound = _bind_wasm_arguments(sig, term, lowering, arrays_and_scalars)
        results, mean_ms = _run_wasm_invocation_timed(
            self,
            sig,
            bound,
            warmup=warmup,
            iters=iters,
            runtime=runtime,
        )
        return results, mean_ms

    def emit_mjs(self, wasm_filename: str = "kernel.wasm") -> str:
        """Emit a zero-dependency ES module wrapper for Browser, Node, and Bun."""
        return _generate_mjs(self, wasm_filename=wasm_filename)

    def emit_worker_js(self, wasm_filename: str = "kernel.wasm") -> str:
        """Emit a Cloudflare ``workerd`` CompiledWasm Worker script."""
        return _generate_worker_js(self, wasm_filename=wasm_filename)

    def emit_wrangler_toml(
        self,
        *,
        name: str = "loopty-wasm-worker",
        main: str = "kernel.worker.js",
    ) -> str:
        """Emit a ``wrangler.toml`` with ``CompiledWasm`` for Cloudflare Workers."""
        return (
            f'name = "{name}"\n'
            f'main = "{main}"\n'
            'compatibility_date = "2025-01-01"\n\n'
            "[[rules]]\n"
            'type = "CompiledWasm"\n'
            'globs = ["**/*.wasm"]\n'
            "fallthrough = true\n"
        )

    def save(
        self,
        dir_path: str | Path,
        *,
        name: str | None = None,
    ) -> dict[str, Path]:
        """Write ``<name>.wasm``, ``.mjs``, ``.worker.js``, and ``wrangler.toml``."""
        out_dir = Path(dir_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        if name is None:
            name = (
                next(iter(self.exports))
                if len(self.exports) == 1
                else "loopty_kernels"
            )
        wasm_path = out_dir / f"{name}.wasm"
        mjs_path = out_dir / f"{name}.mjs"
        worker_path = out_dir / f"{name}.worker.js"
        wrangler_path = out_dir / "wrangler.toml"
        wasm_path.write_bytes(self.wasm_bytes)
        mjs_path.write_text(self.emit_mjs(wasm_filename=wasm_path.name))
        worker_path.write_text(self.emit_worker_js(wasm_filename=wasm_path.name))
        wrangler_path.write_text(
            self.emit_wrangler_toml(
                name=name.replace("_", "-"), main=worker_path.name
            )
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
    zig = shutil.which("zig")
    if zig:
        return zig
    # Check python-zig in current venv / PATH
    py_zig = shutil.which("python-zig")
    if py_zig:
        return py_zig
    venv_zig = Path(sys.executable).parent / "python-zig"
    if venv_zig.exists():
        return str(venv_zig)
    # Check ziglang package without importing it eagerly at module import time
    spec = importlib.util.find_spec("ziglang")
    if spec is not None and spec.origin is not None:
        candidate = Path(spec.origin).parent / "zig"
        if candidate.exists():
            return str(candidate)
    return None


def detect_wasm_toolchain() -> WasmToolchain | None:
    """Auto-detect an installed C-to-wasm32 freestanding toolchain.

    Priority order:
    1. ``clang`` + ``wasm-ld`` (from ``PATH`` or ``LLVM_PATH`` / ``LLVM_BIN``)
    2. ``zig cc`` (``zig`` CLI or Python ``ziglang`` package)
    3. ``emcc`` (Emscripten standalone Wasm)
    """
    search_dirs: list[str] = []
    for env_var in ("LLVM_PATH", "LLVM_BIN"):
        val = os.environ.get(env_var)
        if val:
            search_dirs.append(val)
            bin_sub = os.path.join(val, "bin")
            if os.path.isdir(bin_sub):
                search_dirs.append(bin_sub)
    path_str = os.pathsep.join([*search_dirs, os.environ.get("PATH", "")])

    clang = shutil.which("clang", path=path_str)
    wasm_ld = shutil.which("wasm-ld", path=path_str)
    if clang and wasm_ld:
        return WasmToolchain(kind="clang+wasm-ld", compiler=clang, linker=wasm_ld)

    zig = _find_zig_binary()
    if zig:
        return WasmToolchain(kind="zig", compiler=zig)

    emcc = shutil.which("emcc")
    if emcc:
        return WasmToolchain(kind="emcc", compiler=emcc)

    return None


def detect_wasm_runtime(preferred: str | None = None) -> str | None:
    """Auto-detect a WebAssembly + SIMD128 execution runtime.

    Priority order: ``wasmtime`` (in-process), ``node`` (V8), ``bun`` (JSC).
    """
    order = (preferred,) if preferred is not None else ("wasmtime", "node", "bun")
    for candidate in order:
        if candidate == "wasmtime":
            if importlib.util.find_spec("wasmtime") is not None:
                return "wasmtime"
        elif candidate == "node":
            if shutil.which("node"):
                return "node"
        elif candidate == "bun":
            if shutil.which("bun"):
                return "bun"
        else:
            raise ValueError(
                f"unknown wasm runtime {candidate!r}; expected 'wasmtime', "
                "'node', or 'bun'"
            )
    return None


# ---------------------------------------------------------------------------
# Freestanding Wasm C99 post-processor
# ---------------------------------------------------------------------------


def _needed_math_symbols(c_source: str) -> list[str]:
    """Return topologically ordered freestanding math functions referenced in C."""
    needed: set[str] = set()
    for sym in _MATH_DEPS:
        if re.search(rf"\b{re.escape(sym)}\s*\(", c_source):
            needed.add(sym)
    # Transitive closure over dependencies.
    queue = list(needed)
    while queue:
        sym = queue.pop()
        for dep in _MATH_DEPS.get(sym, ()):
            if dep not in needed:
                needed.add(dep)
                queue.append(dep)
    # Topological sort (dependencies before dependents).
    ordered: list[str] = []
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        for dep in _MATH_DEPS.get(name, ()):
            if dep in needed:
                visit(dep)
        ordered.append(name)

    for sym in sorted(needed):
        visit(sym)
    return ordered


_WASM_SIMD_HSUM4_I32X4 = """\
static inline v128_t loopty_wasm_hsum4_i32x4(
    v128_t r0, v128_t r1, v128_t r2, v128_t r3) {
  v128_t t0 = wasm_i32x4_shuffle(r0, r1, 0, 1, 4, 5);
  v128_t t1 = wasm_i32x4_shuffle(r0, r1, 2, 3, 6, 7);
  v128_t t2 = wasm_i32x4_shuffle(r2, r3, 0, 1, 4, 5);
  v128_t t3 = wasm_i32x4_shuffle(r2, r3, 2, 3, 6, 7);
  v128_t s01 = wasm_i32x4_add(t0, t1);
  v128_t s23 = wasm_i32x4_add(t2, t3);
  v128_t ev = wasm_i32x4_shuffle(s01, s23, 0, 2, 4, 6);
  v128_t od = wasm_i32x4_shuffle(s01, s23, 1, 3, 5, 7);
  return wasm_i32x4_add(ev, od);
}"""

_WASM_SIMD_HSUM4_I16X8_TO_I32X4 = """\
static inline v128_t loopty_wasm_hsum4_i16x8_to_i32x4(
    v128_t r0, v128_t r1, v128_t r2, v128_t r3) {
  v128_t s01 = wasm_i16x8_add(
      wasm_i64x2_shuffle(r0, r1, 0, 2), wasm_i64x2_shuffle(r0, r1, 1, 3));
  v128_t s23 = wasm_i16x8_add(
      wasm_i64x2_shuffle(r2, r3, 0, 2), wasm_i64x2_shuffle(r2, r3, 1, 3));
  v128_t u0 = wasm_i32x4_shuffle(s01, s23, 0, 2, 4, 6);
  v128_t u1 = wasm_i32x4_shuffle(s01, s23, 1, 3, 5, 7);
  return wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(u0, u1));
}"""

_WASM_SIMD_DOT4_U4_I8_32_PORTABLE = """\
static inline void loopty_wasm_dot4_u4_i8_32_acc(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float xs,
    int32_t xsum,
    float *__restrict__ out) {
  (void)xsum;
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t eight = wasm_i8x16_splat(8);
  v128_t xl0 = wasm_i16x8_load8x8(xq);
  v128_t xl1 = wasm_i16x8_load8x8(xq + 8);
  v128_t xh0 = wasm_i16x8_load8x8(xq + 16);
  v128_t xh1 = wasm_i16x8_load8x8(xq + 24);
  v128_t d0, d1, d2, d3;
  {
    v128_t wb = wasm_v128_load(wq);
    v128_t wl = wasm_i8x16_sub(wasm_v128_and(wb, mask), eight);
    v128_t wh = wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), eight);
    d0 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wl), xl0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wl), xl1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wh), xh0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wh), xh1)));
  }
  {
    v128_t wb = wasm_v128_load(wq + 16);
    v128_t wl = wasm_i8x16_sub(wasm_v128_and(wb, mask), eight);
    v128_t wh = wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), eight);
    d1 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wl), xl0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wl), xl1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wh), xh0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wh), xh1)));
  }
  {
    v128_t wb = wasm_v128_load(wq + 32);
    v128_t wl = wasm_i8x16_sub(wasm_v128_and(wb, mask), eight);
    v128_t wh = wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), eight);
    d2 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wl), xl0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wl), xl1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wh), xh0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wh), xh1)));
  }
  {
    v128_t wb = wasm_v128_load(wq + 48);
    v128_t wl = wasm_i8x16_sub(wasm_v128_and(wb, mask), eight);
    v128_t wh = wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), eight);
    d3 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wl), xl0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wl), xl1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wh), xh0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wh), xh1)));
  }
  v128_t sums = wasm_f32x4_convert_i32x4(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3));
  v128_t sc = wasm_f32x4_mul(wasm_v128_load(ws), wasm_f32x4_splat(xs));
  v128_t cur = wasm_v128_load(out);
  wasm_v128_store(out, wasm_f32x4_add(cur, wasm_f32x4_mul(sums, sc)));
}"""

_WASM_SIMD_DOT4_U4_I8_32_RELAXED = """\
static inline void loopty_wasm_dot4_u4_i8_32_acc(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float xs,
    int32_t xsum,
    float *__restrict__ out) {
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t xl = wasm_v128_load(xq);
  v128_t xh = wasm_v128_load(xq + 16);
  v128_t wb0 = wasm_v128_load(wq);
  v128_t r0 = wasm_i16x8_add(
      wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, wasm_v128_and(wb0, mask)),
      wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, wasm_u8x16_shr(wb0, 4)));
  v128_t wb1 = wasm_v128_load(wq + 16);
  v128_t r1 = wasm_i16x8_add(
      wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, wasm_v128_and(wb1, mask)),
      wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, wasm_u8x16_shr(wb1, 4)));
  v128_t wb2 = wasm_v128_load(wq + 32);
  v128_t r2 = wasm_i16x8_add(
      wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, wasm_v128_and(wb2, mask)),
      wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, wasm_u8x16_shr(wb2, 4)));
  v128_t wb3 = wasm_v128_load(wq + 48);
  v128_t r3 = wasm_i16x8_add(
      wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, wasm_v128_and(wb3, mask)),
      wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, wasm_u8x16_shr(wb3, 4)));
  v128_t bias = wasm_i32x4_splat(-8 * xsum);
  v128_t iv = wasm_i32x4_add(
      loopty_wasm_hsum4_i16x8_to_i32x4(r0, r1, r2, r3), bias);
  v128_t sc = wasm_f32x4_mul(wasm_v128_load(ws), wasm_f32x4_splat(xs));
  v128_t cur = wasm_v128_load(out);
  wasm_v128_store(
      out, wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(iv), sc, cur));
}"""

_WASM_SIMD_DOT4_U4_I8_32_RELAXED_I32 = """\
static inline void loopty_wasm_dot4_u4_i8_32_acc(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float xs,
    int32_t xsum,
    float *__restrict__ out) {
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t zero = wasm_i32x4_splat(0);
  v128_t xl = wasm_v128_load(xq);
  v128_t xh = wasm_v128_load(xq + 16);
  v128_t wb0 = wasm_v128_load(wq);
  v128_t d0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      xh, wasm_u8x16_shr(wb0, 4),
      wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, wasm_v128_and(wb0, mask), zero));
  v128_t wb1 = wasm_v128_load(wq + 16);
  v128_t d1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      xh, wasm_u8x16_shr(wb1, 4),
      wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, wasm_v128_and(wb1, mask), zero));
  v128_t wb2 = wasm_v128_load(wq + 32);
  v128_t d2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      xh, wasm_u8x16_shr(wb2, 4),
      wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, wasm_v128_and(wb2, mask), zero));
  v128_t wb3 = wasm_v128_load(wq + 48);
  v128_t d3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      xh, wasm_u8x16_shr(wb3, 4),
      wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, wasm_v128_and(wb3, mask), zero));
  v128_t bias = wasm_i32x4_splat(-8 * xsum);
  v128_t iv = wasm_i32x4_add(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3), bias);
  v128_t sc = wasm_f32x4_mul(wasm_v128_load(ws), wasm_f32x4_splat(xs));
  v128_t cur = wasm_v128_load(out);
  wasm_v128_store(
      out, wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(iv), sc, cur));
}"""

_WASM_SIMD_DOT4_U4_I8_64_PORTABLE = """\
static inline void loopty_wasm_dot4_u4_i8_64_acc(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float xs,
    int32_t xsum,
    float *__restrict__ out) {
  (void)xsum;
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t eight = wasm_i8x16_splat(8);
  v128_t x0 = wasm_i16x8_load8x8(xq);
  v128_t x1 = wasm_i16x8_load8x8(xq + 8);
  v128_t x2 = wasm_i16x8_load8x8(xq + 16);
  v128_t x3 = wasm_i16x8_load8x8(xq + 24);
  v128_t x4 = wasm_i16x8_load8x8(xq + 32);
  v128_t x5 = wasm_i16x8_load8x8(xq + 40);
  v128_t x6 = wasm_i16x8_load8x8(xq + 48);
  v128_t x7 = wasm_i16x8_load8x8(xq + 56);
  v128_t d[4];
  for (int32_t r = 0; r < 4; ++r) {
    v128_t wa = wasm_v128_load(wq + r * 32);
    v128_t wb = wasm_v128_load(wq + r * 32 + 16);
    v128_t wal = wasm_i8x16_sub(wasm_v128_and(wa, mask), eight);
    v128_t wbl = wasm_i8x16_sub(wasm_v128_and(wb, mask), eight);
    v128_t wah = wasm_i8x16_sub(wasm_u8x16_shr(wa, 4), eight);
    v128_t wbh = wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), eight);
    v128_t s0 = wasm_i32x4_add(
        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wal), x0),
        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wal), x1));
    v128_t s1 = wasm_i32x4_add(
        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wbl), x2),
        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wbl), x3));
    v128_t s2 = wasm_i32x4_add(
        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wah), x4),
        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wah), x5));
    v128_t s3 = wasm_i32x4_add(
        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wbh), x6),
        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wbh), x7));
    d[r] = wasm_i32x4_add(wasm_i32x4_add(s0, s1), wasm_i32x4_add(s2, s3));
  }
  v128_t sums = wasm_f32x4_convert_i32x4(
      loopty_wasm_hsum4_i32x4(d[0], d[1], d[2], d[3]));
  v128_t sc = wasm_f32x4_mul(wasm_v128_load(ws), wasm_f32x4_splat(xs));
  v128_t cur = wasm_v128_load(out);
  wasm_v128_store(out, wasm_f32x4_add(cur, wasm_f32x4_mul(sums, sc)));
}"""

_WASM_SIMD_DOT4_U4_I8_64_RELAXED = """\
static inline void loopty_wasm_dot4_u4_i8_64_acc(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float xs,
    int32_t xsum,
    float *__restrict__ out) {
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t zero = wasm_i32x4_splat(0);
  v128_t x0 = wasm_v128_load(xq);
  v128_t x1 = wasm_v128_load(xq + 16);
  v128_t x2 = wasm_v128_load(xq + 32);
  v128_t x3 = wasm_v128_load(xq + 48);
  v128_t d0, d1, d2, d3;
  {
    v128_t wa = wasm_v128_load(wq);
    v128_t wb = wasm_v128_load(wq + 16);
    d0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x0, wasm_v128_and(wa, mask), zero);
    d0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x1, wasm_v128_and(wb, mask), d0);
    d0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x2, wasm_u8x16_shr(wa, 4), d0);
    d0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x3, wasm_u8x16_shr(wb, 4), d0);
  }
  {
    v128_t wa = wasm_v128_load(wq + 32);
    v128_t wb = wasm_v128_load(wq + 48);
    d1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x0, wasm_v128_and(wa, mask), zero);
    d1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x1, wasm_v128_and(wb, mask), d1);
    d1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x2, wasm_u8x16_shr(wa, 4), d1);
    d1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x3, wasm_u8x16_shr(wb, 4), d1);
  }
  {
    v128_t wa = wasm_v128_load(wq + 64);
    v128_t wb = wasm_v128_load(wq + 80);
    d2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x0, wasm_v128_and(wa, mask), zero);
    d2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x1, wasm_v128_and(wb, mask), d2);
    d2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x2, wasm_u8x16_shr(wa, 4), d2);
    d2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x3, wasm_u8x16_shr(wb, 4), d2);
  }
  {
    v128_t wa = wasm_v128_load(wq + 96);
    v128_t wb = wasm_v128_load(wq + 112);
    d3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x0, wasm_v128_and(wa, mask), zero);
    d3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x1, wasm_v128_and(wb, mask), d3);
    d3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x2, wasm_u8x16_shr(wa, 4), d3);
    d3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x3, wasm_u8x16_shr(wb, 4), d3);
  }
  v128_t bias = wasm_i32x4_splat(-8 * xsum);
  v128_t iv = wasm_i32x4_add(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3), bias);
  v128_t sc = wasm_f32x4_mul(wasm_v128_load(ws), wasm_f32x4_splat(xs));
  v128_t cur = wasm_v128_load(out);
  wasm_v128_store(
      out, wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(iv), sc, cur));
}"""

_WASM_SIMD_DOT4_I8_32_PORTABLE = """\
static inline void loopty_wasm_dot4_i8_32_acc(
    int8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float xs,
    float *__restrict__ out) {
  v128_t xl0 = wasm_i16x8_load8x8(xq);
  v128_t xl1 = wasm_i16x8_load8x8(xq + 8);
  v128_t xh0 = wasm_i16x8_load8x8(xq + 16);
  v128_t xh1 = wasm_i16x8_load8x8(xq + 24);
  v128_t d0 = wasm_i32x4_add(
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq), xl0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 8), xl1)),
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 16), xh0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 24), xh1)));
  v128_t d1 = wasm_i32x4_add(
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 32), xl0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 40), xl1)),
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 48), xh0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 56), xh1)));
  v128_t d2 = wasm_i32x4_add(
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 64), xl0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 72), xl1)),
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 80), xh0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 88), xh1)));
  v128_t d3 = wasm_i32x4_add(
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 96), xl0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 104), xl1)),
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 112), xh0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 120), xh1)));
  v128_t sums = wasm_f32x4_convert_i32x4(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3));
  v128_t sc = wasm_f32x4_mul(wasm_v128_load(ws), wasm_f32x4_splat(xs));
  v128_t cur = wasm_v128_load(out);
  wasm_v128_store(out, wasm_f32x4_add(cur, wasm_f32x4_mul(sums, sc)));
}"""

_WASM_SIMD_DOT4_I8_32_RELAXED = """\
static inline void loopty_wasm_dot4_i8_32_acc(
    int8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float xs,
    float *__restrict__ out) {
  v128_t xl0 = wasm_i16x8_load8x8(xq);
  v128_t xl1 = wasm_i16x8_load8x8(xq + 8);
  v128_t xh0 = wasm_i16x8_load8x8(xq + 16);
  v128_t xh1 = wasm_i16x8_load8x8(xq + 24);
  v128_t d0 = wasm_i32x4_add(
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq), xl0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 8), xl1)),
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 16), xh0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 24), xh1)));
  v128_t d1 = wasm_i32x4_add(
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 32), xl0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 40), xl1)),
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 48), xh0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 56), xh1)));
  v128_t d2 = wasm_i32x4_add(
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 64), xl0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 72), xl1)),
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 80), xh0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 88), xh1)));
  v128_t d3 = wasm_i32x4_add(
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 96), xl0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 104), xl1)),
      wasm_i32x4_add(
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 112), xh0),
          wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wq + 120), xh1)));
  v128_t sums = wasm_f32x4_convert_i32x4(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3));
  v128_t sc = wasm_f32x4_mul(wasm_v128_load(ws), wasm_f32x4_splat(xs));
  v128_t cur = wasm_v128_load(out);
  wasm_v128_store(out, wasm_f32x4_relaxed_madd(sums, sc, cur));
}"""

_WASM_SIMD_DOT4_U4_I8_32_BATCH_PORTABLE = """\
static inline void loopty_wasm_dot4_u4_i8_32_batch(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs,
    int32_t const *__restrict__ xsum,
    float *__restrict__ out,
    int32_t nt) {
  (void)xsum;
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t eight = wasm_i8x16_splat(8);
  v128_t wb0 = wasm_v128_load(wq);
  v128_t wb1 = wasm_v128_load(wq + 16);
  v128_t wb2 = wasm_v128_load(wq + 32);
  v128_t wb3 = wasm_v128_load(wq + 48);
  v128_t w0l = wasm_i8x16_sub(wasm_v128_and(wb0, mask), eight);
  v128_t w0h = wasm_i8x16_sub(wasm_u8x16_shr(wb0, 4), eight);
  v128_t w1l = wasm_i8x16_sub(wasm_v128_and(wb1, mask), eight);
  v128_t w1h = wasm_i8x16_sub(wasm_u8x16_shr(wb1, 4), eight);
  v128_t w2l = wasm_i8x16_sub(wasm_v128_and(wb2, mask), eight);
  v128_t w2h = wasm_i8x16_sub(wasm_u8x16_shr(wb2, 4), eight);
  v128_t w3l = wasm_i8x16_sub(wasm_v128_and(wb3, mask), eight);
  v128_t w3h = wasm_i8x16_sub(wasm_u8x16_shr(wb3, 4), eight);
  v128_t wsv = wasm_v128_load(ws);
  for (int32_t p = 0; p < nt; ++p) {
    int8_t const *xp = xq + p * 32;
    v128_t xl0 = wasm_i16x8_load8x8(xp);
    v128_t xl1 = wasm_i16x8_load8x8(xp + 8);
    v128_t xh0 = wasm_i16x8_load8x8(xp + 16);
    v128_t xh1 = wasm_i16x8_load8x8(xp + 24);
    v128_t d0 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0l), xl0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0l), xl1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0h), xh0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0h), xh1)));
    v128_t d1 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1l), xl0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1l), xl1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1h), xh0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1h), xh1)));
    v128_t d2 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2l), xl0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2l), xl1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2h), xh0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2h), xh1)));
    v128_t d3 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3l), xl0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3l), xl1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3h), xh0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3h), xh1)));
    v128_t sums = wasm_f32x4_convert_i32x4(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3));
    v128_t sc = wasm_f32x4_mul(wsv, wasm_f32x4_splat(xs[p]));
    float *op = out + p * 4;
    wasm_v128_store(op, wasm_f32x4_add(wasm_v128_load(op), wasm_f32x4_mul(sums, sc)));
  }
}"""

_WASM_SIMD_DOT4_U4_I8_32_BATCH_RELAXED = """\
static inline void loopty_wasm_dot4_u4_i8_32_batch(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs,
    int32_t const *__restrict__ xsum,
    float *__restrict__ out,
    int32_t nt) {
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t wb0 = wasm_v128_load(wq);
  v128_t wb1 = wasm_v128_load(wq + 16);
  v128_t wb2 = wasm_v128_load(wq + 32);
  v128_t wb3 = wasm_v128_load(wq + 48);
  v128_t w0l = wasm_v128_and(wb0, mask), w0h = wasm_u8x16_shr(wb0, 4);
  v128_t w1l = wasm_v128_and(wb1, mask), w1h = wasm_u8x16_shr(wb1, 4);
  v128_t w2l = wasm_v128_and(wb2, mask), w2h = wasm_u8x16_shr(wb2, 4);
  v128_t w3l = wasm_v128_and(wb3, mask), w3h = wasm_u8x16_shr(wb3, 4);
  v128_t wsv = wasm_v128_load(ws);
  for (int32_t p = 0; p < nt; ++p) {
    v128_t xl = wasm_v128_load(xq + p * 32);
    v128_t xh = wasm_v128_load(xq + p * 32 + 16);
    v128_t r0 = wasm_i16x8_add(
        wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w0l),
        wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w0h));
    v128_t r1 = wasm_i16x8_add(
        wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w1l),
        wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w1h));
    v128_t r2 = wasm_i16x8_add(
        wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w2l),
        wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w2h));
    v128_t r3 = wasm_i16x8_add(
        wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w3l),
        wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w3h));
    v128_t iv = wasm_i32x4_add(
        loopty_wasm_hsum4_i16x8_to_i32x4(r0, r1, r2, r3),
        wasm_i32x4_splat(-8 * xsum[p]));
    v128_t sc = wasm_f32x4_mul(wsv, wasm_f32x4_splat(xs[p]));
    float *op = out + p * 4;
    wasm_v128_store(
        op,
        wasm_f32x4_relaxed_madd(
            wasm_f32x4_convert_i32x4(iv), sc, wasm_v128_load(op)));
  }
}"""

_WASM_SIMD_DOT4_U4_I8_32_BATCH_RELAXED_I32 = """\
static inline void loopty_wasm_dot4_u4_i8_32_batch(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs,
    int32_t const *__restrict__ xsum,
    float *__restrict__ out,
    int32_t nt) {
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t zero = wasm_i32x4_splat(0);
  v128_t wb0 = wasm_v128_load(wq);
  v128_t wb1 = wasm_v128_load(wq + 16);
  v128_t wb2 = wasm_v128_load(wq + 32);
  v128_t wb3 = wasm_v128_load(wq + 48);
  v128_t w0l = wasm_v128_and(wb0, mask), w0h = wasm_u8x16_shr(wb0, 4);
  v128_t w1l = wasm_v128_and(wb1, mask), w1h = wasm_u8x16_shr(wb1, 4);
  v128_t w2l = wasm_v128_and(wb2, mask), w2h = wasm_u8x16_shr(wb2, 4);
  v128_t w3l = wasm_v128_and(wb3, mask), w3h = wasm_u8x16_shr(wb3, 4);
  v128_t wsv = wasm_v128_load(ws);
  for (int32_t p = 0; p < nt; ++p) {
    v128_t xl = wasm_v128_load(xq + p * 32);
    v128_t xh = wasm_v128_load(xq + p * 32 + 16);
    v128_t d0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        xh, w0h, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, w0l, zero));
    v128_t d1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        xh, w1h, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, w1l, zero));
    v128_t d2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        xh, w2h, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, w2l, zero));
    v128_t d3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        xh, w3h, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, w3l, zero));
    v128_t iv = wasm_i32x4_add(
        loopty_wasm_hsum4_i32x4(d0, d1, d2, d3),
        wasm_i32x4_splat(-8 * xsum[p]));
    v128_t sc = wasm_f32x4_mul(wsv, wasm_f32x4_splat(xs[p]));
    float *op = out + p * 4;
    wasm_v128_store(
        op,
        wasm_f32x4_relaxed_madd(
            wasm_f32x4_convert_i32x4(iv), sc, wasm_v128_load(op)));
  }
}"""

_WASM_SIMD_DOT4_I8_32_BATCH_PORTABLE = """\
static inline void loopty_wasm_dot4_i8_32_batch(
    int8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs,
    float *__restrict__ out,
    int32_t nt) {
  v128_t w0a = wasm_v128_load(wq), w0b = wasm_v128_load(wq + 16);
  v128_t w1a = wasm_v128_load(wq + 32), w1b = wasm_v128_load(wq + 48);
  v128_t w2a = wasm_v128_load(wq + 64), w2b = wasm_v128_load(wq + 80);
  v128_t w3a = wasm_v128_load(wq + 96), w3b = wasm_v128_load(wq + 112);
  v128_t wsv = wasm_v128_load(ws);
  for (int32_t p = 0; p < nt; ++p) {
    int8_t const *xp = xq + p * 32;
    v128_t x0 = wasm_i16x8_load8x8(xp);
    v128_t x1 = wasm_i16x8_load8x8(xp + 8);
    v128_t x2 = wasm_i16x8_load8x8(xp + 16);
    v128_t x3 = wasm_i16x8_load8x8(xp + 24);
    v128_t d0 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0a), x0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0a), x1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0b), x2),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0b), x3)));
    v128_t d1 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1a), x0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1a), x1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1b), x2),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1b), x3)));
    v128_t d2 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2a), x0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2a), x1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2b), x2),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2b), x3)));
    v128_t d3 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3a), x0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3a), x1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3b), x2),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3b), x3)));
    v128_t sums = wasm_f32x4_convert_i32x4(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3));
    v128_t sc = wasm_f32x4_mul(wsv, wasm_f32x4_splat(xs[p]));
    float *op = out + p * 4;
    wasm_v128_store(op, wasm_f32x4_add(wasm_v128_load(op), wasm_f32x4_mul(sums, sc)));
  }
}"""

_WASM_SIMD_DOT4_I8_32_BATCH_RELAXED = """\
static inline void loopty_wasm_dot4_i8_32_batch(
    int8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs,
    float *__restrict__ out,
    int32_t nt) {
  v128_t w0a = wasm_v128_load(wq), w0b = wasm_v128_load(wq + 16);
  v128_t w1a = wasm_v128_load(wq + 32), w1b = wasm_v128_load(wq + 48);
  v128_t w2a = wasm_v128_load(wq + 64), w2b = wasm_v128_load(wq + 80);
  v128_t w3a = wasm_v128_load(wq + 96), w3b = wasm_v128_load(wq + 112);
  v128_t wsv = wasm_v128_load(ws);
  for (int32_t p = 0; p < nt; ++p) {
    int8_t const *xp = xq + p * 32;
    v128_t x0 = wasm_i16x8_load8x8(xp);
    v128_t x1 = wasm_i16x8_load8x8(xp + 8);
    v128_t x2 = wasm_i16x8_load8x8(xp + 16);
    v128_t x3 = wasm_i16x8_load8x8(xp + 24);
    v128_t d0 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0a), x0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0a), x1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0b), x2),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0b), x3)));
    v128_t d1 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1a), x0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1a), x1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1b), x2),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1b), x3)));
    v128_t d2 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2a), x0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2a), x1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2b), x2),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2b), x3)));
    v128_t d3 = wasm_i32x4_add(
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3a), x0),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3a), x1)),
        wasm_i32x4_add(
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3b), x2),
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3b), x3)));
    v128_t sums = wasm_f32x4_convert_i32x4(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3));
    v128_t sc = wasm_f32x4_mul(wsv, wasm_f32x4_splat(xs[p]));
    float *op = out + p * 4;
    wasm_v128_store(op, wasm_f32x4_relaxed_madd(sums, sc, wasm_v128_load(op)));
  }
}"""

def _emit_wasm_dot4_u4_kbatch_relaxed() -> str:
    """Emit the 4-row Relaxed-SIMD U4×I8 kbatch helper with (8, 4, 1) waterfall."""
    load_w4 = (
        "      uint8_t const *wp = wq + b * 64;\n"
        "      v128_t wb0 = wasm_v128_load(wp), wb1 = wasm_v128_load(wp + 16);\n"
        "      v128_t wb2 = wasm_v128_load(wp + 32), wb3 = wasm_v128_load(wp + 48);\n"
        "      v128_t w0l = wasm_v128_and(wb0, mask), w0h = wasm_u8x16_shr(wb0, 4);\n"
        "      v128_t w1l = wasm_v128_and(wb1, mask), w1h = wasm_u8x16_shr(wb1, 4);\n"
        "      v128_t w2l = wasm_v128_and(wb2, mask), w2h = wasm_u8x16_shr(wb2, 4);\n"
        "      v128_t w3l = wasm_v128_and(wb3, mask), w3h = wasm_u8x16_shr(wb3, 4);\n"
        "      v128_t wsv = wasm_v128_load(ws + b * 4);\n"
    )
    dot_step_macro = (
        "#define LOOPTY_KB_STEP(K, ACC) do { \\\n"
        "        v128_t xl = wasm_v128_load(xp + (K) * 32); \\\n"
        "        v128_t xh = wasm_v128_load(xp + (K) * 32 + 16); \\\n"
        "        v128_t r0 = wasm_i16x8_add( \\\n"
        "            wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w0l), \\\n"
        "            wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w0h)); \\\n"
        "        v128_t r1 = wasm_i16x8_add( \\\n"
        "            wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w1l), \\\n"
        "            wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w1h)); \\\n"
        "        v128_t r2 = wasm_i16x8_add( \\\n"
        "            wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w2l), \\\n"
        "            wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w2h)); \\\n"
        "        v128_t r3 = wasm_i16x8_add( \\\n"
        "            wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w3l), \\\n"
        "            wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w3h)); \\\n"
        "        v128_t iv = wasm_i32x4_add( \\\n"
        "            loopty_wasm_hsum4_i16x8_to_i32x4(r0, r1, r2, r3), \\\n"
        "            wasm_i32x4_splat(-8 * xsump[(K)])); \\\n"
        "        v128_t sc = wasm_f32x4_mul(wsv, wasm_f32x4_splat(xsp[(K)])); \\\n"
        "        ACC = wasm_f32x4_relaxed_madd( \\\n"
        "            wasm_f32x4_convert_i32x4(iv), sc, ACC); \\\n"
        "      } while (0)\n"
    )

    def _strip_loop(w: int) -> str:
        loads = "\n".join(
            f"    v128_t a{k} = wasm_v128_load(out + (p0 + {k}) * 4);"
            for k in range(w)
        )
        steps = " ".join(f"LOOPTY_KB_STEP({k}, a{k});" for k in range(w))
        stores = "\n".join(
            f"    wasm_v128_store(out + (p0 + {k}) * 4, a{k});" for k in range(w)
        )
        cond = f"p0 + {w - 1} < nt" if w > 1 else "p0 < nt"
        inc = f"p0 += {w}" if w > 1 else "++p0"
        return (
            f"  for (; {cond}; {inc}) {{\n"
            f"{loads}\n"
            f"    for (int32_t b = 0; b < nb; ++b) {{\n"
            f"{load_w4}"
            f"      int8_t const *xp = xq + (b * nt + p0) * 32;\n"
            f"      float const *xsp = xs + b * nt + p0;\n"
            f"      int32_t const *xsump = xsum + b * nt + p0;\n"
            f"      {steps}\n"
            f"    }}\n"
            f"{stores}\n"
            f"  }}\n"
        )

    return (
        "static inline void loopty_wasm_dot4_u4_i8_32_kbatch(\n"
        "    uint8_t const *__restrict__ wq,\n"
        "    float const *__restrict__ ws,\n"
        "    int8_t const *__restrict__ xq,\n"
        "    float const *__restrict__ xs,\n"
        "    int32_t const *__restrict__ xsum,\n"
        "    float *__restrict__ out,\n"
        "    int32_t nb,\n"
        "    int32_t nt) {\n"
        "  v128_t mask = wasm_i8x16_splat(0x0f);\n"
        f"{dot_step_macro}"
        "  if (nt > 8 && nt < 16) {\n"
        "    for (int32_t b = 0; b < nb; ++b) {\n"
        f"{load_w4}"
        "      int8_t const *xp = xq + b * nt * 32;\n"
        "      float const *xsp = xs + b * nt;\n"
        "      int32_t const *xsump = xsum + b * nt;\n"
        "      for (int32_t p = 0; p < nt; ++p) {\n"
        "        float *op = out + p * 4;\n"
        "        v128_t acc = wasm_v128_load(op);\n"
        "        LOOPTY_KB_STEP(p, acc);\n"
        "        wasm_v128_store(op, acc);\n"
        "      }\n"
        "    }\n"
        "    return;\n"
        "  }\n"
        "  int32_t p0 = 0;\n"
        f"{_strip_loop(8)}"
        f"{_strip_loop(4)}"
        f"{_strip_loop(1)}"
        "#undef LOOPTY_KB_STEP\n"
        "}"
    )


_WASM_SIMD_DOT4_U4_I8_32_KBATCH_RELAXED = _emit_wasm_dot4_u4_kbatch_relaxed()

_WASM_SIMD_DOT4_U4_I8_32_KBATCH_WRAPPER = """\
static inline void loopty_wasm_dot4_u4_i8_32_kbatch(
    uint8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs,
    int32_t const *__restrict__ xsum,
    float *__restrict__ out,
    int32_t nb,
    int32_t nt) {
  for (int32_t b = 0; b < nb; ++b) {
    loopty_wasm_dot4_u4_i8_32_batch(
        wq + b * 64, ws + b * 4, xq + b * nt * 32,
        xs + b * nt, xsum + b * nt, out, nt);
  }
}"""

_WASM_SIMD_DOT4_I8_32_KBATCH_RELAXED = """\
static inline void loopty_wasm_dot4_i8_32_kbatch(
    int8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs,
    float *__restrict__ out,
    int32_t nb,
    int32_t nt) {
  int32_t p0 = 0;
  for (; p0 + 3 < nt; p0 += 4) {
    v128_t a0 = wasm_v128_load(out + (p0 + 0) * 4);
    v128_t a1 = wasm_v128_load(out + (p0 + 1) * 4);
    v128_t a2 = wasm_v128_load(out + (p0 + 2) * 4);
    v128_t a3 = wasm_v128_load(out + (p0 + 3) * 4);
    for (int32_t b = 0; b < nb; ++b) {
      int8_t const *wp = wq + b * 128;
      v128_t w0a = wasm_v128_load(wp), w0b = wasm_v128_load(wp + 16);
      v128_t w1a = wasm_v128_load(wp + 32), w1b = wasm_v128_load(wp + 48);
      v128_t w2a = wasm_v128_load(wp + 64), w2b = wasm_v128_load(wp + 80);
      v128_t w3a = wasm_v128_load(wp + 96), w3b = wasm_v128_load(wp + 112);
      v128_t wsv = wasm_v128_load(ws + b * 4);
      int8_t const *xp = xq + (b * nt + p0) * 32;
      float const *xsp = xs + b * nt + p0;
#define LOOPTY_I8KB4(K, ACC) do { \\
        int8_t const *xr = xp + (K) * 32; \\
        v128_t x0 = wasm_i16x8_load8x8(xr), x1 = wasm_i16x8_load8x8(xr + 8); \\
        v128_t x2 = wasm_i16x8_load8x8(xr + 16), x3 = wasm_i16x8_load8x8(xr + 24); \\
        v128_t d0 = wasm_i32x4_add( \\
            wasm_i32x4_add( \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0a), x0), \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0a), x1)), \\
            wasm_i32x4_add( \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0b), x2), \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0b), x3))); \\
        v128_t d1 = wasm_i32x4_add( \\
            wasm_i32x4_add( \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1a), x0), \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1a), x1)), \\
            wasm_i32x4_add( \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1b), x2), \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1b), x3))); \\
        v128_t d2 = wasm_i32x4_add( \\
            wasm_i32x4_add( \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2a), x0), \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2a), x1)), \\
            wasm_i32x4_add( \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2b), x2), \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2b), x3))); \\
        v128_t d3 = wasm_i32x4_add( \\
            wasm_i32x4_add( \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3a), x0), \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3a), x1)), \\
            wasm_i32x4_add( \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3b), x2), \\
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3b), x3))); \\
        v128_t sc = wasm_f32x4_mul(wsv, wasm_f32x4_splat(xsp[(K)])); \\
        v128_t hs = loopty_wasm_hsum4_i32x4(d0, d1, d2, d3); \\
        ACC = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(hs), sc, ACC); \\
      } while (0)
      LOOPTY_I8KB4(0, a0); LOOPTY_I8KB4(1, a1);
      LOOPTY_I8KB4(2, a2); LOOPTY_I8KB4(3, a3);
#undef LOOPTY_I8KB4
    }
    wasm_v128_store(out + (p0 + 0) * 4, a0);
    wasm_v128_store(out + (p0 + 1) * 4, a1);
    wasm_v128_store(out + (p0 + 2) * 4, a2);
    wasm_v128_store(out + (p0 + 3) * 4, a3);
  }
  for (; p0 < nt; ++p0) {
    v128_t a0 = wasm_v128_load(out + p0 * 4);
    for (int32_t b = 0; b < nb; ++b) {
      int8_t const *wp = wq + b * 128;
      int8_t const *xr = xq + (b * nt + p0) * 32;
      v128_t x0 = wasm_i16x8_load8x8(xr), x1 = wasm_i16x8_load8x8(xr + 8);
      v128_t x2 = wasm_i16x8_load8x8(xr + 16), x3 = wasm_i16x8_load8x8(xr + 24);
      v128_t d0 = wasm_i32x4_add(
          wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp), x0),
                         wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 8), x1)),
          wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 16), x2),
                         wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 24), x3)));
      v128_t d1 = wasm_i32x4_add(
          wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 32), x0),
                         wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 40), x1)),
          wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 48), x2),
                         wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 56), x3)));
      v128_t d2 = wasm_i32x4_add(
          wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 64), x0),
                         wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 72), x1)),
          wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 80), x2),
                         wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 88), x3)));
      v128_t d3 = wasm_i32x4_add(
          wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 96), x0),
                         wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 104), x1)),
          wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 112), x2),
                         wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + 120), x3)));
      v128_t sc = wasm_f32x4_mul(
          wasm_v128_load(ws + b * 4), wasm_f32x4_splat(xs[b * nt + p0]));
      a0 = wasm_f32x4_relaxed_madd(
          wasm_f32x4_convert_i32x4(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3)), sc, a0);
    }
    wasm_v128_store(out + p0 * 4, a0);
  }
}"""

_WASM_SIMD_DOT4_I8_32_KBATCH_PORTABLE = """\
static inline void loopty_wasm_dot4_i8_32_kbatch(
    int8_t const *__restrict__ wq,
    float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs,
    float *__restrict__ out,
    int32_t nb,
    int32_t nt) {
  for (int32_t b = 0; b < nb; ++b) {
    loopty_wasm_dot4_i8_32_batch(
        wq + b * 128, ws + b * 4, xq + b * nt * 32, xs + b * nt, out, nt);
  }
}"""

# ---------------------------------------------------------------------------
# W7A8 4x2 Register-Tiled Relaxed-SIMD (0x113) & Portable SIMD128 Helpers
# + Vectorized Pade tanh/GELU + Fused Row-Quantizing Epilogue Helpers
# ---------------------------------------------------------------------------

_WASM_SIMD_F32X4_RELAXED_MACROS = """\
#define LOOPTY_F32X4_MADD(a, b, c) wasm_f32x4_relaxed_madd((a), (b), (c))
#define LOOPTY_F32X4_MAX(a, b) wasm_f32x4_relaxed_max((a), (b))
#define LOOPTY_F32X4_MIN(a, b) wasm_f32x4_relaxed_min((a), (b))"""

_WASM_SIMD_F32X4_PORTABLE_MACROS = """\
#define LOOPTY_F32X4_MADD(a, b, c) wasm_f32x4_add(wasm_f32x4_mul((a), (b)), (c))
#define LOOPTY_F32X4_MAX(a, b) wasm_f32x4_pmax((a), (b))
#define LOOPTY_F32X4_MIN(a, b) wasm_f32x4_pmin((a), (b))"""

_WASM_SIMD_W7A8_GEMM_4X2_R4K16_RELAXED = """\
static inline void loopty_wasm_w7a8_gemm_4x2_r4k16(
    int32_t m4,
    int32_t nk,
    int32_t nt,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    int32_t const *__restrict__ x_sum,
    float *__restrict__ out) {
  int32_t stride = m4 * 4;
  size_t k_stride = (size_t)nk * 16;
  v128_t zero = wasm_i32x4_splat(0);
  v128_t fzero = wasm_f32x4_splat(0.0f);
  for (int32_t t = 0; t < m4; ++t) {
    uint8_t const *wbase = w_u7 + (size_t)t * (size_t)nk * 64;
    v128_t wsv = wasm_v128_load(w_scale + (size_t)t * 4);
    v128_t bv = bias ? wasm_v128_load(bias + (size_t)t * 4) : fzero;
    int32_t p = 0;
    for (; p + 1 < nt; p += 2) {
      v128_t a00 = zero, a01 = zero, a02 = zero, a03 = zero;
      v128_t a10 = zero, a11 = zero, a12 = zero, a13 = zero;
      int8_t const *x0 = x_q + (size_t)(p + 0) * k_stride;
      int8_t const *x1 = x_q + (size_t)(p + 1) * k_stride;
      for (int32_t kb = 0; kb < nk; ++kb) {
        uint8_t const *wp = wbase + (size_t)kb * 64;
        v128_t xv0 = wasm_v128_load(x0 + (size_t)kb * 16);
        v128_t xv1 = wasm_v128_load(x1 + (size_t)kb * 16);
        v128_t w0 = wasm_v128_load(wp);
        a00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, w0, a00);
        a10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv1, w0, a10);
        v128_t w1 = wasm_v128_load(wp + 16);
        a01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, w1, a01);
        a11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv1, w1, a11);
        v128_t w2 = wasm_v128_load(wp + 32);
        a02 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, w2, a02);
        a12 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv1, w2, a12);
        v128_t w3 = wasm_v128_load(wp + 48);
        a03 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, w3, a03);
        a13 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv1, w3, a13);
      }
      v128_t iv0 = wasm_i32x4_sub(
          loopty_wasm_hsum4_i32x4(a00, a01, a02, a03),
          wasm_i32x4_splat(64 * x_sum[p + 0]));
      v128_t iv1 = wasm_i32x4_sub(
          loopty_wasm_hsum4_i32x4(a10, a11, a12, a13),
          wasm_i32x4_splat(64 * x_sum[p + 1]));
      wasm_v128_store(
          out + (size_t)(p + 0) * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_relaxed_madd(
              wasm_f32x4_convert_i32x4(iv0),
              wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p + 0])),
              bv));
      wasm_v128_store(
          out + (size_t)(p + 1) * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_relaxed_madd(
              wasm_f32x4_convert_i32x4(iv1),
              wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p + 1])),
              bv));
    }
    if (p < nt) {
      v128_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
      int8_t const *x0 = x_q + (size_t)p * k_stride;
      for (int32_t kb = 0; kb < nk; ++kb) {
        uint8_t const *wp = wbase + (size_t)kb * 64;
        v128_t xv0 = wasm_v128_load(x0 + (size_t)kb * 16);
        a0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, wasm_v128_load(wp), a0);
        a1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, wasm_v128_load(wp + 16), a1);
        a2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, wasm_v128_load(wp + 32), a2);
        a3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, wasm_v128_load(wp + 48), a3);
      }
      v128_t iv = wasm_i32x4_sub(
          loopty_wasm_hsum4_i32x4(a0, a1, a2, a3),
          wasm_i32x4_splat(64 * x_sum[p]));
      wasm_v128_store(
          out + (size_t)p * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_relaxed_madd(
              wasm_f32x4_convert_i32x4(iv),
              wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p])),
              bv));
    }
  }
}"""

_WASM_SIMD_W7A8_GEMM_4X2_R4K16_PORTABLE = """\
static inline void loopty_wasm_w7a8_gemm_4x2_r4k16(
    int32_t m4,
    int32_t nk,
    int32_t nt,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    int32_t const *__restrict__ x_sum,
    float *__restrict__ out) {
  int32_t stride = m4 * 4;
  size_t k_stride = (size_t)nk * 16;
  v128_t zero = wasm_i32x4_splat(0);
  v128_t fzero = wasm_f32x4_splat(0.0f);
  for (int32_t t = 0; t < m4; ++t) {
    uint8_t const *wbase = w_u7 + (size_t)t * (size_t)nk * 64;
    v128_t wsv = wasm_v128_load(w_scale + (size_t)t * 4);
    v128_t bv = bias ? wasm_v128_load(bias + (size_t)t * 4) : fzero;
    int32_t p = 0;
    for (; p + 1 < nt; p += 2) {
      v128_t a00 = zero, a01 = zero, a02 = zero, a03 = zero;
      v128_t a10 = zero, a11 = zero, a12 = zero, a13 = zero;
      int8_t const *x0 = x_q + (size_t)(p + 0) * k_stride;
      int8_t const *x1 = x_q + (size_t)(p + 1) * k_stride;
      for (int32_t kb = 0; kb < nk; ++kb) {
        uint8_t const *wp = wbase + (size_t)kb * 64;
        v128_t x0l = wasm_i16x8_load8x8(x0 + (size_t)kb * 16);
        v128_t x0h = wasm_i16x8_load8x8(x0 + (size_t)kb * 16 + 8);
        v128_t x1l = wasm_i16x8_load8x8(x1 + (size_t)kb * 16);
        v128_t x1h = wasm_i16x8_load8x8(x1 + (size_t)kb * 16 + 8);
        v128_t wb0 = wasm_v128_load(wp);
        v128_t wl0 = wasm_u16x8_extend_low_u8x16(wb0);
        v128_t wh0 = wasm_u16x8_extend_high_u8x16(wb0);
        a00 = wasm_i32x4_add(
            a00,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl0, x0l), wasm_i32x4_dot_i16x8(wh0, x0h)));
        a10 = wasm_i32x4_add(
            a10,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl0, x1l), wasm_i32x4_dot_i16x8(wh0, x1h)));
        v128_t wb1 = wasm_v128_load(wp + 16);
        v128_t wl1 = wasm_u16x8_extend_low_u8x16(wb1);
        v128_t wh1 = wasm_u16x8_extend_high_u8x16(wb1);
        a01 = wasm_i32x4_add(
            a01,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl1, x0l), wasm_i32x4_dot_i16x8(wh1, x0h)));
        a11 = wasm_i32x4_add(
            a11,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl1, x1l), wasm_i32x4_dot_i16x8(wh1, x1h)));
        v128_t wb2 = wasm_v128_load(wp + 32);
        v128_t wl2 = wasm_u16x8_extend_low_u8x16(wb2);
        v128_t wh2 = wasm_u16x8_extend_high_u8x16(wb2);
        a02 = wasm_i32x4_add(
            a02,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl2, x0l), wasm_i32x4_dot_i16x8(wh2, x0h)));
        a12 = wasm_i32x4_add(
            a12,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl2, x1l), wasm_i32x4_dot_i16x8(wh2, x1h)));
        v128_t wb3 = wasm_v128_load(wp + 48);
        v128_t wl3 = wasm_u16x8_extend_low_u8x16(wb3);
        v128_t wh3 = wasm_u16x8_extend_high_u8x16(wb3);
        a03 = wasm_i32x4_add(
            a03,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl3, x0l), wasm_i32x4_dot_i16x8(wh3, x0h)));
        a13 = wasm_i32x4_add(
            a13,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl3, x1l), wasm_i32x4_dot_i16x8(wh3, x1h)));
      }
      v128_t iv0 = wasm_i32x4_sub(
          loopty_wasm_hsum4_i32x4(a00, a01, a02, a03),
          wasm_i32x4_splat(64 * x_sum[p + 0]));
      v128_t iv1 = wasm_i32x4_sub(
          loopty_wasm_hsum4_i32x4(a10, a11, a12, a13),
          wasm_i32x4_splat(64 * x_sum[p + 1]));
      wasm_v128_store(
          out + (size_t)(p + 0) * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_add(
              bv,
              wasm_f32x4_mul(
                  wasm_f32x4_convert_i32x4(iv0),
                  wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p + 0])))));
      wasm_v128_store(
          out + (size_t)(p + 1) * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_add(
              bv,
              wasm_f32x4_mul(
                  wasm_f32x4_convert_i32x4(iv1),
                  wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p + 1])))));
    }
    if (p < nt) {
      v128_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
      int8_t const *x0 = x_q + (size_t)p * k_stride;
      for (int32_t kb = 0; kb < nk; ++kb) {
        uint8_t const *wp = wbase + (size_t)kb * 64;
        v128_t x0l = wasm_i16x8_load8x8(x0 + (size_t)kb * 16);
        v128_t x0h = wasm_i16x8_load8x8(x0 + (size_t)kb * 16 + 8);
        v128_t wb0 = wasm_v128_load(wp);
        a0 = wasm_i32x4_add(
            a0,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(wb0), x0l),
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(wb0), x0h)));
        v128_t wb1 = wasm_v128_load(wp + 16);
        a1 = wasm_i32x4_add(
            a1,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(wb1), x0l),
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(wb1), x0h)));
        v128_t wb2 = wasm_v128_load(wp + 32);
        a2 = wasm_i32x4_add(
            a2,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(wb2), x0l),
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(wb2), x0h)));
        v128_t wb3 = wasm_v128_load(wp + 48);
        a3 = wasm_i32x4_add(
            a3,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(wb3), x0l),
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(wb3), x0h)));
      }
      v128_t iv = wasm_i32x4_sub(
          loopty_wasm_hsum4_i32x4(a0, a1, a2, a3),
          wasm_i32x4_splat(64 * x_sum[p]));
      wasm_v128_store(
          out + (size_t)p * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_add(
              bv,
              wasm_f32x4_mul(
                  wasm_f32x4_convert_i32x4(iv),
                  wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p])))));
    }
  }
}"""

_WASM_SIMD_W7A8_GEMM_4X2_R4K_RELAXED = """\
static inline void loopty_wasm_w7a8_gemm_4x2_r4k(
    int32_t m_t,
    int32_t K,
    int32_t nt,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    int32_t const *__restrict__ x_sum,
    float *__restrict__ out) {
  int32_t stride = m_t * 4;
  int32_t k16 = K & ~15;
  v128_t zero = wasm_i32x4_splat(0);
  v128_t fzero = wasm_f32x4_splat(0.0f);
  for (int32_t t = 0; t < m_t; ++t) {
    uint8_t const *wr0 = w_u7 + (size_t)t * 4 * (size_t)K;
    uint8_t const *wr1 = wr0 + (size_t)K;
    uint8_t const *wr2 = wr1 + (size_t)K;
    uint8_t const *wr3 = wr2 + (size_t)K;
    v128_t wsv = wasm_v128_load(w_scale + (size_t)t * 4);
    v128_t bv = bias ? wasm_v128_load(bias + (size_t)t * 4) : fzero;
    int32_t p = 0;
    for (; p + 1 < nt; p += 2) {
      v128_t a00 = zero, a01 = zero, a02 = zero, a03 = zero;
      v128_t a10 = zero, a11 = zero, a12 = zero, a13 = zero;
      int8_t const *x0 = x_q + (size_t)(p + 0) * (size_t)K;
      int8_t const *x1 = x_q + (size_t)(p + 1) * (size_t)K;
      for (int32_t j = 0; j < k16; j += 16) {
        v128_t xv0 = wasm_v128_load(x0 + j);
        v128_t xv1 = wasm_v128_load(x1 + j);
        v128_t w0 = wasm_v128_load(wr0 + j);
        a00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, w0, a00);
        a10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv1, w0, a10);
        v128_t w1 = wasm_v128_load(wr1 + j);
        a01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, w1, a01);
        a11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv1, w1, a11);
        v128_t w2 = wasm_v128_load(wr2 + j);
        a02 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, w2, a02);
        a12 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv1, w2, a12);
        v128_t w3 = wasm_v128_load(wr3 + j);
        a03 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, w3, a03);
        a13 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv1, w3, a13);
      }
      v128_t hs0 = loopty_wasm_hsum4_i32x4(a00, a01, a02, a03);
      v128_t hs1 = loopty_wasm_hsum4_i32x4(a10, a11, a12, a13);
      if (k16 < K) {
        int32_t t00 = 0, t01 = 0, t02 = 0, t03 = 0;
        int32_t t10 = 0, t11 = 0, t12 = 0, t13 = 0;
        for (int32_t j = k16; j < K; ++j) {
          int32_t xv0s = (int32_t)x0[j], xv1s = (int32_t)x1[j];
          t00 += (int32_t)wr0[j] * xv0s; t10 += (int32_t)wr0[j] * xv1s;
          t01 += (int32_t)wr1[j] * xv0s; t11 += (int32_t)wr1[j] * xv1s;
          t02 += (int32_t)wr2[j] * xv0s; t12 += (int32_t)wr2[j] * xv1s;
          t03 += (int32_t)wr3[j] * xv0s; t13 += (int32_t)wr3[j] * xv1s;
        }
        hs0 = wasm_i32x4_add(hs0, wasm_i32x4_make(t00, t01, t02, t03));
        hs1 = wasm_i32x4_add(hs1, wasm_i32x4_make(t10, t11, t12, t13));
      }
      v128_t iv0 = wasm_i32x4_sub(hs0, wasm_i32x4_splat(64 * x_sum[p + 0]));
      v128_t iv1 = wasm_i32x4_sub(hs1, wasm_i32x4_splat(64 * x_sum[p + 1]));
      wasm_v128_store(
          out + (size_t)(p + 0) * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_relaxed_madd(
              wasm_f32x4_convert_i32x4(iv0),
              wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p + 0])),
              bv));
      wasm_v128_store(
          out + (size_t)(p + 1) * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_relaxed_madd(
              wasm_f32x4_convert_i32x4(iv1),
              wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p + 1])),
              bv));
    }
    if (p < nt) {
      v128_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
      int8_t const *x0 = x_q + (size_t)p * (size_t)K;
      for (int32_t j = 0; j < k16; j += 16) {
        v128_t xv0 = wasm_v128_load(x0 + j);
        a0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, wasm_v128_load(wr0 + j), a0);
        a1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, wasm_v128_load(wr1 + j), a1);
        a2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, wasm_v128_load(wr2 + j), a2);
        a3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xv0, wasm_v128_load(wr3 + j), a3);
      }
      v128_t hs = loopty_wasm_hsum4_i32x4(a0, a1, a2, a3);
      if (k16 < K) {
        int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int32_t j = k16; j < K; ++j) {
          int32_t xv0s = (int32_t)x0[j];
          t0 += (int32_t)wr0[j] * xv0s;
          t1 += (int32_t)wr1[j] * xv0s;
          t2 += (int32_t)wr2[j] * xv0s;
          t3 += (int32_t)wr3[j] * xv0s;
        }
        hs = wasm_i32x4_add(hs, wasm_i32x4_make(t0, t1, t2, t3));
      }
      v128_t iv = wasm_i32x4_sub(hs, wasm_i32x4_splat(64 * x_sum[p]));
      wasm_v128_store(
          out + (size_t)p * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_relaxed_madd(
              wasm_f32x4_convert_i32x4(iv),
              wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p])),
              bv));
    }
  }
}"""

_WASM_SIMD_W7A8_GEMM_4X2_R4K_PORTABLE = """\
static inline void loopty_wasm_w7a8_gemm_4x2_r4k(
    int32_t m_t,
    int32_t K,
    int32_t nt,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    int32_t const *__restrict__ x_sum,
    float *__restrict__ out) {
  int32_t stride = m_t * 4;
  int32_t k16 = K & ~15;
  v128_t zero = wasm_i32x4_splat(0);
  v128_t fzero = wasm_f32x4_splat(0.0f);
  for (int32_t t = 0; t < m_t; ++t) {
    uint8_t const *wr0 = w_u7 + (size_t)t * 4 * (size_t)K;
    uint8_t const *wr1 = wr0 + (size_t)K;
    uint8_t const *wr2 = wr1 + (size_t)K;
    uint8_t const *wr3 = wr2 + (size_t)K;
    v128_t wsv = wasm_v128_load(w_scale + (size_t)t * 4);
    v128_t bv = bias ? wasm_v128_load(bias + (size_t)t * 4) : fzero;
    int32_t p = 0;
    for (; p + 1 < nt; p += 2) {
      v128_t a00 = zero, a01 = zero, a02 = zero, a03 = zero;
      v128_t a10 = zero, a11 = zero, a12 = zero, a13 = zero;
      int8_t const *x0 = x_q + (size_t)(p + 0) * (size_t)K;
      int8_t const *x1 = x_q + (size_t)(p + 1) * (size_t)K;
      for (int32_t j = 0; j < k16; j += 16) {
        v128_t x0l = wasm_i16x8_load8x8(x0 + j), x0h = wasm_i16x8_load8x8(x0 + j + 8);
        v128_t x1l = wasm_i16x8_load8x8(x1 + j), x1h = wasm_i16x8_load8x8(x1 + j + 8);
        v128_t wb0 = wasm_v128_load(wr0 + j);
        v128_t wl0 = wasm_u16x8_extend_low_u8x16(wb0);
        v128_t wh0 = wasm_u16x8_extend_high_u8x16(wb0);
        a00 = wasm_i32x4_add(
            a00,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl0, x0l), wasm_i32x4_dot_i16x8(wh0, x0h)));
        a10 = wasm_i32x4_add(
            a10,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl0, x1l), wasm_i32x4_dot_i16x8(wh0, x1h)));
        v128_t wb1 = wasm_v128_load(wr1 + j);
        v128_t wl1 = wasm_u16x8_extend_low_u8x16(wb1);
        v128_t wh1 = wasm_u16x8_extend_high_u8x16(wb1);
        a01 = wasm_i32x4_add(
            a01,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl1, x0l), wasm_i32x4_dot_i16x8(wh1, x0h)));
        a11 = wasm_i32x4_add(
            a11,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl1, x1l), wasm_i32x4_dot_i16x8(wh1, x1h)));
        v128_t wb2 = wasm_v128_load(wr2 + j);
        v128_t wl2 = wasm_u16x8_extend_low_u8x16(wb2);
        v128_t wh2 = wasm_u16x8_extend_high_u8x16(wb2);
        a02 = wasm_i32x4_add(
            a02,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl2, x0l), wasm_i32x4_dot_i16x8(wh2, x0h)));
        a12 = wasm_i32x4_add(
            a12,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl2, x1l), wasm_i32x4_dot_i16x8(wh2, x1h)));
        v128_t wb3 = wasm_v128_load(wr3 + j);
        v128_t wl3 = wasm_u16x8_extend_low_u8x16(wb3);
        v128_t wh3 = wasm_u16x8_extend_high_u8x16(wb3);
        a03 = wasm_i32x4_add(
            a03,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl3, x0l), wasm_i32x4_dot_i16x8(wh3, x0h)));
        a13 = wasm_i32x4_add(
            a13,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wl3, x1l), wasm_i32x4_dot_i16x8(wh3, x1h)));
      }
      v128_t hs0 = loopty_wasm_hsum4_i32x4(a00, a01, a02, a03);
      v128_t hs1 = loopty_wasm_hsum4_i32x4(a10, a11, a12, a13);
      if (k16 < K) {
        int32_t t00 = 0, t01 = 0, t02 = 0, t03 = 0;
        int32_t t10 = 0, t11 = 0, t12 = 0, t13 = 0;
        for (int32_t j = k16; j < K; ++j) {
          int32_t xv0s = (int32_t)x0[j], xv1s = (int32_t)x1[j];
          t00 += (int32_t)wr0[j] * xv0s; t10 += (int32_t)wr0[j] * xv1s;
          t01 += (int32_t)wr1[j] * xv0s; t11 += (int32_t)wr1[j] * xv1s;
          t02 += (int32_t)wr2[j] * xv0s; t12 += (int32_t)wr2[j] * xv1s;
          t03 += (int32_t)wr3[j] * xv0s; t13 += (int32_t)wr3[j] * xv1s;
        }
        hs0 = wasm_i32x4_add(hs0, wasm_i32x4_make(t00, t01, t02, t03));
        hs1 = wasm_i32x4_add(hs1, wasm_i32x4_make(t10, t11, t12, t13));
      }
      v128_t iv0 = wasm_i32x4_sub(hs0, wasm_i32x4_splat(64 * x_sum[p + 0]));
      v128_t iv1 = wasm_i32x4_sub(hs1, wasm_i32x4_splat(64 * x_sum[p + 1]));
      wasm_v128_store(
          out + (size_t)(p + 0) * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_add(
              bv,
              wasm_f32x4_mul(
                  wasm_f32x4_convert_i32x4(iv0),
                  wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p + 0])))));
      wasm_v128_store(
          out + (size_t)(p + 1) * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_add(
              bv,
              wasm_f32x4_mul(
                  wasm_f32x4_convert_i32x4(iv1),
                  wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p + 1])))));
    }
    if (p < nt) {
      v128_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
      int8_t const *x0 = x_q + (size_t)p * (size_t)K;
      for (int32_t j = 0; j < k16; j += 16) {
        v128_t x0l = wasm_i16x8_load8x8(x0 + j), x0h = wasm_i16x8_load8x8(x0 + j + 8);
        v128_t wb0 = wasm_v128_load(wr0 + j);
        a0 = wasm_i32x4_add(
            a0,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(wb0), x0l),
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(wb0), x0h)));
        v128_t wb1 = wasm_v128_load(wr1 + j);
        a1 = wasm_i32x4_add(
            a1,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(wb1), x0l),
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(wb1), x0h)));
        v128_t wb2 = wasm_v128_load(wr2 + j);
        a2 = wasm_i32x4_add(
            a2,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(wb2), x0l),
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(wb2), x0h)));
        v128_t wb3 = wasm_v128_load(wr3 + j);
        a3 = wasm_i32x4_add(
            a3,
            wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(wb3), x0l),
                wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(wb3), x0h)));
      }
      v128_t hs = loopty_wasm_hsum4_i32x4(a0, a1, a2, a3);
      if (k16 < K) {
        int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int32_t j = k16; j < K; ++j) {
          int32_t xv0s = (int32_t)x0[j];
          t0 += (int32_t)wr0[j] * xv0s;
          t1 += (int32_t)wr1[j] * xv0s;
          t2 += (int32_t)wr2[j] * xv0s;
          t3 += (int32_t)wr3[j] * xv0s;
        }
        hs = wasm_i32x4_add(hs, wasm_i32x4_make(t0, t1, t2, t3));
      }
      v128_t iv = wasm_i32x4_sub(hs, wasm_i32x4_splat(64 * x_sum[p]));
      wasm_v128_store(
          out + (size_t)p * (size_t)stride + (size_t)t * 4,
          wasm_f32x4_add(
              bv,
              wasm_f32x4_mul(
                  wasm_f32x4_convert_i32x4(iv),
                  wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[p])))));
    }
  }
}"""

_WASM_SIMD_PADE_TANH_F32X4 = """\
static inline v128_t loopty_wasm_pade_tanh_f32x4(v128_t x) {
  v128_t xc = LOOPTY_F32X4_MIN(
      LOOPTY_F32X4_MAX(x, wasm_f32x4_splat(-9.0f)), wasm_f32x4_splat(9.0f));
  v128_t x2 = wasm_f32x4_mul(xc, xc);
  v128_t p = wasm_f32x4_splat(-2.76076847742355e-16f);
  p = LOOPTY_F32X4_MADD(x2, p, wasm_f32x4_splat(2.00018790482477e-13f));
  p = LOOPTY_F32X4_MADD(x2, p, wasm_f32x4_splat(-8.60467152213735e-11f));
  p = LOOPTY_F32X4_MADD(x2, p, wasm_f32x4_splat(5.12229709037114e-08f));
  p = LOOPTY_F32X4_MADD(x2, p, wasm_f32x4_splat(1.48572235717979e-05f));
  p = LOOPTY_F32X4_MADD(x2, p, wasm_f32x4_splat(6.37261928875436e-04f));
  p = LOOPTY_F32X4_MADD(x2, p, wasm_f32x4_splat(4.89352455891786e-03f));
  p = wasm_f32x4_mul(xc, p);
  v128_t q = wasm_f32x4_splat(1.19825839466702e-06f);
  q = LOOPTY_F32X4_MADD(x2, q, wasm_f32x4_splat(1.18534705686654e-04f));
  q = LOOPTY_F32X4_MADD(x2, q, wasm_f32x4_splat(2.26843463243900e-03f));
  q = LOOPTY_F32X4_MADD(x2, q, wasm_f32x4_splat(4.89352518554385e-03f));
  v128_t th = wasm_f32x4_div(p, q);
  return LOOPTY_F32X4_MAX(
      wasm_f32x4_splat(-1.0f), LOOPTY_F32X4_MIN(wasm_f32x4_splat(1.0f), th));
}

static inline float loopty_wasm_pade_tanh_f32(float x) {
  return wasm_f32x4_extract_lane(
      loopty_wasm_pade_tanh_f32x4(wasm_f32x4_splat(x)), 0);
}"""

_WASM_SIMD_PADE_GELU_F32X4 = """\
static inline float loopty_wasm_pade_gelu_f32(float v) {
  float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + loopty_wasm_pade_tanh_f32(inner));
}

static inline v128_t loopty_wasm_pade_gelu_f32x4(v128_t v) {
  v128_t v2 = wasm_f32x4_mul(v, v);
  v128_t inner = wasm_f32x4_mul(
      wasm_f32x4_splat(0.7978845608f),
      LOOPTY_F32X4_MADD(wasm_f32x4_mul(wasm_f32x4_splat(0.044715f), v), v2, v));
  v128_t th = loopty_wasm_pade_tanh_f32x4(inner);
  return wasm_f32x4_mul(
      wasm_f32x4_mul(wasm_f32x4_splat(0.5f), v),
      wasm_f32x4_add(wasm_f32x4_splat(1.0f), th));
}"""

_WASM_SIMD_PADE_TANH_VEC = """\
static inline void loopty_wasm_pade_tanh_vec(
    int32_t n, float const *__restrict__ x, float *__restrict__ out) {
  int32_t i = 0;
  for (; i + 3 < n; i += 4) {
    wasm_v128_store(out + i, loopty_wasm_pade_tanh_f32x4(wasm_v128_load(x + i)));
  }
  for (; i < n; ++i) {
    out[i] = loopty_wasm_pade_tanh_f32(x[i]);
  }
}"""

_WASM_SIMD_PADE_GELU_VEC = """\
static inline void loopty_wasm_pade_gelu_vec(
    int32_t n, float const *__restrict__ x, float *__restrict__ out) {
  int32_t i = 0;
  for (; i + 3 < n; i += 4) {
    wasm_v128_store(out + i, loopty_wasm_pade_gelu_f32x4(wasm_v128_load(x + i)));
  }
  for (; i < n; ++i) {
    out[i] = loopty_wasm_pade_gelu_f32(x[i]);
  }
}"""

_WASM_SIMD_QUANT_ROW_I8_FROM_AMAX = """\
static inline void loopty_wasm_quant_row_i8_from_amax(
    int32_t K,
    float const *__restrict__ x,
    float amax,
    int8_t *__restrict__ xq,
    float *__restrict__ x_scale_out,
    int32_t *__restrict__ x_sum_out) {
  float sc = amax / 127.0f;
  if (sc < 1e-30f) sc = 1e-30f;
  float inv = 1.0f / sc;
  v128_t vinv = wasm_f32x4_splat(inv);
  v128_t vlo = wasm_f32x4_splat(-127.0f), vhi = wasm_f32x4_splat(127.0f);
  v128_t vsum = wasm_i32x4_splat(0);
  int32_t i = 0;
  for (; i + 15 < K; i += 16) {
    v128_t q0 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(
        LOOPTY_F32X4_MIN(LOOPTY_F32X4_MAX(
            wasm_f32x4_mul(wasm_v128_load(x + i), vinv), vlo), vhi)));
    v128_t q1 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(
        LOOPTY_F32X4_MIN(LOOPTY_F32X4_MAX(
            wasm_f32x4_mul(wasm_v128_load(x + i + 4), vinv), vlo), vhi)));
    v128_t q2 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(
        LOOPTY_F32X4_MIN(LOOPTY_F32X4_MAX(
            wasm_f32x4_mul(wasm_v128_load(x + i + 8), vinv), vlo), vhi)));
    v128_t q3 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(
        LOOPTY_F32X4_MIN(LOOPTY_F32X4_MAX(
            wasm_f32x4_mul(wasm_v128_load(x + i + 12), vinv), vlo), vhi)));
    vsum = wasm_i32x4_add(
        vsum, wasm_i32x4_add(wasm_i32x4_add(q0, q1), wasm_i32x4_add(q2, q3)));
    v128_t p01 = wasm_i16x8_narrow_i32x4(q0, q1);
    v128_t p23 = wasm_i16x8_narrow_i32x4(q2, q3);
    wasm_v128_store(xq + i, wasm_i8x16_narrow_i16x8(p01, p23));
  }
  int32_t sum = wasm_i32x4_extract_lane(vsum, 0) + wasm_i32x4_extract_lane(vsum, 1)
              + wasm_i32x4_extract_lane(vsum, 2) + wasm_i32x4_extract_lane(vsum, 3);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
  for (; i < K; ++i) {
    float v = x[i] * inv;
    if (v < -127.0f) v = -127.0f;
    if (v > 127.0f) v = 127.0f;
    int32_t qi = (int32_t)rintf(v);
    xq[i] = (int8_t)qi;
    sum += qi;
  }
  *x_scale_out = sc;
  *x_sum_out = sum;
}"""

_WASM_SIMD_QUANT_ROW_I8 = """\
static inline void loopty_wasm_quant_row_i8(
    int32_t K,
    float const *__restrict__ x,
    int8_t *__restrict__ xq,
    float *__restrict__ x_scale_out,
    int32_t *__restrict__ x_sum_out) {
  v128_t vmax = wasm_f32x4_splat(0.0f);
  int32_t i = 0;
  for (; i + 3 < K; i += 4) {
    vmax = LOOPTY_F32X4_MAX(vmax, wasm_f32x4_abs(wasm_v128_load(x + i)));
  }
  float amax = wasm_f32x4_extract_lane(vmax, 0);
  float m1 = wasm_f32x4_extract_lane(vmax, 1);
  float m2 = wasm_f32x4_extract_lane(vmax, 2);
  float m3 = wasm_f32x4_extract_lane(vmax, 3);
  if (m1 > amax) amax = m1;
  if (m2 > amax) amax = m2;
  if (m3 > amax) amax = m3;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
  for (; i < K; ++i) {
    float a = fabsf(x[i]);
    if (a > amax) amax = a;
  }
  loopty_wasm_quant_row_i8_from_amax(K, x, amax, xq, x_scale_out, x_sum_out);
}"""

_WASM_SIMD_LAYERNORM_QUANT_ROW = """\
static inline void loopty_wasm_layernorm_quant_row(
    int32_t dim,
    float const *__restrict__ x,
    float const *__restrict__ residual,
    float const *__restrict__ w,
    float const *__restrict__ b,
    float inv_d,
    float eps,
    float *__restrict__ y_out,
    int8_t *__restrict__ xq,
    float *__restrict__ x_scale_out,
    int32_t *__restrict__ x_sum_out) {
  v128_t vsum = wasm_f32x4_splat(0.0f);
  float tail_sum = 0.0f;
  int32_t i = 0;
  if (residual) {
    for (; i + 3 < dim; i += 4) {
      v128_t s = wasm_f32x4_add(wasm_v128_load(x + i), wasm_v128_load(residual + i));
      wasm_v128_store(y_out + i, s);
      vsum = wasm_f32x4_add(vsum, s);
    }
    for (; i < dim; ++i) {
      float s = x[i] + residual[i];
      y_out[i] = s;
      tail_sum += s;
    }
  } else {
    for (; i + 3 < dim; i += 4) {
      v128_t s = wasm_v128_load(x + i);
      wasm_v128_store(y_out + i, s);
      vsum = wasm_f32x4_add(vsum, s);
    }
    for (; i < dim; ++i) {
      float s = x[i];
      y_out[i] = s;
      tail_sum += s;
    }
  }
  float mu = (wasm_f32x4_extract_lane(vsum, 0) + wasm_f32x4_extract_lane(vsum, 1)
            + wasm_f32x4_extract_lane(vsum, 2) + wasm_f32x4_extract_lane(vsum, 3)
            + tail_sum) * inv_d;
  v128_t vmu = wasm_f32x4_splat(mu);
  v128_t vvar = wasm_f32x4_splat(0.0f);
  float tail_var = 0.0f;
  i = 0;
  for (; i + 3 < dim; i += 4) {
    v128_t d = wasm_f32x4_sub(wasm_v128_load(y_out + i), vmu);
    vvar = LOOPTY_F32X4_MADD(d, d, vvar);
  }
  for (; i < dim; ++i) {
    float d = y_out[i] - mu;
    tail_var += d * d;
  }
  float var = (wasm_f32x4_extract_lane(vvar, 0) + wasm_f32x4_extract_lane(vvar, 1)
             + wasm_f32x4_extract_lane(vvar, 2) + wasm_f32x4_extract_lane(vvar, 3)
             + tail_var) * inv_d;
  float inv_std = 1.0f / sqrtf(var + eps);
  v128_t vistd = wasm_f32x4_splat(inv_std);
  v128_t vmax = wasm_f32x4_splat(0.0f);
  i = 0;
  for (; i + 3 < dim; i += 4) {
    v128_t n = wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(y_out + i), vmu), vistd);
    v128_t y = LOOPTY_F32X4_MADD(n, wasm_v128_load(w + i), wasm_v128_load(b + i));
    wasm_v128_store(y_out + i, y);
    vmax = LOOPTY_F32X4_MAX(vmax, wasm_f32x4_abs(y));
  }
  float amax = wasm_f32x4_extract_lane(vmax, 0);
  float m1 = wasm_f32x4_extract_lane(vmax, 1);
  float m2 = wasm_f32x4_extract_lane(vmax, 2);
  float m3 = wasm_f32x4_extract_lane(vmax, 3);
  if (m1 > amax) amax = m1;
  if (m2 > amax) amax = m2;
  if (m3 > amax) amax = m3;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
  for (; i < dim; ++i) {
    float y = (y_out[i] - mu) * inv_std * w[i] + b[i];
    y_out[i] = y;
    float a = fabsf(y);
    if (a > amax) amax = a;
  }
  loopty_wasm_quant_row_i8_from_amax(dim, y_out, amax, xq, x_scale_out, x_sum_out);
}"""

_WASM_SIMD_GELU_QUANT_ROW_FAST = """\
static inline void loopty_wasm_gelu_quant_row_fast(
    int32_t hidden,
    float const *__restrict__ x,
    float *__restrict__ tmp_f,
    int8_t *__restrict__ xq,
    float *__restrict__ x_scale_out,
    int32_t *__restrict__ x_sum_out) {
  v128_t vmax = wasm_f32x4_splat(0.0f);
  int32_t i = 0;
  for (; i + 3 < hidden; i += 4) {
    v128_t g = loopty_wasm_pade_gelu_f32x4(wasm_v128_load(x + i));
    wasm_v128_store(tmp_f + i, g);
    vmax = LOOPTY_F32X4_MAX(vmax, wasm_f32x4_abs(g));
  }
  float amax = wasm_f32x4_extract_lane(vmax, 0);
  float m1 = wasm_f32x4_extract_lane(vmax, 1);
  float m2 = wasm_f32x4_extract_lane(vmax, 2);
  float m3 = wasm_f32x4_extract_lane(vmax, 3);
  if (m1 > amax) amax = m1;
  if (m2 > amax) amax = m2;
  if (m3 > amax) amax = m3;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
  for (; i < hidden; ++i) {
    float g = loopty_wasm_pade_gelu_f32(x[i]);
    tmp_f[i] = g;
    float a = fabsf(g);
    if (a > amax) amax = a;
  }
  loopty_wasm_quant_row_i8_from_amax(
      hidden, tmp_f, amax, xq, x_scale_out, x_sum_out);
}"""

_WASM_SIMD_GELU_QUANT_ROW_EXACT = """\
static inline void loopty_wasm_gelu_quant_row_exact(
    int32_t hidden,
    float const *__restrict__ x,
    float *__restrict__ tmp_f,
    int8_t *__restrict__ xq,
    float *__restrict__ x_scale_out,
    int32_t *__restrict__ x_sum_out) {
  float amax = 0.0f;
  for (int32_t i = 0; i < hidden; ++i) {
    float v = x[i];
    float g = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    tmp_f[i] = g;
    float a = fabsf(g);
    if (a > amax) amax = a;
  }
  loopty_wasm_quant_row_i8_from_amax(
      hidden, tmp_f, amax, xq, x_scale_out, x_sum_out);
}"""

_WASM_SIMD_EMBEDDING_I8_LAYERNORM_QUANT_ROW = """\
static inline void loopty_wasm_embedding_i8_layernorm_quant_row(
    int32_t dim,
    int8_t const *__restrict__ wr,
    float we_sc,
    float const *__restrict__ pr,
    float const *__restrict__ tok_type,
    float const *__restrict__ ln_w,
    float const *__restrict__ ln_b,
    float inv_d,
    float eps,
    float *__restrict__ emb_tmp,
    float *__restrict__ y_out,
    int8_t *__restrict__ xq,
    float *__restrict__ x_scale_out,
    int32_t *__restrict__ x_sum_out) {
  v128_t vsc = wasm_f32x4_splat(we_sc);
  int32_t i = 0;
  for (; i + 7 < dim; i += 8) {
    v128_t w16 = wasm_i16x8_load8x8(wr + i);
    v128_t w0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w16));
    v128_t w1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w16));
    v128_t a0 = wasm_f32x4_add(
        wasm_v128_load(pr + i), wasm_v128_load(tok_type + i));
    v128_t a1 = wasm_f32x4_add(
        wasm_v128_load(pr + i + 4), wasm_v128_load(tok_type + i + 4));
    wasm_v128_store(emb_tmp + i, LOOPTY_F32X4_MADD(w0, vsc, a0));
    wasm_v128_store(emb_tmp + i + 4, LOOPTY_F32X4_MADD(w1, vsc, a1));
  }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
  for (; i < dim; ++i) {
    emb_tmp[i] = (float)wr[i] * we_sc + pr[i] + tok_type[i];
  }
  loopty_wasm_layernorm_quant_row(
      dim, emb_tmp, (float const *)0, ln_w, ln_b, inv_d, eps,
      y_out, xq, x_scale_out, x_sum_out);
}"""

_DOT_I8_32_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<acc>[A-Za-z_]\w*)\s*=\s*(?:\(int(?:16|32)_t\)\s*)?0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<j>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=j)\s*<=\s*31;\s*\+\+(?P=j)\s*\)\n"
    r"[ \t]*(?P=acc)\s*=\s*(?P=acc)\s*\+\s*"
    r"\(\s*0\s*\+\s*(?P<a>[A-Za-z_]\w*)\[(?P<abase>[^\]]+?)\s*\+\s*(?P=j)\]\s*\)"
    r"\s*\*\s*"
    r"\(\s*0\s*\+\s*(?P<b>[A-Za-z_]\w*)\[(?P<bbase>[^\]]+?)\s*\+\s*(?P=j)\]\s*\);"
)

def _compile_nibble_dot_regex(half: int, bias: int) -> re.Pattern[str]:
    """Build the split-half 4-bit nibble dot loop matcher for ``(half, bias)``."""
    return re.compile(
        r"(?m)^(?P<indent>[ \t]*)(?P<acc>[A-Za-z_]\w*)\s*=\s*"
        r"(?:\(int(?:16|32)_t\)\s*\(?0\)?|0);\n"
        r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<j>[A-Za-z_]\w*)\s*=\s*0;\s*"
        rf"(?P=j)\s*<=\s*{half - 1};\s*\+\+(?P=j)\s*\)\n"
        r"[ \t]*(?P=acc)\s*=\s*(?P=acc)\s*\+\s*(?:\(int(?:16|32)_t\)\s*)?\(\s*"
        r"(?:\(int(?:16|32)_t\)\s*\(\s*)?"
        rf"(?:\(int(?:16|32)_t\)\s*)?\(\s*{bias}\s*\+\s*\(uint8_t\)\s*\((?P<w>[A-Za-z_]\w*)"
        r"\[(?P<wbase>[^\]]+?)\s*\+\s*(?P=j)\]\s*&\s*15\)\s*\)"
        r"\s*\*\s*(?:\(int(?:16|32)_t\)\s*)?\(\s*0\s*\+\s*(?P<x>[A-Za-z_]\w*)"
        r"\[(?P<xbase>[^\]]+?)\s*\+\s*(?P=j)\]\s*\)\s*\)?"
        r"\s*\+\s*"
        r"(?:\(int(?:16|32)_t\)\s*\(\s*)?"
        rf"(?:\(int(?:16|32)_t\)\s*)?\(\s*{bias}\s*\+\s*loopty_rshift_uint8\("
        r"(?P=w)\[(?P=wbase)\s*\+\s*(?P=j)\],\s*4\)\s*\)"
        r"\s*\*\s*(?:\(int(?:16|32)_t\)\s*)?\(\s*0\s*\+\s*(?P=x)"
        r"\[(?P<xbase2>[^\]]+?)\s*\+\s*(?P=j)\]\s*\)\s*\)?\s*\);"
    )


_DOT_Q4_I8_32_RE = _compile_nibble_dot_regex(16, -8)
_DOT_U4_I8_32_RE = _compile_nibble_dot_regex(16, 0)
_DOT_U4_I8_64_RE = _compile_nibble_dot_regex(32, 0)

_DOT_CALL_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<acc>[A-Za-z_]\w*)\s*=\s*"
    r"loopty_wasm_dot_(?P<kind>u4_i8_32|u4_i8_64|i8_32)\(&\((?P<w>[A-Za-z_]\w*)\[(?P<widx>[^\]]+)\]\),\s*"
    r"&\((?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\)\);$"
)

_ACC_U4_LINE_RE = re.compile(
    r"^[ \t]*(?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\s*=\s*"
    r"(?:\(float\)\s*\(\s*)?(?P=out)\[(?P=oidx)\]\s*\+\s*"
    r"(?:\(double\)\s*)?\(\s*(?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\s*\*\s*"
    r"(?P<xs>[^)]+)\)\s*\*\s*\(\s*(?P<acc>[A-Za-z_]\w*)\s*"
    r"(?:\+\s*-1\s*\*\s*\(\s*8\s*\*\s*(?P<xsum1>[^)]+)\s*\)|-\s*8\s*\*\s*(?P<xsum2>[^)]+))\s*\)\s*\)?;$"
)

_ACC_I8_LINE_RE = re.compile(
    r"^[ \t]*(?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\s*=\s*"
    r"(?:\(float\)\s*\(\s*)?(?P=out)\[(?P=oidx)\]\s*\+\s*"
    r"(?:\(double\)\s*)?\(\s*(?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\s*\*\s*"
    r"(?P<xs>[^)]+)\)\s*\*\s*(?P<acc>[A-Za-z_]\w*)\s*\)?;$"
)


def _split_additive_index(expr: str) -> tuple[tuple[str, ...], int] | None:
    """Decompose an additive C index expression into ``(symbolic_terms, const)``."""
    terms: list[str] = []
    const = 0
    for raw in expr.split("+"):
        part = raw.strip()
        if not part:
            return None
        if re.fullmatch(r"-?\d+", part):
            const += int(part)
            continue
        mul_m = re.fullmatch(r"(\d+)\s*\*\s*(\d+)", part)
        if mul_m:
            const += int(mul_m.group(1)) * int(mul_m.group(2))
            continue
        terms.append(re.sub(r"\s+", " ", part))
    terms.sort()
    return tuple(terms), const


def _index_offset(expr_a: str, expr_b: str) -> int | None:
    """Return ``expr_b - expr_a`` if they differ only by an integer constant."""
    da = _split_additive_index(expr_a)
    db = _split_additive_index(expr_b)
    if da is None or db is None or da[0] != db[0]:
        return None
    return db[1] - da[1]


def _parse_dot_acc_pair(line1: str, line2: str) -> dict[str, str] | None:
    m1 = _DOT_CALL_LINE_RE.match(line1)
    if m1 is None:
        return None
    kind = m1.group("kind")
    acc = m1.group("acc")
    if kind in ("u4_i8_32", "u4_i8_64"):
        m2 = _ACC_U4_LINE_RE.match(line2)
        if m2 is None or m2.group("acc") != acc:
            return None
        xsum = (m2.group("xsum1") or m2.group("xsum2") or "").strip()
    else:
        m2 = _ACC_I8_LINE_RE.match(line2)
        if m2 is None or m2.group("acc") != acc:
            return None
        xsum = ""
    return {
        "indent": m1.group("indent"),
        "kind": kind,
        "w": m1.group("w"),
        "widx": m1.group("widx").strip(),
        "x": m1.group("x"),
        "xidx": m1.group("xidx").strip(),
        "out": m2.group("out"),
        "oidx": m2.group("oidx").strip(),
        "s": m2.group("s"),
        "sidx": m2.group("sidx").strip(),
        "xs": m2.group("xs").strip(),
        "xsum": xsum,
    }


def _fuse_simd128_dot4_groups(c_body: str) -> str:
    """Fuse 4 consecutive row-packed 32/64-el block dot updates into one SIMD call."""
    lines = c_body.splitlines()
    out_lines: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        if i + 7 < n:
            g = [
                _parse_dot_acc_pair(lines[i + 2 * k], lines[i + 2 * k + 1])
                for k in range(4)
            ]
            if all(p is not None for p in g):
                p0 = g[0]
                assert p0 is not None
                w_step = 16 if p0["kind"] == "u4_i8_32" else 32
                same_ctx = all(
                    p is not None
                    and p["indent"] == p0["indent"]
                    and p["kind"] == p0["kind"]
                    and p["w"] == p0["w"]
                    and p["x"] == p0["x"]
                    and p["xidx"] == p0["xidx"]
                    and p["out"] == p0["out"]
                    and p["s"] == p0["s"]
                    and p["xs"] == p0["xs"]
                    and p["xsum"] == p0["xsum"]
                    for p in g[1:]
                )
                if same_ctx and all(
                    g[k] is not None
                    and _index_offset(p0["widx"], g[k]["widx"]) == k * w_step
                    and _index_offset(p0["sidx"], g[k]["sidx"]) == k
                    and _index_offset(p0["oidx"], g[k]["oidx"]) == k
                    for k in (1, 2, 3)
                ):
                    if p0["kind"] in ("u4_i8_32", "u4_i8_64"):
                        out_lines.append(
                            f"{p0['indent']}loopty_wasm_dot4_{p0['kind']}_acc("
                            f"&({p0['w']}[{p0['widx']}]), "
                            f"&({p0['s']}[{p0['sidx']}]), "
                            f"&({p0['x']}[{p0['xidx']}]), "
                            f"{p0['xs']}, {p0['xsum']}, "
                            f"&({p0['out']}[{p0['oidx']}]));"
                        )
                    else:
                        out_lines.append(
                            f"{p0['indent']}loopty_wasm_dot4_i8_32_acc("
                            f"&({p0['w']}[{p0['widx']}]), "
                            f"&({p0['s']}[{p0['sidx']}]), "
                            f"&({p0['x']}[{p0['xidx']}]), "
                            f"{p0['xs']}, "
                            f"&({p0['out']}[{p0['oidx']}]));"
                        )
                    i += 8
                    continue
        out_lines.append(lines[i])
        i += 1
    return "\n".join(out_lines)


_DOT4_BATCH_U4_LOOP_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<p>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=p)\s*<=\s*-1\s*\+\s*(?P<nt>[A-Za-z_]\w*);\s*\+\+(?P=p)\s*\)\n"
    r"(?:[ \t]*\{\n)?"
    r"[ \t]*loopty_wasm_dot4_u4_i8_32_acc\("
    r"&\((?P<w>[A-Za-z_]\w*)\[(?P<widx>[^\]]+)\]\),\s*"
    r"&\((?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\),\s*"
    r"&\((?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\),\s*"
    r"(?P<xs>[A-Za-z_]\w*)\[(?P<xsidx>[^\]]+)\],\s*"
    r"(?P<xsum>[A-Za-z_]\w*)\[(?P<xsumidx>[^\]]+)\],\s*"
    r"&\((?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\)\);\n?"
    r"(?:[ \t]*\})?"
)

_DOT4_BATCH_I8_LOOP_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<p>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=p)\s*<=\s*-1\s*\+\s*(?P<nt>[A-Za-z_]\w*);\s*\+\+(?P=p)\s*\)\n"
    r"(?:[ \t]*\{\n)?"
    r"[ \t]*loopty_wasm_dot4_i8_32_acc\("
    r"&\((?P<w>[A-Za-z_]\w*)\[(?P<widx>[^\]]+)\]\),\s*"
    r"&\((?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\),\s*"
    r"&\((?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\),\s*"
    r"(?P<xs>[A-Za-z_]\w*)\[(?P<xsidx>[^\]]+)\],\s*"
    r"&\((?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\)\);\n?"
    r"(?:[ \t]*\})?"
)


def _strip_linear_var(expr: str, var: str, coeff: int) -> str | None:
    """Return ``base`` if ``expr == base + coeff * var`` with ``var`` free."""
    terms = [part.strip() for part in expr.split("+")]
    if any(not t for t in terms):
        return None
    target_pats = (
        (rf"^{re.escape(var)}$", rf"^1\s*\*\s*{re.escape(var)}$")
        if coeff == 1
        else (
            rf"^{coeff}\s*\*\s*{re.escape(var)}$",
            rf"^{re.escape(var)}\s*\*\s*{coeff}$",
        )
    )
    matched = False
    rest: list[str] = []
    var_re = re.compile(rf"\b{re.escape(var)}\b")
    for t in terms:
        if not matched and any(re.fullmatch(pat, t) for pat in target_pats):
            matched = True
            continue
        if var_re.search(t):
            return None
        rest.append(t)
    if not matched:
        return None
    return " + ".join(rest) if rest else "0"


def _fuse_simd128_dot4_batch_loops(c_body: str) -> str:
    """Hoist loop-invariant 4-row weight loads across contiguous token/batch loops."""

    def _repl_u4(m: re.Match[str]) -> str:
        p = m.group("p")
        var_re = re.compile(rf"\b{re.escape(p)}\b")
        if var_re.search(m.group("widx")) or var_re.search(m.group("sidx")):
            return m.group(0)
        xbase = _strip_linear_var(m.group("xidx"), p, 32)
        xsbase = _strip_linear_var(m.group("xsidx"), p, 1)
        xsumbase = _strip_linear_var(m.group("xsumidx"), p, 1)
        obase = _strip_linear_var(m.group("oidx"), p, 4)
        if None in (xbase, xsbase, xsumbase, obase):
            return m.group(0)
        return (
            f"{m.group('indent')}loopty_wasm_dot4_u4_i8_32_batch("
            f"&({m.group('w')}[{m.group('widx').strip()}]), "
            f"&({m.group('s')}[{m.group('sidx').strip()}]), "
            f"&({m.group('x')}[{xbase}]), "
            f"&({m.group('xs')}[{xsbase}]), "
            f"&({m.group('xsum')}[{xsumbase}]), "
            f"&({m.group('out')}[{obase}]), "
            f"(int32_t)({m.group('nt')}));"
        )

    def _repl_i8(m: re.Match[str]) -> str:
        p = m.group("p")
        var_re = re.compile(rf"\b{re.escape(p)}\b")
        if var_re.search(m.group("widx")) or var_re.search(m.group("sidx")):
            return m.group(0)
        xbase = _strip_linear_var(m.group("xidx"), p, 32)
        xsbase = _strip_linear_var(m.group("xsidx"), p, 1)
        obase = _strip_linear_var(m.group("oidx"), p, 4)
        if None in (xbase, xsbase, obase):
            return m.group(0)
        return (
            f"{m.group('indent')}loopty_wasm_dot4_i8_32_batch("
            f"&({m.group('w')}[{m.group('widx').strip()}]), "
            f"&({m.group('s')}[{m.group('sidx').strip()}]), "
            f"&({m.group('x')}[{xbase}]), "
            f"&({m.group('xs')}[{xsbase}]), "
            f"&({m.group('out')}[{obase}]), "
            f"(int32_t)({m.group('nt')}));"
        )

    c_body = _DOT4_BATCH_U4_LOOP_RE.sub(_repl_u4, c_body)
    return _DOT4_BATCH_I8_LOOP_RE.sub(_repl_i8, c_body)


_DOT4_KBATCH_U4_LOOP_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<b>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=b)\s*<=\s*-1\s*\+\s*(?P<nb>[A-Za-z_]\w*);\s*\+\+(?P=b)\s*\)\n"
    r"(?:[ \t]*if\s*\(\s*-1\s*\+\s*(?P<nt_if>[A-Za-z_]\w*)\s*>=\s*0\s*\)\n)?"
    r"[ \t]*loopty_wasm_dot4_u4_i8_32_batch\("
    r"&\((?P<w>[A-Za-z_]\w*)\[(?P<widx>[^\]]+)\]\),\s*"
    r"&\((?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\),\s*"
    r"&\((?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\),\s*"
    r"&\((?P<xs>[A-Za-z_]\w*)\[(?P<xsidx>[^\]]+)\]\),\s*"
    r"&\((?P<xsum>[A-Za-z_]\w*)\[(?P<xsumidx>[^\]]+)\]\),\s*"
    r"&\((?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\),\s*"
    r"\(int32_t\)\((?P<nt>[A-Za-z_]\w*)\)\);"
)

_DOT4_KBATCH_I8_LOOP_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<b>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=b)\s*<=\s*-1\s*\+\s*(?P<nb>[A-Za-z_]\w*);\s*\+\+(?P=b)\s*\)\n"
    r"(?:[ \t]*if\s*\(\s*-1\s*\+\s*(?P<nt_if>[A-Za-z_]\w*)\s*>=\s*0\s*\)\n)?"
    r"[ \t]*loopty_wasm_dot4_i8_32_batch\("
    r"&\((?P<w>[A-Za-z_]\w*)\[(?P<widx>[^\]]+)\]\),\s*"
    r"&\((?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\),\s*"
    r"&\((?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\),\s*"
    r"&\((?P<xs>[A-Za-z_]\w*)\[(?P<xsidx>[^\]]+)\]\),\s*"
    r"&\((?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\),\s*"
    r"\(int32_t\)\((?P<nt>[A-Za-z_]\w*)\)\);"
)


def _strip_symbolic_mul(expr: str, var: str, coeff_expr: str) -> str | None:
    """Return ``base`` if ``expr == base + coeff_expr * var``."""
    terms = [part.strip() for part in expr.split("+")]
    if any(not t for t in terms):
        return None
    norm_coeff = re.sub(r"\s+", " ", coeff_expr.strip())
    var_re = re.compile(rf"\b{re.escape(var)}\b")
    matched = False
    rest: list[str] = []
    for t in terms:
        nt = re.sub(r"\s+", " ", t)
        if not matched and nt in (f"{norm_coeff} * {var}", f"{var} * {norm_coeff}"):
            matched = True
            continue
        if var_re.search(nt):
            return None
        rest.append(t)
    if not matched:
        return None
    return " + ".join(rest) if rest else "0"


def _fuse_simd128_dot4_kbatch_loops(c_body: str) -> str:
    """Promote 2D ``(b, p)`` batch-dot loops into register-accumulated K-loops."""

    def _repl_u4(m: re.Match[str]) -> str:
        b = m.group("b")
        nt = m.group("nt")
        if m.group("nt_if") and m.group("nt_if") != nt:
            return m.group(0)
        if re.search(rf"\b{re.escape(b)}\b", m.group("oidx")):
            return m.group(0)
        wbase = _strip_linear_var(m.group("widx"), b, 64)
        sbase = _strip_linear_var(m.group("sidx"), b, 4)
        xbase = _strip_symbolic_mul(m.group("xidx"), b, f"32 * {nt}")
        xsbase = _strip_symbolic_mul(m.group("xsidx"), b, nt)
        xsumbase = _strip_symbolic_mul(m.group("xsumidx"), b, nt)
        if None in (wbase, sbase, xbase, xsbase, xsumbase):
            return m.group(0)
        return (
            f"{m.group('indent')}loopty_wasm_dot4_u4_i8_32_kbatch("
            f"&({m.group('w')}[{wbase}]), "
            f"&({m.group('s')}[{sbase}]), "
            f"&({m.group('x')}[{xbase}]), "
            f"&({m.group('xs')}[{xsbase}]), "
            f"&({m.group('xsum')}[{xsumbase}]), "
            f"&({m.group('out')}[{m.group('oidx').strip()}]), "
            f"(int32_t)({m.group('nb')}), (int32_t)({nt}));"
        )

    def _repl_i8(m: re.Match[str]) -> str:
        b = m.group("b")
        nt = m.group("nt")
        if m.group("nt_if") and m.group("nt_if") != nt:
            return m.group(0)
        if re.search(rf"\b{re.escape(b)}\b", m.group("oidx")):
            return m.group(0)
        wbase = _strip_linear_var(m.group("widx"), b, 128)
        sbase = _strip_linear_var(m.group("sidx"), b, 4)
        xbase = _strip_symbolic_mul(m.group("xidx"), b, f"32 * {nt}")
        xsbase = _strip_symbolic_mul(m.group("xsidx"), b, nt)
        if None in (wbase, sbase, xbase, xsbase):
            return m.group(0)
        return (
            f"{m.group('indent')}loopty_wasm_dot4_i8_32_kbatch("
            f"&({m.group('w')}[{wbase}]), "
            f"&({m.group('s')}[{sbase}]), "
            f"&({m.group('x')}[{xbase}]), "
            f"&({m.group('xs')}[{xsbase}]), "
            f"&({m.group('out')}[{m.group('oidx').strip()}]), "
            f"(int32_t)({m.group('nb')}), (int32_t)({nt}));"
        )

    c_body = _DOT4_KBATCH_U4_LOOP_RE.sub(_repl_u4, c_body)
    return _DOT4_KBATCH_I8_LOOP_RE.sub(_repl_i8, c_body)


# ---------------------------------------------------------------------------
# W7A8 4x2 GEMM/GEMV & Fused Row-Quantizing Epilogue / Pade-GELU Lowerings
# ---------------------------------------------------------------------------


def _norm_mul_terms(expr: str) -> set[tuple[str, ...]] | None:
    """Normalize an additive C index expression into a set of sorted factor tuples."""
    parts = [p.strip() for p in expr.split("+")]
    if not parts or any(not p for p in parts):
        return None
    out: set[tuple[str, ...]] = set()
    for part in parts:
        factors = [f.strip() for f in part.split("*")]
        if not factors or any(not f for f in factors):
            return None
        const = 1
        syms: list[str] = []
        for f in factors:
            if re.fullmatch(r"\d+", f):
                const *= int(f)
            else:
                syms.append(f)
        syms.sort()
        if const != 1 or not syms:
            syms.insert(0, str(const))
        out.add(tuple(syms))
    return out


def _idx_eq(expr: str, expected: str) -> bool:
    a = _norm_mul_terms(expr)
    b = _norm_mul_terms(expected)
    return a is not None and b is not None and a == b


_W7A8_R4K16_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<o1>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=o1)\s*<=\s*-1\s*\+\s*(?P<n1>[A-Za-z_]\w*);\s*\+\+(?P=o1)\s*\)\n"
    r"(?:[ \t]*if\s*\(\s*-1\s*\+\s*(?P<n2_if>[A-Za-z_]\w*)\s*>=\s*0\s*\)\n)?"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<o2>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=o2)\s*<=\s*-1\s*\+\s*(?P<n2>[A-Za-z_]\w*);\s*\+\+(?P=o2)\s*\)\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<r>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=r)\s*<=\s*3;\s*\+\+(?P=r)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<acc>[A-Za-z_]\w*)\s*=\s*0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<k1>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=k1)\s*<=\s*(?P<k1_hi>15|-1\s*\+\s*[A-Za-z_]\w*);\s*\+\+(?P=k1)\s*\)\n"
    r"(?:[ \t]*if\s*\(\s*-1\s*\+\s*[A-Za-z_]\w*\s*>=\s*0\s*\)\n)?"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<k2>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=k2)\s*<=\s*(?P<k2_hi>15|-1\s*\+\s*[A-Za-z_]\w*);\s*\+\+(?P=k2)\s*\)\n"
    r"[ \t]*(?P=acc)\s*=\s*(?P=acc)\s*\+\s*"
    r"\(\s*0\s*\+\s*(?P<a1>[A-Za-z_]\w*)\[(?P<a1idx>[^\]]+)\]\s*\)\s*\*\s*"
    r"\(\s*0\s*\+\s*(?P<a2>[A-Za-z_]\w*)\[(?P<a2idx>[^\]]+)\]\s*\);\n"
    r"[ \t]*(?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\s*=\s*"
    r"(?:\(float\)\s*\(\s*)?"
    r"(?:(?P<bias>[A-Za-z_]\w*)\[(?P<bidx>[^\]]+)\]\s*\+\s*)?"
    r"(?:\(double\)\s*)?\(\s*(?P<s1>[A-Za-z_]\w*)\[(?P<s1idx>[^\]]+)\]\s*\*\s*"
    r"(?P<s2>[A-Za-z_]\w*)\[(?P<s2idx>[^\]]+)\]\s*\)\s*\*\s*"
    r"\(\s*(?P=acc)\s*(?:\+\s*-1\s*\*\s*\(\s*64\s*\*\s*"
    r"(?P<xsum1>[A-Za-z_]\w*)\[(?P<xsum1i>[^\]]+)\]\s*\)"
    r"|-\s*64\s*\*\s*(?P<xsum2>[A-Za-z_]\w*)\[(?P<xsum2i>[^\]]+)\])\s*\)\s*\)?;\n"
    r"[ \t]*\}"
)

_W7A8_R4K_GEMM_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<o1>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=o1)\s*<=\s*-1\s*\+\s*(?P<n1>[A-Za-z_]\w*);\s*\+\+(?P=o1)\s*\)\n"
    r"(?:[ \t]*if\s*\(\s*-1\s*\+\s*(?P<n2_if>[A-Za-z_]\w*)\s*>=\s*0\s*\)\n)?"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<o2>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=o2)\s*<=\s*-1\s*\+\s*(?P<n2>[A-Za-z_]\w*);\s*\+\+(?P=o2)\s*\)\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<r>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=r)\s*<=\s*3;\s*\+\+(?P=r)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<acc>[A-Za-z_]\w*)\s*=\s*0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<j>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=j)\s*<=\s*-1\s*\+\s*(?P<k>[A-Za-z_]\w*);\s*\+\+(?P=j)\s*\)\n"
    r"[ \t]*(?P=acc)\s*=\s*(?P=acc)\s*\+\s*"
    r"\(\s*0\s*\+\s*(?P<a1>[A-Za-z_]\w*)\[(?P<a1idx>[^\]]+)\]\s*\)\s*\*\s*"
    r"\(\s*0\s*\+\s*(?P<a2>[A-Za-z_]\w*)\[(?P<a2idx>[^\]]+)\]\s*\);\n"
    r"[ \t]*(?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\s*=\s*"
    r"(?:\(float\)\s*\(\s*)?"
    r"(?:(?P<bias>[A-Za-z_]\w*)\[(?P<bidx>[^\]]+)\]\s*\+\s*)?"
    r"(?:\(double\)\s*)?\(\s*(?P<s1>[A-Za-z_]\w*)\[(?P<s1idx>[^\]]+)\]\s*\*\s*"
    r"(?P<s2>[A-Za-z_]\w*)\[(?P<s2idx>[^\]]+)\]\s*\)\s*\*\s*"
    r"\(\s*(?P=acc)\s*(?:\+\s*-1\s*\*\s*\(\s*64\s*\*\s*"
    r"(?P<xsum1>[A-Za-z_]\w*)\[(?P<xsum1i>[^\]]+)\]\s*\)"
    r"|-\s*64\s*\*\s*(?P<xsum2>[A-Za-z_]\w*)\[(?P<xsum2i>[^\]]+)\])\s*\)\s*\)?;\n"
    r"[ \t]*\}"
)

_W7A8_R4K_GEMV_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<t>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=t)\s*<=\s*-1\s*\+\s*(?P<m4>[A-Za-z_]\w*);\s*\+\+(?P=t)\s*\)\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<r>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=r)\s*<=\s*3;\s*\+\+(?P=r)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<acc>[A-Za-z_]\w*)\s*=\s*0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<j>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=j)\s*<=\s*-1\s*\+\s*(?P<k>[A-Za-z_]\w*);\s*\+\+(?P=j)\s*\)\n"
    r"[ \t]*(?P=acc)\s*=\s*(?P=acc)\s*\+\s*"
    r"\(\s*0\s*\+\s*(?P<a1>[A-Za-z_]\w*)\[(?P<a1idx>[^\]]+)\]\s*\)\s*\*\s*"
    r"\(\s*0\s*\+\s*(?P<a2>[A-Za-z_]\w*)\[(?P<a2idx>[^\]]+)\]\s*\);\n"
    r"[ \t]*(?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\s*=\s*"
    r"(?:\(float\)\s*\(\s*)?"
    r"(?:(?P<bias>[A-Za-z_]\w*)\[(?P<bidx>[^\]]+)\]\s*\+\s*)?"
    r"(?:\(double\)\s*)?\(\s*(?P<ws>[A-Za-z_]\w*)\[(?P<wsidx>[^\]]+)\]\s*\*\s*"
    r"(?P<xs>[A-Za-z_]\w*)\s*\)\s*\*\s*"
    r"\(\s*(?P=acc)\s*(?:\+\s*-1\s*\*\s*\(\s*64\s*\*\s*(?P<xsum1>[A-Za-z_]\w*)\s*\)"
    r"|-\s*64\s*\*\s*(?P<xsum2>[A-Za-z_]\w*))\s*\)\s*\)?;\n"
    r"[ \t]*\}"
)


def _lower_simd128_w7a8_gemm(c_body: str) -> str:
    """Lower dense W7A8 shifted-7-bit GEMM/GEMV nests to 4x2 Relaxed-SIMD calls."""

    def _repl_r4k16(m: re.Match[str]) -> str:
        o1, n1, o2, n2 = m.group("o1"), m.group("n1"), m.group("o2"), m.group("n2")
        if m.group("n2_if") and m.group("n2_if") != n2:
            return m.group(0)
        r = m.group("r")
        k1, k1_hi = m.group("k1"), m.group("k1_hi").strip()
        k2, k2_hi = m.group("k2"), m.group("k2_hi").strip()
        if k1_hi == "15" and k2_hi.startswith("-1"):
            j_var, kb_var = k1, k2
            nk_m = re.match(r"^-1\s*\+\s*([A-Za-z_]\w*)$", k2_hi)
            if not nk_m:
                return m.group(0)
            nk_sym = nk_m.group(1)
        elif k2_hi == "15" and k1_hi.startswith("-1"):
            kb_var, j_var = k1, k2
            nk_m = re.match(r"^-1\s*\+\s*([A-Za-z_]\w*)$", k1_hi)
            if not nk_m:
                return m.group(0)
            nk_sym = nk_m.group(1)
        else:
            return m.group(0)

        xsum = m.group("xsum1") or m.group("xsum2")
        xsum_i = (m.group("xsum1i") or m.group("xsum2i") or "").strip()
        if xsum_i == o2:
            t_var, m4_sym, p_var, nt_sym = o1, n1, o2, n2
        elif xsum_i == o1:
            p_var, nt_sym, t_var, m4_sym = o1, n1, o2, n2
        else:
            return m.group(0)

        # Identify w_u7 vs x_q regardless of multiplication order
        w_exp = f"64 * {nk_sym} * {t_var} + 64 * {kb_var} + 16 * {r} + {j_var}"
        x_exp = f"16 * {nk_sym} * {p_var} + 16 * {kb_var} + {j_var}"
        if _idx_eq(m.group("a1idx"), w_exp) and _idx_eq(m.group("a2idx"), x_exp):
            w_arr, x_arr = m.group("a1"), m.group("a2")
        elif _idx_eq(m.group("a2idx"), w_exp) and _idx_eq(m.group("a1idx"), x_exp):
            w_arr, x_arr = m.group("a2"), m.group("a1")
        else:
            return m.group(0)

        # Identify w_scale vs x_scale
        ws_exp = f"4 * {t_var} + {r}"
        if _idx_eq(m.group("s1idx"), ws_exp) and _idx_eq(m.group("s2idx"), p_var):
            ws_arr, xs_arr = m.group("s1"), m.group("s2")
        elif _idx_eq(m.group("s2idx"), ws_exp) and _idx_eq(m.group("s1idx"), p_var):
            ws_arr, xs_arr = m.group("s2"), m.group("s1")
        else:
            return m.group(0)

        out_exp = f"4 * {m4_sym} * {p_var} + 4 * {t_var} + {r}"
        if not _idx_eq(m.group("oidx"), out_exp):
            return m.group(0)

        bias_arr = m.group("bias")
        if bias_arr is not None:
            if not _idx_eq(m.group("bidx"), ws_exp):
                return m.group(0)
            bias_arg = bias_arr
        else:
            bias_arg = "(float const *)0"

        return (
            f"{m.group('indent')}loopty_wasm_w7a8_gemm_4x2_r4k16("
            f"(int32_t)({m4_sym}), (int32_t)({nk_sym}), (int32_t)({nt_sym}), "
            f"{w_arr}, {ws_arr}, {bias_arg}, {x_arr}, {xs_arr}, {xsum}, "
            f"{m.group('out')});"
        )

    def _repl_r4k_gemm(m: re.Match[str]) -> str:
        o1, n1, o2, n2 = m.group("o1"), m.group("n1"), m.group("o2"), m.group("n2")
        if m.group("n2_if") and m.group("n2_if") != n2:
            return m.group(0)
        r, j_var, k_sym = m.group("r"), m.group("j"), m.group("k")
        xsum = m.group("xsum1") or m.group("xsum2")
        xsum_i = (m.group("xsum1i") or m.group("xsum2i") or "").strip()
        if xsum_i == o2:
            mt_var, m4_sym, p_var, nt_sym = o1, n1, o2, n2
        elif xsum_i == o1:
            p_var, nt_sym, mt_var, m4_sym = o1, n1, o2, n2
        else:
            return m.group(0)

        w_exp = f"4 * {k_sym} * {mt_var} + {k_sym} * {r} + {j_var}"
        x_exp = f"{k_sym} * {p_var} + {j_var}"
        if _idx_eq(m.group("a1idx"), w_exp) and _idx_eq(m.group("a2idx"), x_exp):
            w_arr, x_arr = m.group("a1"), m.group("a2")
        elif _idx_eq(m.group("a2idx"), w_exp) and _idx_eq(m.group("a1idx"), x_exp):
            w_arr, x_arr = m.group("a2"), m.group("a1")
        else:
            return m.group(0)

        ws_exp = f"4 * {mt_var} + {r}"
        if _idx_eq(m.group("s1idx"), ws_exp) and _idx_eq(m.group("s2idx"), p_var):
            ws_arr, xs_arr = m.group("s1"), m.group("s2")
        elif _idx_eq(m.group("s2idx"), ws_exp) and _idx_eq(m.group("s1idx"), p_var):
            ws_arr, xs_arr = m.group("s2"), m.group("s1")
        else:
            return m.group(0)

        out_exp = f"4 * {m4_sym} * {p_var} + 4 * {mt_var} + {r}"
        if not _idx_eq(m.group("oidx"), out_exp):
            return m.group(0)

        bias_arr = m.group("bias")
        if bias_arr is not None:
            if not _idx_eq(m.group("bidx"), ws_exp):
                return m.group(0)
            bias_arg = bias_arr
        else:
            bias_arg = "(float const *)0"

        return (
            f"{m.group('indent')}loopty_wasm_w7a8_gemm_4x2_r4k("
            f"(int32_t)({m4_sym}), (int32_t)({k_sym}), (int32_t)({nt_sym}), "
            f"{w_arr}, {ws_arr}, {bias_arg}, {x_arr}, {xs_arr}, {xsum}, "
            f"{m.group('out')});"
        )

    def _repl_r4k_gemv(m: re.Match[str]) -> str:
        t_var, m4_sym = m.group("t"), m.group("m4")
        r, j_var, k_sym = m.group("r"), m.group("j"), m.group("k")
        xsum = m.group("xsum1") or m.group("xsum2")
        w_exp = f"4 * {k_sym} * {t_var} + {k_sym} * {r} + {j_var}"
        if _idx_eq(m.group("a1idx"), w_exp) and _idx_eq(m.group("a2idx"), j_var):
            w_arr, x_arr = m.group("a1"), m.group("a2")
        elif _idx_eq(m.group("a2idx"), w_exp) and _idx_eq(m.group("a1idx"), j_var):
            w_arr, x_arr = m.group("a2"), m.group("a1")
        else:
            return m.group(0)

        ws_exp = f"4 * {t_var} + {r}"
        if not (_idx_eq(m.group("wsidx"), ws_exp) and _idx_eq(m.group("oidx"), ws_exp)):
            return m.group(0)

        bias_arr = m.group("bias")
        if bias_arr is not None:
            if not _idx_eq(m.group("bidx"), ws_exp):
                return m.group(0)
            bias_arg = bias_arr
        else:
            bias_arg = "(float const *)0"

        indent = m.group("indent")
        return (
            f"{indent}{{ float _l_xs = {m.group('xs')}; "
            f"int32_t _l_xsum = {xsum}; "
            f"loopty_wasm_w7a8_gemm_4x2_r4k("
            f"(int32_t)({m4_sym}), (int32_t)({k_sym}), 1, "
            f"{w_arr}, {m.group('ws')}, {bias_arg}, {x_arr}, &_l_xs, &_l_xsum, "
            f"{m.group('out')}); }}"
        )

    c_body = _W7A8_R4K16_RE.sub(_repl_r4k16, c_body)
    c_body = _W7A8_R4K_GEMM_RE.sub(_repl_r4k_gemm, c_body)
    return _W7A8_R4K_GEMV_RE.sub(_repl_r4k_gemv, c_body)


_QUANT_TAIL_PAT = (
    r"[ \t]*(?P<xscale>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*"
    r"\(\((?P=amax)\[(?P=p)\]\s*/\s*127\.0f\s*>=\s*1\.0\d*e-30f[^\n]+\n"
    r"[ \t]*(?P<invs>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*"
    r"1\.0f\s*/\s*(?P=xscale)\[(?P=p)\];\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<jq>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=jq)\s*<=\s*-1\s*\+\s*(?P=dim);\s*\+\+(?P=jq)\s*\)\n"
    r"[ \t]*(?P<xq>[A-Za-z_]\w*)\[(?P<xqidx>[^\]]+)\]\s*=\s*"
    r"\(int8_t\)\s*\(\s*0\s*\+\s*rintf\("
    r"[^\n]*?(?P<qsrc>[A-Za-z_]\w*)\[(?P<qsrcidx>[^\]]+)\]\s*\*\s*"
    r"(?P=invs)\[(?P=p)\][^\n]*?-127\.0f[^\n]*?127\.0f[^\n]*?\)\);\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<js>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=js)\s*<=\s*-1\s*\+\s*(?P=dim);\s*\+\+(?P=js)\s*\)\n"
    r"[ \t]*(?P=accsum)\s*=\s*(?P=accsum)\s*\+\s*"
    r"\(\s*0\s*\+\s*(?P=xq)\[(?P<xsidx>[^\]]+)\]\s*\);\n"
    r"[ \t]*(?P<xsum>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*(?P=accsum);\n"
    r"[ \t]*\}"
)

_QUANT_ROW_I8_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<p>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=p)\s*<=\s*-1\s*\+\s*(?P<nt>[A-Za-z_]\w*);\s*\+\+(?P=p)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<amax>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<accsum>[A-Za-z_]\w*)\s*=\s*0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<ja>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=ja)\s*<=\s*-1\s*\+\s*(?P<dim>[A-Za-z_]\w*);\s*\+\+(?P=ja)\s*\)\n"
    r"[ \t]*(?P=amax)\[(?P=p)\]\s*=\s*\(\((?P=amax)\[(?P=p)\]\s*>=\s*"
    r"fabsf\((?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\)\s*\|\|[^\n]+\n"
    + _QUANT_TAIL_PAT
)

_GELU_QUANT_ROW_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<p>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=p)\s*<=\s*-1\s*\+\s*(?P<nt>[A-Za-z_]\w*);\s*\+\+(?P=p)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<amax>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<accsum>[A-Za-z_]\w*)\s*=\s*0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<jg>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=jg)\s*<=\s*-1\s*\+\s*(?P<dim>[A-Za-z_]\w*);\s*\+\+(?P=jg)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<tmp>[A-Za-z_]\w*)\[(?P<tmpidx>[^\]]+)\]\s*=\s*0\.5f\s*\*\s*"
    r"(?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\s*\*\s*\(\s*1\.0f\s*\+\s*tanhf\(\s*"
    r"0\.797884\d*f\s*\*\s*\(\s*(?P=x)\[(?P=xidx)\]\s*\+\s*0\.04471\d*f\s*\*\s*"
    r"(?P=x)\[(?P=xidx)\]\s*\*\s*(?P=x)\[(?P=xidx)\]\s*\*\s*"
    r"(?P=x)\[(?P=xidx)\]\s*\)\s*\)\s*\);\n"
    r"[ \t]*(?P=amax)\[(?P=p)\]\s*=\s*\(\((?P=amax)\[(?P=p)\]\s*>=\s*"
    r"fabsf\((?P=tmp)\[(?P=tmpidx)\]\)\s*\|\|[^\n]+\n"
    r"[ \t]*\}\n"
    + _QUANT_TAIL_PAT
)

_LN_QUANT_COMMON_BODY = (
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<i1>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=i1)\s*<=\s*-1\s*\+\s*(?P<dim>[A-Za-z_]\w*);\s*\+\+(?P=i1)\s*\)\n"
    r"[ \t]*(?P=acc1)\s*=\s*(?P=acc1)\s*\+\s*"
    r"(?P<lnsrc>[A-Za-z_]\w*)\[(?P<lnsrc1>[^\]]+)\];\n"
    r"[ \t]*(?P<mu>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*"
    r"(?P=acc1)\s*\*\s*(?P<inv_d>[A-Za-z_]\w*);\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<i2>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=i2)\s*<=\s*-1\s*\+\s*(?P=dim);\s*\+\+(?P=i2)\s*\)\n"
    r"[ \t]*(?P=acc2)\s*=\s*(?P=acc2)\s*\+\s*"
    r"\((?P=lnsrc)\[(?P<lnsrc2>[^\]]+)\]\s*\+\s*-1\.0f\s*\*\s*(?P=mu)\[(?P=p)\]\)\s*\*\s*"
    r"\((?P=lnsrc)\[(?P=lnsrc2)\]\s*\+\s*-1\.0f\s*\*\s*(?P=mu)\[(?P=p)\]\);\n"
    r"[ \t]*(?P<invstd>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*1\.0f\s*/\s*"
    r"sqrtf\((?P=acc2)\s*\*\s*(?P=inv_d)\s*\+\s*(?P<eps>[A-Za-z_]\w*)\);\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<i3>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=i3)\s*<=\s*-1\s*\+\s*(?P=dim);\s*\+\+(?P=i3)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<yout>[A-Za-z_]\w*)\[(?P<youtidx>[^\]]+)\]\s*=\s*"
    r"\((?P=lnsrc)\[(?P<lnsrc3>[^\]]+)\]\s*\+\s*-1\.0f\s*\*\s*(?P=mu)\[(?P=p)\]\)\s*\*\s*"
    r"(?P=invstd)\[(?P=p)\]\s*\*\s*(?P<w>[A-Za-z_]\w*)\[(?P=i3)\]\s*\+\s*"
    r"(?P<b>[A-Za-z_]\w*)\[(?P=i3)\];\n"
    r"[ \t]*(?P=amax)\[(?P=p)\]\s*=\s*\(\((?P=amax)\[(?P=p)\]\s*>=\s*"
    r"fabsf\((?P=yout)\[(?P=youtidx)\]\)\s*\|\|[^\n]+\n"
    r"[ \t]*\}\n"
    + _QUANT_TAIL_PAT
)

_LAYERNORM_QUANT_ROW_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<p>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=p)\s*<=\s*-1\s*\+\s*(?P<nt>[A-Za-z_]\w*);\s*\+\+(?P=p)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<acc1>[A-Za-z_]\w*)\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<acc2>[A-Za-z_]\w*)\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<amax>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<accsum>[A-Za-z_]\w*)\s*=\s*0;\n"
    + _LN_QUANT_COMMON_BODY
)

_RES_LAYERNORM_QUANT_ROW_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<p>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=p)\s*<=\s*-1\s*\+\s*(?P<nt>[A-Za-z_]\w*);\s*\+\+(?P=p)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<acc1>[A-Za-z_]\w*)\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<acc2>[A-Za-z_]\w*)\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<amax>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<accsum>[A-Za-z_]\w*)\s*=\s*0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<i0>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=i0)\s*<=\s*-1\s*\+\s*(?P<dim0>[A-Za-z_]\w*);\s*\+\+(?P=i0)\s*\)\n"
    r"[ \t]*(?P<resbuf>[A-Za-z_]\w*)\[(?P<resbufidx>[^\]]+)\]\s*=\s*"
    r"(?P<rx>[A-Za-z_]\w*)\[(?P<rxidx>[^\]]+)\]\s*\+\s*"
    r"(?P<res>[A-Za-z_]\w*)\[(?P<residx>[^\]]+)\];\n"
    + _LN_QUANT_COMMON_BODY
)

_EMBED_LAYERNORM_QUANT_ROW_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<p>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=p)\s*<=\s*-1\s*\+\s*(?P<nt>[A-Za-z_]\w*);\s*\+\+(?P=p)\s*\)\n"
    r"[ \t]*\{\n"
    r"[ \t]*(?P<acc1>[A-Za-z_]\w*)\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<acc2>[A-Za-z_]\w*)\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<amax>[A-Za-z_]\w*)\[(?P=p)\]\s*=\s*0\.0f;\n"
    r"[ \t]*(?P<accsum>[A-Za-z_]\w*)\s*=\s*0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<i0>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=i0)\s*<=\s*-1\s*\+\s*(?P<dim0>[A-Za-z_]\w*);\s*\+\+(?P=i0)\s*\)\n"
    r"[ \t]*(?P<embtmp>[A-Za-z_]\w*)\[(?P<embidx>[^\]]+)\]\s*=\s*"
    r"\(\s*0\.0f\s*\+\s*(?P<weq>[A-Za-z_]\w*)"
    r"\[(?P<weqidx>(?:[^\[\]]+|\[[^\]]*\])+)\]\s*\)\s*\*\s*"
    r"(?P<wes>[A-Za-z_]\w*)\[(?P<tids>[A-Za-z_]\w*)\[(?P=p)\]\]\s*\+\s*"
    r"(?P<pos>[A-Za-z_]\w*)\[(?P<posidx>[^\]]+)\]\s*\+\s*"
    r"(?P<tt>[A-Za-z_]\w*)\[(?P=i0)\];\n"
    + _LN_QUANT_COMMON_BODY
)

_PADE_GELU_LOOP_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<i0>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=i0)\s*<=\s*-1\s*\+\s*(?P<n>[A-Za-z_]\w*);\s*\+\+(?P=i0)\s*\)\n"
    r"[ \t]*(?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\s*=\s*0\.5f\s*\*\s*"
    r"(?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\s*\*\s*\(\s*1\.0f\s*\+\s*tanhf\(\s*"
    r"0\.797884\d*f\s*\*\s*\(\s*(?P=x)\[(?P=xidx)\]\s*\+\s*0\.04471\d*f\s*\*\s*"
    r"(?P=x)\[(?P=xidx)\]\s*\*\s*(?P=x)\[(?P=xidx)\]\s*\*\s*"
    r"(?P=x)\[(?P=xidx)\]\s*\)\s*\)\s*\);"
)

_PADE_TANH_LOOP_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+"
    r"(?P<i0>[A-Za-z_]\w*)\s*=\s*0;\s*"
    r"(?P=i0)\s*<=\s*-1\s*\+\s*(?P<n>[A-Za-z_]\w*);\s*\+\+(?P=i0)\s*\)\n"
    r"[ \t]*(?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\s*=\s*"
    r"tanhf\((?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\);"
)


def _check_quant_tail_indices(
    m: re.Match[str], src_arr: str, dim: str, p: str
) -> bool:
    jq, js = m.group("jq"), m.group("js")
    return (
        m.group("qsrc") == src_arr
        and _idx_eq(m.group("xqidx"), f"{dim} * {p} + {jq}")
        and _idx_eq(m.group("qsrcidx"), f"{dim} * {p} + {jq}")
        and _idx_eq(m.group("xsidx"), f"{dim} * {p} + {js}")
    )


def _expr_contains_tanh(expr: Any) -> bool:
    """Return True if ``expr`` calls ``tanh`` (walking AST safely without ``str``)."""
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | bool | str | bytes):
            continue
        fn = getattr(cur, "function", None)
        if fn is not None and getattr(fn, "name", None) == "tanh":
            return True
        if hasattr(cur, "body"):
            stack.append(cur.body)
        if hasattr(cur, "children"):
            stack.extend(cur.children)
        elif hasattr(cur, "parameters"):
            stack.extend(cur.parameters)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
        elif hasattr(cur, "numerator") and hasattr(cur, "denominator"):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif hasattr(cur, "base") and hasattr(cur, "exponent"):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif hasattr(cur, "aggregate") and hasattr(cur, "index"):
            stack.append(cur.aggregate)
            idx = cur.index
            if isinstance(idx, tuple):
                stack.extend(idx)
            else:
                stack.append(idx)
        elif (
            hasattr(cur, "condition")
            and hasattr(cur, "then")
            and hasattr(cur, "else_")
        ):
            stack.append(cur.condition)
            stack.append(cur.then)
            stack.append(cur.else_)
        elif isinstance(cur, tuple | list):
            stack.extend(cur)
    return False


def _allow_standalone_pade_vec(term: Any) -> bool:
    """Return False when guards appear only on unrelated statements.

    Standalone ``tanh``/GELU vectorization is an opportunistic rewrite for dense
    unary loops. When a multi-statement kernel (such as ``pooler_tanh_classifier``)
    mixes an unguarded ``tanh`` statement with a separate guarded ``reduce_max``
    statement, skipping the opportunistic rewrite preserves compilation without
    weakening the TCB domain-contract gate. Single-statement kernels, guarded
    ``tanh`` statements, and all ``Where``-masked kernels still pass through
    :func:`loopty.tcb_gate.verify_template_domain_contract`.
    """
    if term is None:
        return True
    stmts = getattr(term, "stmts", ())
    if len(stmts) <= 1:
        return True
    has_other_guard = False
    for stmt in stmts:
        has_guard = (
            getattr(stmt, "guard", None) is not None
            or bool(getattr(stmt, "path", ()))
            or bool(getattr(stmt, "unnarrowed", ()))
        )
        if not has_guard:
            continue
        if _expr_contains_tanh(getattr(stmt, "expr", None)):
            return True
        has_other_guard = True
    return not has_other_guard


def _lower_simd128_epilogues(
    c_body: str, *, fast_math: bool = False, term: Any = None
) -> str:
    """Lower dense fused row-quantizing epilogues and fast-math Pade GELU/tanh loops."""

    def _repl_quant(m: re.Match[str]) -> str:
        p, nt, dim = m.group("p"), m.group("nt"), m.group("dim")
        x_arr, ja = m.group("x"), m.group("ja")
        if not (
            _idx_eq(m.group("xidx"), f"{dim} * {p} + {ja}")
            and _check_quant_tail_indices(m, x_arr, dim, p)
        ):
            return m.group(0)
        indent = m.group("indent")
        return (
            f"{indent}for (int32_t {p} = 0; {p} < (int32_t)({nt}); ++{p})\n"
            f"{indent}  loopty_wasm_quant_row_i8("
            f"(int32_t)({dim}), {x_arr} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('xq')} + (size_t){p} * (size_t)({dim}), "
            f"&({m.group('xscale')}[{p}]), &({m.group('xsum')}[{p}]));"
        )

    def _repl_gelu_quant(m: re.Match[str]) -> str:
        p, nt, dim = m.group("p"), m.group("nt"), m.group("dim")
        x_arr, tmp_arr, jg = m.group("x"), m.group("tmp"), m.group("jg")
        if not (
            _idx_eq(m.group("xidx"), f"{dim} * {p} + {jg}")
            and _idx_eq(m.group("tmpidx"), f"{dim} * {p} + {jg}")
            and _check_quant_tail_indices(m, tmp_arr, dim, p)
        ):
            return m.group(0)
        indent = m.group("indent")
        helper = (
            "loopty_wasm_gelu_quant_row_fast"
            if fast_math
            else "loopty_wasm_gelu_quant_row_exact"
        )
        return (
            f"{indent}for (int32_t {p} = 0; {p} < (int32_t)({nt}); ++{p})\n"
            f"{indent}  {helper}("
            f"(int32_t)({dim}), {x_arr} + (size_t){p} * (size_t)({dim}), "
            f"{tmp_arr} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('xq')} + (size_t){p} * (size_t)({dim}), "
            f"&({m.group('xscale')}[{p}]), &({m.group('xsum')}[{p}]));"
        )

    def _check_ln_indices(m: re.Match[str], src_arr: str, dim: str, p: str) -> bool:
        i1, i2, i3 = m.group("i1"), m.group("i2"), m.group("i3")
        return (
            m.group("lnsrc") == src_arr
            and _idx_eq(m.group("lnsrc1"), f"{dim} * {p} + {i1}")
            and _idx_eq(m.group("lnsrc2"), f"{dim} * {p} + {i2}")
            and _idx_eq(m.group("lnsrc3"), f"{dim} * {p} + {i3}")
            and _idx_eq(m.group("youtidx"), f"{dim} * {p} + {i3}")
            and _check_quant_tail_indices(m, m.group("yout"), dim, p)
        )

    def _repl_embed_ln_quant(m: re.Match[str]) -> str:
        p, nt, dim = m.group("p"), m.group("nt"), m.group("dim")
        if m.group("dim0") != dim:
            return m.group(0)
        i0, embtmp, tids = m.group("i0"), m.group("embtmp"), m.group("tids")
        if not (
            _idx_eq(m.group("embidx"), f"{dim} * {p} + {i0}")
            and _idx_eq(m.group("posidx"), f"{dim} * {p} + {i0}")
            and _idx_eq(m.group("weqidx"), f"{dim} * {tids}[{p}] + {i0}")
            and _check_ln_indices(m, embtmp, dim, p)
        ):
            return m.group(0)
        indent = m.group("indent")
        return (
            f"{indent}for (int32_t {p} = 0; {p} < (int32_t)({nt}); ++{p})\n"
            f"{indent}  loopty_wasm_embedding_i8_layernorm_quant_row("
            f"(int32_t)({dim}), "
            f"{m.group('weq')} + (size_t){tids}[{p}] * (size_t)({dim}), "
            f"{m.group('wes')}[{tids}[{p}]], "
            f"{m.group('pos')} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('tt')}, {m.group('w')}, {m.group('b')}, "
            f"{m.group('inv_d')}, {m.group('eps')}, "
            f"{embtmp} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('yout')} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('xq')} + (size_t){p} * (size_t)({dim}), "
            f"&({m.group('xscale')}[{p}]), &({m.group('xsum')}[{p}]));"
        )

    def _repl_res_ln_quant(m: re.Match[str]) -> str:
        p, nt, dim = m.group("p"), m.group("nt"), m.group("dim")
        if m.group("dim0") != dim:
            return m.group(0)
        i0, resbuf = m.group("i0"), m.group("resbuf")
        if not (
            _idx_eq(m.group("resbufidx"), f"{dim} * {p} + {i0}")
            and _idx_eq(m.group("rxidx"), f"{dim} * {p} + {i0}")
            and _idx_eq(m.group("residx"), f"{dim} * {p} + {i0}")
            and _check_ln_indices(m, resbuf, dim, p)
        ):
            return m.group(0)
        indent = m.group("indent")
        return (
            f"{indent}for (int32_t {p} = 0; {p} < (int32_t)({nt}); ++{p})\n"
            f"{indent}  loopty_wasm_layernorm_quant_row("
            f"(int32_t)({dim}), "
            f"{m.group('rx')} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('res')} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('w')}, {m.group('b')}, {m.group('inv_d')}, {m.group('eps')}, "
            f"{m.group('yout')} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('xq')} + (size_t){p} * (size_t)({dim}), "
            f"&({m.group('xscale')}[{p}]), &({m.group('xsum')}[{p}]));"
        )

    def _repl_ln_quant(m: re.Match[str]) -> str:
        p, nt, dim = m.group("p"), m.group("nt"), m.group("dim")
        src_arr = m.group("lnsrc")
        if not _check_ln_indices(m, src_arr, dim, p):
            return m.group(0)
        indent = m.group("indent")
        return (
            f"{indent}for (int32_t {p} = 0; {p} < (int32_t)({nt}); ++{p})\n"
            f"{indent}  loopty_wasm_layernorm_quant_row("
            f"(int32_t)({dim}), "
            f"{src_arr} + (size_t){p} * (size_t)({dim}), "
            f"(float const *)0, "
            f"{m.group('w')}, {m.group('b')}, {m.group('inv_d')}, {m.group('eps')}, "
            f"{m.group('yout')} + (size_t){p} * (size_t)({dim}), "
            f"{m.group('xq')} + (size_t){p} * (size_t)({dim}), "
            f"&({m.group('xscale')}[{p}]), &({m.group('xsum')}[{p}]));"
        )

    c_body = _EMBED_LAYERNORM_QUANT_ROW_RE.sub(_repl_embed_ln_quant, c_body)
    c_body = _RES_LAYERNORM_QUANT_ROW_RE.sub(_repl_res_ln_quant, c_body)
    c_body = _LAYERNORM_QUANT_ROW_RE.sub(_repl_ln_quant, c_body)
    c_body = _GELU_QUANT_ROW_RE.sub(_repl_gelu_quant, c_body)
    c_body = _QUANT_ROW_I8_RE.sub(_repl_quant, c_body)

    if fast_math and _allow_standalone_pade_vec(term):

        def _repl_vec_unary(helper: str):
            def _sub(m: re.Match[str]) -> str:
                i0 = m.group("i0")
                obase = _strip_linear_var(m.group("oidx"), i0, 1)
                xbase = _strip_linear_var(m.group("xidx"), i0, 1)
                if obase is None or xbase is None:
                    return m.group(0)
                return (
                    f"{m.group('indent')}{helper}("
                    f"(int32_t)({m.group('n')}), "
                    f"&({m.group('x')}[{xbase}]), &({m.group('out')}[{obase}]));"
                )

            return _sub

        c_body = _PADE_GELU_LOOP_RE.sub(
            _repl_vec_unary("loopty_wasm_pade_gelu_vec"), c_body
        )
        c_body = _PADE_TANH_LOOP_RE.sub(
            _repl_vec_unary("loopty_wasm_pade_tanh_vec"), c_body
        )

    return c_body


def _lower_simd128_dot_idioms(
    c_body: str,
    *,
    simd128: bool = True,
    fast_math: bool = False,
    term: Any = None,
    export_name: str | None = None,
) -> str:
    """Lower dense int8/Q4/W7A8 dot loops and fused epilogues to Wasm SIMD128 helpers.

    Rewrites single-row 32/64-element dot idioms, fuses contiguous 4-row packed
    dot-accumulate groups into vector-transposed ``v128`` helpers, lowers W7A8
    shifted-7-bit GEMM/GEMV nests to 4x2 register-tiled ``0x113`` Relaxed-SIMD
    (with portable SIMD128 fallback), and lowers fused row-quantizing epilogues
    and fast-math Padé ``tanh``/GELU loops to ``v128`` intrinsics. Scalar builds
    (``simd128=False``) are untouched.

    Enforces the permanent TCB domain-contract gate whenever any dense Wasm SIMD
    template fires so masked ``Where`` domains or guards are refused loudly
    instead of silently emitting unmasked dense code.
    """
    if not simd128:
        return c_body
    rewritten = _DOT_I8_32_RE.sub(
        lambda m: (
            f"{m.group('indent')}{m.group('acc')} = loopty_wasm_dot_i8_32("
            f"&({m.group('a')}[{m.group('abase')}]), "
            f"&({m.group('b')}[{m.group('bbase')}]));"
        ),
        c_body,
    )

    def _sub_nibble(fn: str, half_stride: int):
        def _repl(m: re.Match[str]) -> str:
            if _index_offset(m.group("xbase"), m.group("xbase2")) != half_stride:
                return m.group(0)
            return (
                f"{m.group('indent')}{m.group('acc')} = {fn}("
                f"&({m.group('w')}[{m.group('wbase')}]), "
                f"&({m.group('x')}[{m.group('xbase')}]));"
            )

        return _repl

    rewritten = _DOT_Q4_I8_32_RE.sub(
        _sub_nibble("loopty_wasm_dot_q4_i8_32", 16), rewritten
    )
    rewritten = _DOT_U4_I8_32_RE.sub(
        _sub_nibble("loopty_wasm_dot_u4_i8_32", 16), rewritten
    )
    rewritten = _DOT_U4_I8_64_RE.sub(
        _sub_nibble("loopty_wasm_dot_u4_i8_64", 32), rewritten
    )
    rewritten = _fuse_simd128_dot4_kbatch_loops(
        _fuse_simd128_dot4_batch_loops(_fuse_simd128_dot4_groups(rewritten))
    )
    rewritten = _lower_simd128_w7a8_gemm(rewritten)
    rewritten = _lower_simd128_epilogues(rewritten, fast_math=fast_math, term=term)
    if rewritten != c_body and term is not None:
        from loopty.tcb_gate import verify_template_domain_contract

        if (
            "loopty_wasm_w7a8_gemm_4x2_r4k16(" in rewritten
            or "loopty_wasm_w7a8_gemm_4x2_r4k(" in rewritten
        ):
            tpl_kind = "wasm_w7a8_gemm"
        elif "loopty_wasm_embedding_i8_layernorm_quant_row(" in rewritten:
            tpl_kind = "wasm_simd_embedding_layernorm_quant"
        elif "loopty_wasm_layernorm_quant_row(" in rewritten:
            tpl_kind = "wasm_simd_layernorm_quant_row"
        elif (
            "loopty_wasm_gelu_quant_row_fast(" in rewritten
            or "loopty_wasm_gelu_quant_row_exact(" in rewritten
        ):
            tpl_kind = "wasm_simd_gelu_quant_row"
        elif "loopty_wasm_quant_row_i8(" in rewritten:
            tpl_kind = "wasm_simd_quant_row_i8"
        elif "loopty_wasm_pade_gelu_vec(" in rewritten:
            tpl_kind = "wasm_simd_pade_gelu"
        elif "loopty_wasm_pade_tanh_vec(" in rewritten:
            tpl_kind = "wasm_simd_pade_tanh"
        elif (
            "loopty_wasm_dot4_u4_i8_32_kbatch(" in rewritten
            or "loopty_wasm_dot4_i8_32_kbatch(" in rewritten
        ):
            tpl_kind = "wasm_kbatch"
        elif (
            "loopty_wasm_dot4_u4_i8_32_batch(" in rewritten
            or "loopty_wasm_dot4_i8_32_batch(" in rewritten
        ):
            tpl_kind = "wasm_simd_dot4_batch"
        elif "loopty_wasm_dot4_" in rewritten:
            tpl_kind = "wasm_simd_dot4"
        else:
            tpl_kind = "wasm_simd_dot"
        tpl_name = f"{tpl_kind}:{export_name}" if export_name else tpl_kind
        verify_template_domain_contract(
            term,
            template_name=tpl_name,
            supported_masks=("dense",),
            allow_guards=False,
        )
    return rewritten


def _build_math_preamble(
    c_source: str,
    *,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
) -> str:
    if relaxed_dot_mode not in ("auto", "i16x8", "i32x4"):
        raise ValueError(
            f"unknown relaxed_dot_mode {relaxed_dot_mode!r}; "
            "expected 'auto', 'i16x8', or 'i32x4'"
        )
    uses_dot_i8 = "loopty_wasm_dot_i8_32(" in c_source
    uses_dot_q4 = "loopty_wasm_dot_q4_i8_32(" in c_source
    uses_dot_u4_32 = "loopty_wasm_dot_u4_i8_32(" in c_source
    uses_dot_u4_64 = "loopty_wasm_dot_u4_i8_64(" in c_source
    uses_dot4_u4_32 = "loopty_wasm_dot4_u4_i8_32_acc(" in c_source
    uses_dot4_u4_64 = "loopty_wasm_dot4_u4_i8_64_acc(" in c_source
    uses_dot4_i8 = "loopty_wasm_dot4_i8_32_acc(" in c_source
    uses_dot4_u4_32_batch = "loopty_wasm_dot4_u4_i8_32_batch(" in c_source
    uses_dot4_i8_batch = "loopty_wasm_dot4_i8_32_batch(" in c_source
    uses_dot4_u4_32_kbatch = "loopty_wasm_dot4_u4_i8_32_kbatch(" in c_source
    uses_dot4_i8_kbatch = "loopty_wasm_dot4_i8_32_kbatch(" in c_source
    uses_w7a8_r4k16 = "loopty_wasm_w7a8_gemm_4x2_r4k16(" in c_source
    uses_w7a8_r4k = "loopty_wasm_w7a8_gemm_4x2_r4k(" in c_source
    uses_embed_ln_quant = "loopty_wasm_embedding_i8_layernorm_quant_row(" in c_source
    uses_ln_quant = (
        "loopty_wasm_layernorm_quant_row(" in c_source or uses_embed_ln_quant
    )
    uses_gelu_quant_fast = "loopty_wasm_gelu_quant_row_fast(" in c_source
    uses_gelu_quant_exact = "loopty_wasm_gelu_quant_row_exact(" in c_source
    uses_quant_row = "loopty_wasm_quant_row_i8(" in c_source
    uses_quant_from_amax = (
        uses_quant_row
        or uses_ln_quant
        or uses_gelu_quant_fast
        or uses_gelu_quant_exact
    )
    uses_pade_gelu_vec = "loopty_wasm_pade_gelu_vec(" in c_source
    uses_pade_tanh_vec = "loopty_wasm_pade_tanh_vec(" in c_source
    uses_pade_gelu = uses_gelu_quant_fast or uses_pade_gelu_vec
    uses_pade_tanh = uses_pade_gelu or uses_pade_tanh_vec
    uses_f32x4_macros = (
        uses_pade_tanh
        or uses_quant_from_amax
        or uses_quant_row
        or uses_ln_quant
        or uses_embed_ln_quant
    )

    # Include any freestanding math symbols required by emitted SIMD epilogue helpers.
    extra_math_refs: list[str] = []
    if uses_quant_from_amax:
        extra_math_refs.extend(("rintf(", "fabsf("))
    if uses_ln_quant:
        extra_math_refs.append("sqrtf(")
    if uses_gelu_quant_exact:
        extra_math_refs.append("tanhf(")
    symbols = _needed_math_symbols(
        c_source + ("\n" + " ".join(extra_math_refs) if extra_math_refs else "")
    )

    use_i32_dot32 = relaxed_simd and relaxed_dot_mode == "i32x4"
    if uses_dot4_u4_32_kbatch and (not relaxed_simd or use_i32_dot32):
        uses_dot4_u4_32_batch = True
    if uses_dot4_i8_kbatch and not relaxed_simd:
        uses_dot4_i8_batch = True
    uses_simd = any(
        (
            uses_dot_i8,
            uses_dot_q4,
            uses_dot_u4_32,
            uses_dot_u4_64,
            uses_dot4_u4_32,
            uses_dot4_u4_64,
            uses_dot4_i8,
            uses_dot4_u4_32_batch,
            uses_dot4_i8_batch,
            uses_dot4_u4_32_kbatch,
            uses_dot4_i8_kbatch,
            uses_w7a8_r4k16,
            uses_w7a8_r4k,
            uses_f32x4_macros,
        )
    ) or "wasm_" in c_source
    parts: list[str] = [
        "#include <stdint.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <float.h>",
        "#include <limits.h>",
    ]
    if uses_simd:
        parts.append("#include <wasm_simd128.h>")
    parts.extend([
        "",
        "#ifndef INFINITY",
        "#define INFINITY (__builtin_inff())",
        "#endif",
        "#ifndef NAN",
        '#define NAN (__builtin_nanf(""))',
        "#endif",
        "#ifndef M_PI",
        "#define M_PI 3.14159265358979323846",
        "#endif",
        "#ifndef isfinite",
        "#define isfinite(x) __builtin_isfinite(x)",
        "#endif",
        "#ifndef isnan",
        "#define isnan(x) __builtin_isnan(x)",
        "#endif",
        "#ifndef isinf",
        "#define isinf(x) __builtin_isinf(x)",
        "#endif",
    ])
    if symbols:
        parts.append("")
        parts.append("/* Freestanding Wasm32 math helpers (no libm required) */")
        fast_syms = [s for s in symbols if s in _FAST_MATH_DELEGATED]
        emitted_fast = False
        for sym in symbols:
            if sym in _FAST_MATH_DELEGATED:
                if not emitted_fast:
                    from loopty.fast_math import (
                        MathPolicy,
                        freestanding_math_preamble,
                    )

                    policy = MathPolicy(
                        exactness="approx",
                        target="wasm",
                        allow_fma=True,
                        fast_transcendentals=True,
                        max_ulp_bound=4.0,
                    )
                    fm_code = freestanding_math_preamble(
                        policy, fast_syms, name_prefix=""
                    ).strip()
                    if fm_code:
                        parts.append(fm_code)
                    emitted_fast = True
                continue
            parts.append(_MATH_IMPLS[sym])
    if any(
        (
            uses_dot_i8,
            uses_dot_q4,
            uses_dot_u4_32,
            uses_dot_u4_64,
            uses_dot4_u4_32,
            uses_dot4_u4_64,
            uses_dot4_i8,
            uses_dot4_u4_32_batch,
            uses_dot4_i8_batch,
            uses_dot4_u4_32_kbatch,
            uses_dot4_i8_kbatch,
            uses_w7a8_r4k16,
            uses_w7a8_r4k,
        )
    ):
        parts.append("")
        mode_note = "Relaxed SIMD" if relaxed_simd else "portable SIMD128"
        parts.append(f"/* Freestanding Wasm {mode_note} block dot-product helpers */")
        need_hsum_i32 = (
            uses_dot4_i8
            or uses_dot4_i8_batch
            or uses_dot4_i8_kbatch
            or uses_dot4_u4_64
            or uses_w7a8_r4k16
            or uses_w7a8_r4k
            or (
                (uses_dot4_u4_32 or uses_dot4_u4_32_batch or uses_dot4_u4_32_kbatch)
                and (not relaxed_simd or use_i32_dot32)
            )
        )
        need_hsum_i16 = (
            (uses_dot4_u4_32 or uses_dot4_u4_32_batch or uses_dot4_u4_32_kbatch)
            and relaxed_simd
            and not use_i32_dot32
        )
        if need_hsum_i32:
            parts.append(_WASM_SIMD_HSUM4_I32X4)
        if need_hsum_i16:
            parts.append(_WASM_SIMD_HSUM4_I16X8_TO_I32X4)
        if any((uses_dot_i8, uses_dot_q4, uses_dot_u4_32, uses_dot_u4_64)):
            from loopty.dot_isa import DotSpec, emit_isa_dot_helper

            if uses_dot_i8:
                parts.append(
                    emit_isa_dot_helper(
                        DotSpec((-128, 127), (-128, 127), 32, isa="wasm_simd128"),
                        fn_name="loopty_wasm_dot_i8_32",
                    )
                )
            if uses_dot_q4:
                parts.append(
                    emit_isa_dot_helper(
                        DotSpec(
                            (-128, 127),
                            (-8, 7),
                            32,
                            isa="wasm_simd128",
                            packed_nibble=True,
                            nibble_bias=-8,
                        ),
                        fn_name="loopty_wasm_dot_q4_i8_32",
                    )
                )
            if uses_dot_u4_32:
                parts.append(
                    emit_isa_dot_helper(
                        DotSpec(
                            (-128, 127),
                            (0, 15),
                            32,
                            isa="wasm_relaxed_simd" if relaxed_simd else "wasm_simd128",
                            packed_nibble=True,
                            nibble_bias=0,
                            relaxed_dot_mode=relaxed_dot_mode,
                        ),
                        fn_name="loopty_wasm_dot_u4_i8_32",
                    )
                )
            if uses_dot_u4_64:
                parts.append(
                    emit_isa_dot_helper(
                        DotSpec(
                            (-128, 127),
                            (0, 15),
                            64,
                            isa="wasm_relaxed_simd" if relaxed_simd else "wasm_simd128",
                            packed_nibble=True,
                            nibble_bias=0,
                            relaxed_dot_mode=relaxed_dot_mode,
                        ),
                        fn_name="loopty_wasm_dot_u4_i8_64",
                    )
                )
        if uses_dot4_u4_32:
            if not relaxed_simd:
                parts.append(_WASM_SIMD_DOT4_U4_I8_32_PORTABLE)
            elif use_i32_dot32:
                parts.append(_WASM_SIMD_DOT4_U4_I8_32_RELAXED_I32)
            else:
                parts.append(_WASM_SIMD_DOT4_U4_I8_32_RELAXED)
        if uses_dot4_u4_64:
            parts.append(
                _WASM_SIMD_DOT4_U4_I8_64_RELAXED
                if relaxed_simd
                else _WASM_SIMD_DOT4_U4_I8_64_PORTABLE
            )
        if uses_dot4_i8:
            parts.append(
                _WASM_SIMD_DOT4_I8_32_RELAXED
                if relaxed_simd
                else _WASM_SIMD_DOT4_I8_32_PORTABLE
            )
        if uses_dot4_u4_32_batch:
            if not relaxed_simd:
                parts.append(_WASM_SIMD_DOT4_U4_I8_32_BATCH_PORTABLE)
            elif use_i32_dot32:
                parts.append(_WASM_SIMD_DOT4_U4_I8_32_BATCH_RELAXED_I32)
            else:
                parts.append(_WASM_SIMD_DOT4_U4_I8_32_BATCH_RELAXED)
        if uses_dot4_i8_batch:
            parts.append(
                _WASM_SIMD_DOT4_I8_32_BATCH_RELAXED
                if relaxed_simd
                else _WASM_SIMD_DOT4_I8_32_BATCH_PORTABLE
            )
        if uses_dot4_u4_32_kbatch:
            parts.append(
                _WASM_SIMD_DOT4_U4_I8_32_KBATCH_RELAXED
                if (relaxed_simd and not use_i32_dot32)
                else _WASM_SIMD_DOT4_U4_I8_32_KBATCH_WRAPPER
            )
        if uses_dot4_i8_kbatch:
            parts.append(
                _WASM_SIMD_DOT4_I8_32_KBATCH_RELAXED
                if relaxed_simd
                else _WASM_SIMD_DOT4_I8_32_KBATCH_PORTABLE
            )
        if uses_w7a8_r4k16:
            parts.append(
                _WASM_SIMD_W7A8_GEMM_4X2_R4K16_RELAXED
                if relaxed_simd
                else _WASM_SIMD_W7A8_GEMM_4X2_R4K16_PORTABLE
            )
        if uses_w7a8_r4k:
            parts.append(
                _WASM_SIMD_W7A8_GEMM_4X2_R4K_RELAXED
                if relaxed_simd
                else _WASM_SIMD_W7A8_GEMM_4X2_R4K_PORTABLE
            )
    if uses_f32x4_macros:
        parts.append("")
        mode_note = "Relaxed SIMD" if relaxed_simd else "portable SIMD128"
        parts.append(
            f"/* Freestanding Wasm {mode_note} Padé activation & quant epilogues */"
        )
        parts.append(
            _WASM_SIMD_F32X4_RELAXED_MACROS
            if relaxed_simd
            else _WASM_SIMD_F32X4_PORTABLE_MACROS
        )
        if uses_pade_tanh:
            parts.append(_WASM_SIMD_PADE_TANH_F32X4)
        if uses_pade_gelu:
            parts.append(_WASM_SIMD_PADE_GELU_F32X4)
        if uses_pade_tanh_vec:
            parts.append(_WASM_SIMD_PADE_TANH_VEC)
        if uses_pade_gelu_vec:
            parts.append(_WASM_SIMD_PADE_GELU_VEC)
        if uses_quant_from_amax:
            parts.append(_WASM_SIMD_QUANT_ROW_I8_FROM_AMAX)
        if uses_quant_row:
            parts.append(_WASM_SIMD_QUANT_ROW_I8)
        if uses_ln_quant:
            parts.append(_WASM_SIMD_LAYERNORM_QUANT_ROW)
        if uses_gelu_quant_fast:
            parts.append(_WASM_SIMD_GELU_QUANT_ROW_FAST)
        if uses_gelu_quant_exact:
            parts.append(_WASM_SIMD_GELU_QUANT_ROW_EXACT)
        if uses_embed_ln_quant:
            parts.append(_WASM_SIMD_EMBEDDING_I8_LAYERNORM_QUANT_ROW)
        parts.append("#undef LOOPTY_F32X4_MADD")
        parts.append("#undef LOOPTY_F32X4_MAX")
        parts.append("#undef LOOPTY_F32X4_MIN")
    return "\n".join(parts)


def _strip_headers_and_pragmas(c_source: str, *, simd128: bool = True) -> str:
    lines: list[str] = []
    for line in c_source.splitlines():
        stripped = line.strip()
        # Strip standard includes (we emit our freestanding header block once).
        inc_match = re.match(r"^#\s*include\s*<([^>]+)>", stripped)
        if inc_match:
            header = inc_match.group(1)
            if header in _STRIPPED_HEADERS or header in (
                "stdint.h",
                "stdbool.h",
                "stddef.h",
                "float.h",
                "limits.h",
            ):
                continue
        # Strip GCC-only pragmas that Clang warns on.
        if stripped.startswith("#pragma GCC"):
            continue
        # Translate OpenMP SIMD pragmas to Clang loop vectorization pragmas.
        if re.match(r"^#\s*pragma\s+omp\s+simd\b", stripped):
            if simd128:
                indent = line[: len(line) - len(line.lstrip())]
                lines.append(f"{indent}#pragma clang loop vectorize(enable)")
            continue
        if re.match(r"^#\s*pragma\s+omp\b", stripped):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _annotate_entrypoint(
    c_body: str,
    fn_name: str,
    export_name: str,
    *,
    noinline: bool = False,
) -> str:
    """Attach ``__attribute__((export_name(...)))`` and ensure ``__restrict__``."""
    pattern = re.compile(
        rf"(?m)^(void\s+{re.escape(fn_name)}\s*\(([^)]*)\))"
    )
    match = pattern.search(c_body)
    if match is None:
        return c_body

    params_text = match.group(2)
    # Ensure every pointer parameter carries __restrict__ for aggressive LLVM SIMD128.
    new_params: list[str] = []
    for part in params_text.split(","):
        p = part.strip()
        if "*" in p and "__restrict__" not in p and "restrict" not in p:
            p = p.replace("*", "*__restrict__ ", 1)
        new_params.append(p)
    joined = ", ".join(new_params)
    c_fn_name = export_name if export_name != fn_name else fn_name
    attrs = (
        f'__attribute__((noinline, export_name("{export_name}")))\n'
        if noinline
        else f'__attribute__((export_name("{export_name}")))\n'
    )
    replacement = f"{attrs}void {c_fn_name}({joined})"
    return c_body[: match.start()] + replacement + c_body[match.end() :]


def _split_helpers_and_body(
    c_body: str, fn_name: str
) -> tuple[list[tuple[str, str]], str]:
    """Separate Loopy's ``static inline`` helpers from the main kernel function."""
    fn_pat = re.compile(
        rf"(?m)^(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+{re.escape(fn_name)}\s*\("
    )
    match = fn_pat.search(c_body)
    if match is None:
        return [], c_body
    prefix = c_body[: match.start()].strip()
    main = c_body[match.start() :].strip()
    if not prefix:
        return [], main

    # Split prefix into balanced top-level blocks (static inline functions, pragmas,
    # typedefs) so identical Loopy helpers can be deduplicated across bundled kernels.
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
            and (
                stripped.endswith("}")
                or stripped.endswith(";")
                or stripped.startswith("#")
                or stripped.endswith(")")
            )
        ):
            text = "\n".join(buf).strip()
            if text:
                sig_line = text.splitlines()[0].strip()
                blocks.append((sig_line, text))
            buf = []
            depth = 0
    if buf:
        text = "\n".join(buf).strip()
        if text:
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
    fn_name: str | None = None
    if kernel is not None:
        fn_name = kernel.default_entrypoint.name
    elif lowering is not None:
        fn_name = lowering.name
    if fn_name is None:
        m = re.search(r"(?m)^void\s+([A-Za-z_]\w*)\s*\(", c_source)
        fn_name = m.group(1) if m else "kernel"
    exp_name = export_name or fn_name
    eff_term = term if term is not None else getattr(lowering, "term", None)

    body = _strip_headers_and_pragmas(c_source, simd128=simd128)
    body = _annotate_entrypoint(body, fn_name, exp_name)
    body = _lower_simd128_dot_idioms(
        body,
        simd128=simd128,
        fast_math=fast_math,
        term=eff_term,
        export_name=exp_name,
    )
    preamble = _build_math_preamble(
        body, relaxed_simd=relaxed_simd, relaxed_dot_mode=relaxed_dot_mode
    )
    return f"{preamble}\n\n{body}\n"


# ---------------------------------------------------------------------------
# Lowering helpers for Schedule / Kernel -> Wasm C99 + WasmKernelSig
# ---------------------------------------------------------------------------


def _resolve_for_wasm(obj: Any) -> tuple[Any, Any, Any]:
    """Resolve a Loopty ``Kernel`` or ``Schedule`` into ``(term, kernel, lowering)``."""
    from loopty.executor import _off_the_stack, _resolve
    from loopty.schedule import Schedule

    if isinstance(obj, Schedule):
        sched = obj if obj.target == "wasm" else obj.retarget("wasm")
        term, lp_kernel, lowering, _target = _resolve(sched, "wasm", running=False)
    else:
        term, lp_kernel, lowering, _target = _resolve(obj, "wasm", running=False)
    lp_kernel, _heap = _off_the_stack(lp_kernel, term)
    return term, lp_kernel, lowering


def _extract_signature(
    lp_kernel: Any,
    term: Any,
    lowering: Any,
    export_name: str,
) -> WasmKernelSig:
    """Build exact ABI metadata from a lowered Loopy kernel."""
    import loopy as lp

    entry = lp_kernel.default_entrypoint
    outputs = tuple(lowering.outputs)
    output_set = set(outputs)
    temp_set = set(lowering.temporaries)
    array_arg_set = set(lowering.array_args)
    value_arg_set = set(lowering.value_args)
    param_names = {name for name, _ in term.params}

    params: list[WasmParam] = []
    size_params: list[str] = []
    for arg in entry.args:
        is_ptr = isinstance(arg, lp.ArrayArg)
        dtype = np.dtype(arg.dtype.numpy_dtype)
        is_temp = arg.name in temp_set
        is_out = arg.name in output_set
        shape_exprs = tuple(arg.shape) if (is_ptr and arg.shape) else ()
        params.append(
            WasmParam(
                name=arg.name,
                dtype=dtype,
                is_pointer=is_ptr,
                is_output=is_out,
                is_temporary=is_temp,
                alignment=16,
                shape_exprs=shape_exprs,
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
]:
    """Generate one freestanding Wasm C99 translation unit for one or more kernels."""
    import loopy as lp

    from loopty.isl_reading import declining
    from loopty.refusal import naming_the_fix

    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")

    exports: dict[str, WasmKernelSig] = {}
    terms: dict[str, Any] = {}
    lowerings: dict[str, Any] = {}
    kernels: dict[str, Any] = {}
    seen_helpers: dict[str, str] = {}
    resolved_items: list[tuple[str, Any, Any, Any]] = []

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
            resolved_items.append((export_name, term, lp_kernel, lowering))

        use_fast_math = (
            _infer_fast_math(terms) if fast_math is None else bool(fast_math)
        )
        kernel_bodies: list[str] = []
        for export_name, term, lp_kernel, lowering in resolved_items:
            fn_name = lp_kernel.default_entrypoint.name
            with naming_the_fix(lowering):
                raw_c = lp.generate_code_v2(lp_kernel).device_code()
            cleaned = _strip_headers_and_pragmas(raw_c, simd128=simd128)
            helpers, main_fn = _split_helpers_and_body(cleaned, fn_name)
            for sig_key, block in helpers:
                if sig_key not in seen_helpers:
                    seen_helpers[sig_key] = block
            annotated = _annotate_entrypoint(
                main_fn, fn_name, export_name, noinline=bool(entry_glue)
            )
            lowered_body = _lower_simd128_dot_idioms(
                annotated,
                simd128=simd128,
                fast_math=use_fast_math,
                term=term,
                export_name=export_name,
            )
            kernel_bodies.append(lowered_body)

    combined_body = "\n\n".join([*seen_helpers.values(), *kernel_bodies])
    if entry_glue:
        glue_clean = entry_glue.strip()
        if glue_clean:
            combined_body = (
                f"{combined_body}\n\n"
                f"/* Caller-supplied in-Wasm pipeline entrypoints */\n"
                f"{glue_clean}"
            )
    preamble = _build_math_preamble(
        combined_body,
        relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode,
    )
    full_c = f"{preamble}\n\n{combined_body}\n"
    return full_c, exports, terms, lowerings, kernels


def _normalize_bundle(
    obj: Any,
    *,
    name: str | None = None,
) -> list[tuple[str, Any]]:
    """Normalize a kernel, schedule, sequence, or mapping into ``(name, obj)`` pairs."""
    if isinstance(obj, Mapping):
        return [(str(k), v) for k, v in obj.items()]
    if isinstance(obj, Sequence) and not isinstance(obj, str | bytes):
        out: list[tuple[str, Any]] = []
        for item in obj:
            exp_name = _default_export_name(item)
            out.append((exp_name, item))
        return out
    exp_name = name or _default_export_name(obj)
    return [(exp_name, obj)]


def _default_export_name(obj: Any) -> str:
    from loopty.schedule import Schedule

    if isinstance(obj, Schedule):
        return str(obj.term.name)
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
    """Emit standalone freestanding Wasm32 C99 source (no Wasm compiler required).

    Accepts a single ``Kernel``/``Schedule``, a list of them, or a
    ``{export_name: kernel_or_schedule}`` mapping.
    """
    items = _normalize_bundle(sched_or_list, name=name)
    c_source, _exports, _terms, _lowerings, _kernels = _generate_bundle_c(
        items,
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

_SIMD_MNEMONICS: dict[int, str] = {
    0x00: "v128.load",
    0x01: "v128.load8x8_s",
    0x02: "v128.load8x8_u",
    0x03: "v128.load16x4_s",
    0x04: "v128.load16x4_u",
    0x05: "v128.load32x2_s",
    0x06: "v128.load32x2_u",
    0x07: "v128.load8_splat",
    0x08: "v128.load16_splat",
    0x09: "v128.load32_splat",
    0x0A: "v128.load64_splat",
    0x0B: "v128.store",
    0x0C: "v128.const",
    0x0D: "i8x16.shuffle",
    0x0E: "i8x16.swizzle",
    0x0F: "i8x16.splat",
    0x10: "i16x8.splat",
    0x11: "i32x4.splat",
    0x12: "i64x2.splat",
    0x13: "f32x4.splat",
    0x14: "f64x2.splat",
    0x1B: "i32x4.extract_lane",
    0x1C: "i32x4.replace_lane",
    0x1F: "f32x4.extract_lane",
    0x20: "f32x4.replace_lane",
    0x21: "f64x2.extract_lane",
    0x22: "f64x2.replace_lane",
    0x41: "f32x4.eq",
    0x42: "f32x4.ne",
    0x43: "f32x4.lt",
    0x44: "f32x4.gt",
    0x45: "f32x4.le",
    0x46: "f32x4.ge",
    0x4E: "v128.and",
    0x50: "v128.or",
    0x51: "v128.xor",
    0x52: "v128.bitselect",
    0x54: "v128.load8_lane",
    0x55: "v128.load16_lane",
    0x56: "v128.load32_lane",
    0x57: "v128.load64_lane",
    0x58: "v128.store8_lane",
    0x59: "v128.store16_lane",
    0x5A: "v128.store32_lane",
    0x5B: "v128.store64_lane",
    0x5C: "v128.load32_zero",
    0x5D: "v128.load64_zero",
    0x60: "i8x16.abs",
    0x61: "i8x16.neg",
    0x65: "i8x16.narrow_i16x8_s",
    0x66: "i8x16.narrow_i16x8_u",
    0x67: "f32x4.ceil",
    0x68: "f32x4.floor",
    0x69: "f32x4.trunc",
    0x6A: "f32x4.nearest",
    0x6B: "i8x16.shl",
    0x6C: "i8x16.shr_s",
    0x6D: "i8x16.shr_u",
    0x6E: "i8x16.add",
    0x71: "i8x16.sub",
    0x76: "i8x16.min_s",
    0x78: "i8x16.max_s",
    0x7C: "i16x8.extadd_pairwise_i8x16_s",
    0x7D: "i16x8.extadd_pairwise_i8x16_u",
    0x7E: "i32x4.extadd_pairwise_i16x8_s",
    0x7F: "i32x4.extadd_pairwise_i16x8_u",
    0x85: "i16x8.narrow_i32x4_s",
    0x86: "i16x8.narrow_i32x4_u",
    0x87: "i16x8.extend_low_i8x16_s",
    0x88: "i16x8.extend_high_i8x16_s",
    0x89: "i16x8.extend_low_i8x16_u",
    0x8A: "i16x8.extend_high_i8x16_u",
    0x8E: "i16x8.add",
    0x91: "i16x8.sub",
    0x95: "i16x8.mul",
    0x9C: "i16x8.extmul_low_i8x16_s",
    0x9D: "i16x8.extmul_high_i8x16_s",
    0xA7: "i32x4.extend_low_i16x8_s",
    0xA8: "i32x4.extend_high_i16x8_s",
    0xA9: "i32x4.extend_low_i16x8_u",
    0xAA: "i32x4.extend_high_i16x8_u",
    0xAB: "i32x4.shl",
    0xAC: "i32x4.shr_s",
    0xAD: "i32x4.shr_u",
    0xAE: "i32x4.add",
    0xB1: "i32x4.sub",
    0xB5: "i32x4.mul",
    0xBA: "i32x4.dot_i16x8_s",
    0xBC: "i32x4.extmul_low_i16x8_s",
    0xBD: "i32x4.extmul_high_i16x8_s",
    0xE0: "f32x4.abs",
    0xE1: "f32x4.neg",
    0xE3: "f32x4.sqrt",
    0xE4: "f32x4.add",
    0xE5: "f32x4.sub",
    0xE6: "f32x4.mul",
    0xE7: "f32x4.div",
    0xE8: "f32x4.min",
    0xE9: "f32x4.max",
    0xEA: "f32x4.pmin",
    0xEB: "f32x4.pmax",
    0xEC: "f64x2.abs",
    0xED: "f64x2.neg",
    0xEF: "f64x2.sqrt",
    0xF0: "f64x2.add",
    0xF1: "f64x2.sub",
    0xF2: "f64x2.mul",
    0xF3: "f64x2.div",
    0xF8: "i32x4.trunc_sat_f32x4_s",
    0xF9: "i32x4.trunc_sat_f32x4_u",
    0xFA: "f32x4.convert_i32x4_s",
    0xFB: "f32x4.convert_i32x4_u",
    # WebAssembly Relaxed SIMD (0xFD 0x100 .. 0x113)
    0x100: "i8x16.relaxed_swizzle",
    0x101: "i32x4.relaxed_trunc_f32x4_s",
    0x102: "i32x4.relaxed_trunc_f32x4_u",
    0x105: "f32x4.relaxed_madd",
    0x106: "f32x4.relaxed_nmadd",
    0x107: "f64x2.relaxed_madd",
    0x108: "f64x2.relaxed_nmadd",
    0x109: "i8x16.relaxed_laneselect",
    0x10A: "i16x8.relaxed_laneselect",
    0x10B: "i32x4.relaxed_laneselect",
    0x10C: "i64x2.relaxed_laneselect",
    0x10D: "f32x4.relaxed_min",
    0x10E: "f32x4.relaxed_max",
    0x111: "i16x8.relaxed_q15mulr_s",
    0x112: "i16x8.relaxed_dot_i8x16_i7x16_s",
    0x113: "i32x4.relaxed_dot_i8x16_i7x16_add_s",
}


def _read_u32_leb(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7


def _skip_sleb(data: bytes, pos: int) -> int:
    while True:
        byte = data[pos]
        pos += 1
        if (byte & 0x80) == 0:
            return pos


def _scan_code_body_simd(
    data: bytes, start: int, end: int, counts: dict[str, int]
) -> int:
    """Decode one Wasm function body and count exact ``0xFD`` SIMD128 instructions."""
    pos = start
    # Skip local declarations.
    local_groups, pos = _read_u32_leb(data, pos)
    for _ in range(local_groups):
        _, pos = _read_u32_leb(data, pos)  # count
        pos += 1  # valtype

    total = 0
    while pos < end:
        op = data[pos]
        pos += 1
        if op in (0x02, 0x03, 0x04):  # block, loop, if: blocktype (s33)
            pos = _skip_sleb(data, pos)
        elif op in (0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26):
            # br, br_if, call, local.*, global.*, table.*
            _, pos = _read_u32_leb(data, pos)
        elif op == 0x0E:  # br_table
            n_targets, pos = _read_u32_leb(data, pos)
            for _ in range(n_targets + 1):
                _, pos = _read_u32_leb(data, pos)
        elif op == 0x11:  # call_indirect: typeidx + tableidx
            _, pos = _read_u32_leb(data, pos)
            _, pos = _read_u32_leb(data, pos)
        elif op == 0x1C:  # select t*
            n_types, pos = _read_u32_leb(data, pos)
            pos += n_types
        elif 0x28 <= op <= 0x3E:  # memory load/store: align + offset
            _, pos = _read_u32_leb(data, pos)
            _, pos = _read_u32_leb(data, pos)
        elif op in (0x3F, 0x40):  # memory.size, memory.grow: memidx
            _, pos = _read_u32_leb(data, pos)
        elif op in (0x41, 0x42):  # i32.const, i64.const
            pos = _skip_sleb(data, pos)
        elif op == 0x43:  # f32.const
            pos += 4
        elif op == 0x44:  # f64.const
            pos += 8
        elif op == 0xFC:  # misc prefix (sat trunc, bulk memory, table ops)
            sub, pos = _read_u32_leb(data, pos)
            if sub in (8, 10, 12, 14):  # memory.init, memory.copy, table.init/copy
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
            elif sub in (9, 11, 13, 15, 16, 17):
                _, pos = _read_u32_leb(data, pos)
        elif op == 0xFD:  # SIMD128 prefix!
            sub, pos = _read_u32_leb(data, pos)
            total += 1
            mnemonic = _SIMD_MNEMONICS.get(sub, f"simd_0x{sub:02x}")
            counts[mnemonic] = counts.get(mnemonic, 0) + 1
            # Skip SIMD128 immediates per WebAssembly SIMD spec.
            if sub <= 0x0B or sub in (0x5C, 0x5D):  # memarg
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
            elif sub == 0x0C or sub == 0x0D:  # v128.const / i8x16.shuffle (16 bytes)
                pos += 16
            elif 0x15 <= sub <= 0x22:  # extract_lane / replace_lane (1 laneidx byte)
                pos += 1
            elif 0x54 <= sub <= 0x5B:  # v128.load*_lane / store*_lane (memarg + lane)
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
                pos += 1
        elif op == 0xFE:  # threads/atomics prefix
            sub, pos = _read_u32_leb(data, pos)
            if sub == 0x03:  # atomic.fence
                pos += 1
            else:
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
    return total


def inspect_wasm_binary(wasm_bytes: bytes) -> dict[str, Any]:
    """Parse a compiled ``.wasm`` binary and return exports and SIMD128 stats."""
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise ValueError("invalid WebAssembly binary (missing \\x00asm magic)")
    pos = 8
    exported_names: list[str] = []
    simd_count = 0
    simd_breakdown: dict[str, int] = {}
    code_bytes = 0

    while pos < len(wasm_bytes):
        sec_id = wasm_bytes[pos]
        pos += 1
        sec_size, pos = _read_u32_leb(wasm_bytes, pos)
        sec_end = pos + sec_size
        if sec_id == 7:  # Export section
            n_exp, cur = _read_u32_leb(wasm_bytes, pos)
            for _ in range(n_exp):
                name_len, cur = _read_u32_leb(wasm_bytes, cur)
                name = wasm_bytes[cur : cur + name_len].decode("utf-8", "replace")
                cur += name_len
                cur += 1  # kind
                _, cur = _read_u32_leb(wasm_bytes, cur)  # index
                exported_names.append(name)
        elif sec_id == 10:  # Code section
            code_bytes = sec_size
            n_funcs, cur = _read_u32_leb(wasm_bytes, pos)
            for _ in range(n_funcs):
                body_size, cur = _read_u32_leb(wasm_bytes, cur)
                body_end = cur + body_size
                simd_count += _scan_code_body_simd(
                    wasm_bytes, cur, body_end, simd_breakdown
                )
                cur = body_end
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


def _compile_c_to_wasm(
    c_source: str,
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    opt_level: int = 3,
    fast_math: bool = False,
    stack_size: int = 65536,
    toolchain: WasmToolchain | None = None,
) -> tuple[bytes, str]:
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

    from loopty.fast_math import MathPolicy, c_compiler_flags

    # Delegate compiler flags to loopty.fast_math (preserves -INFINITY for reduce_max).
    math_flags = list(
        c_compiler_flags(
            MathPolicy(
                exactness="approx" if fast_math else "exact",
                target="wasm",
                allow_fma=fast_math,
                fast_transcendentals=fast_math,
                max_ulp_bound=4.0 if fast_math else 0.5,
            )
        )
    )

    with tempfile.TemporaryDirectory(prefix="loopty_wasm_") as tmpdir:
        tmp = Path(tmpdir)
        src_path = tmp / "kernels.c"
        wasm_path = tmp / "kernels.wasm"
        src_path.write_text(c_source)

        if tc.kind == "clang+wasm-ld":
            assert tc.linker is not None
            obj_path = tmp / "kernels.o"
            feat_flags = (
                [
                    "-msimd128",
                    *(["-mrelaxed-simd"] if relaxed_simd else []),
                    "-mnontrapping-fptoint",
                    "-mbulk-memory",
                    "-msign-ext",
                ]
                if simd128
                else [
                    "-mno-simd128",
                    "-mnontrapping-fptoint",
                    "-mbulk-memory",
                    "-msign-ext",
                ]
            )
            c_cmd = [
                tc.compiler,
                "--target=wasm32",
                f"-O{opt_level}",
                *feat_flags,
                "-ffreestanding",
                *math_flags,
                "-c",
                "-o",
                str(obj_path),
                str(src_path),
            ]
            r1 = subprocess.run(c_cmd, capture_output=True, text=True)
            if r1.returncode != 0:
                raise RuntimeError(
                    f"clang wasm32 compilation failed:\n{r1.stderr}\n"
                    f"--- C source ---\n{c_source}"
                )
            l_cmd = [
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
            ]
            r2 = subprocess.run(l_cmd, capture_output=True, text=True)
            if r2.returncode != 0:
                raise RuntimeError(f"wasm-ld linking failed:\n{r2.stderr}")
        elif tc.kind == "zig":
            relaxed_ext = "+relaxed_simd" if relaxed_simd else ""
            mcpu = (
                f"generic+simd128{relaxed_ext}+nontrapping_fptoint+bulk_memory+sign_ext"
                if simd128
                else "generic-simd128+nontrapping_fptoint+bulk_memory+sign_ext"
            )
            cmd = [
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
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(
                    f"zig cc wasm32 compilation failed:\n{r.stderr}\n"
                    f"--- C source ---\n{c_source}"
                )
        elif tc.kind == "emcc":
            feat_flags = (
                [
                    "-msimd128",
                    *(["-mrelaxed-simd"] if relaxed_simd else []),
                    "-mnontrapping-fptoint",
                    "-mbulk-memory",
                    "-msign-ext",
                ]
                if simd128
                else [
                    "-mno-simd128",
                    "-mnontrapping-fptoint",
                    "-mbulk-memory",
                    "-msign-ext",
                ]
            )
            cmd = [
                tc.compiler,
                f"-O{opt_level}",
                *feat_flags,
                *math_flags,
                "-sSTANDALONE_WASM=1",
                "--no-entry",
                "-Wl,--export-dynamic",
                "-Wl,--export=__heap_base",
                "-o",
                str(wasm_path),
                str(src_path),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"emcc wasm32 compilation failed:\n{r.stderr}")
        else:
            raise RuntimeError(f"unsupported toolchain kind: {tc.kind!r}")

        return wasm_path.read_bytes(), tc.kind


def _infer_fast_math(terms: Mapping[str, Any]) -> bool:
    """Allow ``-ffast-math`` when every output permits non-exact rounding."""
    from loopty.lower import allows_contraction

    return bool(terms) and all(allows_contraction(t) for t in terms.values())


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
    """Compile one or more Loopty kernels/schedules into a standalone ``.wasm`` module.

    Parameters
    ----------
    sched_or_list:
        A single ``Kernel`` or ``Schedule``, a sequence of them, or a
        ``{export_name: kernel_or_schedule}`` mapping.
    simd128:
        Enable WebAssembly SIMD128 (``v128``) vector instructions (default ``True``).
    relaxed_simd:
        Enable WebAssembly Relaxed SIMD (``i16x8.relaxed_dot_i8x16_i7x16_s``,
        ``i32x4.relaxed_dot_i8x16_i7x16_add_s``, ``f32x4.relaxed_madd``, etc.;
        supported in V8/Node/Chrome/Cloudflare Workers). Defaults to ``False``
        for portable baseline SIMD128.
    relaxed_dot_mode:
        Selects the Relaxed SIMD dot opcode for 32-element unsigned-4-bit blocks:
        ``"auto"`` (default: ``0x112`` ``i16x8.relaxed_dot`` for 32-element blocks
        and ``0x113`` ``i32x4.relaxed_dot_add`` for 64-element blocks),
        ``"i16x8"``, or ``"i32x4"``.
    opt_level:
        Optimization level ``0..3`` (default ``3``).
    fast_math:
        ``True`` enables associative/contracting math (enables SIMD128 reduction
        vectorization and hardware FMA contraction); ``False`` enforces strict
        IEEE rounding; ``None`` (default) enables it iff every bundled kernel's
        output types permit non-exact rounding (never for ``exact`` outputs).
    name:
        Optional export name when compiling a single kernel/schedule.
    stack_size:
        Wasm linear stack size in bytes (default 64 KiB).
    entry_glue:
        Optional freestanding C99 source appended after the bundled Loopty kernels
        (for example, an exported multi-kernel pipeline function that orchestrates
        the verified Loopty kernels directly inside WebAssembly without host
        trampoline crossings).
    """
    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")
    items = _normalize_bundle(sched_or_list, name=name)
    c_source, exports, terms, lowerings, kernels = _generate_bundle_c(
        items,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode,
        fast_math=fast_math,
        entry_glue=entry_glue,
    )
    use_fast_math = _infer_fast_math(terms) if fast_math is None else bool(fast_math)
    wasm_bytes, tc_kind = _compile_c_to_wasm(
        c_source,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        opt_level=opt_level,
        fast_math=use_fast_math,
        stack_size=stack_size,
    )
    info = inspect_wasm_binary(wasm_bytes)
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
        _terms=terms,
        _lowerings=lowerings,
        _kernels=kernels,
    )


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


def _bind_wasm_arguments(
    sig: WasmKernelSig,
    term: Any,
    lowering: Any,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind caller arrays/scalars + inferred dimension sizes + scratch buffers."""
    from pymbolic import evaluate

    from loopty.contract import resolve_sizes

    bound: dict[str, Any] = {}
    sizes: dict[str, int] = {}
    if term is not None:
        sizes.update(resolve_sizes(dict(term.params), supplied))

    # Populate explicitly supplied scalars/sizes first so expressions can read them.
    for p in sig.params:
        if not p.is_pointer and p.name in supplied:
            val = supplied[p.name]
            bound[p.name] = _coerce_scalar(val, p.dtype)
            if p.dtype.kind in "iu":
                sizes[p.name] = int(val)

    # Fill inferred dimension parameters.
    for p in sig.params:
        if not p.is_pointer and p.name not in bound:
            if p.name in sizes:
                bound[p.name] = _coerce_scalar(sizes[p.name], p.dtype)
            else:
                raise KeyError(
                    f"kernel {sig.name!r} missing scalar/size parameter {p.name!r}"
                )

    # Bind arrays and auto-allocate scratch temporaries or omitted outputs.
    for p in sig.params:
        if not p.is_pointer:
            continue
        if p.name in supplied:
            raw = supplied[p.name]
            if hasattr(raw, "numpy"):
                raw = raw.numpy()
            arr = np.ascontiguousarray(np.asarray(raw, dtype=p.dtype))
            bound[p.name] = arr
        elif p.is_temporary or p.is_output:
            if not p.shape_exprs:
                raise KeyError(
                    f"kernel {sig.name!r} missing array argument {p.name!r}"
                )
            shape = tuple(
                int(evaluate(ext, dict(sizes))) for ext in p.shape_exprs
            )
            bound[p.name] = np.zeros(shape, dtype=p.dtype)
        else:
            raise KeyError(
                f"kernel {sig.name!r} missing input array argument {p.name!r}"
            )
    return bound


def _coerce_scalar(value: Any, dtype: np.dtype) -> int | float:
    if dtype.kind == "f":
        return float(value)
    return int(value)


def _align_up(offset: int, align: int = 16) -> int:
    return (offset + align - 1) & ~(align - 1)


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

    import wasmtime

    config = wasmtime.Config()
    config.wasm_simd = True
    if mod.relaxed_simd and hasattr(config, "wasm_relaxed_simd"):
        config.wasm_relaxed_simd = True
    engine = wasmtime.Engine(config)
    store = wasmtime.Store(engine)
    module = wasmtime.Module(engine, mod.wasm_bytes)
    instance = wasmtime.Instance(store, module, [])
    exports = instance.exports(store)
    mem = exports["memory"]
    fn = exports[sig.name]

    heap_base = 65536
    if "__heap_base" in exports:
        heap_base = int(exports["__heap_base"].value(store))

    cursor = _align_up(heap_base, 16)
    offsets: dict[str, tuple[int, int, tuple[int, ...], np.dtype]] = {}
    call_args: list[Any] = []
    for p in sig.params:
        if p.is_pointer:
            arr: np.ndarray = bound[p.name]
            nbytes = arr.nbytes
            ptr = cursor
            cursor = _align_up(cursor + max(nbytes, 16), 16)
            offsets[p.name] = (ptr, nbytes, arr.shape, arr.dtype)
            call_args.append(ptr)
        else:
            call_args.append(bound[p.name])

    current_bytes = mem.data_len(store)
    if cursor > current_bytes:
        extra_pages = (cursor - current_bytes + 65535) // 65536
        mem.grow(store, extra_pages)

    base_ptr = mem.data_ptr(store)
    base_addr = ctypes.addressof(base_ptr.contents)
    for p in sig.params:
        if p.is_pointer:
            ptr, nbytes, _shape, _dt = offsets[p.name]
            if nbytes > 0:
                ctypes.memmove(base_addr + ptr, bound[p.name].ctypes.data, nbytes)

    for _ in range(warmup):
        fn(store, *call_args)

    t0 = time.perf_counter()
    for _ in range(iters):
        fn(store, *call_args)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)

    outputs: dict[str, np.ndarray] = {}
    for out_name in sig.outputs:
        ptr, nbytes, shape, dt = offsets[out_name]
        buf = ctypes.string_at(base_addr + ptr, nbytes)
        outputs[out_name] = np.frombuffer(buf, dtype=dt).reshape(shape).copy()
    return outputs, elapsed_ms


_NODE_RUNNER_SCRIPT = r"""
const fs = require("fs");
const meta = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const wasmBytes = fs.readFileSync(meta.wasmPath);
const inBuf = fs.readFileSync(meta.inPath);

(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const exports = instance.exports;
  const memory = exports.memory;
  const fn = exports[meta.kernel];
  if (typeof fn !== "function") {
    throw new Error("Missing Wasm export: " + meta.kernel);
  }
  const heapBase = exports.__heap_base ? Number(exports.__heap_base.value) : 65536;
  const align16 = (x) => (x + 15) & ~15;
  let cursor = align16(heapBase);

  const ptrMap = {};
  const callArgs = [];
  for (const p of meta.params) {
    if (p.isPointer) {
      const ptr = cursor;
      cursor = align16(cursor + Math.max(p.nbytes, 16));
      ptrMap[p.name] = { ptr, nbytes: p.nbytes };
      callArgs.push(ptr);
    } else if (p.wasmType === "i64") {
      callArgs.push(BigInt(p.value));
    } else {
      callArgs.push(Number(p.value));
    }
  }

  const curBytes = memory.buffer.byteLength;
  if (cursor > curBytes) {
    const pages = Math.ceil((cursor - curBytes) / 65536);
    memory.grow(pages);
  }
  const memU8 = new Uint8Array(memory.buffer);
  for (const p of meta.params) {
    if (p.isPointer && p.nbytes > 0) {
      memU8.set(inBuf.subarray(p.inOffset, p.inOffset + p.nbytes), ptrMap[p.name].ptr);
    }
  }

  const warmup = meta.warmup || 0;
  const iters = meta.iters || 1;
  for (let w = 0; w < warmup; w++) fn(...callArgs);

  const t0 = process.hrtime.bigint();
  for (let it = 0; it < iters; it++) fn(...callArgs);
  const dtNs = Number(process.hrtime.bigint() - t0);
  const meanMs = dtNs / 1e6 / iters;

  const outView = new Uint8Array(memory.buffer);
  const outChunks = [];
  for (const name of meta.outputs) {
    const info = ptrMap[name];
    outChunks.push(Buffer.from(outView.subarray(info.ptr, info.ptr + info.nbytes)));
  }
  fs.writeFileSync(meta.outPath, Buffer.concat(outChunks));
  process.stdout.write(JSON.stringify({ meanMs }));
})().catch((err) => {
  process.stderr.write(String(err && err.stack || err) + "\n");
  process.exit(1);
});
"""


def _run_with_js_runtime(
    runtime_bin: str,
    mod: WasmModule,
    sig: WasmKernelSig,
    bound: Mapping[str, Any],
    *,
    warmup: int = 0,
    iters: int = 1,
) -> tuple[dict[str, np.ndarray], float]:
    wasm_path = mod._ensure_wasm_file()
    with tempfile.TemporaryDirectory(prefix="loopty_wasm_run_") as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "in.bin"
        out_path = tmp / "out.bin"
        meta_path = tmp / "meta.json"
        runner_path = tmp / "runner.cjs"
        runner_path.write_text(_NODE_RUNNER_SCRIPT)

        in_chunks: list[bytes] = []
        in_offset = 0
        param_meta: list[dict[str, Any]] = []
        out_shapes: dict[str, tuple[tuple[int, ...], np.dtype, int]] = {}
        for p in sig.params:
            if p.is_pointer:
                arr: np.ndarray = bound[p.name]
                raw = arr.tobytes(order="C")
                param_meta.append(
                    {
                        "name": p.name,
                        "isPointer": True,
                        "wasmType": "i32",
                        "nbytes": len(raw),
                        "inOffset": in_offset,
                    }
                )
                in_chunks.append(raw)
                in_offset += len(raw)
                if p.name in sig.outputs:
                    out_shapes[p.name] = (arr.shape, arr.dtype, len(raw))
            else:
                val = bound[p.name]
                param_meta.append(
                    {
                        "name": p.name,
                        "isPointer": False,
                        "wasmType": p.wasm_type,
                        "value": str(val) if p.wasm_type == "i64" else val,
                    }
                )

        in_path.write_bytes(b"".join(in_chunks))
        meta = {
            "wasmPath": str(wasm_path),
            "inPath": str(in_path),
            "outPath": str(out_path),
            "kernel": sig.name,
            "params": param_meta,
            "outputs": list(sig.outputs),
            "warmup": warmup,
            "iters": iters,
        }
        meta_path.write_text(json.dumps(meta))

        proc = subprocess.run(
            [runtime_bin, str(runner_path), str(meta_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"WebAssembly execution via {runtime_bin!r} failed:\n{proc.stderr}"
            )
        timing = json.loads(proc.stdout.strip())
        out_bytes = out_path.read_bytes()

        outputs: dict[str, np.ndarray] = {}
        pos = 0
        for name in sig.outputs:
            shape, dt, nbytes = out_shapes[name]
            chunk = out_bytes[pos : pos + nbytes]
            pos += nbytes
            outputs[name] = np.frombuffer(chunk, dtype=dt).reshape(shape).copy()
        return outputs, float(timing["meanMs"])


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
    outputs, _ms = _run_wasm_invocation_timed(
        mod, sig, bound, warmup=0, iters=1, runtime=runtime
    )
    return outputs


# ---------------------------------------------------------------------------
# LoopyExecutor integration helper (cached by lowered kernel C source)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def _compile_cached_c(c_source: str, simd128: bool) -> bytes:
    wasm_bytes, _tc = _compile_c_to_wasm(c_source, simd128=simd128)
    return wasm_bytes


def _execute_lowered_wasm(
    lp_kernel: Any,
    lowering: Any,
    call: Mapping[str, Any],
) -> tuple[np.ndarray, ...]:
    """Compile and run a lowered Loopy kernel for ``LoopyExecutor(target='wasm')``."""
    import loopy as lp

    from loopty.isl_reading import declining

    with declining():
        raw_c = lp.generate_code_v2(lp_kernel).device_code()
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

    bound = _bind_wasm_arguments(sig, lowering.term, lowering, call)
    out_dict = _run_wasm_invocation(mod, sig, bound)
    return tuple(out_dict[name] for name in lowering.outputs)


# ---------------------------------------------------------------------------
# Zero-dependency ES Module (.mjs) & Cloudflare Worker (.worker.js) emitters
# ---------------------------------------------------------------------------


def _js_array_ctor(dtype: np.dtype) -> str:
    return _DTYPE_TO_JS_TYPED_ARRAY.get(dtype.name, "Uint8Array")


def _generate_mjs(mod: WasmModule, *, wasm_filename: str = "kernel.wasm") -> str:
    """Emit a self-contained ES module for Browser, Node.js, and Bun."""
    sig_meta = {
        name: {
            "params": [
                {
                    "name": p.name,
                    "dtype": p.dtype.name,
                    "arrayType": _js_array_ctor(p.dtype),
                    "bytesPerElement": int(p.dtype.itemsize),
                    "isPointer": p.is_pointer,
                    "isOutput": p.is_output,
                    "isTemporary": p.is_temporary,
                    "wasmType": p.wasm_type,
                }
                for p in sig.params
            ],
            "outputs": list(sig.outputs),
        }
        for name, sig in mod.exports.items()
    }
    meta_json = json.dumps(sig_meta, indent=2)

    wrapper_lines: list[str] = []
    for name, sig in mod.exports.items():
        arg_names = ", ".join(p.name for p in sig.params)
        call_exprs = ", ".join(
            f"BigInt({p.name})"
            if (not p.is_pointer and p.wasm_type == "i64")
            else p.name
            for p in sig.params
        )
        wrapper_lines.append(
            f"    {name}({arg_names}) {{ return exports.{name}({call_exprs}); }},"
        )
    wrappers_block = "\n".join(wrapper_lines)

    simd_flag = str(mod.simd128).lower()
    return f"""\
// Auto-generated by loopty.wasm
// SIMD128={simd_flag}, {mod.size_bytes} bytes, {mod.simd_opcode_count} v128 ops
// Zero-dependency ES module for Browser, Node.js, Bun, and Cloudflare Workers.

export const KERNEL_METADATA = {meta_json};

export class WasmArena {{
  constructor(memory, heapBase = 65536) {{
    this.memory = memory;
    this.heapBase = (heapBase + 15) & ~15;
    this.offset = this.heapBase;
  }}

  reset(mark = this.heapBase) {{
    this.offset = mark;
  }}

  mark() {{
    return this.offset;
  }}

  ensureCapacity(endByte) {{
    const cur = this.memory.buffer.byteLength;
    if (endByte > cur) {{
      const pages = Math.ceil((endByte - cur) / 65536);
      this.memory.grow(pages);
    }}
  }}

  allocBytes(nbytes, align = 16) {{
    const ptr = (this.offset + align - 1) & ~(align - 1);
    const end = ptr + Math.max(nbytes, align);
    this.ensureCapacity(end);
    this.offset = end;
    return ptr;
  }}

  writeTyped(typedArray) {{
    const bytes = new Uint8Array(
      typedArray.buffer,
      typedArray.byteOffset,
      typedArray.byteLength
    );
    const ptr = this.allocBytes(bytes.byteLength, 16);
    new Uint8Array(this.memory.buffer).set(bytes, ptr);
    return ptr;
  }}

  allocTyped(TypedArrayCtor, length) {{
    const nbytes = length * TypedArrayCtor.BYTES_PER_ELEMENT;
    const ptr = this.allocBytes(nbytes, 16);
    new Uint8Array(this.memory.buffer, ptr, nbytes).fill(0);
    return ptr;
  }}

  readTyped(TypedArrayCtor, ptr, length) {{
    return new TypedArrayCtor(this.memory.buffer, ptr, length).slice();
  }}
}}

const TYPED_ARRAY_CTORS = {{
  Float32Array,
  Float64Array,
  Int8Array,
  Uint8Array,
  Int16Array,
  Uint16Array,
  Int32Array,
  Uint32Array,
  BigInt64Array,
  BigUint64Array,
}};

function _wrapInstance(instance) {{
  const exports = instance.exports;
  const heapBase = exports.__heap_base ? Number(exports.__heap_base.value) : 65536;
  const arena = new WasmArena(exports.memory, heapBase);

  return {{
    instance,
    exports,
    memory: exports.memory,
    arena,
    metadata: KERNEL_METADATA,
    raw: {{
{wrappers_block}
    }},
    run(kernelName, args) {{
      const meta = KERNEL_METADATA[kernelName];
      if (!meta) throw new Error(`Unknown kernel: ${{kernelName}}`);
      const mark = arena.mark();
      try {{
        const ptrs = {{}};
        const callArgs = [];
        for (const p of meta.params) {{
          if (p.isPointer) {{
            const Ctor = TYPED_ARRAY_CTORS[p.arrayType];
            const val = args[p.name];
            if (val === undefined) {{
              throw new Error(`Missing array argument: ${{p.name}}`);
            }}
            const typed = val instanceof Ctor ? val : new Ctor(val);
            const ptr = arena.writeTyped(typed);
            ptrs[p.name] = {{ ptr, length: typed.length, Ctor }};
            callArgs.push(ptr);
          }} else {{
            const val = args[p.name];
            if (val === undefined) {{
              throw new Error(`Missing scalar argument: ${{p.name}}`);
            }}
            callArgs.push(p.wasmType === "i64" ? BigInt(val) : Number(val));
          }}
        }}
        exports[kernelName](...callArgs);
        const out = {{}};
        for (const outName of meta.outputs) {{
          const info = ptrs[outName];
          out[outName] = arena.readTyped(info.Ctor, info.ptr, info.length);
        }}
        return out;
      }} finally {{
        arena.reset(mark);
      }}
    }},
  }};
}}

export function instantiateSync(wasmModule, imports = {{}}) {{
  if (!(wasmModule instanceof WebAssembly.Module)) {{
    throw new TypeError("instantiateSync requires a compiled WebAssembly.Module");
  }}
  return _wrapInstance(new WebAssembly.Instance(wasmModule, imports));
}}

export async function instantiate(wasmSource, imports = {{}}) {{
  if (wasmSource instanceof WebAssembly.Module) {{
    return instantiateSync(wasmSource, imports);
  }}
  let instance;
  if (wasmSource instanceof ArrayBuffer || ArrayBuffer.isView(wasmSource)) {{
    const res = await WebAssembly.instantiate(wasmSource, imports);
    instance = res.instance;
  }} else if (typeof Response !== "undefined" && wasmSource instanceof Response) {{
    const res = await WebAssembly.instantiateStreaming(wasmSource, imports);
    instance = res.instance;
  }} else {{
    throw new TypeError("wasmSource must be WebAssembly.Module, bytes, or Response");
  }}
  return _wrapInstance(instance);
}}

export async function loadFromUrl(
  url = new URL("./{wasm_filename}", import.meta.url)
) {{
  if (typeof process !== "undefined" && process.versions && process.versions.node) {{
    const {{ readFile }} = await import("node:fs/promises");
    const bytes = await readFile(url);
    return instantiate(bytes);
  }}
  const resp = await fetch(url);
  return instantiate(resp);
}}

export function createWorkerHandler(wasmSource, info = {{}}) {{
  let cachedEngine = null;
  const kernels = Object.keys(KERNEL_METADATA).sort();
  const simd128 = info.simd128 ?? {simd_flag};
  const wasmBytes = info.wasmBytes ?? {mod.size_bytes};
  const simdOpcodeCount = info.simdOpcodeCount ?? {mod.simd_opcode_count};

  async function getEngine(env) {{
    if (!cachedEngine) {{
      const src = (env && env.WASM_MODULE) || wasmSource;
      if (src instanceof WebAssembly.Module) {{
        cachedEngine = instantiateSync(src);
      }} else if (src) {{
        cachedEngine = await instantiate(src);
      }} else {{
        cachedEngine = await loadFromUrl();
      }}
    }}
    return cachedEngine;
  }}

  return {{
    async fetch(request, env = {{}}, ctx = {{}}) {{
      const url = new URL(request.url);
      if (request.method === "GET" && url.pathname === "/health") {{
        const engine = await getEngine(env);
        return Response.json({{
          status: "ok",
          simd128,
          wasmBytes,
          simdOpcodeCount,
          memoryBytes: engine.memory.buffer.byteLength,
          kernels,
        }});
      }}
      if (request.method === "POST" && url.pathname === "/run") {{
        const payload = await request.json();
        const kernelName = payload.kernel;
        if (!KERNEL_METADATA[kernelName]) {{
          return Response.json(
            {{ error: `Unknown kernel '${{kernelName}}'`, kernels }},
            {{ status: 400 }}
          );
        }}
        const engine = await getEngine(env);
        const t0 = performance.now();
        const outputs = engine.run(kernelName, payload.args || {{}});
        const elapsedMs = performance.now() - t0;
        const serialized = {{}};
        for (const [k, arr] of Object.entries(outputs)) {{
          serialized[k] = Array.from(arr, (v) =>
            typeof v === "bigint" ? Number(v) : v
          );
        }}
        return Response.json({{ kernel: kernelName, elapsedMs, outputs: serialized }});
      }}
      return Response.json({{
        service: "loopty-wasm-worker",
        endpoints: ["GET /health", "POST /run"],
        kernels,
      }});
    }},
  }};
}}
"""


def _generate_worker_js(mod: WasmModule, *, wasm_filename: str = "kernel.wasm") -> str:
    """Emit a Cloudflare ``workerd`` CompiledWasm Worker script."""
    mjs_filename = Path(wasm_filename).with_suffix(".mjs").name
    simd_flag = str(mod.simd128).lower()
    return f"""\
// Auto-generated Cloudflare Worker (workerd CompiledWasm) by loopty.wasm
// Module: {wasm_filename} ({mod.size_bytes} B, SIMD128={simd_flag},
//   {mod.simd_opcode_count} v128 ops)
// Uses static CompiledWasm import + synchronous WebAssembly.Instance (zero eval).

import wasmModule from "./{wasm_filename}";
import {{ createWorkerHandler }} from "./{mjs_filename}";

export default createWorkerHandler(wasmModule);
"""
