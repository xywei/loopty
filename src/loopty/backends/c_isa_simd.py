"""Native host C SIMD lowerings: AVX-512 BF16, AVX-512 VNNI, AVX2, ARM64 SDOT.

Provides verified, portable C emitters and cached native shared-library
compilers for:

* **BF16 storage + FP32 accumulation** (``#ifdef __AVX512BF16__`` using
  ``_mm512_dpbf16_ps`` and ``_mm512_cvtne2ps_pbh`` in an ``8x32`` register-tiled
  cache-blocked microkernel, plus bit-exact portable ``uint16_t`` fallback).
* **W7A8 & Q8_0 quantized linear/GEMM/GEMV** (``#ifdef __AVX512VNNI__`` using
  ``_mm512_dpbusd_epi32`` in a ``6x4`` register-tiled microkernel,
  ``#elif defined(__ARM_FEATURE_DOTPROD)`` using ``vdotq_s32``,
  ``#elif defined(__AVX2__)``, plus exact portable C fallback).

Imports no ``loopy``, ``islpy``, or ``pyopencl`` at module import time so
``import loopty`` remains lazy.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from loopty.backends.toolchain import C_FLAGS

__all__ = [
    "CCompiledBF16Linear",
    "CCompiledQuantized",
    "CBF16LinearLowering",
    "HostCIsa",
    "PackedBF16Weights",
    "c_isa_compile_flags",
    "compile_c_bf16_linear",
    "compile_c_quantized",
    "decode_bf16_u16",
    "detect_c_bf16_linear",
    "detect_host_c_isa",
    "emit_c_bf16_linear_source",
    "emit_c_quantized_source",
    "encode_bf16_u16",
    "pack_bf16_weights",
    "preferred_c_bf16_isa",
    "preferred_c_vnni_isa",
]

_C_LIB_LOCK = threading.Lock()
_C_LIB_CACHE: dict[str, ctypes.CDLL] = {}


# ---------------------------------------------------------------------------
# Host ISA Detection & Compiler Flag Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostCIsa:
    """Detected host CPU SIMD capabilities for native C compilation."""

    arch: str
    avx2: bool = False
    fma: bool = False
    avx512f: bool = False
    avx512bw: bool = False
    avx512vl: bool = False
    avx512vnni: bool = False
    avx512bf16: bool = False
    avx512fp16: bool = False
    avx_vnni: bool = False
    arm_neon: bool = False
    arm_dotprod: bool = False
    arm_bf16: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "avx2": self.avx2,
            "fma": self.fma,
            "avx512f": self.avx512f,
            "avx512bw": self.avx512bw,
            "avx512vl": self.avx512vl,
            "avx512vnni": self.avx512vnni,
            "avx512bf16": self.avx512bf16,
            "avx512fp16": self.avx512fp16,
            "avx_vnni": self.avx_vnni,
            "arm_neon": self.arm_neon,
            "arm_dotprod": self.arm_dotprod,
            "arm_bf16": self.arm_bf16,
        }


def _read_cpu_flag_tokens() -> frozenset[str]:
    tokens: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                low = line.lower()
                if low.startswith(("flags", "features")):
                    _, _, rhs = low.partition(":")
                    tokens.update(rhs.split())
                    break
        except OSError:
            pass
    if not tokens and platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-a"], text=True, stderr=subprocess.DEVNULL, timeout=3
            ).lower()
            for line in out.splitlines():
                if "hw.optional" in line or "machdep.cpu.features" in line:
                    tokens.update(line.replace(":", " ").split())
        except Exception:
            pass
    return frozenset(tokens)


@lru_cache(maxsize=1)
def detect_host_c_isa() -> HostCIsa:
    """Detect active host CPU ISA flags for native C SIMD lowering."""
    arch = platform.machine().lower() or "unknown"
    flags = _read_cpu_flag_tokens()
    is_arm64 = arch in ("aarch64", "arm64")
    return HostCIsa(
        arch=arch,
        avx2="avx2" in flags,
        fma="fma" in flags,
        avx512f="avx512f" in flags,
        avx512bw="avx512bw" in flags,
        avx512vl="avx512vl" in flags,
        avx512vnni=("avx512_vnni" in flags or "avx512vnni" in flags),
        avx512bf16=("avx512_bf16" in flags or "avx512bf16" in flags),
        avx512fp16=("avx512_fp16" in flags or "avx512fp16" in flags),
        avx_vnni="avx_vnni" in flags,
        arm_neon=(is_arm64 or "asimd" in flags or "neon" in flags),
        arm_dotprod=(
            "asimddp" in flags
            or "dotprod" in flags
            or "hw.optional.arm.feat_dotprod" in flags
        ),
        arm_bf16=("bf16" in flags or "hw.optional.arm.feat_bf16" in flags),
    )


def preferred_c_bf16_isa(host: HostCIsa | None = None) -> str:
    """Return preferred native-C BF16 ISA label for ``host``."""
    h = detect_host_c_isa() if host is None else host
    if h.avx512f and h.avx512bf16:
        return "avx512_bf16"
    if h.arm_bf16:
        return "arm_bf16"
    return "portable"


def preferred_c_vnni_isa(host: HostCIsa | None = None) -> str:
    """Return preferred native-C INT8 dot-product ISA label for ``host``."""
    h = detect_host_c_isa() if host is None else host
    if h.avx512f and h.avx512vnni:
        return "avx512_vnni"
    if h.avx_vnni:
        return "avx_vnni"
    if h.avx2:
        return "avx2"
    if h.arm_dotprod:
        return "arm_sdot"
    return "portable"


def c_isa_compile_flags(
    *,
    native: bool = True,
    openmp: bool = True,
    fp_contract_off: bool = False,
    extra_flags: Sequence[str] = (),
) -> tuple[str, ...]:
    """Build C compiler flags for native-C BF16 / VNNI shared libraries."""
    flags: list[str] = [
        "-O3",
        "-fPIC",
        "-shared",
        *C_FLAGS,
        "-fno-trapping-math",
    ]
    if native:
        flags.append("-march=native")
    if fp_contract_off:
        flags.append("-ffp-contract=off")
    if openmp:
        flags.append("-fopenmp")
    for flag in extra_flags:
        if flag not in flags:
            flags.append(flag)
    return tuple(flags)


def _find_host_cc() -> str:
    from loopty.pipeline.arena import _find_c_compiler

    return _find_c_compiler()


def _compile_shared_c(
    source: str,
    prefix: str,
    flags: Sequence[str],
) -> tuple[ctypes.CDLL, tuple[str, ...], Path]:
    from loopty.backends.toolchain import build_flags

    cc = _find_host_cc()
    used_flags = tuple(dict.fromkeys((*flags, *build_flags(cc))))
    payload = f"{cc}\n{' '.join(used_flags)}\n{source}"
    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    cache_dir = Path(tempfile.gettempdir()) / "loopty_c_isa_simd"
    cache_dir.mkdir(parents=True, exist_ok=True)
    c_path = cache_dir / f"{prefix}_{key}.c"
    so_path = cache_dir / f"{prefix}_{key}.so"

    with _C_LIB_LOCK:
        cached = _C_LIB_CACHE.get(key)
        if cached is not None and so_path.exists():
            return cached, used_flags, so_path
        if not so_path.exists():
            c_path.write_text(source, encoding="utf-8")
            tmp_so = cache_dir / f"{prefix}_{key}_{os.getpid()}.so"
            cmd = [cc, *used_flags, str(c_path), "-o", str(tmp_so), "-lm"]
            done = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if done.returncode != 0 and "-fopenmp" in used_flags:
                # Fallback if toolchain lacks OpenMP runtime (e.g. minimal clang)
                no_omp = tuple(f for f in used_flags if f != "-fopenmp")
                cmd2 = [cc, *no_omp, str(c_path), "-o", str(tmp_so), "-lm"]
                done2 = subprocess.run(
                    cmd2, check=False, capture_output=True, text=True
                )
                if done2.returncode != 0:
                    raise RuntimeError(
                        f"C compilation failed ({' '.join(cmd2)}):\n{done2.stderr}"
                    )
                used_flags = no_omp
            elif done.returncode != 0:
                raise RuntimeError(
                    f"C compilation failed ({' '.join(cmd)}):\n{done.stderr}"
                )
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        _C_LIB_CACHE[key] = lib
        return lib, used_flags, so_path


# ---------------------------------------------------------------------------
# BF16 Bit-Exact Encoding / ISL-Proved Pair-Blocked Packing
# ---------------------------------------------------------------------------


def encode_bf16_u16(x: Any) -> np.ndarray:
    """Encode a float array to IEEE round-to-nearest-even BF16 ``uint16``."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        f32 = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    qnan = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.ascontiguousarray(np.where(is_nan, qnan, rounded).astype(np.uint16))


def decode_bf16_u16(x_u16: Any) -> np.ndarray:
    """Decode a BF16 ``uint16`` array back to ``float32``."""
    u16 = np.ascontiguousarray(np.asarray(x_u16, dtype=np.uint16))
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return np.ascontiguousarray(u32.view(np.float32))


def _bf16_pair_block_layout(nr: int = 32) -> Any:
    """ISL-proved bijective BF16-pair layout ``[n, k] -> [nb, kp, ni, ki]``."""
    from loopty.ir.layout import LayoutTransform

    class _BF16PairBlockLayout(LayoutTransform):
        def __init__(self, tile_n: int) -> None:
            self.tile_n = int(tile_n)
            isl_map = (
                f"[N_t, K_t] -> {{ [n, k] -> [nb, kp, ni, ki] : "
                f"0 <= n < {self.tile_n} * N_t and 0 <= k < 2 * K_t and "
                f"nb = floor(n / {self.tile_n}) and ni = n mod {self.tile_n} and "
                f"kp = floor(k / 2) and ki = k mod 2 }}"
            )
            packed_dom = (
                f"[N_t, K_t] -> {{ [nb, kp, ni, ki] : "
                f"0 <= nb < N_t and 0 <= kp < K_t and "
                f"0 <= ni < {self.tile_n} and 0 <= ki < 2 }}"
            )
            super().__init__(
                name=f"BF16PairBlockLayout(nr={self.tile_n}, k_pair=2)",
                isl_map=isl_map,
                packed_domain=packed_dom,
            )

        def pack(self, host_array: Any) -> np.ndarray:
            arr = np.asarray(host_array, dtype=np.uint16)
            if arr.ndim != 2:
                raise ValueError(f"expected 2D uint16 array, got shape {arr.shape}")
            n, k = arr.shape
            n_pad = (-n) % self.tile_n
            k_pad = k % 2
            if n_pad or k_pad:
                arr = np.pad(
                    arr, ((0, n_pad), (0, k_pad)), mode="constant", constant_values=0
                )
            nb = arr.shape[0] // self.tile_n
            kp = arr.shape[1] // 2
            return np.ascontiguousarray(
                arr.reshape(nb, self.tile_n, kp, 2).transpose(0, 2, 1, 3),
                dtype=np.uint16,
            )

        def unpack(self, packed_array: Any) -> np.ndarray:
            arr = np.asarray(packed_array, dtype=np.uint16)
            if arr.ndim != 4 or arr.shape[2] != self.tile_n or arr.shape[3] != 2:
                raise ValueError(
                    f"expected 4D packed array (*, *, {self.tile_n}, 2), "
                    f"got shape {arr.shape}"
                )
            nb, kp, _, _ = arr.shape
            return np.ascontiguousarray(
                arr.transpose(0, 2, 1, 3).reshape(nb * self.tile_n, kp * 2),
                dtype=np.uint16,
            )

    return _BF16PairBlockLayout(nr)


@dataclass(frozen=True)
class PackedBF16Weights:
    """Offline-packed BF16 weights in ``(N_blocks, K2, 32, 2)`` VNNI-pair layout."""

    w_bf16: np.ndarray
    orig_shape: tuple[int, int]
    layout: Any
    nr: int = 32
    transposed: bool = False

    @property
    def nbytes(self) -> int:
        return int(self.w_bf16.nbytes)

    def dequantize(self) -> np.ndarray:
        """Decode packed BF16 weights back to 2D ``float32`` in ``orig_shape``."""
        unpacked = self.layout.unpack(self.w_bf16)
        n_rows, k_cols = (
            (self.orig_shape[1], self.orig_shape[0])
            if self.transposed
            else self.orig_shape
        )
        trimmed = unpacked[:n_rows, :k_cols]
        f32 = decode_bf16_u16(trimmed)
        if self.transposed:
            return np.ascontiguousarray(f32.T)
        return np.ascontiguousarray(f32)


def pack_bf16_weights(
    w: Any, *, nr: int = 32, transposed: bool = False
) -> PackedBF16Weights:
    """Convert and pack 2D weight matrix ``(N, K)`` (or ``(K, N)``) to BF16 pairs."""
    arr = np.asarray(w)
    if arr.ndim != 2:
        raise ValueError(f"pack_bf16_weights expects a 2D array, got shape {arr.shape}")
    orig_shape = (int(arr.shape[0]), int(arr.shape[1]))
    w_nk = arr.T if transposed else arr
    w_u16 = (
        np.ascontiguousarray(w_nk, dtype=np.uint16)
        if w_nk.dtype == np.uint16
        else encode_bf16_u16(w_nk)
    )
    layout = _bf16_pair_block_layout(nr)
    return PackedBF16Weights(
        w_bf16=layout.pack(w_u16),
        orig_shape=orig_shape,
        layout=layout,
        nr=nr,
        transposed=transposed,
    )


# ---------------------------------------------------------------------------
# BF16 Linear/GEMM Pattern Detection & Native-C AVX-512 Emitter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CBF16LinearLowering:
    """Verified native-C AVX-512 BF16 linear/GEMM/GEMV lowering descriptor."""

    fn_name: str
    act_name: str
    weight_name: str
    out_name: str
    bias_name: str | None
    is_batched: bool
    weight_transposed: bool
    round_out_bf16: bool
    bias_bf16: bool
    param_order: tuple[str, ...]
    certificate: Any


def detect_c_bf16_linear(
    term: Any,
    arr_specs: Mapping[str, Any],
    accum_spec: Any,
) -> CBF16LinearLowering | None:
    """Detect dense linear/GEMM/GEMV eligible for native-C AVX-512 BF16 lowering.

    Enforces the permanent default-deny TCB domain-contract gate before
    accepting any specialized template. Returns ``None`` if the kernel is not a
    dense linear/GEMM/GEMV or fails the TCB gate (caller falls back safely).
    """
    if getattr(accum_spec, "storage_fmt", None) != "fp32":
        return None

    from loopty.ir.term import ArrType
    from loopty.schedule.quantize import _analyze_linear_kernel
    from loopty.verify.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    try:
        cert = verify_template_domain_contract(
            term,
            template_name=f"c_avx512_bf16:{term.name}",
            supported_masks=("dense",),
            allow_guards=False,
        )
    except UnsupportedTemplateLowering:
        return None

    # Candidate 2D array parameters that could act as the weight matrix.
    cand_2d = [
        name
        for name, typ in term.params
        if isinstance(typ, ArrType) and typ.ndim == 2
    ]
    pattern = None
    # Prefer non-transposed weight (e.g. ml.linear's w[o, j]) when both are 2D
    for cand in reversed(cand_2d):
        try:
            pat = _analyze_linear_kernel(term, cand)
        except ValueError:
            continue
        if not pat.weight_transposed:
            pattern = pat
            break
        if pattern is None:
            pattern = pat
    if pattern is None:
        return None

    x_spec = arr_specs.get(pattern.act_name)
    w_spec = arr_specs.get(pattern.weight_name)
    out_spec = arr_specs.get(pattern.out_name)
    if (
        getattr(x_spec, "storage_fmt", None) != "bf16"
        or getattr(w_spec, "storage_fmt", None) != "bf16"
        or out_spec is None
    ):
        return None

    round_out_bf16 = getattr(out_spec, "storage_fmt", None) == "bf16"
    bias_spec = arr_specs.get(pattern.bias_name) if pattern.bias_name else None
    bias_bf16 = getattr(bias_spec, "storage_fmt", None) == "bf16"
    param_order = tuple(name for name, _ in term.params)
    return CBF16LinearLowering(
        fn_name=f"{term.name}_bf16_c",
        act_name=pattern.act_name,
        weight_name=pattern.weight_name,
        out_name=pattern.out_name,
        bias_name=pattern.bias_name,
        is_batched=pattern.is_batched,
        weight_transposed=pattern.weight_transposed,
        round_out_bf16=round_out_bf16,
        bias_bf16=bias_bf16,
        param_order=param_order,
        certificate=cert,
    )


_C_BF16_COMMON_HELPERS = r"""\
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__AVX512BF16__) && defined(__AVX512F__)
#include <immintrin.h>
#endif

static inline uint16_t loopty_f32_to_bf16_rne(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return (uint16_t)((u >> 16) | 0x0040u);
  }
  uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

static inline float loopty_bf16_to_f32(uint16_t h) {
  uint32_t u = ((uint32_t)h) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline float loopty_round_f32_bf16(float x) {
  return loopty_bf16_to_f32(loopty_f32_to_bf16_rne(x));
}

#if defined(__AVX512BF16__) && defined(__AVX512F__)
static inline __m512bh loopty_load_m512bh(uint16_t const *ptr) {
  __m512i vi = _mm512_loadu_si512((void const *)ptr);
  __m512bh vb;
  memcpy(&vb, &vi, sizeof(vb));
  return vb;
}

static inline __m512bh loopty_bcast_bf16pair(uint16_t const *ptr) {
  uint32_t pair;
  memcpy(&pair, ptr, sizeof(pair));
  __m512i vi = _mm512_set1_epi32((int32_t)pair);
  __m512bh vb;
  memcpy(&vb, &vi, sizeof(vb));
  return vb;
}

static inline __m512 loopty_round_m512_bf16(__m512 v) {
  __m256bh bh = _mm512_cvtneps_pbh(v);
  __m256i u16;
  memcpy(&u16, &bh, sizeof(u16));
  __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
  return _mm512_castsi512_ps(u32);
}

static inline void loopty_avx512_bf16_micro_8x32(
    int64_t k2,
    uint16_t const *__restrict__ a_panel,
    int64_t lda_u16,
    uint16_t const *__restrict__ b_panel,
    float *__restrict__ c_ptr,
    int64_t ldc,
    int accumulate) {
  __m512 c00, c01, c10, c11, c20, c21, c30, c31;
  __m512 c40, c41, c50, c51, c60, c61, c70, c71;
  if (accumulate) {
    c00 = _mm512_loadu_ps(c_ptr + 0 * ldc);
    c01 = _mm512_loadu_ps(c_ptr + 0 * ldc + 16);
    c10 = _mm512_loadu_ps(c_ptr + 1 * ldc);
    c11 = _mm512_loadu_ps(c_ptr + 1 * ldc + 16);
    c20 = _mm512_loadu_ps(c_ptr + 2 * ldc);
    c21 = _mm512_loadu_ps(c_ptr + 2 * ldc + 16);
    c30 = _mm512_loadu_ps(c_ptr + 3 * ldc);
    c31 = _mm512_loadu_ps(c_ptr + 3 * ldc + 16);
    c40 = _mm512_loadu_ps(c_ptr + 4 * ldc);
    c41 = _mm512_loadu_ps(c_ptr + 4 * ldc + 16);
    c50 = _mm512_loadu_ps(c_ptr + 5 * ldc);
    c51 = _mm512_loadu_ps(c_ptr + 5 * ldc + 16);
    c60 = _mm512_loadu_ps(c_ptr + 6 * ldc);
    c61 = _mm512_loadu_ps(c_ptr + 6 * ldc + 16);
    c70 = _mm512_loadu_ps(c_ptr + 7 * ldc);
    c71 = _mm512_loadu_ps(c_ptr + 7 * ldc + 16);
  } else {
    c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
    c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
    c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
    c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
    c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
    c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
    c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
    c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
  }
  uint16_t const *a0 = a_panel + 0 * lda_u16;
  uint16_t const *a1 = a_panel + 1 * lda_u16;
  uint16_t const *a2 = a_panel + 2 * lda_u16;
  uint16_t const *a3 = a_panel + 3 * lda_u16;
  uint16_t const *a4 = a_panel + 4 * lda_u16;
  uint16_t const *a5 = a_panel + 5 * lda_u16;
  uint16_t const *a6 = a_panel + 6 * lda_u16;
  uint16_t const *a7 = a_panel + 7 * lda_u16;
  uint16_t const *bp = b_panel;
  for (int64_t kp = 0; kp < k2; ++kp) {
    __m512bh b0 = loopty_load_m512bh(bp);
    __m512bh b1 = loopty_load_m512bh(bp + 32);
    bp += 64;
    __m512bh av;
    av = loopty_bcast_bf16pair(a0 + kp * 2);
    c00 = _mm512_dpbf16_ps(c00, av, b0); c01 = _mm512_dpbf16_ps(c01, av, b1);
    av = loopty_bcast_bf16pair(a1 + kp * 2);
    c10 = _mm512_dpbf16_ps(c10, av, b0); c11 = _mm512_dpbf16_ps(c11, av, b1);
    av = loopty_bcast_bf16pair(a2 + kp * 2);
    c20 = _mm512_dpbf16_ps(c20, av, b0); c21 = _mm512_dpbf16_ps(c21, av, b1);
    av = loopty_bcast_bf16pair(a3 + kp * 2);
    c30 = _mm512_dpbf16_ps(c30, av, b0); c31 = _mm512_dpbf16_ps(c31, av, b1);
    av = loopty_bcast_bf16pair(a4 + kp * 2);
    c40 = _mm512_dpbf16_ps(c40, av, b0); c41 = _mm512_dpbf16_ps(c41, av, b1);
    av = loopty_bcast_bf16pair(a5 + kp * 2);
    c50 = _mm512_dpbf16_ps(c50, av, b0); c51 = _mm512_dpbf16_ps(c51, av, b1);
    av = loopty_bcast_bf16pair(a6 + kp * 2);
    c60 = _mm512_dpbf16_ps(c60, av, b0); c61 = _mm512_dpbf16_ps(c61, av, b1);
    av = loopty_bcast_bf16pair(a7 + kp * 2);
    c70 = _mm512_dpbf16_ps(c70, av, b0); c71 = _mm512_dpbf16_ps(c71, av, b1);
  }
  _mm512_storeu_ps(c_ptr + 0 * ldc, c00); _mm512_storeu_ps(c_ptr + 0 * ldc + 16, c01);
  _mm512_storeu_ps(c_ptr + 1 * ldc, c10); _mm512_storeu_ps(c_ptr + 1 * ldc + 16, c11);
  _mm512_storeu_ps(c_ptr + 2 * ldc, c20); _mm512_storeu_ps(c_ptr + 2 * ldc + 16, c21);
  _mm512_storeu_ps(c_ptr + 3 * ldc, c30); _mm512_storeu_ps(c_ptr + 3 * ldc + 16, c31);
  _mm512_storeu_ps(c_ptr + 4 * ldc, c40); _mm512_storeu_ps(c_ptr + 4 * ldc + 16, c41);
  _mm512_storeu_ps(c_ptr + 5 * ldc, c50); _mm512_storeu_ps(c_ptr + 5 * ldc + 16, c51);
  _mm512_storeu_ps(c_ptr + 6 * ldc, c60); _mm512_storeu_ps(c_ptr + 6 * ldc + 16, c61);
  _mm512_storeu_ps(c_ptr + 7 * ldc, c70); _mm512_storeu_ps(c_ptr + 7 * ldc + 16, c71);
}

static inline void loopty_avx512_bf16_micro_tail(
    int64_t mr,
    int64_t nr,
    int64_t k2,
    uint16_t const *__restrict__ a_panel,
    int64_t lda_u16,
    uint16_t const *__restrict__ b_panel,
    float *__restrict__ c_ptr,
    int64_t ldc,
    int accumulate) {
  __mmask16 m0 = (nr >= 16) ? (__mmask16)0xffffu : (__mmask16)((1u << nr) - 1u);
  __mmask16 m1 = (nr > 16) ? (__mmask16)((1u << (nr - 16)) - 1u) : (__mmask16)0u;
  for (int64_t r = 0; r < mr; ++r) {
    __m512 c0 = accumulate
        ? _mm512_maskz_loadu_ps(m0, c_ptr + r * ldc) : _mm512_setzero_ps();
    __m512 c1 = (accumulate && m1)
        ? _mm512_maskz_loadu_ps(m1, c_ptr + r * ldc + 16) : _mm512_setzero_ps();
    uint16_t const *ar = a_panel + r * lda_u16;
    uint16_t const *bp = b_panel;
    for (int64_t kp = 0; kp < k2; ++kp) {
      __m512bh b0 = loopty_load_m512bh(bp);
      __m512bh b1 = loopty_load_m512bh(bp + 32);
      bp += 64;
      __m512bh av = loopty_bcast_bf16pair(ar + kp * 2);
      c0 = _mm512_dpbf16_ps(c0, av, b0);
      if (m1) c1 = _mm512_dpbf16_ps(c1, av, b1);
    }
    _mm512_mask_storeu_ps(c_ptr + r * ldc, m0, c0);
    if (m1) _mm512_mask_storeu_ps(c_ptr + r * ldc + 16, m1, c1);
  }
}
#endif

static void loopty_c_bf16_gemm_packed_core(
    int64_t M,
    int64_t N,
    int64_t K,
    uint16_t const *__restrict__ a_bf16,
    int64_t lda_u16,
    uint16_t const *__restrict__ b_packed,
    float const *__restrict__ bias,
    float *__restrict__ out,
    int round_out_bf16) {
  if (M <= 0 || N <= 0) return;
  int64_t k2 = (K + 1) / 2;
  int64_t n_blocks = (N + 31) / 32;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
  int64_t const MB = 32;
  int64_t const KB2 = 256; /* 256 pairs = 512 bf16 = 32 KiB per 32-col B panel */
  int64_t m_tiles = (M + MB - 1) / MB;
  int64_t total_tiles = m_tiles * n_blocks;
  #pragma omp parallel for schedule(static) if (total_tiles >= 2 && M * N * K >= 65536)
  for (int64_t tile = 0; tile < total_tiles; ++tile) {
    int64_t mt = tile / n_blocks;
    int64_t nb = tile % n_blocks;
    int64_t m0 = mt * MB;
    int64_t m_end = (m0 + MB < M) ? (m0 + MB) : M;
    int64_t n0 = nb * 32;
    int64_t nr = (n0 + 32 <= N) ? 32 : (N - n0);
    uint16_t const *b_base = b_packed + (size_t)nb * (size_t)k2 * 64u;
    if (k2 == 0) {
      for (int64_t r = m0; r < m_end; ++r) {
        for (int64_t c = 0; c < nr; ++c) {
          float v = bias ? bias[n0 + c] : 0.0f;
          out[r * N + n0 + c] = round_out_bf16 ? loopty_round_f32_bf16(v) : v;
        }
      }
      continue;
    }
    for (int64_t kp0 = 0; kp0 < k2; kp0 += KB2) {
      int64_t kp_len = (kp0 + KB2 <= k2) ? KB2 : (k2 - kp0);
      int acc = (kp0 > 0) ? 1 : 0;
      uint16_t const *bp = b_base + (size_t)kp0 * 64u;
      int64_t r = m0;
      if (nr == 32) {
        for (; r + 8 <= m_end; r += 8) {
          loopty_avx512_bf16_micro_8x32(
              kp_len, a_bf16 + r * lda_u16 + kp0 * 2, lda_u16,
              bp, out + r * N + n0, N, acc);
        }
      }
      if (r < m_end) {
        loopty_avx512_bf16_micro_tail(
            m_end - r, nr, kp_len, a_bf16 + r * lda_u16 + kp0 * 2, lda_u16,
            bp, out + r * N + n0, N, acc);
      }
    }
    if (bias || round_out_bf16) {
      __mmask16 m0_k = (nr >= 16) ? (__mmask16)0xffffu : (__mmask16)((1u << nr) - 1u);
      __mmask16 m1_k = (nr > 16) ? (__mmask16)((1u << (nr - 16)) - 1u) : (__mmask16)0u;
      __m512 bv0 = bias
          ? _mm512_maskz_loadu_ps(m0_k, bias + n0) : _mm512_setzero_ps();
      __m512 bv1 = (bias && m1_k)
          ? _mm512_maskz_loadu_ps(m1_k, bias + n0 + 16) : _mm512_setzero_ps();
      for (int64_t r = m0; r < m_end; ++r) {
        float *cp = out + r * N + n0;
        __m512 v0 = _mm512_maskz_loadu_ps(m0_k, cp);
        if (bias) v0 = _mm512_add_ps(v0, bv0);
        if (round_out_bf16) v0 = loopty_round_m512_bf16(v0);
        _mm512_mask_storeu_ps(cp, m0_k, v0);
        if (m1_k) {
          __m512 v1 = _mm512_maskz_loadu_ps(m1_k, cp + 16);
          if (bias) v1 = _mm512_add_ps(v1, bv1);
          if (round_out_bf16) v1 = loopty_round_m512_bf16(v1);
          _mm512_mask_storeu_ps(cp + 16, m1_k, v1);
        }
      }
    }
  }
#else
  /* Portable exact uint16 BF16 -> FP32 shift fallback (zero AVX-512 required). */
  #pragma omp parallel for schedule(static) if (M * n_blocks >= 4 && M * N * K >= 32768)
  for (int64_t r = 0; r < M; ++r) {
    uint16_t const *ar = a_bf16 + r * lda_u16;
    float *cr = out + r * N;
    for (int64_t nb = 0; nb < n_blocks; ++nb) {
      int64_t n0 = nb * 32;
      int64_t nr = (n0 + 32 <= N) ? 32 : (N - n0);
      uint16_t const *b_base = b_packed + (size_t)nb * (size_t)k2 * 64u;
      float acc[32];
      for (int64_t c = 0; c < nr; ++c) {
        acc[c] = 0.0f;
      }
      for (int64_t kp = 0; kp < k2; ++kp) {
        float a0 = loopty_bf16_to_f32(ar[kp * 2]);
        float a1 = loopty_bf16_to_f32(ar[kp * 2 + 1]);
        uint16_t const *bp = b_base + (size_t)kp * 64u;
        for (int64_t c = 0; c < nr; ++c) {
          float b0 = loopty_bf16_to_f32(bp[c * 2]);
          float b1 = loopty_bf16_to_f32(bp[c * 2 + 1]);
          acc[c] += a0 * b0 + a1 * b1;
        }
      }
      for (int64_t c = 0; c < nr; ++c) {
        float v = bias ? (bias[n0 + c] + acc[c]) : acc[c];
        cr[n0 + c] = round_out_bf16 ? loopty_round_f32_bf16(v) : v;
      }
    }
  }
#endif
}

static void loopty_c_pack_f32_to_bf16_a(
    int64_t M, int64_t K, float const *__restrict__ x, uint16_t *__restrict__ a_bf16) {
  int64_t k_even = (K + 1) & ~((int64_t)1);
  #pragma omp parallel for schedule(static) if (M * K >= 65536)
  for (int64_t r = 0; r < M; ++r) {
    float const *xr = x + r * K;
    uint16_t *ar = a_bf16 + r * k_even;
    int64_t j = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    for (; j + 32 <= K; j += 32) {
      __m512 lo = _mm512_loadu_ps(xr + j);
      __m512 hi = _mm512_loadu_ps(xr + j + 16);
      __m512bh packed = _mm512_cvtne2ps_pbh(hi, lo);
      __m512i pi;
      memcpy(&pi, &packed, sizeof(pi));
      _mm512_storeu_si512((void *)(ar + j), pi);
    }
#endif
    for (; j < K; ++j) {
      ar[j] = loopty_f32_to_bf16_rne(xr[j]);
    }
    if (k_even > K) {
      ar[K] = 0u;
    }
  }
}

static void loopty_c_pack_f32_to_bf16_b(
    int64_t N, int64_t K, int transposed,
    float const *__restrict__ w, uint16_t *__restrict__ b_packed) {
  int64_t k2 = (K + 1) / 2;
  int64_t n_blocks = (N + 31) / 32;
  #pragma omp parallel for schedule(static) if (N * K >= 65536)
  for (int64_t nb = 0; nb < n_blocks; ++nb) {
    int64_t n0 = nb * 32;
    int64_t nr = (n0 + 32 <= N) ? 32 : (N - n0);
    uint16_t *b_base = b_packed + (size_t)nb * (size_t)k2 * 64u;
    for (int64_t kp = 0; kp < k2; ++kp) {
      int64_t k0 = kp * 2;
      int64_t k1 = k0 + 1;
      uint16_t *bp = b_base + (size_t)kp * 64u;
      for (int64_t c = 0; c < nr; ++c) {
        int64_t col = n0 + c;
        float v0 = transposed ? w[k0 * N + col] : w[col * K + k0];
        float v1 = (k1 < K) ? (transposed ? w[k1 * N + col] : w[col * K + k1]) : 0.0f;
        bp[c * 2] = loopty_f32_to_bf16_rne(v0);
        bp[c * 2 + 1] = (k1 < K) ? loopty_f32_to_bf16_rne(v1) : 0u;
      }
      for (int64_t c = nr; c < 32; ++c) {
        bp[c * 2] = 0u;
        bp[c * 2 + 1] = 0u;
      }
    }
  }
}
"""


def emit_c_bf16_linear_source(lowering: CBF16LinearLowering) -> str:
    """Emit portable + AVX-512 BF16 (``_mm512_dpbf16_ps``) C source."""
    fn = lowering.fn_name
    trans = 1 if lowering.weight_transposed else 0
    rnd_out = 1 if lowering.round_out_bf16 else 0
    cert_tmpl = lowering.certificate.template_name
    cert_mask = lowering.certificate.matched_mask
    return f"""\
/* Loopty verified native-C AVX-512 BF16 (vdpbf16ps) + portable fallback kernel.
 * TCB domain contract: {cert_tmpl} (mask={cert_mask})
 */
{_C_BF16_COMMON_HELPERS}

void {fn}_bf16_packed(
    int64_t M,
    int64_t N,
    int64_t K,
    uint16_t const *__restrict__ x_bf16,
    int64_t ldx_u16,
    uint16_t const *__restrict__ w_bf16_packed,
    float const *__restrict__ bias,
    float *__restrict__ out) {{
  loopty_c_bf16_gemm_packed_core(
      M, N, K, x_bf16, ldx_u16, w_bf16_packed, bias, out, {rnd_out});
}}

void {fn}_f32_wpacked(
    int64_t M,
    int64_t N,
    int64_t K,
    float const *__restrict__ x,
    uint16_t const *__restrict__ w_bf16_packed,
    float const *__restrict__ bias,
    float *__restrict__ out) {{
  if (M <= 0 || N <= 0) return;
  int64_t k_even = (K + 1) & ~((int64_t)1);
  size_t a_bytes = (size_t)M * (size_t)(k_even > 0 ? k_even : 2) * sizeof(uint16_t);
  uint16_t *a_bf16 = (uint16_t *)malloc(a_bytes);
  if (!a_bf16) return;
  loopty_c_pack_f32_to_bf16_a(M, K, x, a_bf16);
  loopty_c_bf16_gemm_packed_core(
      M, N, K, a_bf16, k_even, w_bf16_packed, bias, out, {rnd_out});
  free(a_bf16);
}}

void {fn}(
    int64_t M,
    int64_t N,
    int64_t K,
    float const *__restrict__ x,
    float const *__restrict__ w,
    float const *__restrict__ bias,
    float *__restrict__ out) {{
  if (M <= 0 || N <= 0) return;
  int64_t k_even = (K + 1) & ~((int64_t)1);
  int64_t k2 = (K + 1) / 2;
  int64_t n_blocks = (N + 31) / 32;
  size_t a_bytes = (size_t)M * (size_t)(k_even > 0 ? k_even : 2) * sizeof(uint16_t);
  size_t b_bytes = (size_t)n_blocks * (size_t)(k2 > 0 ? k2 : 1)
      * 64u * sizeof(uint16_t);
  uint16_t *a_bf16 = (uint16_t *)malloc(a_bytes);
  uint16_t *b_packed = (uint16_t *)malloc(b_bytes);
  if (!a_bf16 || !b_packed) {{
    free(a_bf16);
    free(b_packed);
    return;
  }}
  loopty_c_pack_f32_to_bf16_a(M, K, x, a_bf16);
  loopty_c_pack_f32_to_bf16_b(N, K, {trans}, w, b_packed);
  loopty_c_bf16_gemm_packed_core(
      M, N, K, a_bf16, k_even, b_packed, bias, out, {rnd_out});
  free(a_bf16);
  free(b_packed);
}}
"""


class CCompiledBF16Linear:
    """Compiled native-C AVX-512 BF16 / portable linear callable."""

    def __init__(
        self,
        lowering: CBF16LinearLowering,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> None:
        self.lowering = lowering
        self.c_source = emit_c_bf16_linear_source(lowering)
        flags = c_isa_compile_flags(
            native=native, openmp=openmp, extra_flags=extra_flags
        )
        lib, used_flags, so_path = _compile_shared_c(
            self.c_source, lowering.fn_name, flags
        )
        self._lib = lib
        self.compile_flags = used_flags
        self.so_path = so_path
        self.native = native

        vp = ctypes.c_void_p
        i64 = ctypes.c_int64
        fn_f32 = getattr(lib, lowering.fn_name)
        fn_f32.argtypes = [i64, i64, i64, vp, vp, vp, vp]
        fn_f32.restype = None
        self._fn_f32 = fn_f32

        fn_packed = getattr(lib, f"{lowering.fn_name}_bf16_packed")
        fn_packed.argtypes = [i64, i64, i64, vp, i64, vp, vp, vp]
        fn_packed.restype = None
        self._fn_packed = fn_packed

        fn_f32_wp = getattr(lib, f"{lowering.fn_name}_f32_wpacked")
        fn_f32_wp.argtypes = [i64, i64, i64, vp, vp, vp, vp]
        fn_f32_wp.restype = None
        self._fn_f32_wp = fn_f32_wp

    def pack_weights(self, w: Any) -> PackedBF16Weights:
        return pack_bf16_weights(w, nr=32, transposed=self.lowering.weight_transposed)

    def encode_activations(self, x: Any) -> np.ndarray:
        """Encode 1D/2D activations into even-K-padded BF16 ``uint16``."""
        arr = np.asarray(x)
        u16 = (
            np.ascontiguousarray(arr, dtype=np.uint16)
            if arr.dtype == np.uint16
            else encode_bf16_u16(arr)
        )
        if u16.ndim == 1:
            u16 = u16.reshape(1, -1)
        if u16.shape[-1] % 2 != 0:
            u16 = np.ascontiguousarray(
                np.pad(u16, ((0, 0), (0, 1)), mode="constant", constant_values=0),
                dtype=np.uint16,
            )
        return u16

    def run_packed(
        self,
        x: np.ndarray,
        w_packed: PackedBF16Weights,
        *,
        bias: np.ndarray | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Execute directly on pre-packed BF16 weights (zero weight-pack overhead)."""
        n_rows, k_cols = (
            (w_packed.orig_shape[1], w_packed.orig_shape[0])
            if w_packed.transposed
            else w_packed.orig_shape
        )
        is_1d = x.ndim == 1
        m_rows = 1 if is_1d else int(x.shape[0])
        out_shape = (n_rows,) if is_1d else (m_rows, n_rows)
        if out is None:
            out_arr = np.empty(out_shape, dtype=np.float32)
        else:
            out_arr = out
        work_out = (
            out_arr
            if (out_arr.dtype == np.float32 and out_arr.flags.c_contiguous)
            else np.empty(out_shape, dtype=np.float32)
        )
        b_c = (
            None
            if bias is None
            else np.ascontiguousarray(bias, dtype=np.float32)
        )
        b_ptr = ctypes.c_void_p(0) if b_c is None else ctypes.c_void_p(b_c.ctypes.data)
        if x.dtype == np.uint16:
            x2 = x.reshape(1, -1) if is_1d else x
            if x2.shape[1] < ((k_cols + 1) & ~1) or not x2.flags.c_contiguous:
                x2 = self.encode_activations(x2)
            self._fn_packed(
                m_rows,
                n_rows,
                k_cols,
                ctypes.c_void_p(x2.ctypes.data),
                int(x2.shape[1]),
                ctypes.c_void_p(w_packed.w_bf16.ctypes.data),
                b_ptr,
                ctypes.c_void_p(work_out.ctypes.data),
            )
        else:
            x_f32 = np.ascontiguousarray(x, dtype=np.float32)
            self._fn_f32_wp(
                m_rows,
                n_rows,
                k_cols,
                ctypes.c_void_p(x_f32.ctypes.data),
                ctypes.c_void_p(w_packed.w_bf16.ctypes.data),
                b_ptr,
                ctypes.c_void_p(work_out.ctypes.data),
            )
        if work_out is not out_arr:
            out_arr[...] = work_out.astype(out_arr.dtype, copy=False)
        return out_arr

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        low = self.lowering
        bound = dict(zip(low.param_order, args, strict=False))
        bound.update(kwargs)

        x_raw = bound[low.act_name]
        w_raw = bound[low.weight_name]
        out_raw = bound[low.out_name]
        b_raw = bound.get(low.bias_name) if low.bias_name is not None else None

        if hasattr(x_raw, "numpy"):
            x_raw = x_raw.numpy()
        if hasattr(out_raw, "numpy"):
            out_raw = out_raw.numpy()
        if b_raw is not None and hasattr(b_raw, "numpy"):
            b_raw = b_raw.numpy()

        if isinstance(w_raw, PackedBF16Weights):
            self.run_packed(
                np.asarray(x_raw), w_raw, bias=b_raw, out=out_raw
            )
            return {low.out_name: out_raw}

        if hasattr(w_raw, "numpy"):
            w_raw = w_raw.numpy()
        x_arr = np.asarray(x_raw)
        w_arr = np.asarray(w_raw)
        b_f32 = (
            None
            if b_raw is None
            else np.ascontiguousarray(b_raw, dtype=np.float32)
        )
        b_ptr = (
            ctypes.c_void_p(0)
            if b_f32 is None
            else ctypes.c_void_p(b_f32.ctypes.data)
        )

        m_rows = int(x_arr.shape[0]) if low.is_batched else 1
        if low.weight_transposed:
            k_cols, n_rows = int(w_arr.shape[0]), int(w_arr.shape[1])
        else:
            n_rows, k_cols = int(w_arr.shape[0]), int(w_arr.shape[1])

        work_out = (
            out_raw
            if (out_raw.dtype == np.float32 and out_raw.flags.c_contiguous)
            else np.empty(out_raw.shape, dtype=np.float32)
        )
        x_f32 = np.ascontiguousarray(x_arr, dtype=np.float32)
        w_f32 = np.ascontiguousarray(w_arr, dtype=np.float32)
        self._fn_f32(
            m_rows,
            n_rows,
            k_cols,
            ctypes.c_void_p(x_f32.ctypes.data),
            ctypes.c_void_p(w_f32.ctypes.data),
            b_ptr,
            ctypes.c_void_p(work_out.ctypes.data),
        )
        if work_out is not out_raw:
            out_raw[...] = work_out.astype(out_raw.dtype, copy=False)
        return {low.out_name: out_raw}


def compile_c_bf16_linear(
    lowering: CBF16LinearLowering,
    *,
    native: bool = True,
    openmp: bool = True,
    extra_flags: Sequence[str] = (),
) -> CCompiledBF16Linear:
    """Compile a verified :class:`CBF16LinearLowering` into a native C callable."""
    return CCompiledBF16Linear(
        lowering, native=native, openmp=openmp, extra_flags=extra_flags
    )


# ---------------------------------------------------------------------------
# Native-C AVX-512 VNNI (vpdpbusd) / AVX2 / ARM64 SDOT (vdotq_s32) Emitters
# ---------------------------------------------------------------------------

_C_VNNI_PREAMBLE = r"""\
#include <stdint.h>
#include <stddef.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
static inline __m128i loopty_avx512_hsum4x4_epi32(__m512i v) {
  __m512i s1 = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
  __m512i s2 = _mm512_add_epi32(s1, _mm512_shuffle_epi32(s1, _MM_SHUFFLE(1, 0, 3, 2)));
  __m512i idx = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 8, 4, 0);
  return _mm512_castsi512_si128(_mm512_permutexvar_epi32(idx, s2));
}

static inline void loopty_avx512_w7a8_epilogue4(
    __m512i acc,
    int32_t x_sum_val,
    float x_scale_val,
    float const *__restrict__ w_scale_t,
    float const *__restrict__ bias_t,
    float *__restrict__ out_pt) {
  __m128i hs = loopty_avx512_hsum4x4_epi32(acc);
  __m128i iv = _mm_sub_epi32(hs, _mm_set1_epi32(64 * x_sum_val));
  __m128 ws = _mm_loadu_ps(w_scale_t);
  __m128 sc = _mm_mul_ps(ws, _mm_set1_ps(x_scale_val));
  __m256d dv = _mm256_cvtepi32_pd(iv);
  __m256d dsc = _mm256_cvtps_pd(sc);
  __m256d prod = _mm256_mul_pd(dsc, dv);
  __m256d res_d = bias_t
      ? _mm256_add_pd(_mm256_cvtps_pd(_mm_loadu_ps(bias_t)), prod) : prod;
  _mm_storeu_ps(out_pt, _mm256_cvtpd_ps(res_d));
}
#elif defined(__AVX2__)
static inline int32_t loopty_avx2_hsum_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  return _mm_cvtsi128_si32(s);
}

static inline int32_t loopty_avx2_hsum128_epi32(__m128i v) {
  __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  return _mm_cvtsi128_si32(s);
}
#endif
"""


def _emit_c_w7a8_r4k16_body(fn_name: str, *, batched: bool) -> str:
    """Emit W7A8 (m4, nk, 4, 16) kernel across AVX-512 VNNI, AVX2, SDOT, scalar."""
    if batched:
        return f"""\
void {fn_name}(
    int64_t m4,
    int64_t nk,
    int64_t nt,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    int32_t const *__restrict__ x_sum,
    float *__restrict__ out) {{
  if (m4 <= 0 || nt <= 0) return;
  size_t const out_stride = (size_t)m4 * 4u;
  size_t const x_stride = (size_t)nk * 16u;
  size_t const w_tile_stride = (size_t)nk * 64u;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  int64_t const PB = 48;
  int64_t const TB = 4;
  int64_t p_blocks = (nt + PB - 1) / PB;
  int64_t t_blocks = (m4 + TB - 1) / TB;
  int64_t total_blocks = p_blocks * t_blocks;
  #pragma omp parallel for schedule(static) \
      if (total_blocks >= 2 && m4 * nt * nk >= 4096)
  for (int64_t blk = 0; blk < total_blocks; ++blk) {{
    int64_t pb = blk / t_blocks;
    int64_t tb = blk % t_blocks;
    int64_t p0 = pb * PB;
    int64_t p_end = (p0 + PB < nt) ? (p0 + PB) : nt;
    int64_t t0 = tb * TB;
    int64_t t_end = (t0 + TB < m4) ? (t0 + TB) : m4;
    if (t_end - t0 == 4) {{
      uint8_t const *wb0 = w_u7 + (size_t)(t0 + 0) * w_tile_stride;
      uint8_t const *wb1 = w_u7 + (size_t)(t0 + 1) * w_tile_stride;
      uint8_t const *wb2 = w_u7 + (size_t)(t0 + 2) * w_tile_stride;
      uint8_t const *wb3 = w_u7 + (size_t)(t0 + 3) * w_tile_stride;
      int64_t p = p0;
      for (; p + 6 <= p_end; p += 6) {{
        __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(),
                a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
        __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(),
                a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
        __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512(),
                a22 = _mm512_setzero_si512(), a23 = _mm512_setzero_si512();
        __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512(),
                a32 = _mm512_setzero_si512(), a33 = _mm512_setzero_si512();
        __m512i a40 = _mm512_setzero_si512(), a41 = _mm512_setzero_si512(),
                a42 = _mm512_setzero_si512(), a43 = _mm512_setzero_si512();
        __m512i a50 = _mm512_setzero_si512(), a51 = _mm512_setzero_si512(),
                a52 = _mm512_setzero_si512(), a53 = _mm512_setzero_si512();
        int8_t const *xp0 = x_q + (size_t)(p + 0) * x_stride;
        int8_t const *xp1 = x_q + (size_t)(p + 1) * x_stride;
        int8_t const *xp2 = x_q + (size_t)(p + 2) * x_stride;
        int8_t const *xp3 = x_q + (size_t)(p + 3) * x_stride;
        int8_t const *xp4 = x_q + (size_t)(p + 4) * x_stride;
        int8_t const *xp5 = x_q + (size_t)(p + 5) * x_stride;
        for (int64_t kb = 0; kb < nk; ++kb) {{
          size_t ow = (size_t)kb * 64u;
          size_t ox = (size_t)kb * 16u;
          __m512i w0 = _mm512_loadu_si512((void const *)(wb0 + ow));
          __m512i w1 = _mm512_loadu_si512((void const *)(wb1 + ow));
          __m512i w2 = _mm512_loadu_si512((void const *)(wb2 + ow));
          __m512i w3 = _mm512_loadu_si512((void const *)(wb3 + ow));
          __m512i xv;
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp0 + ox)));
          a00 = _mm512_dpbusd_epi32(a00, w0, xv);
          a01 = _mm512_dpbusd_epi32(a01, w1, xv);
          a02 = _mm512_dpbusd_epi32(a02, w2, xv);
          a03 = _mm512_dpbusd_epi32(a03, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp1 + ox)));
          a10 = _mm512_dpbusd_epi32(a10, w0, xv);
          a11 = _mm512_dpbusd_epi32(a11, w1, xv);
          a12 = _mm512_dpbusd_epi32(a12, w2, xv);
          a13 = _mm512_dpbusd_epi32(a13, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp2 + ox)));
          a20 = _mm512_dpbusd_epi32(a20, w0, xv);
          a21 = _mm512_dpbusd_epi32(a21, w1, xv);
          a22 = _mm512_dpbusd_epi32(a22, w2, xv);
          a23 = _mm512_dpbusd_epi32(a23, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp3 + ox)));
          a30 = _mm512_dpbusd_epi32(a30, w0, xv);
          a31 = _mm512_dpbusd_epi32(a31, w1, xv);
          a32 = _mm512_dpbusd_epi32(a32, w2, xv);
          a33 = _mm512_dpbusd_epi32(a33, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp4 + ox)));
          a40 = _mm512_dpbusd_epi32(a40, w0, xv);
          a41 = _mm512_dpbusd_epi32(a41, w1, xv);
          a42 = _mm512_dpbusd_epi32(a42, w2, xv);
          a43 = _mm512_dpbusd_epi32(a43, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp5 + ox)));
          a50 = _mm512_dpbusd_epi32(a50, w0, xv);
          a51 = _mm512_dpbusd_epi32(a51, w1, xv);
          a52 = _mm512_dpbusd_epi32(a52, w2, xv);
          a53 = _mm512_dpbusd_epi32(a53, w3, xv);
        }}
        __m512i accs[6][4] = {{
          {{a00, a01, a02, a03}}, {{a10, a11, a12, a13}}, {{a20, a21, a22, a23}},
          {{a30, a31, a32, a33}}, {{a40, a41, a42, a43}}, {{a50, a51, a52, a53}}
        }};
        for (int64_t pr = 0; pr < 6; ++pr) {{
          int64_t pp = p + pr;
          for (int64_t tr = 0; tr < 4; ++tr) {{
            int64_t tt = t0 + tr;
            loopty_avx512_w7a8_epilogue4(
                accs[pr][tr], x_sum[pp], x_scale[pp],
                w_scale + (size_t)tt * 4u,
                bias ? (bias + (size_t)tt * 4u) : NULL,
                out + (size_t)pp * out_stride + (size_t)tt * 4u);
          }}
        }}
      }}
      for (; p < p_end; ++p) {{
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(),
                a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        int8_t const *xp = x_q + (size_t)p * x_stride;
        for (int64_t kb = 0; kb < nk; ++kb) {{
          size_t ow = (size_t)kb * 64u;
          __m512i xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp + (size_t)kb * 16u)));
          __m512i w0 = _mm512_loadu_si512((void const *)(wb0 + ow));
          __m512i w1 = _mm512_loadu_si512((void const *)(wb1 + ow));
          __m512i w2 = _mm512_loadu_si512((void const *)(wb2 + ow));
          __m512i w3 = _mm512_loadu_si512((void const *)(wb3 + ow));
          a0 = _mm512_dpbusd_epi32(a0, w0, xv);
          a1 = _mm512_dpbusd_epi32(a1, w1, xv);
          a2 = _mm512_dpbusd_epi32(a2, w2, xv);
          a3 = _mm512_dpbusd_epi32(a3, w3, xv);
        }}
        __m512i accs[4] = {{a0, a1, a2, a3}};
        for (int64_t tr = 0; tr < 4; ++tr) {{
          int64_t tt = t0 + tr;
          loopty_avx512_w7a8_epilogue4(
              accs[tr], x_sum[p], x_scale[p],
              w_scale + (size_t)tt * 4u,
              bias ? (bias + (size_t)tt * 4u) : NULL,
              out + (size_t)p * out_stride + (size_t)tt * 4u);
        }}
      }}
    }} else {{
      for (int64_t tt = t0; tt < t_end; ++tt) {{
        uint8_t const *wb = w_u7 + (size_t)tt * w_tile_stride;
        for (int64_t p = p0; p < p_end; ++p) {{
          __m512i acc = _mm512_setzero_si512();
          int8_t const *xp = x_q + (size_t)p * x_stride;
          for (int64_t kb = 0; kb < nk; ++kb) {{
            __m512i wv = _mm512_loadu_si512((void const *)(wb + (size_t)kb * 64u));
            __m512i xv = _mm512_broadcast_i32x4(
                _mm_loadu_si128((__m128i const *)(xp + (size_t)kb * 16u)));
            acc = _mm512_dpbusd_epi32(acc, wv, xv);
          }}
          loopty_avx512_w7a8_epilogue4(
              acc, x_sum[p], x_scale[p],
              w_scale + (size_t)tt * 4u,
              bias ? (bias + (size_t)tt * 4u) : NULL,
              out + (size_t)p * out_stride + (size_t)tt * 4u);
        }}
      }}
    }}
  }}
#elif defined(__ARM_FEATURE_DOTPROD)
  #pragma omp parallel for schedule(static) if (m4 >= 4 && m4 * nt * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    for (int64_t p = 0; p < nt; ++p) {{
      int8_t const *xp = x_q + (size_t)p * x_stride;
      int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0),
                a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
      for (int64_t kb = 0; kb < nk; ++kb) {{
        uint8_t const *wp = wb + (size_t)kb * 64u;
        int8x16_t xv = vld1q_s8(xp + (size_t)kb * 16u);
        a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vld1q_u8(wp + 0)), xv);
        a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vld1q_u8(wp + 16)), xv);
        a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vld1q_u8(wp + 32)), xv);
        a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vld1q_u8(wp + 48)), xv);
      }}
      int32_t dots[4] = {{
      vaddvq_s32(a0), vaddvq_s32(a1), vaddvq_s32(a2), vaddvq_s32(a3)
    }};
      int32_t shift = 64 * x_sum[p];
      float xs = x_scale[p];
      float *op = out + (size_t)p * out_stride + (size_t)t * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        double prod = (double)(w_scale[t * 4 + r] * xs) * (double)(dots[r] - shift);
        op[r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
      }}
    }}
  }}
#elif defined(__AVX2__)
  #pragma omp parallel for schedule(static) if (m4 >= 4 && m4 * nt * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    __m256i ones = _mm256_set1_epi16(1);
    for (int64_t p = 0; p < nt; ++p) {{
      int8_t const *xp = x_q + (size_t)p * x_stride;
      __m256i a01 = _mm256_setzero_si256(), a23 = _mm256_setzero_si256();
      for (int64_t kb = 0; kb < nk; ++kb) {{
        uint8_t const *wp = wb + (size_t)kb * 64u;
        __m128i x128 = _mm_loadu_si128((__m128i const *)(xp + (size_t)kb * 16u));
        __m256i xv = _mm256_broadcastsi128_si256(x128);
        __m256i w01 = _mm256_loadu_si256((__m256i const *)(wp + 0));
        __m256i w23 = _mm256_loadu_si256((__m256i const *)(wp + 32));
#if defined(__AVXVNNI__)
        a01 = _mm256_dpbusd_epi32(a01, w01, xv);
        a23 = _mm256_dpbusd_epi32(a23, w23, xv);
#else
        __m256i p01 = _mm256_maddubs_epi16(w01, xv);
        __m256i p23 = _mm256_maddubs_epi16(w23, xv);
        a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(p01, ones));
        a23 = _mm256_add_epi32(a23, _mm256_madd_epi16(p23, ones));
#endif
      }}
      int32_t dots[4] = {{
        loopty_avx2_hsum128_epi32(_mm256_castsi256_si128(a01)),
        loopty_avx2_hsum128_epi32(_mm256_extracti128_si256(a01, 1)),
        loopty_avx2_hsum128_epi32(_mm256_castsi256_si128(a23)),
        loopty_avx2_hsum128_epi32(_mm256_extracti128_si256(a23, 1))
      }};
      int32_t shift = 64 * x_sum[p];
      float xs = x_scale[p];
      float *op = out + (size_t)p * out_stride + (size_t)t * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        double prod = (double)(w_scale[t * 4 + r] * xs) * (double)(dots[r] - shift);
        op[r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
      }}
    }}
  }}
#else
  #pragma omp parallel for schedule(static) if (m4 >= 4 && m4 * nt * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    for (int64_t p = 0; p < nt; ++p) {{
      int8_t const *xp = x_q + (size_t)p * x_stride;
      int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      for (int64_t kb = 0; kb < nk; ++kb) {{
        uint8_t const *wp = wb + (size_t)kb * 64u;
        int8_t const *xk = xp + (size_t)kb * 16u;
        for (int64_t j = 0; j < 16; ++j) {{
          int32_t xj = (int32_t)xk[j];
          d0 += (int32_t)wp[0 + j] * xj;
          d1 += (int32_t)wp[16 + j] * xj;
          d2 += (int32_t)wp[32 + j] * xj;
          d3 += (int32_t)wp[48 + j] * xj;
        }}
      }}
      int32_t dots[4] = {{d0, d1, d2, d3}};
      int32_t shift = 64 * x_sum[p];
      float xs = x_scale[p];
      float *op = out + (size_t)p * out_stride + (size_t)t * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        double prod = (double)(w_scale[t * 4 + r] * xs) * (double)(dots[r] - shift);
        op[r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
      }}
    }}
  }}
#endif
}}"""

    # 1D GEMV variant for W7A8 k_tile=16
    return f"""\
void {fn_name}(
    int64_t m4,
    int64_t nk,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float x_scale_val,
    int32_t x_sum_val,
    float *__restrict__ out) {{
  if (m4 <= 0) return;
  size_t const w_tile_stride = (size_t)nk * 64u;
  int32_t shift = 64 * x_sum_val;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  #pragma omp parallel for schedule(static) if (m4 >= 16 && m4 * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    __m512i acc = _mm512_setzero_si512();
    for (int64_t kb = 0; kb < nk; ++kb) {{
      __m512i wv = _mm512_loadu_si512((void const *)(wb + (size_t)kb * 64u));
      __m512i xv = _mm512_broadcast_i32x4(
          _mm_loadu_si128((__m128i const *)(x_q + (size_t)kb * 16u)));
      acc = _mm512_dpbusd_epi32(acc, wv, xv);
    }}
    loopty_avx512_w7a8_epilogue4(
        acc, x_sum_val, x_scale_val,
        w_scale + (size_t)t * 4u,
        bias ? (bias + (size_t)t * 4u) : NULL,
        out + (size_t)t * 4u);
  }}
#elif defined(__ARM_FEATURE_DOTPROD)
  #pragma omp parallel for schedule(static) if (m4 >= 16 && m4 * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0),
              a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    for (int64_t kb = 0; kb < nk; ++kb) {{
      uint8_t const *wp = wb + (size_t)kb * 64u;
      int8x16_t xv = vld1q_s8(x_q + (size_t)kb * 16u);
      a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vld1q_u8(wp + 0)), xv);
      a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vld1q_u8(wp + 16)), xv);
      a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vld1q_u8(wp + 32)), xv);
      a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vld1q_u8(wp + 48)), xv);
    }}
    int32_t dots[4] = {{
      vaddvq_s32(a0), vaddvq_s32(a1), vaddvq_s32(a2), vaddvq_s32(a3)
    }};
    for (int64_t r = 0; r < 4; ++r) {{
      double sc = (double)(w_scale[t * 4 + r] * x_scale_val);
      double prod = sc * (double)(dots[r] - shift);
      out[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
    }}
  }}
#elif defined(__AVX2__)
  #pragma omp parallel for schedule(static) if (m4 >= 16 && m4 * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    __m256i ones = _mm256_set1_epi16(1);
    __m256i a01 = _mm256_setzero_si256(), a23 = _mm256_setzero_si256();
    for (int64_t kb = 0; kb < nk; ++kb) {{
      uint8_t const *wp = wb + (size_t)kb * 64u;
      __m256i xv = _mm256_broadcastsi128_si256(
          _mm_loadu_si128((__m128i const *)(x_q + (size_t)kb * 16u)));
      __m256i w01 = _mm256_loadu_si256((__m256i const *)(wp + 0));
      __m256i w23 = _mm256_loadu_si256((__m256i const *)(wp + 32));
#if defined(__AVXVNNI__)
      a01 = _mm256_dpbusd_epi32(a01, w01, xv);
      a23 = _mm256_dpbusd_epi32(a23, w23, xv);
#else
      __m256i p01 = _mm256_maddubs_epi16(w01, xv);
      __m256i p23 = _mm256_maddubs_epi16(w23, xv);
      a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(p01, ones));
      a23 = _mm256_add_epi32(a23, _mm256_madd_epi16(p23, ones));
#endif
    }}
    int32_t dots[4] = {{
      loopty_avx2_hsum128_epi32(_mm256_castsi256_si128(a01)),
      loopty_avx2_hsum128_epi32(_mm256_extracti128_si256(a01, 1)),
      loopty_avx2_hsum128_epi32(_mm256_castsi256_si128(a23)),
      loopty_avx2_hsum128_epi32(_mm256_extracti128_si256(a23, 1))
    }};
    for (int64_t r = 0; r < 4; ++r) {{
      double sc = (double)(w_scale[t * 4 + r] * x_scale_val);
      double prod = sc * (double)(dots[r] - shift);
      out[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
    }}
  }}
#else
  #pragma omp parallel for schedule(static) if (m4 >= 16 && m4 * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int64_t kb = 0; kb < nk; ++kb) {{
      uint8_t const *wp = wb + (size_t)kb * 64u;
      int8_t const *xk = x_q + (size_t)kb * 16u;
      for (int64_t j = 0; j < 16; ++j) {{
        int32_t xj = (int32_t)xk[j];
        d0 += (int32_t)wp[0 + j] * xj;
        d1 += (int32_t)wp[16 + j] * xj;
        d2 += (int32_t)wp[32 + j] * xj;
        d3 += (int32_t)wp[48 + j] * xj;
      }}
    }}
    int32_t dots[4] = {{d0, d1, d2, d3}};
    for (int64_t r = 0; r < 4; ++r) {{
      double sc = (double)(w_scale[t * 4 + r] * x_scale_val);
      double prod = sc * (double)(dots[r] - shift);
      out[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
    }}
  }}
#endif
}}"""


def _emit_c_w7a8_r4k_body(fn_name: str, *, batched: bool) -> str:
    """Emit W7A8 (m_t, 4, K) kernel (arbitrary K) across VNNI/SDOT/AVX2/scalar."""
    helper = r"""\
static inline int32_t loopty_c_dot_u7_s8(
    int64_t K, uint8_t const *__restrict__ wu, int8_t const *__restrict__ xq) {
  int64_t j = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  __m512i acc = _mm512_setzero_si512();
  for (; j + 64 <= K; j += 64) {
    __m512i wv = _mm512_loadu_si512((void const *)(wu + j));
    __m512i xv = _mm512_loadu_si512((void const *)(xq + j));
    acc = _mm512_dpbusd_epi32(acc, wv, xv);
  }
  int32_t total = _mm512_reduce_add_epi32(acc);
#elif defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc = vdupq_n_s32(0);
  for (; j + 16 <= K; j += 16) {
    int8x16_t wv = vreinterpretq_s8_u8(vld1q_u8(wu + j));
    int8x16_t xv = vld1q_s8(xq + j);
    acc = vdotq_s32(acc, wv, xv);
  }
  int32_t total = vaddvq_s32(acc);
#elif defined(__AVX2__)
  __m256i acc = _mm256_setzero_si256();
  __m256i ones = _mm256_set1_epi16(1);
  for (; j + 32 <= K; j += 32) {
    __m256i wv = _mm256_loadu_si256((__m256i const *)(wu + j));
    __m256i xv = _mm256_loadu_si256((__m256i const *)(xq + j));
#if defined(__AVXVNNI__)
    acc = _mm256_dpbusd_epi32(acc, wv, xv);
#else
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xv), ones));
#endif
  }
  int32_t total = loopty_avx2_hsum_epi32(acc);
#else
  int32_t total = 0;
#endif
  for (; j < K; ++j) {
    total += (int32_t)wu[j] * (int32_t)xq[j];
  }
  return total;
}
"""
    if batched:
        return f"""\
{helper}
void {fn_name}(
    int64_t m_t,
    int64_t K,
    int64_t nt,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    int32_t const *__restrict__ sum_x_i32,
    float *__restrict__ out) {{
  if (m_t <= 0 || nt <= 0) return;
  size_t const out_stride = (size_t)m_t * 4u;
  #pragma omp parallel for schedule(static) if (m_t * nt >= 16 && m_t * nt * K >= 65536)
  for (int64_t p = 0; p < nt; ++p) {{
    int8_t const *xp = x_q + (size_t)p * (size_t)K;
    int32_t shift = 64 * sum_x_i32[p];
    float xs = x_scale[p];
    float *op = out + (size_t)p * out_stride;
    for (int64_t t = 0; t < m_t; ++t) {{
      uint8_t const *wt = w_u7 + (size_t)t * 4u * (size_t)K;
      for (int64_t r = 0; r < 4; ++r) {{
        int32_t dot = loopty_c_dot_u7_s8(K, wt + (size_t)r * (size_t)K, xp);
        double prod = (double)(w_scale[t * 4 + r] * xs) * (double)(dot - shift);
        op[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
      }}
    }}
  }}
}}"""
    return f"""\
{helper}
void {fn_name}(
    int64_t m_t,
    int64_t K,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float x_scale_val,
    int32_t sum_x_val,
    float *__restrict__ out) {{
  if (m_t <= 0) return;
  int32_t shift = 64 * sum_x_val;
  #pragma omp parallel for schedule(static) if (m_t >= 16 && m_t * K >= 65536)
  for (int64_t t = 0; t < m_t; ++t) {{
    uint8_t const *wt = w_u7 + (size_t)t * 4u * (size_t)K;
    for (int64_t r = 0; r < 4; ++r) {{
      int32_t dot = loopty_c_dot_u7_s8(K, wt + (size_t)r * (size_t)K, x_q);
      double prod = (double)(w_scale[t * 4 + r] * x_scale_val) * (double)(dot - shift);
      out[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
    }}
  }}
}}"""


def _emit_c_q8_0_body(fn_name: str, *, batched: bool, group_size: int) -> str:
    """Emit Q8_0 (m_t, nb, 4, g) kernel: AVX-512 VNNI / ARM64 SDOT / AVX2 / scalar."""
    helper = f"""\
static inline int32_t loopty_c_dot_s8_s8_g{group_size}(
    int8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  int64_t j = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  __m512i acc_b = _mm512_setzero_si512();
  __m512i acc_c = _mm512_setzero_si512();
  __m512i x80 = _mm512_set1_epi8((char)0x80);
  for (; j + 64 <= {group_size}; j += 64) {{
    __m512i wv = _mm512_loadu_si512((void const *)(wq + j));
    __m512i xv = _mm512_loadu_si512((void const *)(xq + j));
    __m512i wb = _mm512_xor_si512(wv, x80);
    acc_b = _mm512_dpbusd_epi32(acc_b, wb, xv);
    acc_c = _mm512_dpbusd_epi32(acc_c, x80, xv);
  }}
  int32_t total = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc_b, acc_c));
#if defined(__AVX512VL__)
  if (j + 32 <= {group_size}) {{
    __m256i x80_256 = _mm256_set1_epi8((char)0x80);
    __m256i wv = _mm256_loadu_si256((__m256i const *)(wq + j));
    __m256i xv = _mm256_loadu_si256((__m256i const *)(xq + j));
    __m256i wb = _mm256_xor_si256(wv, x80_256);
    __m256i db = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wb, xv);
    __m256i dc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), x80_256, xv);
    __m256i diff = _mm256_sub_epi32(db, dc);
    __m128i s = _mm_add_epi32(
        _mm256_castsi256_si128(diff), _mm256_extracti128_si256(diff, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    total += _mm_cvtsi128_si32(s);
    j += 32;
  }}
#endif
#elif defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc = vdupq_n_s32(0);
  for (; j + 16 <= {group_size}; j += 16) {{
    acc = vdotq_s32(acc, vld1q_s8(wq + j), vld1q_s8(xq + j));
  }}
  int32_t total = vaddvq_s32(acc);
#elif defined(__AVX2__)
  __m256i acc = _mm256_setzero_si256();
  __m256i ones = _mm256_set1_epi16(1);
  for (; j + 32 <= {group_size}; j += 32) {{
    __m256i wv = _mm256_loadu_si256((__m256i const *)(wq + j));
    __m256i xv = _mm256_loadu_si256((__m256i const *)(xq + j));
    __m256i aw = _mm256_abs_epi8(wv);
    __m256i sx = _mm256_sign_epi8(xv, wv);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
#else
  int32_t total = 0;
#endif
  for (; j < {group_size}; ++j) {{
    total += (int32_t)wq[j] * (int32_t)xq[j];
  }}
  return total;
}}
"""
    if batched:
        return f"""\
{helper}
void {fn_name}(
    int64_t m_t,
    int64_t nb,
    int64_t nt,
    int8_t const *__restrict__ w_q,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    float *__restrict__ out) {{
  if (m_t <= 0 || nt <= 0) return;
  size_t const out_stride = (size_t)m_t * 4u;
  #pragma omp parallel for schedule(static) if (m_t >= 4 && m_t * nt * nb >= 4096)
  for (int64_t mt = 0; mt < m_t; ++mt) {{
    for (int64_t p = 0; p < nt; ++p) {{
      float acc[4];
      for (int64_t r = 0; r < 4; ++r) {{
        acc[r] = bias ? bias[mt * 4 + r] : 0.0f;
      }}
      for (int64_t b = 0; b < nb; ++b) {{
        int8_t const *xp = x_q + ((size_t)b * (size_t)nt + (size_t)p) * {group_size}u;
        float xs = x_scale[(size_t)b * (size_t)nt + (size_t)p];
        int8_t const *wb = w_q
            + ((size_t)mt * (size_t)nb + (size_t)b) * 4u * {group_size}u;
        float const *ws = w_scale + ((size_t)mt * (size_t)nb + (size_t)b) * 4u;
        for (int64_t r = 0; r < 4; ++r) {{
          int32_t dot = loopty_c_dot_s8_s8_g{group_size}(
              wb + (size_t)r * {group_size}u, xp);
          acc[r] = (float)((double)acc[r] + (double)(ws[r] * xs) * (double)dot);
        }}
      }}
      float *op = out + (size_t)p * out_stride + (size_t)mt * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        op[r] = acc[r];
      }}
    }}
  }}
}}"""
    return f"""\
{helper}
void {fn_name}(
    int64_t m_t,
    int64_t nb,
    int8_t const *__restrict__ w_q,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    float *__restrict__ out) {{
  if (m_t <= 0) return;
  #pragma omp parallel for schedule(static) if (m_t >= 16 && m_t * nb >= 4096)
  for (int64_t t = 0; t < m_t; ++t) {{
    float acc[4];
    for (int64_t r = 0; r < 4; ++r) {{
      acc[r] = bias ? bias[t * 4 + r] : 0.0f;
    }}
    for (int64_t b = 0; b < nb; ++b) {{
      int8_t const *xp = x_q + (size_t)b * {group_size}u;
      float xs = x_scale[b];
      int8_t const *wb = w_q
          + ((size_t)t * (size_t)nb + (size_t)b) * 4u * {group_size}u;
      float const *ws = w_scale + ((size_t)t * (size_t)nb + (size_t)b) * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        int32_t dot = loopty_c_dot_s8_s8_g{group_size}(
            wb + (size_t)r * {group_size}u, xp);
        acc[r] = (float)((double)acc[r] + (double)(ws[r] * xs) * (double)dot);
      }}
    }}
    for (int64_t r = 0; r < 4; ++r) {{
      out[t * 4 + r] = acc[r];
    }}
  }}
}}"""


def supports_c_quantized_simd(qsched: Any) -> bool:
    """Return True if ``qsched`` has a native-C VNNI/SDOT/AVX2 lowering."""
    scheme = getattr(qsched, "scheme", None)
    if scheme is None:
        return False
    if scheme.row_tile != 4:
        return False
    if scheme.is_w7a8:
        return qsched.k_tile in (None, 16)
    if scheme.scheme == "Q8_0" and scheme.group_size is not None:
        return True
    return False


def emit_c_quantized_source(qsched: Any) -> str:
    """Emit portable + AVX-512 VNNI + ARM64 SDOT + AVX2 C source for ``qsched``."""
    if not supports_c_quantized_simd(qsched):
        raise ValueError(
            f"native-C SIMD lowering is not supported for scheme "
            f"{qsched.scheme.scheme!r} (row_tile={qsched.scheme.row_tile}, "
            f"k_tile={qsched.k_tile})"
        )
    fn_name = f"{qsched.kernel.term.name}_c_simd"
    scheme = qsched.scheme
    if scheme.is_w7a8 and qsched.k_tile == 16:
        body = _emit_c_w7a8_r4k16_body(fn_name, batched=qsched.is_batched)
    elif scheme.is_w7a8:
        body = _emit_c_w7a8_r4k_body(fn_name, batched=qsched.is_batched)
    else:
        assert scheme.group_size is not None
        body = _emit_c_q8_0_body(
            fn_name, batched=qsched.is_batched, group_size=scheme.group_size
        )
    return (
        f"/* Loopty verified native-C AVX-512 VNNI / ARM64 SDOT / AVX2 / portable "
        f"{scheme.scheme} kernel.\n"
        f" * ISL-verified layout: {getattr(qsched.layout, 'name', '')}\n"
        f" */\n"
        f"{_C_VNNI_PREAMBLE}\n"
        f"{body}\n"
    )


class CCompiledQuantized:
    """Compiled native-C AVX-512 VNNI / ARM64 SDOT / AVX2 quantized callable."""

    def __init__(
        self,
        qsched: Any,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> None:
        self.qsched = qsched
        self.fn_name = f"{qsched.kernel.term.name}_c_simd"
        self.c_source = emit_c_quantized_source(qsched)
        # fp_contract_off preserves bit-exact parity (0.0 diff) vs native Python
        flags = c_isa_compile_flags(
            native=native,
            openmp=openmp,
            fp_contract_off=True,
            extra_flags=extra_flags,
        )
        lib, used_flags, so_path = _compile_shared_c(
            self.c_source, self.fn_name, flags
        )
        self._lib = lib
        self.compile_flags = used_flags
        self.so_path = so_path
        self.native = native

        fn = getattr(lib, self.fn_name)
        vp = ctypes.c_void_p
        i64 = ctypes.c_int64
        i32 = ctypes.c_int32
        f32 = ctypes.c_float
        if qsched.scheme.is_w7a8:
            if qsched.is_batched:
                fn.argtypes = [i64, i64, i64, vp, vp, vp, vp, vp, vp, vp]
            else:
                fn.argtypes = [i64, i64, vp, vp, vp, vp, f32, i32, vp]
        else:
            if qsched.is_batched:
                fn.argtypes = [i64, i64, i64, vp, vp, vp, vp, vp, vp]
            else:
                fn.argtypes = [i64, i64, vp, vp, vp, vp, vp, vp]
        fn.restype = None
        self._fn = fn

    def run_raw(
        self,
        kwargs: Mapping[str, Any],
        *,
        out_shape: tuple[int, ...],
        nt: int,
    ) -> np.ndarray:
        """Execute on already-prepared quantized arrays from ``_build_call_kwargs``."""
        qs = self.qsched
        out_arr = np.ascontiguousarray(kwargs[qs.out_name], dtype=np.float32)
        if qs.is_batched and nt == 0:
            return np.zeros(out_shape, dtype=np.float32)

        bias_arr = None
        if qs.has_bias and qs.bias_name is not None and qs.bias_name in kwargs:
            bias_arr = np.ascontiguousarray(kwargs[qs.bias_name], dtype=np.float32)
        b_ptr = (
            ctypes.c_void_p(0)
            if bias_arr is None
            else ctypes.c_void_p(bias_arr.ctypes.data)
        )

        if qs.scheme.is_w7a8:
            w_u7 = np.ascontiguousarray(kwargs["w_u7"], dtype=np.uint8)
            w_scale = np.ascontiguousarray(kwargs["w_scale"], dtype=np.float32)
            x_q = np.ascontiguousarray(kwargs["x_q"], dtype=np.int8)
            m_t = int(w_scale.shape[0])
            k_dim = int(w_u7.shape[1]) if qs.k_tile == 16 else int(w_u7.shape[2])
            sum_key = "x_sum" if qs.k_tile is not None else "sum_x_i32"
            if qs.is_batched:
                x_scale = np.ascontiguousarray(kwargs["x_scale"], dtype=np.float32)
                x_sum = np.ascontiguousarray(kwargs[sum_key], dtype=np.int32)
                self._fn(
                    m_t,
                    k_dim,
                    int(nt),
                    ctypes.c_void_p(w_u7.ctypes.data),
                    ctypes.c_void_p(w_scale.ctypes.data),
                    b_ptr,
                    ctypes.c_void_p(x_q.ctypes.data),
                    ctypes.c_void_p(x_scale.ctypes.data),
                    ctypes.c_void_p(x_sum.ctypes.data),
                    ctypes.c_void_p(out_arr.ctypes.data),
                )
            else:
                self._fn(
                    m_t,
                    k_dim,
                    ctypes.c_void_p(w_u7.ctypes.data),
                    ctypes.c_void_p(w_scale.ctypes.data),
                    b_ptr,
                    ctypes.c_void_p(x_q.ctypes.data),
                    float(np.asarray(kwargs["x_scale"]).reshape(-1)[0]),
                    int(np.asarray(kwargs[sum_key]).reshape(-1)[0]),
                    ctypes.c_void_p(out_arr.ctypes.data),
                )
        else:
            w_q = np.ascontiguousarray(kwargs["w_q"], dtype=np.int8)
            w_scale = np.ascontiguousarray(kwargs["w_scale"], dtype=np.float32)
            x_q = np.ascontiguousarray(kwargs["x_q"], dtype=np.int8)
            x_scale = np.ascontiguousarray(kwargs["x_scale"], dtype=np.float32)
            m_t = int(w_q.shape[0])
            nb = int(w_q.shape[1])
            if qs.is_batched:
                self._fn(
                    m_t,
                    nb,
                    int(nt),
                    ctypes.c_void_p(w_q.ctypes.data),
                    ctypes.c_void_p(w_scale.ctypes.data),
                    b_ptr,
                    ctypes.c_void_p(x_q.ctypes.data),
                    ctypes.c_void_p(x_scale.ctypes.data),
                    ctypes.c_void_p(out_arr.ctypes.data),
                )
            else:
                self._fn(
                    m_t,
                    nb,
                    ctypes.c_void_p(w_q.ctypes.data),
                    ctypes.c_void_p(w_scale.ctypes.data),
                    b_ptr,
                    ctypes.c_void_p(x_q.ctypes.data),
                    ctypes.c_void_p(x_scale.ctypes.data),
                    ctypes.c_void_p(out_arr.ctypes.data),
                )
        return np.ascontiguousarray(out_arr.reshape(out_shape))

    def __call__(
        self,
        packed: Any,
        x: Any,
        *,
        bias: Any = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        kwargs, out_shape, nt = self.qsched._build_call_kwargs(packed, x, bias=bias)
        if out is not None and out.dtype == np.float32 and out.flags.c_contiguous:
            kwargs[self.qsched.out_name] = out.reshape(
                kwargs[self.qsched.out_name].shape
            )
            self.run_raw(kwargs, out_shape=out_shape, nt=nt)
            return out
        return self.run_raw(kwargs, out_shape=out_shape, nt=nt)


def compile_c_quantized(
    qsched: Any,
    *,
    native: bool = True,
    openmp: bool = True,
    extra_flags: Sequence[str] = (),
) -> CCompiledQuantized:
    """Compile a :class:`~loopty.schedule.quantize.QuantizedSchedule` into native-C
    SIMD."""
    return CCompiledQuantized(
        qsched, native=native, openmp=openmp, extra_flags=extra_flags
    )
