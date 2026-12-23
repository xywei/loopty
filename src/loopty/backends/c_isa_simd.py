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
    "CCompiledOzakiFP64Gemm",
    "CCompiledQuantized",
    "CBF16LinearLowering",
    "COzakiFP64GemmLowering",
    "HostCIsa",
    "OzakiGemmTimings",
    "PackedBF16Weights",
    "c_isa_compile_flags",
    "compile_c_bf16_linear",
    "compile_c_ozaki_fp64_gemm",
    "compile_c_quantized",
    "decode_bf16_u16",
    "detect_c_bf16_linear",
    "detect_c_ozaki_fp64_gemm",
    "detect_c_ozaki_sliced_term",
    "detect_host_c_isa",
    "emit_c_bf16_linear_source",
    "emit_c_ozaki_fp64_gemm_source",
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


# ---------------------------------------------------------------------------
# Ozaki I INT8-VNNI -> FP64 GEMM (AVX-512 VNNI / AVX2 / ARM64 SDOT / C99)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OzakiGemmTimings:
    """Per-phase wall-clock breakdown (seconds) for an Ozaki INT8-VNNI FP64 GEMM."""

    split_s: float
    vnni_gemm_s: float
    recombine_s: float
    total_s: float

    def to_dict(self) -> dict[str, float]:
        return {
            "split_s": self.split_s,
            "vnni_gemm_s": self.vnni_gemm_s,
            "recombine_s": self.recombine_s,
            "total_s": self.total_s,
        }


@dataclass(frozen=True)
class COzakiFP64GemmLowering:
    """Verified native-C Ozaki INT8-VNNI -> FP64 GEMM lowering descriptor."""

    fn_name: str
    a_name: str
    b_name: str
    out_name: str
    trans_b: bool
    param_order: tuple[str, ...]
    slices: int = 8
    truncate_triangular: bool = True
    is_batched: bool = False
    a_batched: bool = False
    b_batched: bool = False
    certificate: Any = None


def detect_c_ozaki_fp64_gemm(
    term: Any,
    *,
    slices: int = 8,
    truncate_triangular: bool = True,
) -> COzakiFP64GemmLowering | None:
    """Detect a dense 2D or 3D-batched FP64 GEMM eligible for Ozaki INT8-VNNI.

    Enforces the permanent default-deny TCB domain-contract gate before
    accepting the template. Supports:

    - 2D GEMM: ``C[i, j] = sum_k A[i, k] * B[k, j]`` (``trans_b=False``) and
      ``C[i, j] = sum_k A[i, k] * B[j, k]`` (``trans_b=True``).
    - 3D Batched GEMM: ``C[b, i, j] = sum_k A[b, i, k] * B[b, k, j]``
      (including ``B[b, j, k]``, shared ``B[k, j]``/``B[j, k]``, or shared
      ``A[i, k]``).
    """
    import pymbolic.primitives as prim

    from loopty.ir.contract import native_storage
    from loopty.ir.term import ArrType, Reduction
    from loopty.verify.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    try:
        cert = verify_template_domain_contract(
            term,
            template_name=f"c_ozaki_vnni_fp64:{term.name}",
            supported_masks=("dense",),
            allow_guards=False,
        )
    except UnsupportedTemplateLowering:
        return None

    if len(term.stmts) != 1:
        return None
    stmt = term.stmts[0]
    if stmt.guard is not None or len(stmt.inames) not in (2, 3):
        return None
    if not isinstance(stmt.expr, Reduction):
        return None
    red = stmt.expr
    if red.op != "sum" or len(red.inames) != 1:
        return None

    params = dict(term.params)
    out_name = stmt.assignee.array
    out_typ = params.get(out_name)
    is_batched = len(stmt.inames) == 3
    expected_out_ndim = 3 if is_batched else 2
    if (
        not isinstance(out_typ, ArrType)
        or out_typ.ndim != expected_out_ndim
        or any(out_typ.ragged)
    ):
        return None
    if len(stmt.assignee.indices) != expected_out_ndim:
        return None
    if not all(isinstance(n, prim.Variable) for n in stmt.assignee.indices):
        return None
    out_idx_names = tuple(n.name for n in stmt.assignee.indices)
    if len(set(out_idx_names)) != expected_out_ndim:
        return None
    b_iname: str | None = out_idx_names[0] if is_batched else None
    i_name, j_name = (
        (out_idx_names[1], out_idx_names[2]) if is_batched else out_idx_names
    )
    k_name = red.inames[0]
    if k_name in out_idx_names:
        return None

    if not isinstance(red.body, prim.Product) or len(red.body.children) != 2:
        return None
    lhs, rhs = red.body.children
    if not (isinstance(lhs, prim.Subscript) and isinstance(rhs, prim.Subscript)):
        return None

    def _sub_names(sub: Any) -> tuple[str, tuple[str, ...]] | None:
        if not isinstance(sub.aggregate, prim.Variable):
            return None
        idx = sub.index if isinstance(sub.index, tuple) else (sub.index,)
        if len(idx) not in (2, 3) or not all(isinstance(v, prim.Variable) for v in idx):
            return None
        return sub.aggregate.name, tuple(v.name for v in idx)

    l_info = _sub_names(lhs)
    r_info = _sub_names(rhs)
    if l_info is None or r_info is None:
        return None

    a_name: str | None = None
    b_name: str | None = None
    trans_b = False
    a_batched = False
    b_batched = False
    for cand_a, cand_b in ((l_info, r_info), (r_info, l_info)):
        an, a_idx = cand_a
        bn, b_idx = cand_b
        if is_batched and a_idx == (b_iname, i_name, k_name):
            a_ok, ab = True, True
        elif a_idx == (i_name, k_name):
            a_ok, ab = True, False
        else:
            a_ok, ab = False, False
        if not a_ok:
            continue

        if is_batched and b_idx == (b_iname, k_name, j_name):
            b_ok, bb, tb = True, True, False
        elif is_batched and b_idx == (b_iname, j_name, k_name):
            b_ok, bb, tb = True, True, True
        elif b_idx == (k_name, j_name):
            b_ok, bb, tb = True, False, False
        elif b_idx == (j_name, k_name):
            b_ok, bb, tb = True, False, True
        else:
            b_ok, bb, tb = False, False, False

        if b_ok and (not is_batched or ab or bb):
            a_name, b_name, trans_b, a_batched, b_batched = an, bn, tb, ab, bb
            break

    if a_name is None or b_name is None:
        return None

    a_typ = params.get(a_name)
    b_typ = params.get(b_name)
    exp_a_ndim = 3 if a_batched else 2
    exp_b_ndim = 3 if b_batched else 2
    if (
        not isinstance(a_typ, ArrType)
        or not isinstance(b_typ, ArrType)
        or a_typ.ndim != exp_a_ndim
        or b_typ.ndim != exp_b_ndim
        or any(a_typ.ragged)
        or any(b_typ.ragged)
    ):
        return None

    for typ in (a_typ, b_typ, out_typ):
        if native_storage(typ.dtype) != np.float64:
            return None

    return COzakiFP64GemmLowering(
        fn_name=f"{term.name}_ozaki_vnni_fp64",
        a_name=a_name,
        b_name=b_name,
        out_name=out_name,
        trans_b=trans_b,
        param_order=tuple(name for name, _ in term.params),
        slices=int(slices),
        truncate_triangular=bool(truncate_triangular),
        is_batched=is_batched,
        a_batched=a_batched,
        b_batched=b_batched,
        certificate=cert,
    )


def detect_c_ozaki_sliced_term(
    term: Any,
    origin_term: Any = None,
) -> COzakiFP64GemmLowering | None:
    """Recognize an ``ozaki_slice(..., slice_dtype='int8')`` Term for VNNI lowering.

    Inspects the sliced ``int8 -> int32`` contraction statements (``_oz_qa``,
    ``_oz_qb``, ``_oz_dacc``, and ``_oz_dot``) directly in ``term`` to infer
    ``slices`` and ``truncate_triangular``, then verifies the underlying dense
    2D or 3D-batched FP64 GEMM contract via :func:`detect_c_ozaki_fp64_gemm`.
    """
    from loopty.ir.contract import native_storage
    from loopty.ir.term import ArrType

    temps = dict(getattr(term, "temporaries", ()))
    qa_typ = next(
        (
            t
            for nm, t in temps.items()
            if nm.startswith("_oz_qa") and isinstance(t, ArrType)
        ),
        None,
    )
    qb_typ = next(
        (
            t
            for nm, t in temps.items()
            if nm.startswith("_oz_qb") and isinstance(t, ArrType)
        ),
        None,
    )
    dacc_typ = next(
        (
            t
            for nm, t in temps.items()
            if nm.startswith("_oz_dacc") and isinstance(t, ArrType)
        ),
        None,
    )
    if qa_typ is None or qb_typ is None or dacc_typ is None:
        return None
    if (
        native_storage(qa_typ.dtype) != np.int8
        or native_storage(qb_typ.dtype) != np.int8
        or native_storage(dacc_typ.dtype) != np.int32
    ):
        return None
    if dacc_typ.ndim < 2:
        return None
    s_raw = dacc_typ.axes[-1]
    if not isinstance(s_raw, int) or s_raw < 1 or s_raw > 12:
        return None
    if dacc_typ.axes[-2] != s_raw:
        return None
    slices = int(s_raw)

    # Infer truncate_triangular directly from the ISL domain of the _oz_dot stmt
    dot_stmt = next(
        (st for st in getattr(term, "stmts", ()) if "_oz_dot" in st.id),
        None,
    )
    if dot_stmt is None or dot_stmt.guard is not None:
        return None
    truncate_triangular = False
    if slices > 1 and len(dot_stmt.assignee.indices) >= 2:
        import islpy as isl

        m_node, p_node = dot_stmt.assignee.indices[-2], dot_stmt.assignee.indices[-1]
        m_d = getattr(m_node, "name", None)
        p_d = getattr(p_node, "name", None)
        if m_d and p_d:
            dom = dot_stmt.domain
            ls = isl.LocalSpace.from_space(dom.get_space())
            # If (m_d = S-1, p_d = S-1) is excluded from dot_dom, it is triangular!
            corner = dom.add_constraint(
                isl.Constraint.eq_from_names(ls, {m_d: 1, 1: -(slices - 1)})
            ).add_constraint(
                isl.Constraint.eq_from_names(ls, {p_d: 1, 1: -(slices - 1)})
            )
            truncate_triangular = bool(corner.is_empty())

    if origin_term is not None:
        return detect_c_ozaki_fp64_gemm(
            origin_term,
            slices=slices,
            truncate_triangular=truncate_triangular,
        )

    # Pure Term-IR recognition directly from the Ozaki-sliced Term itself
    # (no provenance pointer required!).
    import pymbolic.primitives as prim

    from loopty.verify.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    stmts = tuple(getattr(term, "stmts", ()))
    if any(st.guard is not None for st in stmts):
        return None
    load_a = next((st for st in stmts if "_oz_load_a" in st.id), None)
    load_b = next((st for st in stmts if "_oz_load_b" in st.id), None)
    out_st = next((st for st in stmts if "_oz_out" in st.id), None)
    if load_a is None or load_b is None or out_st is None:
        return None

    params = dict(term.params)
    # Reject if any other statement writes to an external parameter array
    for st in stmts:
        if st is not out_st and st.assignee.array in params:
            return None

    # Verify dense outer & reduction domains on the sliced term via TCB gate
    # (check outer output and load statements have dense domains, zero guards).
    if len(out_st.inames) not in (2, 3):
        return None
    is_batched = len(out_st.inames) == 3
    expected_out_ndim = 3 if is_batched else 2
    out_name = out_st.assignee.array
    out_typ = params.get(out_name)
    if (
        not isinstance(out_typ, ArrType)
        or out_typ.ndim != expected_out_ndim
        or any(out_typ.ragged)
        or len(out_st.assignee.indices) != expected_out_ndim
        or not all(isinstance(n, prim.Variable) for n in out_st.assignee.indices)
    ):
        return None
    out_idx_names = tuple(n.name for n in out_st.assignee.indices)
    if len(set(out_idx_names)) != expected_out_ndim:
        return None
    if len(load_a.inames) != expected_out_ndim + 1 or load_a.inames != load_b.inames:
        return None
    if tuple(load_a.inames[:expected_out_ndim]) != tuple(out_st.inames):
        return None
    k_name = load_a.inames[-1]
    if k_name in out_idx_names:
        return None

    b_iname: str | None = out_idx_names[0] if is_batched else None
    i_name, j_name = (
        (out_idx_names[1], out_idx_names[2]) if is_batched else out_idx_names
    )

    if not (
        isinstance(load_a.expr, prim.Subscript)
        and isinstance(load_b.expr, prim.Subscript)
    ):
        return None

    def _sub_names(sub: Any) -> tuple[str, tuple[str, ...]] | None:
        if not isinstance(sub.aggregate, prim.Variable):
            return None
        idx = sub.index if isinstance(sub.index, tuple) else (sub.index,)
        if len(idx) not in (2, 3) or not all(isinstance(v, prim.Variable) for v in idx):
            return None
        return sub.aggregate.name, tuple(v.name for v in idx)

    l_info = _sub_names(load_a.expr)
    r_info = _sub_names(load_b.expr)
    if l_info is None or r_info is None:
        return None

    a_name: str | None = None
    b_name: str | None = None
    trans_b = False
    a_batched = False
    b_batched = False
    for cand_a, cand_b in ((l_info, r_info), (r_info, l_info)):
        an, a_idx = cand_a
        bn, b_idx = cand_b
        if is_batched and a_idx == (b_iname, i_name, k_name):
            a_ok, ab = True, True
        elif a_idx == (i_name, k_name):
            a_ok, ab = True, False
        else:
            a_ok, ab = False, False
        if not a_ok:
            continue

        if is_batched and b_idx == (b_iname, k_name, j_name):
            b_ok, bb, tb = True, True, False
        elif is_batched and b_idx == (b_iname, j_name, k_name):
            b_ok, bb, tb = True, True, True
        elif b_idx == (k_name, j_name):
            b_ok, bb, tb = True, False, False
        elif b_idx == (j_name, k_name):
            b_ok, bb, tb = True, False, True
        else:
            b_ok, bb, tb = False, False, False

        if b_ok and (not is_batched or ab or bb):
            a_name, b_name, trans_b, a_batched, b_batched = an, bn, tb, ab, bb
            break

    if a_name is None or b_name is None:
        return None

    a_typ = params.get(a_name)
    b_typ = params.get(b_name)
    exp_a_ndim = 3 if a_batched else 2
    exp_b_ndim = 3 if b_batched else 2
    if (
        not isinstance(a_typ, ArrType)
        or not isinstance(b_typ, ArrType)
        or a_typ.ndim != exp_a_ndim
        or b_typ.ndim != exp_b_ndim
        or any(a_typ.ragged)
        or any(b_typ.ragged)
    ):
        return None
    for typ in (a_typ, b_typ, out_typ):
        if native_storage(typ.dtype) != np.float64:
            return None

    # Verify TCB domain contract on the outer/load statements of the sliced term
    from loopty.ir.term import Term as TermCls

    gate_term = TermCls(
        name=term.name,
        params=term.params,
        sizes=term.sizes,
        stmts=(load_a, load_b, out_st),
        post=None,
        temporaries=term.temporaries,
        where=term.where,
        binders=term.binders,
        size_conditions=term.size_conditions,
    )
    try:
        cert = verify_template_domain_contract(
            gate_term,
            template_name=f"c_ozaki_vnni_fp64:{term.name}",
            supported_masks=("dense",),
            allow_guards=False,
        )
    except UnsupportedTemplateLowering:
        return None

    return COzakiFP64GemmLowering(
        fn_name=f"{term.name}_ozaki_vnni_fp64",
        a_name=a_name,
        b_name=b_name,
        out_name=out_name,
        trans_b=trans_b,
        param_order=tuple(name for name, _ in term.params),
        slices=slices,
        truncate_triangular=truncate_triangular,
        is_batched=is_batched,
        a_batched=a_batched,
        b_batched=b_batched,
        certificate=cert,
    )


_C_OZAKI_VNNI_COMMON = r"""\
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <time.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static inline double loopty_oz_now_sec(void) {
#if defined(_OPENMP)
  return omp_get_wtime();
#elif defined(CLOCK_MONOTONIC)
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
#else
  return 0.0;
#endif
}

static inline void loopty_oz_two_sum(double a, double b, double *s, double *e) {
  double sum = a + b;
  double v = sum - a;
  *e = (a - (sum - v)) + (b - v);
  *s = sum;
}

static inline void loopty_oz_dd_add(double *hi, double *lo, double term) {
  double s, e, t, n_hi, n_lo;
  loopty_oz_two_sum(*hi, term, &s, &e);
  t = *lo + e;
  loopty_oz_two_sum(s, t, &n_hi, &n_lo);
  *hi = n_hi;
  *lo = n_lo;
}

static void loopty_oz_split_a(
    int64_t M,
    int64_t K,
    int S,
    double const *__restrict__ A,
    int8_t *__restrict__ qa,
    int32_t *__restrict__ e_a,
    int64_t *__restrict__ sum_a) {
  int64_t k4 = (K + 3) / 4;
  int64_t k_pad = k4 * 4;
  size_t a_slice_stride = (size_t)M * (size_t)k_pad;
  #pragma omp parallel for schedule(static) if (M >= 4 && M * K >= 16384)
  for (int64_t i = 0; i < M; ++i) {
    double const *ar = A + (size_t)i * (size_t)K;
    double max_abs = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      double v = fabs(ar[k]);
      if (v > max_abs) max_abs = v;
    }
    if (max_abs == 0.0) {
      e_a[i] = 0;
      for (int p = 0; p < S; ++p) {
        memset(
            qa + (size_t)p * a_slice_stride + (size_t)i * (size_t)k_pad,
            0,
            (size_t)k_pad);
        sum_a[(size_t)p * (size_t)M + (size_t)i] = 0;
      }
      continue;
    }
    int e = 0;
    double frac = frexp(max_abs, &e);
    if (frac == 0.5) e -= 1;
    e_a[i] = (int32_t)e;
    int fast_scale = (e >= -950 && e <= 950);
    double inv_ea64 = fast_scale ? ldexp(64.0, -e) : 0.0;
    int64_t rsum[12];
    for (int p = 0; p < S; ++p) rsum[p] = 0;
    int64_t k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512BW__)
    if (fast_scale) {
      __m512d v_inv64 = _mm512_set1_pd(inv_ea64);
      __m512d v_128 = _mm512_set1_pd(128.0);
      int32_t tmp8[8];
      for (; k + 8 <= K; k += 8) {
        __m512d r = _mm512_mul_pd(_mm512_loadu_pd(ar + k), v_inv64);
        for (int p = 0; p < S; ++p) {
          __m512d qd = _mm512_roundscale_pd(
              r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
          __m256i q32 = _mm512_cvtpd_epi32(qd);
          _mm256_storeu_si256((__m256i *)tmp8, q32);
          __m128i q8 = _mm256_cvtepi32_epi8(q32);
          _mm_storel_epi64(
              (__m128i *)(qa + (size_t)p * a_slice_stride
                          + (size_t)i * (size_t)k_pad + (size_t)k),
              q8);
          rsum[p] += (int64_t)(
              (tmp8[0] + tmp8[1]) + (tmp8[2] + tmp8[3])
              + (tmp8[4] + tmp8[5]) + (tmp8[6] + tmp8[7]));
          r = _mm512_mul_pd(_mm512_sub_pd(r, qd), v_128);
        }
      }
    }
#endif
    for (; k < K; ++k) {
      double r = fast_scale ? (ar[k] * inv_ea64) : (ldexp(ar[k], -e) * 64.0);
      for (int p = 0; p < S; ++p) {
        double qd = rint(r);
        int8_t qi = (int8_t)(int)qd;
        qa[(size_t)p * a_slice_stride + (size_t)i * (size_t)k_pad + (size_t)k] = qi;
        rsum[p] += (int64_t)qi;
        r = (r - qd) * 128.0;
      }
    }
    for (int p = 0; p < S; ++p) {
      for (int64_t kp = K; kp < k_pad; ++kp) {
        qa[(size_t)p * a_slice_stride + (size_t)i * (size_t)k_pad + (size_t)kp] = 0;
      }
      sum_a[(size_t)p * (size_t)M + (size_t)i] = rsum[p];
    }
  }
}

static void loopty_oz_split_b(
    int64_t N,
    int64_t K,
    int S,
    int trans_b,
    double const *__restrict__ B,
    uint8_t *__restrict__ b_packed,
    int32_t *__restrict__ e_b) {
  int64_t k4 = (K + 3) / 4;
  int64_t n_blocks = (N + 63) / 64;
  size_t b_block_stride = (size_t)k4 * 256u;
  size_t b_slice_stride = (size_t)n_blocks * b_block_stride;
  #pragma omp parallel for schedule(static) if (n_blocks >= 2 && N * K >= 16384)
  for (int64_t nb = 0; nb < n_blocks; ++nb) {
    int64_t j0 = nb * 64;
    int64_t nr = (j0 + 64 <= N) ? 64 : (N - j0);
    double max_b[64];
    double inv_eb64[64];
    int e_loc[64];
    int fast_b[64];
    int all_fast = 1;
    for (int64_t c = 0; c < 64; ++c) {
      max_b[c] = 0.0;
      inv_eb64[c] = 0.0;
      e_loc[c] = 0;
      fast_b[c] = 1;
    }
    if (!trans_b) {
      for (int64_t k = 0; k < K; ++k) {
        double const *bk = B + (size_t)k * (size_t)N + (size_t)j0;
        for (int64_t c = 0; c < nr; ++c) {
          double v = fabs(bk[c]);
          if (v > max_b[c]) max_b[c] = v;
        }
      }
    } else {
      for (int64_t c = 0; c < nr; ++c) {
        double const *br = B + (size_t)(j0 + c) * (size_t)K;
        double mx = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          double v = fabs(br[k]);
          if (v > mx) mx = v;
        }
        max_b[c] = mx;
      }
    }
    for (int64_t c = 0; c < nr; ++c) {
      if (max_b[c] == 0.0) {
        e_loc[c] = 0;
        e_b[j0 + c] = 0;
        inv_eb64[c] = 0.0;
        fast_b[c] = 1;
      } else {
        int e = 0;
        double frac = frexp(max_b[c], &e);
        if (frac == 0.5) e -= 1;
        e_loc[c] = e;
        e_b[j0 + c] = (int32_t)e;
        if (e >= -950 && e <= 950) {
          inv_eb64[c] = ldexp(64.0, -e);
          fast_b[c] = 1;
        } else {
          inv_eb64[c] = 0.0;
          fast_b[c] = 0;
          all_fast = 0;
        }
      }
    }

    if (!trans_b) {
      for (int64_t kg = 0; kg < k4; ++kg) {
        int64_t k_base = kg * 4;
        int full_k4 = (k_base + 4 <= K);
        int64_t c = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
        if (all_fast && full_k4) {
          __m512d v_128 = _mm512_set1_pd(128.0);
          __m256i v64_32 = _mm256_set1_epi32(64);
          double const *bk0 = B + (size_t)(k_base + 0) * (size_t)N + (size_t)j0;
          double const *bk1 = B + (size_t)(k_base + 1) * (size_t)N + (size_t)j0;
          double const *bk2 = B + (size_t)(k_base + 2) * (size_t)N + (size_t)j0;
          double const *bk3 = B + (size_t)(k_base + 3) * (size_t)N + (size_t)j0;
          for (; c + 8 <= nr; c += 8) {
            __m512d vin = _mm512_loadu_pd(inv_eb64 + c);
            __m512d r0 = _mm512_mul_pd(_mm512_loadu_pd(bk0 + c), vin);
            __m512d r1 = _mm512_mul_pd(_mm512_loadu_pd(bk1 + c), vin);
            __m512d r2 = _mm512_mul_pd(_mm512_loadu_pd(bk2 + c), vin);
            __m512d r3 = _mm512_mul_pd(_mm512_loadu_pd(bk3 + c), vin);
            for (int q = 0; q < S; ++q) {
              __m512d qd0 = _mm512_roundscale_pd(
                  r0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              __m512d qd1 = _mm512_roundscale_pd(
                  r1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              __m512d qd2 = _mm512_roundscale_pd(
                  r2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              __m512d qd3 = _mm512_roundscale_pd(
                  r3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              __m256i i0 = _mm256_add_epi32(_mm512_cvtpd_epi32(qd0), v64_32);
              __m256i i1 = _mm256_add_epi32(_mm512_cvtpd_epi32(qd1), v64_32);
              __m256i i2 = _mm256_add_epi32(_mm512_cvtpd_epi32(qd2), v64_32);
              __m256i i3 = _mm256_add_epi32(_mm512_cvtpd_epi32(qd3), v64_32);
              __m256i pk = _mm256_or_si256(
                  _mm256_or_si256(i0, _mm256_slli_epi32(i1, 8)),
                  _mm256_or_si256(
                      _mm256_slli_epi32(i2, 16), _mm256_slli_epi32(i3, 24)));
              uint8_t *dst = b_packed + (size_t)q * b_slice_stride
                             + (size_t)nb * b_block_stride
                             + (size_t)kg * 256u + (size_t)c * 4u;
              _mm256_storeu_si256((__m256i *)dst, pk);
              r0 = _mm512_mul_pd(_mm512_sub_pd(r0, qd0), v_128);
              r1 = _mm512_mul_pd(_mm512_sub_pd(r1, qd1), v_128);
              r2 = _mm512_mul_pd(_mm512_sub_pd(r2, qd2), v_128);
              r3 = _mm512_mul_pd(_mm512_sub_pd(r3, qd3), v_128);
            }
          }
        }
#endif
        for (; c < nr; ++c) {
          for (int64_t t = 0; t < 4; ++t) {
            int64_t k = k_base + t;
            if (k < K) {
              double val = B[(size_t)k * (size_t)N + (size_t)(j0 + c)];
              double r = fast_b[c]
                  ? (val * inv_eb64[c]) : (ldexp(val, -e_loc[c]) * 64.0);
              for (int q = 0; q < S; ++q) {
                double qd = rint(r);
                uint8_t uval = (uint8_t)((int)qd + 64);
                b_packed[(size_t)q * b_slice_stride + (size_t)nb * b_block_stride
                         + (size_t)kg * 256u + (size_t)c * 4u + (size_t)t] = uval;
                r = (r - qd) * 128.0;
              }
            } else {
              for (int q = 0; q < S; ++q) {
                b_packed[(size_t)q * b_slice_stride + (size_t)nb * b_block_stride
                         + (size_t)kg * 256u + (size_t)c * 4u + (size_t)t] = 0u;
              }
            }
          }
        }
        if (nr < 64) {
          for (int q = 0; q < S; ++q) {
            memset(
                b_packed + (size_t)q * b_slice_stride
                + (size_t)nb * b_block_stride + (size_t)kg * 256u
                + (size_t)nr * 4u,
                0,
                (size_t)(64 - nr) * 4u);
          }
        }
      }
    } else {
      for (int64_t c = 0; c < nr; ++c) {
        double const *br = B + (size_t)(j0 + c) * (size_t)K;
        for (int64_t kg = 0; kg < k4; ++kg) {
          for (int64_t t = 0; t < 4; ++t) {
            int64_t k = kg * 4 + t;
            if (k < K) {
              double val = br[k];
              double r = fast_b[c]
                  ? (val * inv_eb64[c]) : (ldexp(val, -e_loc[c]) * 64.0);
              for (int q = 0; q < S; ++q) {
                double qd = rint(r);
                uint8_t uval = (uint8_t)((int)qd + 64);
                b_packed[(size_t)q * b_slice_stride + (size_t)nb * b_block_stride
                         + (size_t)kg * 256u + (size_t)c * 4u + (size_t)t] = uval;
                r = (r - qd) * 128.0;
              }
            } else {
              for (int q = 0; q < S; ++q) {
                b_packed[(size_t)q * b_slice_stride + (size_t)nb * b_block_stride
                         + (size_t)kg * 256u + (size_t)c * 4u + (size_t)t] = 0u;
              }
            }
          }
        }
      }
      if (nr < 64) {
        for (int64_t kg = 0; kg < k4; ++kg) {
          for (int q = 0; q < S; ++q) {
            memset(
                b_packed + (size_t)q * b_slice_stride
                + (size_t)nb * b_block_stride + (size_t)kg * 256u
                + (size_t)nr * 4u,
                0,
                (size_t)(64 - nr) * 4u);
          }
        }
      }
    }
  }
}

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
#define LOOPTY_OZ_NEEDS_BIAS_SUB 1
#if defined(__GNUC__) || defined(__clang__)
#define LOOPTY_OZ_NOINLINE __attribute__((noinline))
#else
#define LOOPTY_OZ_NOINLINE
#endif
static LOOPTY_OZ_NOINLINE void loopty_oz_micro_6x64(
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  __m512i c00, c01, c02, c03;
  __m512i c10, c11, c12, c13;
  __m512i c20, c21, c22, c23;
  __m512i c30, c31, c32, c33;
  __m512i c40, c41, c42, c43;
  __m512i c50, c51, c52, c53;
  if (accumulate) {
    c00 = _mm512_loadu_si512(d_ptr + 0 * ldd + 0);
    c01 = _mm512_loadu_si512(d_ptr + 0 * ldd + 16);
    c02 = _mm512_loadu_si512(d_ptr + 0 * ldd + 32);
    c03 = _mm512_loadu_si512(d_ptr + 0 * ldd + 48);
    c10 = _mm512_loadu_si512(d_ptr + 1 * ldd + 0);
    c11 = _mm512_loadu_si512(d_ptr + 1 * ldd + 16);
    c12 = _mm512_loadu_si512(d_ptr + 1 * ldd + 32);
    c13 = _mm512_loadu_si512(d_ptr + 1 * ldd + 48);
    c20 = _mm512_loadu_si512(d_ptr + 2 * ldd + 0);
    c21 = _mm512_loadu_si512(d_ptr + 2 * ldd + 16);
    c22 = _mm512_loadu_si512(d_ptr + 2 * ldd + 32);
    c23 = _mm512_loadu_si512(d_ptr + 2 * ldd + 48);
    c30 = _mm512_loadu_si512(d_ptr + 3 * ldd + 0);
    c31 = _mm512_loadu_si512(d_ptr + 3 * ldd + 16);
    c32 = _mm512_loadu_si512(d_ptr + 3 * ldd + 32);
    c33 = _mm512_loadu_si512(d_ptr + 3 * ldd + 48);
    c40 = _mm512_loadu_si512(d_ptr + 4 * ldd + 0);
    c41 = _mm512_loadu_si512(d_ptr + 4 * ldd + 16);
    c42 = _mm512_loadu_si512(d_ptr + 4 * ldd + 32);
    c43 = _mm512_loadu_si512(d_ptr + 4 * ldd + 48);
    c50 = _mm512_loadu_si512(d_ptr + 5 * ldd + 0);
    c51 = _mm512_loadu_si512(d_ptr + 5 * ldd + 16);
    c52 = _mm512_loadu_si512(d_ptr + 5 * ldd + 32);
    c53 = _mm512_loadu_si512(d_ptr + 5 * ldd + 48);
  } else {
    c00 = _mm512_setzero_si512(); c01 = _mm512_setzero_si512();
    c02 = _mm512_setzero_si512(); c03 = _mm512_setzero_si512();
    c10 = _mm512_setzero_si512(); c11 = _mm512_setzero_si512();
    c12 = _mm512_setzero_si512(); c13 = _mm512_setzero_si512();
    c20 = _mm512_setzero_si512(); c21 = _mm512_setzero_si512();
    c22 = _mm512_setzero_si512(); c23 = _mm512_setzero_si512();
    c30 = _mm512_setzero_si512(); c31 = _mm512_setzero_si512();
    c32 = _mm512_setzero_si512(); c33 = _mm512_setzero_si512();
    c40 = _mm512_setzero_si512(); c41 = _mm512_setzero_si512();
    c42 = _mm512_setzero_si512(); c43 = _mm512_setzero_si512();
    c50 = _mm512_setzero_si512(); c51 = _mm512_setzero_si512();
    c52 = _mm512_setzero_si512(); c53 = _mm512_setzero_si512();
  }
  int8_t const *a0 = a_ptr + 0 * lda;
  int8_t const *a1 = a_ptr + 1 * lda;
  int8_t const *a2 = a_ptr + 2 * lda;
  int8_t const *a3 = a_ptr + 3 * lda;
  int8_t const *a4 = a_ptr + 4 * lda;
  int8_t const *a5 = a_ptr + 5 * lda;
  uint8_t const *bp = b_ptr;
  for (int64_t kg = 0; kg < k4_len; ++kg) {
    __m512i b0 = _mm512_loadu_si512((void const *)(bp + 0));
    __m512i b1 = _mm512_loadu_si512((void const *)(bp + 64));
    __m512i b2 = _mm512_loadu_si512((void const *)(bp + 128));
    __m512i b3 = _mm512_loadu_si512((void const *)(bp + 192));
    bp += 256;
    int32_t av;
    __m512i a_vec;
    memcpy(&av, a0 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c00 = _mm512_dpbusd_epi32(c00, b0, a_vec);
    c01 = _mm512_dpbusd_epi32(c01, b1, a_vec);
    c02 = _mm512_dpbusd_epi32(c02, b2, a_vec);
    c03 = _mm512_dpbusd_epi32(c03, b3, a_vec);
    memcpy(&av, a1 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c10 = _mm512_dpbusd_epi32(c10, b0, a_vec);
    c11 = _mm512_dpbusd_epi32(c11, b1, a_vec);
    c12 = _mm512_dpbusd_epi32(c12, b2, a_vec);
    c13 = _mm512_dpbusd_epi32(c13, b3, a_vec);
    memcpy(&av, a2 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c20 = _mm512_dpbusd_epi32(c20, b0, a_vec);
    c21 = _mm512_dpbusd_epi32(c21, b1, a_vec);
    c22 = _mm512_dpbusd_epi32(c22, b2, a_vec);
    c23 = _mm512_dpbusd_epi32(c23, b3, a_vec);
    memcpy(&av, a3 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c30 = _mm512_dpbusd_epi32(c30, b0, a_vec);
    c31 = _mm512_dpbusd_epi32(c31, b1, a_vec);
    c32 = _mm512_dpbusd_epi32(c32, b2, a_vec);
    c33 = _mm512_dpbusd_epi32(c33, b3, a_vec);
    memcpy(&av, a4 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c40 = _mm512_dpbusd_epi32(c40, b0, a_vec);
    c41 = _mm512_dpbusd_epi32(c41, b1, a_vec);
    c42 = _mm512_dpbusd_epi32(c42, b2, a_vec);
    c43 = _mm512_dpbusd_epi32(c43, b3, a_vec);
    memcpy(&av, a5 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c50 = _mm512_dpbusd_epi32(c50, b0, a_vec);
    c51 = _mm512_dpbusd_epi32(c51, b1, a_vec);
    c52 = _mm512_dpbusd_epi32(c52, b2, a_vec);
    c53 = _mm512_dpbusd_epi32(c53, b3, a_vec);
  }
  _mm512_storeu_si512(d_ptr + 0 * ldd + 0, c00);
  _mm512_storeu_si512(d_ptr + 0 * ldd + 16, c01);
  _mm512_storeu_si512(d_ptr + 0 * ldd + 32, c02);
  _mm512_storeu_si512(d_ptr + 0 * ldd + 48, c03);
  _mm512_storeu_si512(d_ptr + 1 * ldd + 0, c10);
  _mm512_storeu_si512(d_ptr + 1 * ldd + 16, c11);
  _mm512_storeu_si512(d_ptr + 1 * ldd + 32, c12);
  _mm512_storeu_si512(d_ptr + 1 * ldd + 48, c13);
  _mm512_storeu_si512(d_ptr + 2 * ldd + 0, c20);
  _mm512_storeu_si512(d_ptr + 2 * ldd + 16, c21);
  _mm512_storeu_si512(d_ptr + 2 * ldd + 32, c22);
  _mm512_storeu_si512(d_ptr + 2 * ldd + 48, c23);
  _mm512_storeu_si512(d_ptr + 3 * ldd + 0, c30);
  _mm512_storeu_si512(d_ptr + 3 * ldd + 16, c31);
  _mm512_storeu_si512(d_ptr + 3 * ldd + 32, c32);
  _mm512_storeu_si512(d_ptr + 3 * ldd + 48, c33);
  _mm512_storeu_si512(d_ptr + 4 * ldd + 0, c40);
  _mm512_storeu_si512(d_ptr + 4 * ldd + 16, c41);
  _mm512_storeu_si512(d_ptr + 4 * ldd + 32, c42);
  _mm512_storeu_si512(d_ptr + 4 * ldd + 48, c43);
  _mm512_storeu_si512(d_ptr + 5 * ldd + 0, c50);
  _mm512_storeu_si512(d_ptr + 5 * ldd + 16, c51);
  _mm512_storeu_si512(d_ptr + 5 * ldd + 32, c52);
  _mm512_storeu_si512(d_ptr + 5 * ldd + 48, c53);
}

static LOOPTY_OZ_NOINLINE void loopty_oz_micro_tail(
    int64_t mr,
    int64_t nr,
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  int64_t n_vecs = (nr + 15) / 16;
  for (int64_t r = 0; r < mr; ++r) {
    __m512i c0 = accumulate ? _mm512_loadu_si512(d_ptr + r * ldd + 0)
                            : _mm512_setzero_si512();
    __m512i c1 = (accumulate && n_vecs > 1)
        ? _mm512_loadu_si512(d_ptr + r * ldd + 16) : _mm512_setzero_si512();
    __m512i c2 = (accumulate && n_vecs > 2)
        ? _mm512_loadu_si512(d_ptr + r * ldd + 32) : _mm512_setzero_si512();
    __m512i c3 = (accumulate && n_vecs > 3)
        ? _mm512_loadu_si512(d_ptr + r * ldd + 48) : _mm512_setzero_si512();
    int8_t const *ar = a_ptr + r * lda;
    uint8_t const *bp = b_ptr;
    for (int64_t kg = 0; kg < k4_len; ++kg) {
      int32_t av;
      memcpy(&av, ar + kg * 4, 4);
      __m512i a_vec = _mm512_set1_epi32(av);
      c0 = _mm512_dpbusd_epi32(
          c0, _mm512_loadu_si512((void const *)(bp + 0)), a_vec);
      if (n_vecs > 1) {
        c1 = _mm512_dpbusd_epi32(
            c1, _mm512_loadu_si512((void const *)(bp + 64)), a_vec);
      }
      if (n_vecs > 2) {
        c2 = _mm512_dpbusd_epi32(
            c2, _mm512_loadu_si512((void const *)(bp + 128)), a_vec);
      }
      if (n_vecs > 3) {
        c3 = _mm512_dpbusd_epi32(
            c3, _mm512_loadu_si512((void const *)(bp + 192)), a_vec);
      }
      bp += 256;
    }
    _mm512_storeu_si512(d_ptr + r * ldd + 0, c0);
    if (n_vecs > 1) _mm512_storeu_si512(d_ptr + r * ldd + 16, c1);
    if (n_vecs > 2) _mm512_storeu_si512(d_ptr + r * ldd + 32, c2);
    if (n_vecs > 3) _mm512_storeu_si512(d_ptr + r * ldd + 48, c3);
  }
}
#elif defined(__AVX2__)
#define LOOPTY_OZ_NEEDS_BIAS_SUB 1
static inline void loopty_oz_micro_block_avx2(
    int64_t mr,
    int64_t nr,
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  int64_t n_vecs = (nr + 7) / 8;
  __m256i ones = _mm256_set1_epi16(1);
  for (int64_t r = 0; r < mr; ++r) {
    __m256i cv[8];
    for (int64_t v = 0; v < n_vecs; ++v) {
      cv[v] = accumulate
          ? _mm256_loadu_si256((__m256i const *)(d_ptr + r * ldd + v * 8))
          : _mm256_setzero_si256();
    }
    int8_t const *ar = a_ptr + r * lda;
    uint8_t const *bp = b_ptr;
    for (int64_t kg = 0; kg < k4_len; ++kg) {
      int32_t av;
      memcpy(&av, ar + kg * 4, 4);
      __m256i a_vec = _mm256_set1_epi32(av);
      for (int64_t v = 0; v < n_vecs; ++v) {
        __m256i bv = _mm256_loadu_si256((__m256i const *)(bp + v * 32));
#if defined(__AVXVNNI__)
        cv[v] = _mm256_dpbusd_epi32(cv[v], bv, a_vec);
#else
        __m256i prod16 = _mm256_maddubs_epi16(bv, a_vec);
        cv[v] = _mm256_add_epi32(cv[v], _mm256_madd_epi16(prod16, ones));
#endif
      }
      bp += 256;
    }
    for (int64_t v = 0; v < n_vecs; ++v) {
      _mm256_storeu_si256((__m256i *)(d_ptr + r * ldd + v * 8), cv[v]);
    }
  }
}
#elif defined(__ARM_FEATURE_DOTPROD)
#define LOOPTY_OZ_NEEDS_BIAS_SUB 0
static inline void loopty_oz_micro_block_sdot(
    int64_t mr,
    int64_t nr,
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  int64_t n_vecs = (nr + 3) / 4;
  int8x16_t v64 = vdupq_n_s8(64);
  for (int64_t r = 0; r < mr; ++r) {
    int32x4_t cv[16];
    for (int64_t v = 0; v < n_vecs; ++v) {
      cv[v] = accumulate ? vld1q_s32(d_ptr + r * ldd + v * 4) : vdupq_n_s32(0);
    }
    int8_t const *ar = a_ptr + r * lda;
    uint8_t const *bp = b_ptr;
    for (int64_t kg = 0; kg < k4_len; ++kg) {
      int32_t av;
      memcpy(&av, ar + kg * 4, 4);
      int8x16_t a_vec = vreinterpretq_s8_s32(vdupq_n_s32(av));
      for (int64_t v = 0; v < n_vecs; ++v) {
        int8x16_t bv = vsubq_s8(
            vreinterpretq_s8_u8(vld1q_u8(bp + v * 16)), v64);
        cv[v] = vdotq_s32(cv[v], bv, a_vec);
      }
      bp += 256;
    }
    for (int64_t v = 0; v < n_vecs; ++v) {
      vst1q_s32(d_ptr + r * ldd + v * 4, cv[v]);
    }
  }
}
#else
#define LOOPTY_OZ_NEEDS_BIAS_SUB 1
static inline void loopty_oz_micro_block_scalar(
    int64_t mr,
    int64_t nr,
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  for (int64_t r = 0; r < mr; ++r) {
    int32_t *dr = d_ptr + r * ldd;
    if (!accumulate) {
      for (int64_t c = 0; c < nr; ++c) dr[c] = 0;
    }
    int8_t const *ar = a_ptr + r * lda;
    uint8_t const *bp = b_ptr;
    for (int64_t kg = 0; kg < k4_len; ++kg) {
      int32_t a0 = (int32_t)ar[kg * 4 + 0];
      int32_t a1 = (int32_t)ar[kg * 4 + 1];
      int32_t a2 = (int32_t)ar[kg * 4 + 2];
      int32_t a3 = (int32_t)ar[kg * 4 + 3];
      for (int64_t c = 0; c < nr; ++c) {
        uint8_t const *bc = bp + c * 4;
        dr[c] += (int32_t)bc[0] * a0 + (int32_t)bc[1] * a1
                 + (int32_t)bc[2] * a2 + (int32_t)bc[3] * a3;
      }
      bp += 256;
    }
  }
}
#endif

static void loopty_oz_gemm_recombine(
    int64_t M,
    int64_t N,
    int64_t K,
    int S,
    int truncate_triangular,
    int8_t const *__restrict__ qa,
    int32_t const *__restrict__ e_a,
    int64_t const *__restrict__ sum_a,
    uint8_t const *__restrict__ b_packed,
    int32_t const *__restrict__ e_b,
    double *__restrict__ C,
    double *__restrict__ out_vnni_s,
    double *__restrict__ out_recomb_s) {
  int64_t k4 = (K + 3) / 4;
  int64_t k_pad = k4 * 4;
  int64_t n_blocks = (N + 63) / 64;
  int64_t MB = (M <= 1024) ? 24 : 48;
  int64_t m_blocks = (M + MB - 1) / MB;
  int64_t total_tiles = m_blocks * n_blocks;
  size_t a_slice_stride = (size_t)M * (size_t)k_pad;
  size_t b_block_stride = (size_t)k4 * 256u;
  size_t b_slice_stride = (size_t)n_blocks * b_block_stride;
  int max_diag = truncate_triangular ? (S - 1) : (2 * S - 2);
  double diag_scale[24];
  for (int d = 0; d <= max_diag; ++d) {
    diag_scale[d] = ldexp(1.0, 2 - (d + 2) * 7);
  }
  int64_t const KS4 = 16384; /* 65536 elements -> max int32 <= 5.4e8 << 2^31 */
  int64_t const KC4 = 128;   /* 512 elements -> 32 KiB B panel fits in L1d */

  int do_time = (out_vnni_s != NULL && out_recomb_s != NULL);
  double t_fused_start = do_time ? loopty_oz_now_sec() : 0.0;
  double vnni_thread_sum = 0.0;
  double recomb_thread_sum = 0.0;

  #pragma omp parallel reduction(+:vnni_thread_sum, recomb_thread_sum) \
      if (total_tiles >= 2 && (int64_t)S * M * N * (K > 0 ? K : 1) >= 65536)
  {
    double c_hi[48 * 64];
    double c_lo[48 * 64];
    int64_t diag_acc[48 * 64];
    int32_t d_acc[48 * 64];
    #pragma omp for schedule(static)
    for (int64_t tile = 0; tile < total_tiles; ++tile) {
      int64_t mb = tile / n_blocks;
      int64_t nb = tile % n_blocks;
      int64_t m0 = mb * MB;
      int64_t m_end = (m0 + MB < M) ? (m0 + MB) : M;
      int64_t m_len = m_end - m0;
      int64_t n0 = nb * 64;
      int64_t nr = (n0 + 64 <= N) ? 64 : (N - n0);

      if (K == 0) {
        for (int64_t r = 0; r < m_len; ++r) {
          double *cr = C + (size_t)(m0 + r) * (size_t)N + (size_t)n0;
          for (int64_t c = 0; c < nr; ++c) cr[c] = 0.0;
        }
        continue;
      }

      for (int64_t r = 0; r < m_len; ++r) {
        memset(c_hi + r * 64, 0, (size_t)nr * sizeof(double));
        memset(c_lo + r * 64, 0, (size_t)nr * sizeof(double));
      }

      for (int diag = max_diag; diag >= 0; --diag) {
        for (int64_t r = 0; r < m_len; ++r) {
          memset(diag_acc + r * 64, 0, (size_t)nr * sizeof(int64_t));
        }
        int p_lo = (diag >= S) ? (diag - S + 1) : 0;
        int p_hi = (diag < S) ? diag : (S - 1);

        double t0 = do_time ? loopty_oz_now_sec() : 0.0;
        for (int p = p_lo; p <= p_hi; ++p) {
          int q = diag - p;
          int8_t const *a_base = qa + (size_t)p * a_slice_stride
                                 + (size_t)m0 * (size_t)k_pad;
          uint8_t const *b_base = b_packed + (size_t)q * b_slice_stride
                                  + (size_t)nb * b_block_stride;
          int64_t const *sa_row = sum_a + (size_t)p * (size_t)M + (size_t)m0;

          for (int64_t ks = 0; ks < k4; ks += KS4) {
            int64_t ks_end = (ks + KS4 < k4) ? (ks + KS4) : k4;
            for (int64_t kg0 = ks; kg0 < ks_end; kg0 += KC4) {
              int64_t kg_len = (kg0 + KC4 <= ks_end) ? KC4 : (ks_end - kg0);
              int acc_flag = (kg0 > ks) ? 1 : 0;
              int8_t const *ap = a_base + kg0 * 4;
              uint8_t const *bp = b_base + (size_t)kg0 * 256u;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
              int64_t r = 0;
              if (nr == 64) {
                for (; r + 6 <= m_len; r += 6) {
                  loopty_oz_micro_6x64(
                      kg_len, ap + r * k_pad, k_pad, bp,
                      d_acc + r * 64, 64, acc_flag);
                }
              }
              if (r < m_len) {
                loopty_oz_micro_tail(
                    m_len - r, nr, kg_len, ap + r * k_pad, k_pad, bp,
                    d_acc + r * 64, 64, acc_flag);
              }
#elif defined(__AVX2__)
              loopty_oz_micro_block_avx2(
                  m_len, nr, kg_len, ap, k_pad, bp, d_acc, 64, acc_flag);
#elif defined(__ARM_FEATURE_DOTPROD)
              loopty_oz_micro_block_sdot(
                  m_len, nr, kg_len, ap, k_pad, bp, d_acc, 64, acc_flag);
#else
              loopty_oz_micro_block_scalar(
                  m_len, nr, kg_len, ap, k_pad, bp, d_acc, 64, acc_flag);
#endif
            }
            for (int64_t r = 0; r < m_len; ++r) {
              int32_t const *dr = d_acc + r * 64;
              int64_t *gr = diag_acc + r * 64;
#if LOOPTY_OZ_NEEDS_BIAS_SUB
              int64_t bias = (ks == 0) ? (64LL * sa_row[r]) : 0LL;
              for (int64_t c = 0; c < nr; ++c) {
                gr[c] += (int64_t)dr[c] - bias;
              }
#else
              for (int64_t c = 0; c < nr; ++c) {
                gr[c] += (int64_t)dr[c];
              }
#endif
            }
          }
        }
        double t1 = do_time ? loopty_oz_now_sec() : 0.0;
        if (do_time) vnni_thread_sum += (t1 - t0);

        double dscale = diag_scale[diag];
        for (int64_t r = 0; r < m_len; ++r) {
          int64_t const *gr = diag_acc + r * 64;
          double *hr = c_hi + r * 64;
          double *lr = c_lo + r * 64;
          for (int64_t c = 0; c < nr; ++c) {
            double term = (double)gr[c] * dscale;
            loopty_oz_dd_add(&hr[c], &lr[c], term);
          }
        }
        double t2 = do_time ? loopty_oz_now_sec() : 0.0;
        if (do_time) recomb_thread_sum += (t2 - t1);
      }

      double t_st0 = do_time ? loopty_oz_now_sec() : 0.0;
      for (int64_t r = 0; r < m_len; ++r) {
        int32_t ea = e_a[m0 + r];
        double const *hr = c_hi + r * 64;
        double const *lr = c_lo + r * 64;
        double *cr = C + (size_t)(m0 + r) * (size_t)N + (size_t)n0;
        for (int64_t c = 0; c < nr; ++c) {
          int esum = (int)ea + (int)e_b[n0 + c];
          cr[c] = ldexp(hr[c] + lr[c], esum);
        }
      }
      if (do_time) recomb_thread_sum += (loopty_oz_now_sec() - t_st0);
    }
  }

  if (do_time) {
    double fused_wall = loopty_oz_now_sec() - t_fused_start;
    double denom = vnni_thread_sum + recomb_thread_sum;
    if (denom > 0.0) {
      *out_vnni_s = fused_wall * (vnni_thread_sum / denom);
      *out_recomb_s = fused_wall * (recomb_thread_sum / denom);
    } else {
      *out_vnni_s = fused_wall;
      *out_recomb_s = 0.0;
    }
  }
}
"""


def emit_c_ozaki_fp64_gemm_source(
    *,
    fn_name: str = "loopty_ozaki_fp64_gemm",
    slices: int = 8,
    truncate_triangular: bool = True,
    trans_b: bool = False,
) -> str:
    """Emit portable + AVX-512 VNNI + AVX2 + ARM64 SDOT Ozaki I FP64 GEMM C source."""
    if slices < 1 or slices > 12:
        raise ValueError(f"Ozaki slices must be in [1, 12], got {slices}")
    tri_flag = 1 if truncate_triangular else 0
    tb_flag = 1 if trans_b else 0
    n_pairs = (slices * (slices + 1) // 2) if truncate_triangular else (slices * slices)
    return f"""\
/* Loopty verified native-C Ozaki I INT8-VNNI -> FP64 GEMM.
 * Slices S={slices} (7 bits/slice, {slices * 7} mantissa bits,
 * upper_triangular={bool(truncate_triangular)}, {n_pairs} INT8 slice GEMMs).
 * ISA dispatch: AVX-512 VNNI (_mm512_dpbusd_epi32) -> AVX2 / AVX-VNNI
 *               -> ARM64 SDOT (vdotq_s32) -> portable C99 fallback.
 */
{_C_OZAKI_VNNI_COMMON}

void {fn_name}(
    int64_t M,
    int64_t N,
    int64_t K,
    double const *__restrict__ A,
    double const *__restrict__ B,
    double *__restrict__ C,
    int8_t *__restrict__ qa_ws,
    int32_t *__restrict__ ea_ws,
    int64_t *__restrict__ suma_ws,
    uint8_t *__restrict__ bpk_ws,
    int32_t *__restrict__ eb_ws,
    double *__restrict__ timings_out) {{
  if (M <= 0 || N <= 0) {{
    if (timings_out) {{
      timings_out[0] = 0.0; timings_out[1] = 0.0;
      timings_out[2] = 0.0; timings_out[3] = 0.0;
    }}
    return;
  }}
  int const S = {slices};
  int64_t k4 = (K + 3) / 4;
  int64_t k_pad = (k4 > 0) ? (k4 * 4) : 4;
  int64_t n_blocks = (N + 63) / 64;
  int own_qa = (qa_ws == NULL);
  int own_ea = (ea_ws == NULL);
  int own_sa = (suma_ws == NULL);
  int own_bp = (bpk_ws == NULL);
  int own_eb = (eb_ws == NULL);
  if (own_qa) qa_ws = (int8_t *)malloc((size_t)S * (size_t)M * (size_t)k_pad);
  if (own_ea) ea_ws = (int32_t *)malloc((size_t)M * sizeof(int32_t));
  if (own_sa) suma_ws = (int64_t *)malloc((size_t)S * (size_t)M * sizeof(int64_t));
  if (own_bp) {{
    size_t b_sz = (size_t)S * (size_t)n_blocks
                  * (size_t)(k4 > 0 ? k4 : 1) * 256u;
    bpk_ws = (uint8_t *)malloc(b_sz);
  }}
  if (own_eb) eb_ws = (int32_t *)malloc((size_t)N * sizeof(int32_t));
  if (!qa_ws || !ea_ws || !suma_ws || !bpk_ws || !eb_ws) {{
    if (own_qa) free(qa_ws);
    if (own_ea) free(ea_ws);
    if (own_sa) free(suma_ws);
    if (own_bp) free(bpk_ws);
    if (own_eb) free(eb_ws);
    return;
  }}

  double t0 = timings_out ? loopty_oz_now_sec() : 0.0;
  if (K > 0) {{
    loopty_oz_split_a(M, K, S, A, qa_ws, ea_ws, suma_ws);
    loopty_oz_split_b(N, K, S, {tb_flag}, B, bpk_ws, eb_ws);
  }}
  double t1 = timings_out ? loopty_oz_now_sec() : 0.0;
  double vnni_s = 0.0, recomb_s = 0.0;
  loopty_oz_gemm_recombine(
      M, N, K, S, {tri_flag},
      qa_ws, ea_ws, suma_ws, bpk_ws, eb_ws, C,
      timings_out ? &vnni_s : NULL,
      timings_out ? &recomb_s : NULL);
  double t2 = timings_out ? loopty_oz_now_sec() : 0.0;
  if (timings_out) {{
    timings_out[0] = t1 - t0;
    timings_out[1] = vnni_s;
    timings_out[2] = recomb_s;
    timings_out[3] = t2 - t0;
  }}

  if (own_qa) free(qa_ws);
  if (own_ea) free(ea_ws);
  if (own_sa) free(suma_ws);
  if (own_bp) free(bpk_ws);
  if (own_eb) free(eb_ws);
}}
"""


class CCompiledOzakiFP64Gemm:
    """Compiled native-C Ozaki I INT8-VNNI -> FP64 GEMM callable."""

    def __init__(
        self,
        *,
        slices: int = 8,
        truncate_triangular: bool = True,
        trans_b: bool = False,
        lowering: COzakiFP64GemmLowering | None = None,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> None:
        if slices < 1 or slices > 12:
            raise ValueError(f"Ozaki slices must be in [1, 12], got {slices}")
        self.slices = int(slices)
        self.bits_per_slice = 7
        self.covered_mantissa_bits = self.slices * self.bits_per_slice
        self.truncate_triangular = bool(truncate_triangular)
        self.n_slice_products = (
            self.slices * (self.slices + 1) // 2
            if self.truncate_triangular
            else self.slices * self.slices
        )
        self.lowering = lowering
        self.trans_b = (
            lowering.trans_b if lowering is not None else bool(trans_b)
        )
        base_name = (
            lowering.fn_name
            if lowering is not None
            else f"loopty_ozaki_fp64_gemm_s{self.slices}"
        )
        self.fn_name = (
            f"{base_name}_tri{int(self.truncate_triangular)}_tb{int(self.trans_b)}"
        )
        self.c_source = emit_c_ozaki_fp64_gemm_source(
            fn_name=self.fn_name,
            slices=self.slices,
            truncate_triangular=self.truncate_triangular,
            trans_b=self.trans_b,
        )
        # fp_contract_off preserves exact TwoSum EFT invariants (0-ULP ISA parity)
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
        self.isa_label = preferred_c_vnni_isa() if native else "portable"

        fn = getattr(lib, self.fn_name)
        vp = ctypes.c_void_p
        i64 = ctypes.c_int64
        fn.argtypes = [i64, i64, i64, vp, vp, vp, vp, vp, vp, vp, vp, vp]
        fn.restype = None
        self._fn = fn

        self._ws_lock = threading.Lock()
        self._qa_ws = np.empty(0, dtype=np.int8)
        self._ea_ws = np.empty(0, dtype=np.int32)
        self._sa_ws = np.empty(0, dtype=np.int64)
        self._bp_ws = np.empty(0, dtype=np.uint8)
        self._eb_ws = np.empty(0, dtype=np.int32)

    def _ensure_workspace(
        self, m: int, n: int, k: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k4 = (k + 3) // 4
        k_pad = max(k4 * 4, 4)
        n_blocks = (n + 63) // 64
        qa_len = self.slices * m * k_pad
        sa_len = self.slices * m
        bp_len = self.slices * n_blocks * max(k4, 1) * 256
        if self._qa_ws.size < qa_len:
            self._qa_ws = np.empty(qa_len, dtype=np.int8)
        if self._ea_ws.size < m:
            self._ea_ws = np.empty(m, dtype=np.int32)
        if self._sa_ws.size < sa_len:
            self._sa_ws = np.empty(sa_len, dtype=np.int64)
        if self._bp_ws.size < bp_len:
            self._bp_ws = np.empty(bp_len, dtype=np.uint8)
        if self._eb_ws.size < n:
            self._eb_ws = np.empty(n, dtype=np.int32)
        return self._qa_ws, self._ea_ws, self._sa_ws, self._bp_ws, self._eb_ws

    def _execute_2d(
        self,
        a_arr: np.ndarray,
        b_arr: np.ndarray,
        *,
        out: np.ndarray | None = None,
        collect_timings: bool = False,
    ) -> tuple[np.ndarray, OzakiGemmTimings | None]:
        m, k = int(a_arr.shape[0]), int(a_arr.shape[1])
        if self.trans_b:
            n, kb = int(b_arr.shape[0]), int(b_arr.shape[1])
        else:
            kb, n = int(b_arr.shape[0]), int(b_arr.shape[1])
        if kb != k:
            raise ValueError(
                f"incompatible GEMM shapes A={a_arr.shape}, B={b_arr.shape} "
                f"(trans_b={self.trans_b})"
            )

        if out is None:
            out_arr = np.empty((m, n), dtype=np.float64)
        else:
            if out.shape != (m, n):
                raise ValueError(
                    f"out shape {out.shape} does not match expected {(m, n)}"
                )
            out_arr = out
        work_out = (
            out_arr
            if (out_arr.dtype == np.float64 and out_arr.flags.c_contiguous)
            else np.empty((m, n), dtype=np.float64)
        )

        timings_arr = np.zeros(4, dtype=np.float64) if collect_timings else None
        t_ptr = (
            ctypes.c_void_p(timings_arr.ctypes.data)
            if timings_arr is not None
            else ctypes.c_void_p(0)
        )
        vp = ctypes.c_void_p
        with self._ws_lock:
            qa, ea, sa, bp, eb = self._ensure_workspace(m, n, k)
            self._fn(
                m,
                n,
                k,
                vp(a_arr.ctypes.data),
                vp(b_arr.ctypes.data),
                vp(work_out.ctypes.data),
                vp(qa.ctypes.data),
                vp(ea.ctypes.data),
                vp(sa.ctypes.data),
                vp(bp.ctypes.data),
                vp(eb.ctypes.data),
                t_ptr,
            )

        if work_out is not out_arr:
            out_arr[...] = work_out.astype(out_arr.dtype, copy=False)

        timings = (
            OzakiGemmTimings(
                split_s=float(timings_arr[0]),
                vnni_gemm_s=float(timings_arr[1]),
                recombine_s=float(timings_arr[2]),
                total_s=float(timings_arr[3]),
            )
            if timings_arr is not None
            else None
        )
        return out_arr, timings

    def _input(self, name: str, value: Any) -> np.ndarray:
        """An input as contiguous float64. A NaN has no slices, so it is refused."""
        from loopty.ir.contract import argument_array

        array = argument_array(self.fn_name, name, value, np.float64, written=False)
        finite = np.isfinite(array)
        if not finite.all():
            at = tuple(int(i) for i in np.argwhere(~finite)[0])
            raise ValueError(
                f"{name}{list(at)} is {array[at]}, and {self.fn_name} multiplies "
                "finite numbers only: it splits each entry into integers"
            )
        return array

    def _execute(
        self,
        a: Any,
        b: Any,
        *,
        out: np.ndarray | None = None,
        collect_timings: bool = False,
    ) -> tuple[np.ndarray, OzakiGemmTimings | None]:
        from loopty.ir.contract import argument_array

        low = self.lowering
        names = (low.a_name, low.b_name, low.out_name) if low else ("A", "B", "out")
        a_arr = self._input(names[0], a)
        b_arr = self._input(names[1], b)
        if out is not None:
            # written through a copy where it has strides
            out = argument_array(
                self.fn_name, names[2], out, np.float64, written=True,
                in_place=lambda _array: True,
            )
        if a_arr.ndim == 2 and b_arr.ndim == 2:
            return self._execute_2d(
                a_arr, b_arr, out=out, collect_timings=collect_timings
            )
        if a_arr.ndim in (2, 3) and b_arr.ndim in (2, 3) and (
            a_arr.ndim == 3 or b_arr.ndim == 3
        ):
            a_bat = a_arr.ndim == 3
            b_bat = b_arr.ndim == 3
            if a_bat and b_bat and a_arr.shape[0] != b_arr.shape[0]:
                raise ValueError(
                    f"mismatched batch sizes: A={a_arr.shape}, B={b_arr.shape}"
                )
            batch = int(a_arr.shape[0]) if a_bat else int(b_arr.shape[0])
            m = int(a_arr.shape[-2])
            n = int(b_arr.shape[-2] if self.trans_b else b_arr.shape[-1])
            if out is None:
                out_arr = np.empty((batch, m, n), dtype=np.float64)
            else:
                if out.shape != (batch, m, n):
                    raise ValueError(
                        f"out shape {out.shape} does not match expected {(batch, m, n)}"
                    )
                out_arr = out
            tot_split = tot_vnni = tot_recomb = tot_all = 0.0
            for idx in range(batch):
                a_i = a_arr[idx] if a_bat else a_arr
                b_i = b_arr[idx] if b_bat else b_arr
                _, ti = self._execute_2d(
                    a_i, b_i, out=out_arr[idx], collect_timings=collect_timings
                )
                if ti is not None:
                    tot_split += ti.split_s
                    tot_vnni += ti.vnni_gemm_s
                    tot_recomb += ti.recombine_s
                    tot_all += ti.total_s
            timings = (
                OzakiGemmTimings(tot_split, tot_vnni, tot_recomb, tot_all)
                if collect_timings
                else None
            )
            return out_arr, timings
        raise ValueError(
            f"expected 2D or 3D-batched matrices A and B, got shapes "
            f"{a_arr.shape} and {b_arr.shape}"
        )

    def run_timed(
        self,
        a: Any,
        b: Any,
        *,
        out: np.ndarray | None = None,
    ) -> tuple[np.ndarray, OzakiGemmTimings]:
        """Execute Ozaki INT8-VNNI FP64 GEMM and return ``(C, timings)``."""
        res, timings = self._execute(a, b, out=out, collect_timings=True)
        assert timings is not None
        return res, timings

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.lowering is not None and (
            kwargs
            and any(
                k in kwargs
                for k in (
                    self.lowering.a_name,
                    self.lowering.b_name,
                    self.lowering.out_name,
                )
            )
        ):
            low = self.lowering
            bound = dict(zip(low.param_order, args, strict=False))
            bound.update(kwargs)
            a_raw = bound[low.a_name]
            b_raw = bound[low.b_name]
            out_raw = bound[low.out_name]
            if hasattr(a_raw, "numpy"):
                a_raw = a_raw.numpy()
            if hasattr(b_raw, "numpy"):
                b_raw = b_raw.numpy()
            if hasattr(out_raw, "numpy"):
                out_raw = out_raw.numpy()
            self._execute(a_raw, b_raw, out=out_raw, collect_timings=False)
            return {low.out_name: out_raw}

        if len(args) == 2 and not (set(kwargs) - {"out"}):
            res, _ = self._execute(
                args[0], args[1], out=kwargs.get("out"), collect_timings=False
            )
            return res
        if len(args) == 3 and not kwargs:
            res, _ = self._execute(args[0], args[1], out=args[2], collect_timings=False)
            return res
        if "a" in kwargs and "b" in kwargs:
            res, _ = self._execute(
                kwargs["a"], kwargs["b"], out=kwargs.get("out"), collect_timings=False
            )
            return res
        raise TypeError(
            "expected (A, B[, out]) or keyword kernel arguments matching lowering"
        )


def compile_c_ozaki_fp64_gemm(
    slices: int | None = None,
    *,
    truncate_triangular: bool | None = None,
    trans_b: bool = False,
    kernel: Any = None,
    lowering: COzakiFP64GemmLowering | None = None,
    native: bool = True,
    openmp: bool = True,
    extra_flags: Sequence[str] = (),
) -> CCompiledOzakiFP64Gemm:
    """Compile a verified Ozaki I INT8-VNNI -> FP64 GEMM native C callable.

    Splits FP64 inputs into ``slices`` exact non-overlapping 7-bit signed
    ``int8`` slices, which count in steps of the largest entry of the row of ``A``
    and of the column of ``B``. ``7 * slices`` bits below that entry are kept, and
    what is smaller is cut off (:func:`loopty.derive.accuracy.ozaki_slice` has the
    bound of the error).
    Executes the ``S*(S+1)/2`` upper-triangular slice products ``p + q < S``
    via AVX-512 VNNI ``_mm512_dpbusd_epi32`` (with AVX2, ARM64 ``vdotq_s32``,
    and portable C99 fallbacks), and recombines exact ``int64`` diagonal sums
    with double-double ``TwoSum`` + exact power-of-2 ``ldexp`` scaling.

    When ``kernel`` or ``lowering`` is provided, verifies the permanent TCB
    dense GEMM / batched-GEMM domain contract gate before lowering.
    """
    inferred_slices: int | None = lowering.slices if lowering is not None else None
    inferred_tri: bool | None = (
        lowering.truncate_triangular if lowering is not None else None
    )
    if lowering is None and kernel is not None:
        # Unwrap Derivation objects (from derive(k).factor(method="ozaki", ...))
        steps = getattr(kernel, "steps", None)
        if steps:
            last_meta = getattr(steps[-1], "metadata", None)
            if isinstance(last_meta, Mapping) and "derived_result" in last_meta:
                kernel = last_meta["derived_result"]
        if hasattr(kernel, "kernel") and hasattr(kernel, "evidence"):
            kernel = kernel.kernel
        origin = getattr(kernel, "_origin", None)
        term = getattr(origin, "term", None) if origin is not None else None
        if term is None:
            term = getattr(kernel, "term", kernel)
        lowering = detect_c_ozaki_fp64_gemm(term)
        if lowering is None:
            raise ValueError(
                f"kernel {getattr(term, 'name', term)!r} is not a dense 2D or "
                "3D-batched FP64 GEMM eligible for Ozaki INT8-VNNI lowering "
                "(rejected by TCB gate)"
            )
        ev = getattr(kernel, "evidence", None)
        if ev is not None and isinstance(ev.higham_report, Mapping):
            rep = ev.higham_report
            if rep.get("slice_dtype") == "int8" and "slices" in rep:
                inferred_slices = int(rep["slices"])
            if "truncate_triangular" in rep:
                inferred_tri = bool(rep["truncate_triangular"])
    resolved_slices = (
        int(slices)
        if slices is not None
        else (inferred_slices if inferred_slices is not None else 8)
    )
    resolved_tri = (
        bool(truncate_triangular)
        if truncate_triangular is not None
        else (inferred_tri if inferred_tri is not None else True)
    )
    return CCompiledOzakiFP64Gemm(
        slices=resolved_slices,
        truncate_triangular=resolved_tri,
        trans_b=trans_b,
        lowering=lowering,
        native=native,
        openmp=openmp,
        extra_flags=extra_flags,
    )
