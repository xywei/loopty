"""Host CPU ISA detection, C shared-library compilation, and BF16 codecs."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from loopty.backends.hw_arch import (
    CpuArchSpec,
    read_cpu_flag_tokens,
    select_cpu_arch_from_flags,
)
from loopty.backends.toolchain import C_FLAGS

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

    @property
    def capabilities(self) -> frozenset[str]:
        """Return canonical :mod:`loopty.backends.hw_arch` capability tokens."""
        caps: set[str] = set()
        if self.avx2:
            caps.add("avx2")
        if self.fma:
            caps.add("fma")
        if self.avx512f:
            caps.add("avx512f")
        if self.avx512bw:
            caps.add("avx512bw")
        if self.avx512vl:
            caps.add("avx512vl")
        if self.avx512vnni:
            caps.update(("avx512_vnni", "vnni"))
        if self.avx512bf16:
            caps.update(("avx512_bf16", "bf16"))
        if self.avx512fp16:
            caps.update(("avx512_fp16", "fp16"))
        if self.avx_vnni:
            caps.add("avx_vnni")
        if self.arm_neon:
            caps.add("neon")
        if self.arm_dotprod:
            caps.update(("arm_dotprod", "dotprod"))
        if self.arm_bf16:
            caps.update(("arm_bf16", "bf16"))
        return frozenset(caps)

    def supports(self, cap: str) -> bool:
        """Return ``True`` iff this host ISA advertises capability ``cap``."""
        return cap in self.capabilities

    def cpu_arch_spec(self) -> CpuArchSpec:
        """Resolve the closest registered :class:`CpuArchSpec` for this host ISA."""
        tokens = set(self.capabilities)
        if self.avx512f and self.avx512bw and self.avx512vl:
            tokens.add("avx512dq")
            if self.fma or self.avx512bf16 or self.avx512vnni:
                tokens.add("fma")
        return select_cpu_arch_from_flags(self.arch, tokens)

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
    return read_cpu_flag_tokens()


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
    if h.supports("avx512f") and h.supports("avx512_bf16"):
        return "avx512_bf16"
    if h.supports("arm_bf16"):
        return "arm_bf16"
    return "portable"


def preferred_c_vnni_isa(host: HostCIsa | None = None) -> str:
    """Return preferred native-C INT8 dot-product ISA label for ``host``."""
    h = detect_host_c_isa() if host is None else host
    if h.supports("avx512f") and h.supports("avx512_vnni"):
        return "avx512_vnni"
    if h.supports("avx_vnni"):
        return "avx_vnni"
    if h.supports("avx2"):
        return "avx2"
    if h.supports("arm_dotprod"):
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
    for candidate in (os.environ.get("CC", ""), "cc", "gcc", "clang"):
        if candidate and shutil.which(candidate):
            return candidate
    raise RuntimeError(
        "no C compiler (CC/cc/gcc/clang) found to compile native pipeline"
    )


def _compile_shared_c(
    source: str,
    prefix: str,
    flags: Sequence[str],
) -> tuple[ctypes.CDLL, tuple[str, ...], Path]:
    from loopty.backends._atomic_io import file_lock
    from loopty.backends.disk_cache import compiler_identity, private_dir
    from loopty.backends.native_c import host_cpu_fingerprint
    from loopty.backends.toolchain import build_flags

    cc = _find_host_cc()
    used_flags = tuple(dict.fromkeys((*flags, *build_flags(cc))))
    # -march=native makes other code on another processor
    made_by = (compiler_identity(cc), host_cpu_fingerprint())
    payload = f"{made_by}\n{' '.join(used_flags)}\n{source}"
    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    cache_dir = private_dir("isa_simd")
    so_path = cache_dir / f"{prefix}_{key}.so"
    lock_path = cache_dir / f".{prefix}_{key}.lock"

    with _C_LIB_LOCK:
        cached = _C_LIB_CACHE.get(key)
        if cached is not None and so_path.exists():
            return cached, used_flags, so_path
        if not so_path.exists():
            with (
                file_lock(lock_path, best_effort=True),
                tempfile.TemporaryDirectory(
                    prefix=f".tmp_{prefix}_{key[:8]}_", dir=str(cache_dir)
                ) as stage_str,
            ):
                if not so_path.exists():
                    stage_dir = Path(stage_str)
                    c_path = stage_dir / f"{prefix}_{key}.c"
                    tmp_so = stage_dir / f"{prefix}_{key}.so"
                    c_path.write_text(source, encoding="utf-8")
                    cmd = [cc, *used_flags, str(c_path), "-o", str(tmp_so), "-lm"]
                    done = subprocess.run(
                        cmd, check=False, capture_output=True, text=True
                    )
                    if done.returncode != 0 and "-fopenmp" in used_flags:
                        # Fallback if toolchain lacks OpenMP runtime (minimal clang)
                        no_omp = tuple(f for f in used_flags if f != "-fopenmp")
                        cmd2 = [cc, *no_omp, str(c_path), "-o", str(tmp_so), "-lm"]
                        done2 = subprocess.run(
                            cmd2, check=False, capture_output=True, text=True
                        )
                        if done2.returncode != 0:
                            raise RuntimeError(
                                f"C compilation failed ({' '.join(cmd2)}):\n"
                                f"{done2.stderr}"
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


def as_float32(x: Any) -> np.ndarray:
    """``x`` in float32, such that rounding it again to fewer bits is right.

    Rounded to the nearest float32, a float64 number can become a tie that it was
    not. Rounded toward zero, with the last bit set where it is inexact, it cannot.
    """
    x = np.asarray(x)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        near = x.astype(np.float32)
        if x.dtype.kind != "f" or x.dtype.itemsize <= 4:
            return near
        bits = near.view(np.uint32) - (np.abs(near.astype(x.dtype)) > np.abs(x))
        odd = (bits | ((near != x) & ~np.isnan(x))).astype(np.uint32)
    return np.where(np.isnan(x), near, odd.view(np.float32))


def encode_bf16_u16(x: Any) -> np.ndarray:
    """Encode a float array to IEEE round-to-nearest-even BF16 ``uint16``."""
    f32 = np.ascontiguousarray(as_float32(x))
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    qnan = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.ascontiguousarray(np.where(is_nan, qnan, rounded).astype(np.uint16))


def _call_encode_bf16_u16(x: Any) -> np.ndarray:
    from loopty.backends import c_isa_simd as _pkg

    return _pkg.encode_bf16_u16(x)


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
        else _call_encode_bf16_u16(w_nk)
    )
    layout = _bf16_pair_block_layout(nr)
    return PackedBF16Weights(
        w_bf16=layout.pack(w_u16),
        orig_shape=orig_shape,
        layout=layout,
        nr=nr,
        transposed=transposed,
    )

