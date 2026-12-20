"""Zero-boilerplate CUDA cubin compiler and launcher for emitted SOTA kernels.

Wraps any :class:`~loopty.cuda.mma_ptx.EmittedCudaKernel` produced by Loopty's
TCB-gated Stage-2 emitters (:func:`~loopty.cuda.mma_ptx.emit_fa2_mma_sync_cuda`,
:func:`~loopty.cuda.tma_wgmma.emit_fa3_wgmma_cuda`,
:func:`~loopty.cuda.mma_ptx.emit_dmma_multiwarp_cuda`, or
:func:`~loopty.cuda.decode_fp16.emit_decode_fp16_gqa_cuda`) so it can be:

1. Compiled offline or online to a cached cubin via ``nvcc -cubin -O3``
   (:func:`loopty.cuda.build.build_cubin`) with exact ``ptxas`` register and
   spill-byte diagnostics (:attr:`CompiledCudaKernel.zero_spills`).
2. Launched live on an NVIDIA GPU in one call on PyTorch, CuPy, Numba, or any
   ``__cuda_array_interface__`` device tensor, automatically configuring
   ``CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`` for ``> 48 KB`` Hopper
   and Ampere dynamic shared-memory kernels.

Zero heavy top-level imports: importing this module never pulls in ``numpy``,
``islpy``, ``loopy``, ``pyopencl``, ``torch``, or ``cuda.core``.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loopty.cuda.build import Build, build_cubin
from loopty.cuda.mma_ptx import EmittedCudaKernel

__all__ = [
    "CompiledCudaKernel",
    "PtxasStats",
    "compile_emitted_cuda",
    "parse_cubin_ptxas_stats",
]

# CUDA Driver API constants (stable ABI across CUDA 11/12/13+).
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_DEFAULT_MAX_STATIC_SMEM = 48 * 1024


@dataclass(frozen=True)
class PtxasStats:
    """Per-kernel ``ptxas -v`` resource summary extracted from ``Build.ptxas_log``."""

    registers: int
    smem_bytes: int
    cmem_bytes: int
    spill_stores_bytes: int
    spill_loads_bytes: int
    lmem_bytes: int

    @property
    def zero_spills(self) -> bool:
        """True iff ptxas reported zero stack spill stores and loads."""
        return self.spill_stores_bytes == 0 and self.spill_loads_bytes == 0


def parse_cubin_ptxas_stats(
    ptxas_log: str,
    symbol: str | None = None,
) -> PtxasStats:
    """Parse ``ptxas -v`` register, smem, and spill counts for ``symbol``."""
    section = ptxas_log
    if symbol:
        marker = f"Compiling entry function '{symbol}'"
        idx = ptxas_log.find(marker)
        if idx >= 0:
            nxt = ptxas_log.find("Compiling entry function '", idx + len(marker))
            section = ptxas_log[idx:nxt] if nxt >= 0 else ptxas_log[idx:]

    def _max_int(pattern: str) -> int:
        vals = [int(m.group(1)) for m in re.finditer(pattern, section)]
        return max(vals) if vals else 0

    regs = _max_int(r"Used\s+(\d+)\s+registers")
    smem = _max_int(r"(\d+)\s+bytes\s+smem")
    cmem = _max_int(r"(\d+)\s+bytes\s+cmem\[0\]")
    spill_st = _max_int(r"(\d+)\s+bytes\s+spill\s+stores")
    spill_ld = _max_int(r"(\d+)\s+bytes\s+spill\s+loads")
    lmem = _max_int(r"(\d+)\s+bytes\s+lmem")
    return PtxasStats(
        registers=regs,
        smem_bytes=smem,
        cmem_bytes=cmem,
        spill_stores_bytes=spill_st,
        spill_loads_bytes=spill_ld,
        lmem_bytes=lmem,
    )


def _extract_device_ptr(obj: Any) -> int:
    """Extract a 64-bit CUDA device pointer from any GPU array/tensor."""
    if obj is None:
        return 0
    if isinstance(obj, int):
        return obj
    if hasattr(obj, "data_ptr") and callable(obj.data_ptr):
        return int(obj.data_ptr())
    iface = getattr(obj, "__cuda_array_interface__", None)
    if isinstance(iface, dict) and "data" in iface:
        return int(iface["data"][0])
    data = getattr(obj, "data", None)
    if data is not None and hasattr(data, "ptr"):
        return int(data.ptr)
    raise TypeError(
        f"cannot extract CUDA device pointer from {type(obj).__name__}; "
        "expected a PyTorch CUDA tensor, CuPy array, or __cuda_array_interface__"
    )


def _extract_stream_ptr(stream: Any) -> int:
    """Extract a raw CUstream pointer handle (0 for legacy default stream)."""
    if stream is None or stream == 0:
        return 0
    if isinstance(stream, int):
        return stream
    if hasattr(stream, "cuda_stream"):
        return int(stream.cuda_stream)
    if hasattr(stream, "__cuda_stream__"):
        proto = stream.__cuda_stream__()
        if isinstance(proto, tuple) and len(proto) >= 2:
            return int(proto[1])
    if hasattr(stream, "ptr"):
        return int(stream.ptr)
    if hasattr(stream, "handle"):
        return int(stream.handle)
    return 0


class _CudaDriver:
    """Minimal lazy ``ctypes`` binding to ``libcuda.so.1``."""

    _instance: _CudaDriver | None = None

    def __init__(self) -> None:
        lib = None
        for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError(
                "CUDA driver library (libcuda.so.1) not found on this machine"
            )
        self.lib = lib
        self._bind()

    def _bind(self) -> None:
        lib = self.lib
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int

        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cuCtxGetCurrent.restype = ctypes.c_int

        lib.cuModuleLoadData.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.cuModuleLoadData.restype = ctypes.c_int

        lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        lib.cuModuleUnload.restype = ctypes.c_int

        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = ctypes.c_int

        lib.cuFuncSetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.cuFuncSetAttribute.restype = ctypes.c_int

        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,  # f
            ctypes.c_uint,  # gridDimX
            ctypes.c_uint,  # gridDimY
            ctypes.c_uint,  # gridDimZ
            ctypes.c_uint,  # blockDimX
            ctypes.c_uint,  # blockDimY
            ctypes.c_uint,  # blockDimZ
            ctypes.c_uint,  # sharedMemBytes
            ctypes.c_void_p,  # hStream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.POINTER(ctypes.c_void_p),  # extra
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int

        lib.cuCtxSynchronize.argtypes = []
        lib.cuCtxSynchronize.restype = ctypes.c_int

    @classmethod
    def get(cls) -> _CudaDriver:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def check(self, code: int, op: str) -> None:
        if code != 0:
            raise RuntimeError(f"CUDA driver call {op} failed with error code {code}")


def _discover_cuda_include_dirs(nvcc: str) -> tuple[Path, ...]:
    """Locate sibling CUDA toolkit include directory when ``nvcc`` is symlinked."""
    found = shutil.which(nvcc)
    if found is None:
        return ()
    raw = Path(found)
    resolved = raw.resolve()
    if (resolved.parent.parent / "include" / "cuda_runtime.h").is_file():
        return ()
    candidates = [raw.parent.parent / "include"]
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var, "").strip()
        if val:
            candidates.append(Path(val) / "include")
    for cand in candidates:
        if (cand / "cuda_runtime.h").is_file():
            return (cand,)
    return ()


class CompiledCudaKernel:
    """Zero-boilerplate compiler & live launcher for an :class:`EmittedCudaKernel`.

    Parameters
    ----------
    emitted:
        The TCB-verified :class:`EmittedCudaKernel` to compile and launch.
    default_n_splits:
        Default Split-K partition count for ``decode_fp16_gqa`` kernels.
    compile_now:
        If ``True``, immediately compiles the CUDA source to a cubin via ``nvcc``.
    nvcc:
        Optional path/name of the ``nvcc`` executable.
    extra_flags:
        Extra flags passed to :func:`loopty.cuda.build.build_cubin`.
    """

    def __init__(
        self,
        emitted: EmittedCudaKernel,
        *,
        default_n_splits: int = 64,
        compile_now: bool = False,
        nvcc: str = "nvcc",
        extra_flags: tuple[str, ...] = (),
    ) -> None:
        if not isinstance(emitted, EmittedCudaKernel):
            raise TypeError(
                f"CompiledCudaKernel expects EmittedCudaKernel, "
                f"got {type(emitted).__name__}"
            )
        self.emitted = emitted
        self.default_n_splits = int(default_n_splits)
        self._nvcc = nvcc
        self._extra_flags = tuple(extra_flags)
        self._build: Build | None = None
        self._stats_cache: dict[str | None, PtxasStats] = {}
        self._driver_module: ctypes.c_void_p | None = None
        self._driver_funcs: dict[str, ctypes.c_void_p] = {}
        self._configured_smem: dict[str, int] = {}
        if compile_now:
            self.compile()

    @property
    def name(self) -> str:
        return self.emitted.name

    @property
    def arch(self) -> str:
        return self.emitted.arch

    @property
    def source(self) -> str:
        return self.emitted.source

    @property
    def template(self) -> str:
        return str(self.emitted.metadata.get("template", ""))

    @property
    def build(self) -> Build:
        return self.compile()

    def compile(
        self,
        *,
        nvcc: str | None = None,
        extra_flags: tuple[str, ...] | None = None,
    ) -> Build:
        """Compile the kernel to a cached cubin via ``nvcc -cubin -O3``."""
        if self._build is None:
            eff_nvcc = self._nvcc if nvcc is None else nvcc
            inc_flags = tuple(
                flag
                for inc in _discover_cuda_include_dirs(eff_nvcc)
                for flag in ("-I", str(inc))
            )
            user_flags = (
                self._extra_flags if extra_flags is None else tuple(extra_flags)
            )
            self._build = build_cubin(
                self.emitted.source,
                arch=self.emitted.arch,
                nvcc=eff_nvcc,
                extra_flags=(*inc_flags, *user_flags),
            )
        return self._build

    def ptxas_stats(self, symbol: str | None = None) -> PtxasStats:
        """Return parsed ``ptxas`` register, shared-memory, and spill metrics."""
        if symbol not in self._stats_cache:
            b = self.compile()
            self._stats_cache[symbol] = parse_cubin_ptxas_stats(
                b.ptxas_log, symbol=symbol
            )
        return self._stats_cache[symbol]

    @property
    def registers(self) -> int:
        return self.ptxas_stats().registers

    @property
    def spill_stores_bytes(self) -> int:
        return self.ptxas_stats().spill_stores_bytes

    @property
    def spill_loads_bytes(self) -> int:
        return self.ptxas_stats().spill_loads_bytes

    @property
    def zero_spills(self) -> bool:
        return self.ptxas_stats().zero_spills

    @property
    def cubin_sha256(self) -> str:
        return self.compile().sha256

    @property
    def buildable(self) -> tuple[bool, str]:
        return (True, "")

    def facts(self) -> tuple[Any, ...]:
        return ()

    def _ensure_loaded(self, symbol: str, smem_bytes: int) -> ctypes.c_void_p:
        drv = _CudaDriver.get()
        if self._driver_module is None:
            cur_ctx = ctypes.c_void_p()
            rc = drv.lib.cuCtxGetCurrent(ctypes.byref(cur_ctx))
            if rc != 0 or not cur_ctx.value:
                drv.check(drv.lib.cuInit(0), "cuInit")
            b = self.compile()
            mod = ctypes.c_void_p()
            cubin_buf = ctypes.create_string_buffer(b.cubin)
            drv.check(
                drv.lib.cuModuleLoadData(
                    ctypes.byref(mod), ctypes.cast(cubin_buf, ctypes.c_void_p)
                ),
                f"cuModuleLoadData({self.name})",
            )
            self._driver_module = mod

        fn = self._driver_funcs.get(symbol)
        if fn is None:
            fn = ctypes.c_void_p()
            drv.check(
                drv.lib.cuModuleGetFunction(
                    ctypes.byref(fn), self._driver_module, symbol.encode("utf-8")
                ),
                f"cuModuleGetFunction({symbol})",
            )
            self._driver_funcs[symbol] = fn

        if smem_bytes > _DEFAULT_MAX_STATIC_SMEM:
            prev = self._configured_smem.get(symbol, _DEFAULT_MAX_STATIC_SMEM)
            if smem_bytes > prev:
                drv.check(
                    drv.lib.cuFuncSetAttribute(
                        fn,
                        _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        int(smem_bytes),
                    ),
                    f"cuFuncSetAttribute({symbol}, MAX_DYNAMIC_SHARED={smem_bytes})",
                )
                self._configured_smem[symbol] = smem_bytes
        return fn

    def launch_raw(
        self,
        symbol: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        c_args: tuple[Any, ...],
        *,
        smem_bytes: int = 0,
        stream: Any = 0,
    ) -> None:
        """Launch ``symbol`` from the compiled cubin with packed ``ctypes`` args."""
        drv = _CudaDriver.get()
        fn = self._ensure_loaded(symbol, smem_bytes)
        n = len(c_args)
        param_arr = (ctypes.c_void_p * n)(
            *(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args)
        )
        stream_ptr = ctypes.c_void_p(_extract_stream_ptr(stream))
        gx, gy, gz = (int(grid[0]), int(grid[1]), int(grid[2]))
        bx, by, bz = (int(block[0]), int(block[1]), int(block[2]))
        drv.check(
            drv.lib.cuLaunchKernel(
                fn,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                int(smem_bytes),
                stream_ptr,
                param_arr,
                None,
            ),
            f"cuLaunchKernel({symbol})",
        )

    def run_attention(
        self,
        Q: Any,
        K: Any,
        V: Any,
        out: Any = None,
        *,
        sink: Any = None,
        scale: float | None = None,
        stream: Any = 0,
    ) -> Any:
        """Launch a Gen-9 FA2 (``mma.sync``) or Gen-10 FA3 (``WGMMA``) kernel.

        Expects contiguous 4D tensors:
        ``Q: [B, H_q, N_q, D]``, ``K, V: [B, H_kv, N_kv, D]``,
        ``out: [B, H_q, N_q, D]`` (allocated matching ``out_dtype`` if ``None``),
        and optional ``sink: [H_q]`` FP32 tensor (``None`` passes ``nullptr``).
        """
        meta = self.emitted.metadata
        if len(Q.shape) != 4 or len(K.shape) != 4 or len(V.shape) != 4:
            raise ValueError(
                f"run_attention expects 4D (B, H, N, D) tensors, got "
                f"Q={tuple(Q.shape)}, K={tuple(K.shape)}, V={tuple(V.shape)}"
            )
        batch, n_q_heads, n_q, head_dim = (int(x) for x in Q.shape)
        _, n_kv_heads, n_kv, _ = (int(x) for x in K.shape)
        if n_q_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_q_heads={n_q_heads} must be divisible by n_kv_heads={n_kv_heads}"
            )
        group_size = n_q_heads // n_kv_heads
        if head_dim != int(meta["head_dim"]):
            raise ValueError(
                f"tensor head_dim={head_dim} != kernel head_dim={meta['head_dim']}"
            )
        if out is None:
            out = _alloc_like(Q, Q.shape, meta.get("out_dtype", "float32"))
        eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
        block_r = int(meta["block_r"])
        grid = ((n_q + block_r - 1) // block_r, batch * n_q_heads, 1)
        c_args = (
            ctypes.c_void_p(_extract_device_ptr(out)),
            ctypes.c_void_p(_extract_device_ptr(Q)),
            ctypes.c_void_p(_extract_device_ptr(K)),
            ctypes.c_void_p(_extract_device_ptr(V)),
            ctypes.c_void_p(_extract_device_ptr(sink)),
            ctypes.c_float(eff_scale),
            ctypes.c_int(n_q_heads),
            ctypes.c_int(group_size),
            ctypes.c_int(n_q),
            ctypes.c_int(n_kv),
        )
        self.launch_raw(
            self.emitted.name,
            grid,
            self.emitted.block_dim,
            c_args,
            smem_bytes=self.emitted.smem_bytes,
            stream=stream,
        )
        return out

    def run_decode(
        self,
        Q: Any,
        K: Any,
        V: Any,
        out: Any = None,
        *,
        sink: Any = None,
        scale: float | None = None,
        n_splits: int | None = None,
        partial_bufs: tuple[Any, Any, Any] | None = None,
        stream: Any = 0,
    ) -> Any:
        """Launch Stage 1 + Stage 2 of a Gen-9 FP16 ``half8`` Split-K GQA kernel.

        Expects contiguous tensors:
        ``Q: [B, H_q, 1, D]`` (or ``[B, H_q, D]``),
        ``K, V: [B, H_kv, N_kv, D]``,
        ``out: [B, H_q, 1, D]`` (or ``[B, H_q, D]`` matching ``Q``).
        """
        meta = self.emitted.metadata
        q_shape = tuple(int(x) for x in Q.shape)
        if len(q_shape) == 4:
            batch, n_q_heads, n_q, head_dim = q_shape
            if n_q != 1:
                raise ValueError(f"decode expects n_q=1, got {n_q}")
        elif len(q_shape) == 3:
            batch, n_q_heads, head_dim = q_shape
        else:
            raise ValueError(f"decode expects 3D or 4D Q, got shape {q_shape}")
        _, n_kv_heads, n_kv, _ = (int(x) for x in K.shape)
        group_size = n_q_heads // n_kv_heads
        if group_size != int(meta["group_size"]):
            raise ValueError(
                f"tensor GQA group={group_size} != "
                f"kernel group_size={meta['group_size']}"
            )
        if head_dim != int(meta["head_dim"]):
            raise ValueError(
                f"tensor head_dim={head_dim} != kernel head_dim={meta['head_dim']}"
            )
        splits = self.default_n_splits if n_splits is None else int(n_splits)
        if out is None:
            out = _alloc_like(Q, q_shape, meta.get("out_dtype", "float32"))
        if partial_bufs is None:
            pm = _alloc_like(Q, (batch * n_q_heads, splits), "float32")
            pl = _alloc_like(Q, (batch * n_q_heads, splits), "float32")
            po = _alloc_like(Q, (batch * n_q_heads, splits, head_dim), "float32")
        else:
            pm, pl, po = partial_bufs

        eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
        s1_args = (
            ctypes.c_void_p(_extract_device_ptr(pm)),
            ctypes.c_void_p(_extract_device_ptr(pl)),
            ctypes.c_void_p(_extract_device_ptr(po)),
            ctypes.c_void_p(_extract_device_ptr(Q)),
            ctypes.c_void_p(_extract_device_ptr(K)),
            ctypes.c_void_p(_extract_device_ptr(V)),
            ctypes.c_float(eff_scale),
            ctypes.c_int(n_kv_heads),
            ctypes.c_int(n_kv),
            ctypes.c_int(splits),
        )
        self.launch_raw(
            str(meta["stage1_name"]),
            (splits, n_kv_heads, batch),
            self.emitted.block_dim,
            s1_args,
            smem_bytes=self.emitted.smem_bytes,
            stream=stream,
        )
        s2_args = (
            ctypes.c_void_p(_extract_device_ptr(out)),
            ctypes.c_void_p(_extract_device_ptr(pm)),
            ctypes.c_void_p(_extract_device_ptr(pl)),
            ctypes.c_void_p(_extract_device_ptr(po)),
            ctypes.c_void_p(_extract_device_ptr(sink)),
            ctypes.c_int(n_q_heads),
            ctypes.c_int(splits),
        )
        s2_block = tuple(int(x) for x in meta["stage2_block_dim"])
        self.launch_raw(
            str(meta["stage2_name"]),
            (n_q_heads, batch, 1),
            (s2_block[0], s2_block[1], s2_block[2]),
            s2_args,
            smem_bytes=0,
            stream=stream,
        )
        return out

    def run_gemm(
        self,
        A: Any,
        B: Any,
        C: Any = None,
        *,
        stream: Any = 0,
    ) -> Any:
        """Launch a Gen-9 multi-warp FP64 ``dmma.sync.m8n8k4`` GEMM kernel."""
        meta = self.emitted.metadata
        batched = bool(meta.get("batched", False))
        trans_b = bool(meta.get("trans_b", False))
        if batched:
            if len(A.shape) != 3 or len(B.shape) != 3:
                raise ValueError(
                    f"batched DMMA expects 3D A/B, got "
                    f"{tuple(A.shape)}, {tuple(B.shape)}"
                )
            batch, M, K = (int(x) for x in A.shape)
            N = int(B.shape[1]) if trans_b else int(B.shape[2])
            c_shape = (batch, M, N)
        else:
            if len(A.shape) != 2 or len(B.shape) != 2:
                raise ValueError(
                    f"dense DMMA expects 2D A/B, got {tuple(A.shape)}, {tuple(B.shape)}"
                )
            batch = 1
            M, K = (int(x) for x in A.shape)
            N = int(B.shape[0]) if trans_b else int(B.shape[1])
            c_shape = (M, N)

        if C is None:
            C = _alloc_like(A, c_shape, "float64")

        lda = K
        ldb = K if trans_b else N
        ldc = N
        block_m = int(meta["block_m"])
        block_n = int(meta["block_n"])
        grid = ((N + block_n - 1) // block_n, (M + block_m - 1) // block_m, batch)
        args: list[Any] = [
            ctypes.c_void_p(_extract_device_ptr(C)),
            ctypes.c_void_p(_extract_device_ptr(A)),
            ctypes.c_void_p(_extract_device_ptr(B)),
            ctypes.c_int(M),
            ctypes.c_int(N),
            ctypes.c_int(K),
            ctypes.c_int(lda),
            ctypes.c_int(ldb),
            ctypes.c_int(ldc),
        ]
        if batched:
            args.extend(
                (
                    ctypes.c_longlong(M * K),
                    ctypes.c_longlong((N * K) if trans_b else (K * N)),
                    ctypes.c_longlong(M * N),
                )
            )
        self.launch_raw(
            self.emitted.name,
            grid,
            self.emitted.block_dim,
            tuple(args),
            smem_bytes=self.emitted.smem_bytes,
            stream=stream,
        )
        return C

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Dispatch to ``run_attention``, ``run_decode``, or ``run_gemm``."""
        tmpl = self.template
        if tmpl in ("fa2_mma_sync", "fa3_wgmma"):
            return self.run_attention(*args, **kwargs)
        if tmpl == "decode_fp16_gqa":
            return self.run_decode(*args, **kwargs)
        if tmpl == "dmma_multiwarp":
            return self.run_gemm(*args, **kwargs)
        raise ValueError(
            f"unsupported template {tmpl!r} for __call__; use launch_raw(...)"
        )


def _alloc_like(ref: Any, shape: tuple[int, ...], dtype_name: str) -> Any:
    """Allocate an uninitialized device tensor matching ``ref``'s framework."""
    mod = type(ref).__module__.split(".")[0]
    if mod == "torch":
        import torch

        dt_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float64": torch.float64,
        }
        return torch.empty(shape, dtype=dt_map[dtype_name], device=ref.device)
    if mod == "cupy":
        import cupy as cp

        return cp.empty(shape, dtype=dtype_name)
    raise TypeError(
        f"cannot auto-allocate output tensor like {type(ref).__name__}; "
        "pass an explicit output buffer O= or C="
    )


def compile_emitted_cuda(
    emitted: EmittedCudaKernel,
    *,
    default_n_splits: int = 64,
    compile_now: bool = False,
    nvcc: str = "nvcc",
    extra_flags: tuple[str, ...] = (),
) -> CompiledCudaKernel:
    """Convenience constructor returning a :class:`CompiledCudaKernel`."""
    return CompiledCudaKernel(
        emitted,
        default_n_splits=default_n_splits,
        compile_now=compile_now,
        nvcc=nvcc,
        extra_flags=extra_flags,
    )
