"""Zero-boilerplate CUDA cubin compiler and launcher for emitted SOTA kernels.

Zero heavy top-level imports.
"""

from __future__ import annotations

import ctypes
import math
import numbers
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loopty.backends.cuda.build import Build, build_cubin
from loopty.backends.cuda.mma_ptx import EmittedCudaKernel

__all__ = [
    "CompiledCudaKernel",
    "PtxasStats",
    "compile_emitted_cuda",
    "parse_cubin_ptxas_stats",
]

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_DEFAULT_MAX_STATIC_SMEM = 48 * 1024

_PTXAS_PATTERNS = (
    r"Used\s+(\d+)\s+registers",
    r"(\d+)\s+bytes\s+smem",
    r"(\d+)\s+bytes\s+cmem\[0\]",
    r"(\d+)\s+bytes\s+spill\s+stores",
    r"(\d+)\s+bytes\s+spill\s+loads",
    r"(\d+)\s+bytes\s+lmem",
)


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
        return self.spill_stores_bytes == 0 and self.spill_loads_bytes == 0


def parse_cubin_ptxas_stats(ptxas_log: str, symbol: str | None = None) -> PtxasStats:
    """Parse ``ptxas -v`` register, smem, and spill counts for ``symbol``."""
    section = ptxas_log
    if symbol:
        marker = f"Compiling entry function '{symbol}'"
        idx = ptxas_log.find(marker)
        if idx >= 0:
            nxt = ptxas_log.find("Compiling entry function '", idx + len(marker))
            section = ptxas_log[idx:nxt] if nxt >= 0 else ptxas_log[idx:]

    vals = [
        max((int(m.group(1)) for m in re.finditer(pat, section)), default=0)
        for pat in _PTXAS_PATTERNS
    ]
    return PtxasStats(*vals)


def _extract_device_ptr(obj: Any) -> int:
    """Extract a 64-bit CUDA device pointer from any GPU array/tensor."""
    if obj is None:
        return 0
    if isinstance(obj, int):
        return obj
    if callable(getattr(obj, "data_ptr", None)):
        raw_ptr: Any = obj.data_ptr()
        return int(raw_ptr)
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


_EXTENDED_FLOAT_ITEMSIZES: dict[str, int] = {
    "bfloat16": 2,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}

_DTYPE_ALIASES: dict[str, str] = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "__nv_bfloat16": "bfloat16",
    "__bf16": "bfloat16",
    "fp8_e4m3": "float8_e4m3fn",
    "fp8_e4m3fn": "float8_e4m3fn",
    "f8_e4m3fn": "float8_e4m3fn",
    "float8_e4m3fn": "float8_e4m3fn",
    "__nv_fp8_e4m3": "float8_e4m3fn",
    "fp8_e5m2": "float8_e5m2",
    "f8_e5m2": "float8_e5m2",
    "float8_e5m2": "float8_e5m2",
    "__nv_fp8_e5m2": "float8_e5m2",
    "fp4": "float4_e2m1fn",
    "nvfp4": "float4_e2m1fn",
    "fp4_e2m1": "float4_e2m1fn",
    "float4_e2m1fn": "float4_e2m1fn",
    "__nv_fp4_e2m1": "float4_e2m1fn",
    "fp16": "float16",
    "f16": "float16",
    "half": "float16",
    "__half": "float16",
    "fp32": "float32",
    "f32": "float32",
    "fp64": "float64",
    "f64": "float64",
    "bool_": "bool",
}


def _normalize_dtype_name(raw: Any) -> str:
    """Normalize a framework dtype object or string to its canonical name."""
    text = getattr(raw, "name", None)
    text = str(raw) if not isinstance(text, str) else text
    name = text.strip().lower()
    for prefix in (
        "torch.",
        "jax.numpy.",
        "jnp.",
        "ml_dtypes.",
        "numpy.",
        "np.",
        "cupy.",
        "cp.",
    ):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    return _DTYPE_ALIASES.get(name, name)


def _type_and_contiguity(obj: Any) -> tuple[str, bool]:
    """The element type of a device array, by name, and whether it is contiguous."""
    contiguous = getattr(obj, "is_contiguous", None)
    if callable(contiguous):  # torch
        return _normalize_dtype_name(obj.dtype), bool(contiguous())

    iface = getattr(obj, "__cuda_array_interface__", None)
    if isinstance(iface, dict):
        raw_dtype: Any = iface["typestr"]
        strides = iface.get("strides")
        shape = tuple(int(s) for s in iface["shape"])
    else:
        raw_dtype = obj.dtype
        strides = getattr(obj, "strides", None)
        shape = tuple(int(s) for s in obj.shape)

    norm = _normalize_dtype_name(raw_dtype)
    if norm in _EXTENDED_FLOAT_ITEMSIZES:
        dtype_name = norm
        itemsize = _EXTENDED_FLOAT_ITEMSIZES[norm]
    else:
        import numpy as np

        dtype = np.dtype(raw_dtype)
        dtype_name = _normalize_dtype_name(dtype.name)
        itemsize = dtype.itemsize

    if strides is None or 0 in shape:
        return dtype_name, True
    step = itemsize
    for extent, stride in zip(reversed(shape), reversed(strides), strict=True):
        if extent != 1 and int(stride) != step:
            return dtype_name, False
        step *= extent
    return dtype_name, True


def _cptr(kernel: str, name: str, obj: Any, dtype: str) -> ctypes.c_void_p:
    """The address of ``obj``, which ``kernel`` reads as contiguous ``dtype``.

    ``None`` and an address given as an integer have no type to check.
    """
    if obj is not None and not isinstance(obj, int):
        have, contiguous = _type_and_contiguity(obj)
        want = _normalize_dtype_name(dtype)
        # numpy has no bfloat16; its 16 bits are passed as uint16 or as raw bytes.
        bits = want == "bfloat16" and have in ("uint16", "void16")
        if have != want and not bits:
            raise ValueError(
                f"{kernel} reads {name} as {dtype}; the array passed has elements of "
                f"{have}. Pass it as the type the kernel reads: nothing is converted"
            )
        if not contiguous:
            raise ValueError(
                f"{kernel} reads {name} as a C-contiguous array; the array passed has "
                "other strides. Pass a contiguous copy"
            )
    return ctypes.c_void_p(_extract_device_ptr(obj))


def _extract_stream_ptr(stream: Any) -> int:
    """Extract a raw CUstream pointer handle (0 for legacy default stream).

    Accepts ``None``, ``0``, raw integer handles, PyTorch ``torch.cuda.Stream``
    (``.cuda_stream``), CUDA Python ``__cuda_stream__``, CuPy ``Stream``
    (``.ptr``), and ``cuda.core.Stream`` (``.handle``).
    """
    if stream is None:
        return 0
    if isinstance(stream, bool):
        raise TypeError("CUDA stream handle cannot be a bool")
    if isinstance(stream, numbers.Integral):
        ptr = int(stream)
        if ptr < 0:
            raise ValueError(f"CUDA stream handle must be non-negative, got {ptr}")
        return ptr
    if hasattr(stream, "cuda_stream"):
        raw = stream.cuda_stream
        if raw is not None:
            ptr = int(raw)
            if ptr < 0:
                raise ValueError(f"CUDA stream handle must be non-negative, got {ptr}")
            return ptr
    proto_fn = getattr(stream, "__cuda_stream__", None)
    if callable(proto_fn):
        proto = proto_fn()
        if isinstance(proto, tuple) and len(proto) >= 2:
            ptr = int(proto[1])
            if ptr < 0:
                raise ValueError(f"CUDA stream handle must be non-negative, got {ptr}")
            return ptr
    for attr in ("ptr", "handle"):
        if hasattr(stream, attr):
            raw = getattr(stream, attr)
            if raw is not None:
                ptr = int(raw)
                if ptr < 0:
                    raise ValueError(
                        f"CUDA stream handle must be non-negative, got {ptr}"
                    )
                return ptr
    raise TypeError(
        f"cannot extract CUDA stream handle from {type(stream).__name__}; "
        "expected None, an int handle, torch.cuda.Stream (.cuda_stream), "
        "CuPy Stream (.ptr), cuda.core.Stream (.handle), or __cuda_stream__"
    )


_VOID_P = ctypes.c_void_p
_VOID_PP = ctypes.POINTER(_VOID_P)
_DRIVER_SPECS: tuple[tuple[str, list[Any]], ...] = (
    ("cuInit", [ctypes.c_uint]),
    ("cuCtxGetCurrent", [_VOID_PP]),
    ("cuModuleLoadData", [_VOID_PP, _VOID_P]),
    ("cuModuleUnload", [_VOID_P]),
    ("cuModuleGetFunction", [_VOID_PP, _VOID_P, ctypes.c_char_p]),
    ("cuFuncSetAttribute", [_VOID_P, ctypes.c_int, ctypes.c_int]),
    (
        "cuLaunchKernel",
        [_VOID_P, *(ctypes.c_uint,) * 7, _VOID_P, _VOID_PP, _VOID_PP],
    ),
    ("cuCtxSynchronize", []),
)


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
        for fn_name, argtypes in _DRIVER_SPECS:
            fn = getattr(lib, fn_name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int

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
    if (raw.resolve().parent.parent / "include" / "cuda_runtime.h").is_file():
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
    """Zero-boilerplate compiler & live launcher for an :class:`EmittedCudaKernel`."""

    def __init__(
        self,
        emitted: EmittedCudaKernel,
        *,
        default_n_splits: int = 64,
        compile_now: bool = False,
        nvcc: str = "nvcc",
        extra_flags: tuple[str, ...] = (),
        compiler_hints: Sequence[Any] = (),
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
        self._compiler_hints: tuple[Any, ...] = tuple(compiler_hints)
        self._source: str = emitted.source
        if self._compiler_hints:
            from loopty.ir.compiler_hints import (
                apply_compiler_hints_to_source,
                resolve_compiler_hint,
            )

            self._compiler_hints = tuple(
                resolve_compiler_hint(h) for h in self._compiler_hints
            )
            self._source = apply_compiler_hints_to_source(
                emitted.source, self._compiler_hints, target="cuda"
            )
        self._build: Build | None = None
        self._stats_cache: dict[str | None, PtxasStats] = {}
        self._driver_module: ctypes.c_void_p | None = None
        self._driver_funcs: dict[str, ctypes.c_void_p] = {}
        self._configured_smem: dict[str, int] = {}
        if compile_now:
            self.compile()

    def _effective_symbol(self, base_symbol: str) -> str:
        """Resolve ``base_symbol`` after applying any CUDA symbol-naming hints."""
        if not self._compiler_hints:
            return base_symbol
        from loopty.ir.compiler_hints import (
            apply_compiler_hints_to_source,
            extract_cuda_global_symbol,
        )

        probe = apply_compiler_hints_to_source(
            f'extern "C" __global__ void {base_symbol}()',
            self._compiler_hints,
            target="cuda",
        )
        return extract_cuda_global_symbol(probe) or base_symbol

    @property
    def name(self) -> str:
        return self._effective_symbol(self.emitted.name)

    @property
    def arch(self) -> str:
        return self.emitted.arch

    @property
    def source(self) -> str:
        return self._source

    @property
    def compiler_hints(self) -> tuple[Any, ...]:
        return self._compiler_hints

    @property
    def template(self) -> str:
        return str(self.emitted.metadata.get("template", ""))

    @property
    def build(self) -> Build:
        return self.compile()

    def compile(
        self, *, nvcc: str | None = None, extra_flags: tuple[str, ...] | None = None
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
                compiler_hints=self._compiler_hints,
            )
        return self._build

    def ptxas_stats(self, symbol: str | None = None) -> PtxasStats:
        """Return parsed ``ptxas`` register, shared-memory, and spill metrics."""
        if symbol not in self._stats_cache:
            self._stats_cache[symbol] = parse_cubin_ptxas_stats(
                self.compile().ptxas_log, symbol=symbol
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
            if drv.lib.cuCtxGetCurrent(ctypes.byref(cur_ctx)) != 0 or not cur_ctx.value:
                drv.check(drv.lib.cuInit(0), "cuInit")
            mod = ctypes.c_void_p()
            cubin_buf = ctypes.create_string_buffer(self.compile().cubin)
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
            if smem_bytes > self._configured_smem.get(symbol, _DEFAULT_MAX_STATIC_SMEM):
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

    def prepare(
        self, symbol: str | None = None, *, smem_bytes: int | None = None
    ) -> None:
        """Pre-load the cubin, function handle(s), and dynamic smem attribute.

        Call before entering CUDA Graph capture so subsequent launches perform
        zero module loads or driver attribute mutations during capture.
        """
        if symbol is not None:
            eff_smem = (
                self.emitted.smem_bytes if smem_bytes is None else int(smem_bytes)
            )
            self._ensure_loaded(symbol, eff_smem)
            return
        meta = self.emitted.metadata
        if self.template == "decode_fp16_gqa":
            self._ensure_loaded(
                self._effective_symbol(str(meta["stage1_name"])),
                self.emitted.smem_bytes,
            )
            self._ensure_loaded(
                self._effective_symbol(str(meta["stage2_name"])), 0
            )
            return
        self._ensure_loaded(self.name, self.emitted.smem_bytes)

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
        param_arr = (ctypes.c_void_p * len(c_args))(
            *(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args)
        )
        drv.check(
            drv.lib.cuLaunchKernel(
                fn,
                *(int(x) for x in grid),
                *(int(x) for x in block),
                int(smem_bytes),
                ctypes.c_void_p(_extract_stream_ptr(stream)),
                param_arr,
                None,
            ),
            f"cuLaunchKernel({symbol})",
        )

    def _check_sink(self, sink: Any) -> None:
        """Refuse a sink the kernel has not, and a kernel's sink left out."""
        wanted = self.emitted.metadata.get("sink")
        if wanted is not None and wanted != (sink is not None):
            raise ValueError(
                f"{self.emitted.name} "
                + ("needs its sink argument" if wanted else "has no sink argument")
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
        """Launch a Gen-9 FA2 (``mma.sync``) or Gen-10 FA3 (``WGMMA``) kernel."""
        meta = self.emitted.metadata
        self._check_sink(sink)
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
        if head_dim != int(meta["head_dim"]):
            raise ValueError(
                f"tensor head_dim={head_dim} != kernel head_dim={meta['head_dim']}"
            )
        if out is None:
            out = _alloc_like(Q, Q.shape, meta.get("out_dtype", "float32"))
        eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
        block_r = int(meta["block_r"])
        c_args = (
            _cptr(self.name, "out", out, meta.get("out_dtype", "float32")),
            _cptr(self.name, "Q", Q, meta["dtype"]),
            _cptr(self.name, "K", K, meta["dtype"]),
            _cptr(self.name, "V", V, meta["dtype"]),
            _cptr(self.name, "sink", sink, "float32"),
            ctypes.c_float(eff_scale),
            _size(self.name, "n_q_heads", n_q_heads),
            _size(self.name, "group_size", n_q_heads // n_kv_heads),
            _size(self.name, "n_q", n_q),
            _size(self.name, "n_kv", n_kv),
        )
        self.launch_raw(
            self.name,
            ((n_q + block_r - 1) // block_r, batch * n_q_heads, 1),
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
        """Launch Stage 1 + Stage 2 of a Gen-9 FP16 ``half8`` Split-K GQA kernel."""
        meta = self.emitted.metadata
        self._check_sink(sink)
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
        partial = tuple(
            _cptr(self.name, f"partial_bufs[{i}]", buf, "float32")
            for i, buf in enumerate((pm, pl, po))
        )
        # Every array is checked before the first of the two launches.
        out_ptr = _cptr(self.name, "out", out, meta.get("out_dtype", "float32"))
        sink_ptr = _cptr(self.name, "sink", sink, "float32")
        self.launch_raw(
            self._effective_symbol(str(meta["stage1_name"])),
            (splits, n_kv_heads, batch),
            self.emitted.block_dim,
            (
                *partial,
                _cptr(self.name, "Q", Q, meta["dtype"]),
                _cptr(self.name, "K", K, meta["dtype"]),
                _cptr(self.name, "V", V, meta["dtype"]),
                ctypes.c_float(eff_scale),
                _size(self.name, "n_kv_heads", n_kv_heads),
                _size(self.name, "n_kv", n_kv),
                _size(self.name, "n_splits", splits),
            ),
            smem_bytes=self.emitted.smem_bytes,
            stream=stream,
        )
        s2_block = tuple(int(x) for x in meta["stage2_block_dim"])
        self.launch_raw(
            self._effective_symbol(str(meta["stage2_name"])),
            (n_q_heads, batch, 1),
            (s2_block[0], s2_block[1], s2_block[2]),
            (
                out_ptr,
                *partial,
                sink_ptr,
                _size(self.name, "n_q_heads", n_q_heads),
                _size(self.name, "n_splits", splits),
            ),
            smem_bytes=0,
            stream=stream,
        )
        return out

    def run_gemm(
        self, A: Any, B: Any, C: Any = None, *, stream: Any = 0
    ) -> Any:
        """Launch a Gen-9 multi-warp FP64 ``dmma.sync.m8n8k4`` GEMM kernel."""
        meta = self.emitted.metadata
        batched = bool(meta.get("batched", False))
        trans_b = bool(meta.get("trans_b", False))
        expected_rank = 3 if batched else 2
        if len(A.shape) != expected_rank or len(B.shape) != expected_rank:
            kind = "batched" if batched else "dense"
            raise ValueError(
                f"{kind} DMMA expects {expected_rank}D A/B, got "
                f"{tuple(A.shape)}, {tuple(B.shape)}"
            )
        if batched:
            batch, m_dim, k_dim = (int(x) for x in A.shape)
            n_dim = int(B.shape[1 if trans_b else 2])
            c_shape: tuple[int, ...] = (batch, m_dim, n_dim)
        else:
            batch = 1
            m_dim, k_dim = (int(x) for x in A.shape)
            n_dim = int(B.shape[0 if trans_b else 1])
            c_shape = (m_dim, n_dim)

        out_c = _alloc_like(A, c_shape, "float64") if C is None else C
        block_m, block_n = int(meta["block_m"]), int(meta["block_n"])
        args: list[Any] = [
            _cptr(self.name, "C", out_c, "float64"),
            _cptr(self.name, "A", A, "float64"),
            _cptr(self.name, "B", B, "float64"),
            _size(self.name, "M", m_dim),
            _size(self.name, "N", n_dim),
            _size(self.name, "K", k_dim),
            _size(self.name, "K", k_dim),
            _size(self.name, "ldb", k_dim if trans_b else n_dim),
            _size(self.name, "N", n_dim),
        ]
        if batched:
            args.extend(
                (
                    ctypes.c_longlong(m_dim * k_dim),
                    ctypes.c_longlong(n_dim * k_dim),
                    ctypes.c_longlong(m_dim * n_dim),
                )
            )
        self.launch_raw(
            self.name,
            (
                (n_dim + block_n - 1) // block_n,
                (m_dim + block_m - 1) // block_m,
                batch,
            ),
            self.emitted.block_dim,
            tuple(args),
            smem_bytes=self.emitted.smem_bytes,
            stream=stream,
        )
        return out_c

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


#: The templates count rows, columns and tiles in ``int`` and run at most one tile
#: past an extent. Every offset made of them is 64 bits wide.
_LARGEST_EXTENT = 2**31 - 4096


def _size(kernel: str, name: str, value: int) -> ctypes.c_int:
    """An extent for a template's ``int`` parameter; ctypes would cut it silently."""
    if not 0 <= value <= _LARGEST_EXTENT:
        raise ValueError(
            f"{kernel} takes {name} as int, up to {_LARGEST_EXTENT}; here it is "
            f"{value}. Split that axis over several calls"
        )
    return ctypes.c_int(value)


def _alloc_like(ref: Any, shape: tuple[int, ...], dtype_name: str) -> Any:
    """Allocate an uninitialized device tensor matching ``ref``'s framework."""
    mod = type(ref).__module__.split(".")[0]
    if mod == "torch":
        import torch  # pyright: ignore[reportMissingImports]

        dt_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float64": torch.float64,
        }
        for fp8_name in ("float8_e4m3fn", "float8_e5m2"):
            fp8_dt = getattr(torch, fp8_name, None)
            if fp8_dt is not None:
                dt_map[fp8_name] = fp8_dt
        return torch.empty(shape, dtype=dt_map[dtype_name], device=ref.device)
    if mod == "cupy":
        import cupy as cp  # pyright: ignore[reportMissingImports]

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
    compiler_hints: Sequence[Any] = (),
) -> CompiledCudaKernel:
    """Convenience constructor returning a :class:`CompiledCudaKernel`."""
    return CompiledCudaKernel(
        emitted,
        default_n_splits=default_n_splits,
        compile_now=compile_now,
        nvcc=nvcc,
        extra_flags=extra_flags,
        compiler_hints=compiler_hints,
    )
