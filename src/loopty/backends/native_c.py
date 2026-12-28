# SPDX-License-Identifier: MIT
"""Zero-copy native host C execution runtime for Loopty ``target="c"`` schedules.

Compiles verified Loopty :class:`~loopty.schedule.Schedule` objects into
content-addressed native shared libraries cached via :mod:`loopty.backends.disk_cache`
and invokes them directly over host NumPy buffers with zero-copy :mod:`ctypes`
pointer passing — eliminating Python/C-extension marshaling and device copy
overhead.

Design invariants:
- Imports only the Python standard library at module load time (preserving
  Loopty's zero-heavy-import startup boundary).
- Reuses :mod:`loopty.backends.disk_cache` (Tier 1 ``native_libs/``) and
  :mod:`loopty.backends.toolchain` for cross-process persistent caching and compiler
  fingerprinting.
- Supports real, integer, boolean, and complex (``complex64``/``complex128``)
  arrays and scalars (via an ISO C99 complex-scalar ABI shim when needed),
  strided NumPy views (``<arr>_stride<ax>``), ragged CSR :class:`~loopty.Rows`
  buffers, zero-length safe dummy pointers, promoted body-local heap
  temporaries backed by :class:`HostScratchPool`, automatic
  :meth:`~NativeCKernel.checking_once`, and shape-binding fast paths.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import inspect
import json
import math
import os
import pickle
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopty.backends.hooks import cross_check_asked

if TYPE_CHECKING:
    import numpy as np

    from loopty.backends.device_contract import CallContract
    from loopty.schedule import Schedule
    from loopty.verify.decided import Basis

__all__ = [
    "BoundNativeCKernel",
    "CParamSpec",
    "CompilerCapabilities",
    "HostScratchPool",
    "NativeCKernel",
    "NativeCUnavailableError",
    "NotKept",
    "cached_native_c_kernel",
    "clear_native_c_cache",
    "compile_kernel",
    "compile_native_c",
    "find_c_compiler",
    "host_cpu_fingerprint",
    "native_c_available",
    "parse_c_entrypoint",
    "probe_c_compiler",
]

#: Platform shared library filename suffix.
_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)

#: C99 base type tokens mapped to canonical NumPy dtype names.
_C_TYPE_TO_DTYPE_NAME: dict[str, str] = {
    "double": "float64",
    "float": "float32",
    "double complex": "complex128",
    "double _Complex": "complex128",
    "_Complex double": "complex128",
    "float complex": "complex64",
    "float _Complex": "complex64",
    "_Complex float": "complex64",
    "int8_t": "int8",
    "signed char": "int8",
    "uint8_t": "uint8",
    "unsigned char": "uint8",
    "int16_t": "int16",
    "short": "int16",
    "uint16_t": "uint16",
    "loopty_fp16_bits": "float16",
    "unsigned short": "uint16",
    "int32_t": "int32",
    "int": "int32",
    "uint32_t": "uint32",
    "unsigned int": "uint32",
    "int64_t": "int64",
    "long": "int64",
    "long long": "int64",
    "ptrdiff_t": "int64",
    "uint64_t": "uint64",
    "unsigned long": "uint64",
    "unsigned long long": "uint64",
    "size_t": "uint64",
    "bool": "bool",
    "_Bool": "bool",
}

#: Canonical NumPy dtype names mapped to scalar ctypes types.
_DTYPE_NAME_TO_CTYPES: dict[str, Any] = {
    "float64": ctypes.c_double,
    "float32": ctypes.c_float,
    "int8": ctypes.c_int8,
    "uint8": ctypes.c_uint8,
    "int16": ctypes.c_int16,
    "uint16": ctypes.c_uint16,
    "float16": ctypes.c_uint16,  # the bits: ctypes has no half-precision number
    "int32": ctypes.c_int32,
    "uint32": ctypes.c_uint32,
    "int64": ctypes.c_int64,
    "uint64": ctypes.c_uint64,
    "bool": ctypes.c_bool,
}

#: Regex matching a top-level non-static ``void func_name(params)`` C99 header.
_C_ENTRY_RE = re.compile(
    r"(?m)^void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:\{|$)",
)

#: Regex matching Loopty-emitted element stride parameters ``<arr>_stride<ax>``.
_STRIDE_PARAM_RE = re.compile(r"^(.+)_stride(\d+)$")

_CACHE_LOCK = threading.Lock()
_COMPILER_PROBE_CACHE: dict[str, CompilerCapabilities | None] = {}
_LOADED_LIB_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Path, tuple[str, ...]]] = {}
_SCHEDULE_KERNEL_CACHE: dict[tuple[Any, ...], NativeCKernel] = {}
_DUMMY_BUF_LOCK = threading.Lock()
_DUMMY_BUFS: dict[str, Any] = {}
_EPHEMERAL_DIR: Path | None = None


class NativeCUnavailableError(RuntimeError):
    """Raised when no working C99 compiler toolchain is available on the host."""


class NotKept(LookupError):
    """Raised by ``compile_c(..., kept_only=True)`` when no kept kernel is available."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class CompilerCapabilities:
    """Detected C99 compiler toolchain and host ISA capabilities."""

    compiler: str
    version_tag: str
    supports_openmp: bool
    supports_march_native: bool
    supports_fp_contract: bool
    machine: str
    supports_cx_limited_range: bool = False
    supports_openmp_simd: bool = False
    kind: str = "cc"


@dataclass(frozen=True)
class CParamSpec:
    """One parsed C99 parameter of a Loopty-emitted kernel entrypoint."""

    name: str
    dtype: Any
    is_pointer: bool
    is_const: bool


def _ephemeral_build_dir() -> Path:
    """Return a process-scoped temporary directory used when disk cache is off."""
    global _EPHEMERAL_DIR
    with _CACHE_LOCK:
        if _EPHEMERAL_DIR is None or not _EPHEMERAL_DIR.is_dir():
            tmp = Path(tempfile.mkdtemp(prefix="loopty_native_c_ephemeral_"))
            _EPHEMERAL_DIR = tmp

            def _cleanup(path: Path = tmp) -> None:
                shutil.rmtree(path, ignore_errors=True)

            atexit.register(_cleanup)
        return _EPHEMERAL_DIR


def _array_arg_ndim(arg: Any) -> int:
    """Return the rank of a loopy ``ArrayArg`` even when ``arg.shape`` is ``None``."""
    if isinstance(arg.shape, tuple):
        return len(arg.shape)
    dim_tags = getattr(arg, "dim_tags", None)
    if isinstance(dim_tags, tuple) and dim_tags:
        return len(dim_tags)
    num_axes = getattr(arg, "num_user_axes", None)
    if callable(num_axes):
        with contextlib.suppress(Exception):
            val = num_axes()
            if isinstance(val, int) and val >= 1:
                return val
    return 1


def _dummy_ptr(dtype: Any) -> int:
    """Return a valid non-null address of a 1-element zero array for *dtype*."""
    import numpy as np

    dt = np.dtype(dtype)
    key = dt.str
    buf = _DUMMY_BUFS.get(key)
    if buf is None:
        with _DUMMY_BUF_LOCK:
            buf = _DUMMY_BUFS.get(key)
            if buf is None:
                buf = np.zeros(1, dtype=dt)
                _DUMMY_BUFS[key] = buf
    return int(buf.ctypes.data)


# {{{ Compiler discovery, probing & CPU fingerprinting


def find_c_compiler(
    explicit: str | None = None,
    *,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
) -> str | None:
    """Locate a C99 compiler executable on the host, or return ``None``."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    for env_key in env_vars:
        val = os.environ.get(env_key)
        if val:
            candidates.append(val)
    candidates.extend(("gcc", "clang", "cc"))
    for cand in candidates:
        path = shutil.which(cand)
        if path is not None:
            return path
    return None


def _run_probe_compile(cc: str, code: str, extra_flags: Sequence[str]) -> bool:
    """Return ``True`` if *cc* builds *code* into a shared lib with *extra_flags*."""
    with tempfile.TemporaryDirectory(prefix="loopty_nc_probe_") as tmpdir:
        c_path = Path(tmpdir) / "probe.c"
        so_path = Path(tmpdir) / f"probe{_SHARED_LIB_SUFFIX}"
        c_path.write_text(code, encoding="utf-8")
        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-shared",
            "-fPIC",
            *extra_flags,
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0 and so_path.exists()


def probe_c_compiler(
    explicit: str | None = None,
    *,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
) -> CompilerCapabilities | None:
    """Probe and cache the active C99 compiler's OpenMP and host ISA flags."""
    cc = find_c_compiler(explicit, env_vars=env_vars)
    if cc is None:
        return None
    with _CACHE_LOCK:
        if cc in _COMPILER_PROBE_CACHE:
            return _COMPILER_PROBE_CACHE[cc]

    from loopty.backends.disk_cache import compiler_identity
    from loopty.backends.toolchain import compiler_kind

    _resolved, version_line, _size, _mtime = compiler_identity(cc)
    version_tag = version_line or Path(cc).name
    kind = compiler_kind(version_tag)

    base_code = (
        "void _loopty_probe(int n, double *x) { "
        "for (int i = 0; i < n; ++i) x[i] += 1.0; }\n"
    )
    if not _run_probe_compile(cc, base_code, ()):
        with _CACHE_LOCK:
            _COMPILER_PROBE_CACHE[cc] = None
        return None

    omp_code = (
        "void _loopty_probe_omp(int n, double *x) {\n"
        "  #pragma omp parallel for\n"
        "  for (int i = 0; i < n; ++i) x[i] += 1.0;\n"
        "}\n"
    )
    omp_simd_code = (
        "void _loopty_probe_simd(int n, double *x) {\n"
        "  #pragma omp simd\n"
        "  for (int i = 0; i < n; ++i) x[i] += 1.0;\n"
        "}\n"
    )
    supports_omp = _run_probe_compile(cc, omp_code, ("-fopenmp",))
    supports_omp_simd = _run_probe_compile(cc, omp_simd_code, ("-fopenmp-simd",))
    supports_native = _run_probe_compile(cc, base_code, ("-march=native",))
    supports_contract = _run_probe_compile(cc, base_code, ("-ffp-contract=fast",))
    supports_cx_limited = _run_probe_compile(cc, base_code, ("-fcx-limited-range",))

    caps = CompilerCapabilities(
        compiler=cc,
        version_tag=version_tag,
        supports_openmp=supports_omp,
        supports_march_native=supports_native,
        supports_fp_contract=supports_contract,
        machine=platform.machine() or "unknown",
        supports_cx_limited_range=supports_cx_limited,
        supports_openmp_simd=supports_omp_simd,
        kind=kind,
    )
    with _CACHE_LOCK:
        _COMPILER_PROBE_CACHE[cc] = caps
    return caps


def native_c_available(
    explicit_cc: str | None = None,
    *,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
) -> bool:
    """Return ``True`` when a working C99 compiler is available on the host."""
    return probe_c_compiler(explicit_cc, env_vars=env_vars) is not None


@lru_cache(maxsize=1)
def host_cpu_fingerprint() -> str:
    """Return a short hash of host CPU ISA features for ``-march=native`` isolation."""
    parts: list[str] = [platform.machine() or "unknown"]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        with contextlib.suppress(OSError):
            raw = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in raw.splitlines():
                lower = line.lower()
                if lower.startswith(("flags", "features")):
                    _, _, vals = line.partition(":")
                    parts.append(" ".join(sorted(vals.split())))
                    break
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def clear_native_c_cache(*, remove_disk: bool = False) -> None:
    """Clear in-memory Native-C caches (and optionally persistent ``native_libs``)."""
    with _CACHE_LOCK:
        _LOADED_LIB_CACHE.clear()
        _SCHEDULE_KERNEL_CACHE.clear()
        _COMPILER_PROBE_CACHE.clear()
    if remove_disk:
        from loopty.backends.disk_cache import clear_disk_cache

        clear_disk_cache(tiers=("native_libs",))


# }}}


# {{{ C99 entrypoint parser & complex-scalar ABI shim


def _parse_c_param(raw: str) -> CParamSpec:
    """Parse one C99 function parameter emitted by :func:`loopty.emit_code`."""
    import numpy as np

    text = " ".join(raw.strip().split())
    is_pointer = "*" in text
    if is_pointer:
        left, right = text.rsplit("*", 1)
        rhs_tokens = [
            tok
            for tok in right.replace("__restrict__", " ")
            .replace("restrict", " ")
            .split()
            if tok and tok != "const"
        ]
        if not rhs_tokens:
            raise ValueError(f"cannot parse C pointer parameter name from {raw!r}")
        name = rhs_tokens[-1]
        lhs_tokens = [tok for tok in left.split() if tok]
        is_const = "const" in lhs_tokens
        type_str = " ".join(tok for tok in lhs_tokens if tok != "const")
    else:
        tokens = [tok for tok in text.split() if tok]
        if len(tokens) < 2:
            raise ValueError(f"cannot parse C scalar parameter from {raw!r}")
        name = tokens[-1]
        type_tokens = tokens[:-1]
        is_const = "const" in type_tokens
        type_str = " ".join(tok for tok in type_tokens if tok != "const")
    dtype_name = _C_TYPE_TO_DTYPE_NAME.get(type_str)
    if dtype_name is None:
        raise ValueError(f"unsupported C parameter type {type_str!r} in {raw!r}")
    return CParamSpec(
        name=name,
        dtype=np.dtype(dtype_name),
        is_pointer=is_pointer,
        is_const=is_const,
    )


def parse_c_entrypoint(c_source: str) -> tuple[str, tuple[CParamSpec, ...]]:
    """Extract the exported C99 entrypoint name and parameter specs from *c_source*."""
    matches = list(_C_ENTRY_RE.finditer(c_source))
    if not matches:
        raise ValueError(
            "could not locate C99 void entrypoint in Loopty emitted code"
        )
    match = matches[-1]
    func_name = match.group(1)
    param_blob = match.group(2).strip()
    if not param_blob or param_blob == "void":
        return func_name, ()
    params = tuple(_parse_c_param(part) for part in param_blob.split(","))
    return func_name, params


def _dtype_to_c_decl(spec: CParamSpec) -> str:
    """Render a C99 parameter declaration for *spec* (used in ABI shims)."""
    name_map = {
        "float64": "double",
        "float32": "float",
        "complex128": "double _Complex",
        "complex64": "float _Complex",
        "int8": "int8_t",
        "uint8": "uint8_t",
        "int16": "int16_t",
        "uint16": "uint16_t",
        "float16": "loopty_fp16_bits",
        "int32": "int32_t",
        "uint32": "uint32_t",
        "int64": "int64_t",
        "uint64": "uint64_t",
        "bool": "bool",
    }
    base = name_map[spec.dtype.name]
    if spec.is_pointer:
        qual = " const" if spec.is_const else ""
        return f"{base}{qual} *__restrict__ {spec.name}"
    return f"{base} const {spec.name}"


def _build_complex_scalar_shim(
    func_name: str,
    c_params: Sequence[CParamSpec],
) -> tuple[str, str, list[Any]] | None:
    """Return ``(abi_fn_name, shim_c_code, argtypes)`` when any scalar is complex.

    Python's :mod:`ctypes` lacks portable value-passing support for ISO C99
    ``float _Complex`` / ``double _Complex`` scalars across Python versions and
    CPU ABIs. Passing ``(real, imag)`` real scalars into a tiny ISO C99 union
    shim is 100% standard-conforming (§6.2.5p13), zero-allocation, and portable.
    """
    has_complex_scalar = any(
        (not p.is_pointer) and p.dtype.kind == "c" for p in c_params
    )
    if not has_complex_scalar:
        return None

    abi_name = f"__loopty_abi_{func_name}"
    shim_params: list[str] = []
    argtypes: list[Any] = []
    decls: list[str] = []
    call_args: list[str] = []

    for p in c_params:
        if (not p.is_pointer) and p.dtype.kind == "c":
            is_f32 = p.dtype.name == "complex64"
            real_c = "float" if is_f32 else "double"
            cpx_c = "float _Complex" if is_f32 else "double _Complex"
            ctype = ctypes.c_float if is_f32 else ctypes.c_double
            re_name = f"__loopty_re_{p.name}"
            im_name = f"__loopty_im_{p.name}"
            u_name = f"__loopty_u_{p.name}"
            shim_params.append(f"{real_c} const {re_name}")
            shim_params.append(f"{real_c} const {im_name}")
            argtypes.extend((ctype, ctype))
            decls.append(
                f"  union {{ {real_c} _p[2]; {cpx_c} _z; }} {u_name} = "
                f"{{{{ {re_name}, {im_name} }}}};"
            )
            call_args.append(f"{u_name}._z")
        elif p.is_pointer:
            shim_params.append(_dtype_to_c_decl(p))
            argtypes.append(ctypes.c_void_p)
            call_args.append(p.name)
        else:
            shim_params.append(_dtype_to_c_decl(p))
            argtypes.append(_DTYPE_NAME_TO_CTYPES[p.dtype.name])
            call_args.append(p.name)

    shim_code = (
        f"\nvoid {abi_name}({', '.join(shim_params)})\n{{\n"
        + "\n".join(decls)
        + f"\n  {func_name}({', '.join(call_args)});\n}}\n"
    )
    return abi_name, shim_code, argtypes


# }}}


# {{{ HostScratchPool


class HostScratchPool:
    """Reusable aligned host scratch buffer pool avoiding ``mmap``/page-fault churn.

    Each named *slot* owns a byte buffer aligned to *alignment* bytes (default
    64 bytes for AVX-512 cache-line alignment) that grows monotonically on
    demand and is re-viewed as any contiguous shape/dtype on subsequent calls.
    """

    def __init__(self, *, alignment: int = 64) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(
                f"alignment must be a positive power of two, got {alignment}"
            )
        self._alignment = int(alignment)
        self._bufs: dict[str, Any] = {}

    @property
    def alignment(self) -> int:
        """Byte alignment guaranteed for every non-empty buffer view."""
        return self._alignment

    @property
    def slots(self) -> tuple[str, ...]:
        """Names of currently allocated scratch slots."""
        return tuple(self._bufs.keys())

    @property
    def total_bytes(self) -> int:
        """Total live byte capacity retained across all slots."""
        return sum(int(buf.nbytes) for buf in self._bufs.values())

    def __len__(self) -> int:
        return len(self._bufs)

    def __contains__(self, slot: object) -> bool:
        return slot in self._bufs

    def clear(self, slot: str | None = None) -> None:
        """Release *slot*, or release all scratch slots when *slot* is ``None``."""
        if slot is None:
            self._bufs.clear()
        else:
            self._bufs.pop(slot, None)

    def get(
        self,
        slot: str,
        shape: tuple[int, ...] | int,
        dtype: Any,
        *,
        zero: bool = False,
    ) -> np.ndarray:
        """Return an aligned C-contiguous view of *slot* with *shape* and *dtype*."""
        import numpy as np

        norm_shape = (int(shape),) if isinstance(shape, int) else tuple(
            int(d) for d in shape
        )
        dt = np.dtype(dtype)
        n_elems = int(math.prod(norm_shape))
        nbytes = n_elems * dt.itemsize
        if nbytes == 0:
            return np.empty(norm_shape, dtype=dt)
        raw = self._bufs.get(slot)
        if raw is None or raw.nbytes < nbytes:
            align = self._alignment
            backing = np.empty(nbytes + align, dtype=np.uint8)
            offset = (-int(backing.ctypes.data)) & (align - 1)
            raw = backing[offset : offset + nbytes]
            self._bufs[slot] = raw
        view = raw[:nbytes].view(dt).reshape(norm_shape)
        if zero:
            view.fill(0)
        return view


# }}}


# {{{ Metadata extraction from Schedule


def _parse_affine_extent(
    expr: Any,
) -> tuple[tuple[tuple[str, int], ...], int] | None:
    """Decompose an integer-linear extent expression into ``(coeffs, const)``.

    Returns ``(((sym, coeff), ...), const)`` representing
    ``sum(coeff * sym) + const``, or ``None`` if *expr* is not affine with
    integer coefficients.
    """
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return (), int(expr)

    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        VAR_TYPES,
    )

    def _walk(node: Any) -> tuple[dict[str, int], int] | None:
        if isinstance(node, bool):
            return None
        if isinstance(node, int):
            return {}, int(node)
        if hasattr(node, "item") and type(node).__module__ == "numpy":
            val = node.item()
            if isinstance(val, int) and not isinstance(val, bool):
                return {}, int(val)
            return None
        if isinstance(node, VAR_TYPES):
            return {node.name: 1}, 0
        if isinstance(node, ADD_TYPES):
            coeffs: dict[str, int] = {}
            const = 0
            for child in node.children:
                part = _walk(child)
                if part is None:
                    return None
                c_map, c_const = part
                const += c_const
                for sym, coeff in c_map.items():
                    new_val = coeffs.get(sym, 0) + coeff
                    if new_val == 0:
                        coeffs.pop(sym, None)
                    else:
                        coeffs[sym] = new_val
            return coeffs, const
        if isinstance(node, PRODUCT_TYPES):
            coeffs = {}
            const = 1
            for child in node.children:
                part = _walk(child)
                if part is None:
                    return None
                c_map, c_const = part
                if not c_map:
                    if c_const == 0:
                        return {}, 0
                    const *= c_const
                    for sym in list(coeffs):
                        coeffs[sym] *= c_const
                elif not coeffs:
                    if const == 0:
                        return {}, 0
                    scale = const
                    coeffs = {sym: coeff * scale for sym, coeff in c_map.items()}
                    const = c_const * scale
                else:
                    return None
            return coeffs, const
        return None

    parsed = _walk(expr)
    if parsed is None:
        return None
    coeffs_map, const_val = parsed
    sorted_coeffs = tuple(
        (sym, coeff) for sym, coeff in sorted(coeffs_map.items()) if coeff != 0
    )
    return sorted_coeffs, const_val


def _extent_free_names(expr: Any) -> tuple[str, ...]:
    """Return sorted free variable names appearing in an axis extent expression."""
    if isinstance(expr, int | bool):
        return ()
    name = getattr(expr, "name", None)
    if isinstance(name, str):
        return (name,)
    try:
        from lanky.terms import free_variables

        return tuple(sorted(free_variables(expr)))
    except Exception:  # noqa: BLE001
        return ()


def _render_extent(expr: Any) -> str:
    """Render an axis extent expression cleanly for diagnostics."""
    try:
        from lanky.terms import render

        return str(render(expr))
    except Exception:  # noqa: BLE001
        return str(expr)


def _build_schedule_binding_metadata(
    sched: Schedule,
    c_params: Sequence[CParamSpec],
) -> tuple[
    dict[str, tuple[str, int]],
    dict[str, tuple[tuple[str, int], ...]],
    tuple[tuple[str, int, tuple[tuple[str, int], ...], int, str], ...],
    dict[str, tuple[tuple[str, int, str], ...]],
    dict[str, str],
    tuple[str, ...],
    dict[str, tuple[tuple[Any, ...], Any]],
    frozenset[str],
]:
    """Extract symbolic size sources, affine extents, ragged maps, and heap temps."""
    c_param_names = {p.name for p in c_params}
    term_param_names = tuple(name for name, _ in sched.term.params)
    term_param_set = set(term_param_names)
    written_set = frozenset(getattr(sched.lowering, "results", ()) or ())

    ragged_map: dict[str, str] = dict(getattr(sched.lowering, "ragged", {}) or {})
    offset_to_ragged: dict[str, str] = {}
    for arr_name, off_name in ragged_map.items():
        if off_name in c_param_names and off_name not in offset_to_ragged:
            offset_to_ragged[off_name] = arr_name

    # Map symbolic dimension names -> primary (param_name, axis_idx) AND all
    # (param_name, axis_idx) occurrences for shape consistency verification.
    # axis_idx == -1 means read len(offsets) - 1 from a ragged Rows/Arr argument.
    size_sources: dict[str, tuple[str, int]] = {}
    all_size_occ: dict[str, list[tuple[str, int]]] = {}
    fallback_ragged_sources: dict[str, tuple[str, int]] = {}
    affine_extents: list[tuple[str, int, tuple[tuple[str, int], ...], int, str]] = []
    size_expr_refs_mut: dict[str, list[tuple[str, int, str]]] = {}

    for pname, ptype in sched.term.params:
        axes = getattr(ptype, "axes", None)
        ragged_flags = getattr(ptype, "ragged", None)
        if axes is None:
            continue
        is_ragged_arr = bool(ragged_flags and any(ragged_flags))
        for ax_idx, ax in enumerate(axes):
            if ragged_flags and ragged_flags[ax_idx]:
                continue
            if is_ragged_arr and ax_idx != 0:
                continue
            src_ax = -1 if (is_ragged_arr and ax_idx == 0) else ax_idx
            dim_name = getattr(ax, "name", None)
            if isinstance(dim_name, str) and dim_name:
                if dim_name in term_param_set:
                    continue
                src = (pname, src_ax)
                all_size_occ.setdefault(dim_name, []).append(src)
                size_expr_refs_mut.setdefault(dim_name, []).append(
                    (pname, src_ax, dim_name)
                )
                if is_ragged_arr:
                    if dim_name not in fallback_ragged_sources:
                        fallback_ragged_sources[dim_name] = src
                elif dim_name not in size_sources:
                    size_sources[dim_name] = src
                continue
            if isinstance(ax, int | bool):
                continue
            rendered = _render_extent(ax)
            for sym in _extent_free_names(ax):
                if sym not in term_param_set:
                    size_expr_refs_mut.setdefault(sym, []).append(
                        (pname, src_ax, rendered)
                    )
            parsed = _parse_affine_extent(ax)
            if parsed is not None:
                coeffs, const = parsed
                if coeffs:
                    affine_extents.append((pname, src_ax, coeffs, const, rendered))

    for dim_name, src in fallback_ragged_sources.items():
        size_sources.setdefault(dim_name, src)

    # Also record dimensions that appear on multiple arrays even if specialized
    # out of C params, so mismatched array shapes are always rejected.
    size_checks: dict[str, tuple[tuple[str, int], ...]] = {
        d: tuple(occ) for d, occ in all_size_occ.items() if len(occ) >= 2
    }
    size_expr_refs: dict[str, tuple[tuple[str, int, str], ...]] = {
        sym: tuple(refs) for sym, refs in size_expr_refs_mut.items()
    }

    # Promoted body-local temporaries (_off_the_stack adds them as pointer C args).
    heap_temps: dict[str, tuple[tuple[Any, ...], Any]] = {}
    for tname, ttype in getattr(sched.term, "temporaries", ()) or ():
        if tname in c_param_names and tname not in term_param_set:
            axes = tuple(getattr(ttype, "axes", ()) or ())
            heap_temps[tname] = (axes, getattr(ttype, "dtype", None))

    return (
        size_sources,
        size_checks,
        tuple(affine_extents),
        size_expr_refs,
        offset_to_ragged,
        term_param_names,
        heap_temps,
        written_set,
    )


def _eval_axis_extent(axis_expr: Any, sizes: Mapping[str, int]) -> int:
    """Evaluate a symbolic temporary axis extent against *sizes*."""
    if isinstance(axis_expr, int):
        return int(axis_expr)
    name = getattr(axis_expr, "name", None)
    if isinstance(name, str) and name in sizes:
        return int(sizes[name])
    from loopty.ir.expr import eval_expr

    return int(eval_expr(axis_expr, dict(sizes)))


def _strides_compatible(
    arr: Any,
    stride_axes: Mapping[int, Any],
) -> bool:
    """Return ``True`` if *arr*'s memory layout can be passed zero-copy to C."""
    if arr.size == 0 or arr.flags.c_contiguous:
        return True
    itemsize = int(arr.itemsize)
    if itemsize <= 0:
        return False
    ndim = arr.ndim
    running = 1
    for ax in range(ndim - 1, -1, -1):
        byte_stride = int(arr.strides[ax])
        if byte_stride % itemsize != 0:
            return False
        elem_stride = byte_stride // itemsize
        st_dt = stride_axes.get(ax)
        if st_dt is not None:
            if elem_stride < 0 and st_dt.kind != "i":
                return False
        elif int(arr.shape[ax]) > 1 and elem_stride != running:
            return False
        running *= int(arr.shape[ax])
    return True


def _unwrap_host_array(val: Any) -> tuple[Any, Any | None]:
    """Unwrap a host array, :class:`~loopty.Rows`, or :class:`~loopty.Arr`.

    Returns ``(values_array, offsets_or_None)``.
    """
    from loopty.backends.compiled import Rows

    if isinstance(val, Rows):
        return val.values, val.offsets
    if hasattr(val, "is_ragged") and hasattr(val, "numpy"):
        if val.is_ragged:
            return val.numpy(), val.offsets
        return val.numpy(), None
    return val, None


# }}}


# {{{ BoundNativeCKernel & NativeCKernel


class BoundNativeCKernel:
    """Zero-overhead bound :class:`NativeCKernel` invocation over fixed buffers.

    Verifies live buffer addresses, shapes, strides, dtypes, and writeability
    (and any non-static value checks) before invoking the compiled C function
    pointer directly. Supports zero-copy same-layout buffer swaps via
    ``bound(rhs=new_rhs)`` and ``bound.replace(rhs=new_rhs)``.
    """

    __slots__ = (
        "_buffers",
        "_c_args",
        "_c_fn",
        "_fast_bound_call",
        "_keepalive",
        "_kernel",
        "_lib",
        "_plan_bound",
    )

    def __init__(
        self,
        kernel: NativeCKernel,
        c_args: tuple[Any, ...],
        buffers: list[tuple[Any, ...]],
        keepalive: tuple[Any, ...],
        plan_bound: Any = None,
    ) -> None:
        self._kernel = kernel
        self._lib = kernel._lib
        self._c_fn = kernel._c_fn
        self._c_args = c_args
        self._buffers = buffers
        self._keepalive = keepalive
        self._plan_bound = plan_bound
        self._fast_bound_call = (
            plan_bound._fast_bound_call
            if (plan_bound is not None and not plan_bound._has_value_checks)
            else None
        )

    @property
    def name(self) -> str:
        return self._kernel.name

    def replace(self, **updates: Any) -> BoundNativeCKernel:
        """Return a new bound call with one or more same-layout buffers swapped."""
        if self._plan_bound is None:
            raise ValueError(
                f"{self.name}.bind.replace() is only supported for direct host buffers"
            )
        new_pb = self._plan_bound.replace(**updates)
        return BoundNativeCKernel(
            self._kernel,
            new_pb._c_args,
            self._buffers,
            new_pb._keepalive,
            plan_bound=new_pb,
        )

    def __call__(self, **overrides: Any) -> None:
        if not overrides:
            fast = self._fast_bound_call
            if fast is not None:
                if fast() == 0:
                    self._kernel.call_count += 1
                    return
        if self._plan_bound is not None:
            self._plan_bound(**overrides)
            return
        if overrides:
            raise TypeError(
                f"{self.name}.bind() cannot swap buffers on ragged/heap-temp bindings"
            )
        from loopty.backends.compiled import check_buffers

        check_buffers(self._buffers)
        self._c_fn(*self._c_args)
        self._kernel.call_count += 1

    def __repr__(self) -> str:
        return f"<BoundNativeCKernel {self._kernel.name!r}>"


class NativeCKernel:
    """Zero-copy compiled Loopty ``target='c'`` kernel bound via :mod:`ctypes`.

    Accepts host :class:`numpy.ndarray` objects, :class:`loopty.Rows` /
    :class:`loopty.Arr` wrappers, and scalar values (including complex64 and
    complex128 scalars). C-contiguous and stride-compatible inputs/outputs are
    passed by raw pointer with zero copies; outputs are modified in place.
    """

    def __init__(
        self,
        *,
        name: str,
        c_source: str,
        so_path: Path,
        compile_flags: tuple[str, ...],
        c_params: tuple[CParamSpec, ...],
        size_sources: Mapping[str, tuple[str, int]],
        size_checks: Mapping[str, tuple[tuple[str, int], ...]],
        offset_to_ragged_param: Mapping[str, str],
        term_param_names: tuple[str, ...],
        term_params: Mapping[str, Any],
        ragged_map: Mapping[str, str],
        written_names: frozenset[str],
        heap_temps: Mapping[str, tuple[tuple[Any, ...], Any]],
        lib: ctypes.CDLL,
        c_fn: Any,
        contract: CallContract | None = None,
        check_contract: bool = True,
        scratch_pool: HostScratchPool | None = None,
        size_conditions: tuple[Any, ...],
        affine_extents: Sequence[
            tuple[str, int, tuple[tuple[str, int], ...], int, str]
        ] = (),
        size_expr_refs: Mapping[str, tuple[tuple[str, int, str], ...]] | None = None,
        const_values: Mapping[str, Any] | None = None,
        unused_names: tuple[str, ...] = (),
        wide_indices: frozenset[str] = frozenset(),
        entry_check_artifact: Any = None,
        max_layout_entries: int = 64,
    ) -> None:
        #: What the kernel requires of its sizes, and what its schedule assumed;
        #: no default, so that no way of making a kernel can leave it out.
        self._size_conditions = size_conditions
        self.name = name
        self.c_source = c_source
        self.so_path = so_path
        self.compile_flags = compile_flags
        self.c_params = c_params
        self._size_sources = dict(size_sources)
        self._size_checks = tuple(size_checks.items())
        self._affine_extents = tuple(affine_extents)
        self._size_expr_refs = (
            dict(size_expr_refs) if size_expr_refs is not None else {}
        )
        #: What the kernel's ``Const`` parameters were when it was compiled.
        self._const_values = dict(const_values or {})
        #: The kernel's sizes and local arrays, which a call may give although
        #: this schedule's code may need none of them.
        self._unused_names = tuple(unused_names)
        self._offset_to_ragged = dict(offset_to_ragged_param)
        self._term_param_names = term_param_names
        self._term_params = dict(term_params)
        self._ragged_map = dict(ragged_map)
        self._written_names = written_names
        self._heap_temps = dict(heap_temps)
        # Keep the CDLL reference alive for the lifetime of this kernel.
        self._lib = lib
        self._c_fn = c_fn
        self._contract = contract
        self._check_contract = bool(check_contract)
        self._scratch_pool = (
            scratch_pool if scratch_pool is not None else HostScratchPool()
        )
        self.call_count: int = 0
        #: Whether this process checked the kernel or loaded a kept check, and
        #: why (:meth:`loopty.Kernel.compile_c`).
        self.startup: str = "checked and compiled by this process"
        #: The facts the kernel rests on that are not proved, and those a waiver
        #: accepted (:mod:`loopty.verify.decided`); ``None`` where nobody asked.
        self.basis: Basis | None = None
        #: What ``LOOPTY_CROSS_CHECK=1`` runs before the first call.
        self._before_first: Callable[[], None] | None = None
        #: What this process built it from; ``None`` for a kernel that was kept.
        self._unit: _Unit | None = None
        #: Polymorphic ``Fin`` / count-free offset dtype variants (lazily built).
        self._wide_indices: frozenset[str] = frozenset(wide_indices)
        self._variant_lock = threading.RLock()
        self._variants: dict[
            tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]],
            NativeCKernel,
        ] = {}
        # Precompute flexible Fin index parameters and count-free ragged offsets.
        import numpy as np

        from loopty.ir.contract import _index_sort, counts_family
        from loopty.ir.term import ArrType

        ptr_dtypes = {p.name: p.dtype for p in c_params if p.is_pointer}
        self._flex_index_dtypes: dict[str, np.dtype] = {}
        self._flex_offset_dtypes: dict[str, tuple[str, np.dtype]] = {}
        for pname, ptyp in self._term_params.items():
            if not isinstance(ptyp, ArrType):
                continue
            if _index_sort(ptyp.dtype) and pname in ptr_dtypes:
                if ptr_dtypes[pname] in (
                    np.dtype(np.int32),
                    np.dtype(np.int64),
                    np.dtype(np.uint32),
                ):
                    self._flex_index_dtypes[pname] = ptr_dtypes[pname]
            if any(ptyp.ragged):
                off_name = self._ragged_map.get(pname)
                fam = counts_family(ptyp)
                is_count_free = fam is not None and fam not in self._term_params
                if (
                    is_count_free
                    and off_name is not None
                    and off_name not in self._term_params
                    and off_name in ptr_dtypes
                ):
                    self._flex_offset_dtypes[pname] = (off_name, ptr_dtypes[off_name])

        # Whether any parameter has runtime value checks (Fin, Distinct, Ragged, Bool).
        self._checked_params: tuple[str, ...] = (
            tuple(
                pname
                for pname in term_param_names
                if contract is not None and contract.properties(pname)
            )
            if contract is not None
            else ()
        )
        self._has_contract_checks = bool(
            self._check_contract and contract is not None and self._checked_params
        )

        # Map each pointer arg name -> {axis_idx: stride_dtype} for explicit strides.
        pointer_names = {p.name for p in c_params if p.is_pointer}
        term_param_set = set(term_param_names)
        stride_axes_by_array: dict[str, dict[int, Any]] = {}
        for spec in c_params:
            if (
                not spec.is_pointer
                and spec.name not in self._size_sources
                and spec.name not in self._size_expr_refs
                and spec.name not in term_param_set
            ):
                sm = _STRIDE_PARAM_RE.match(spec.name)
                if sm is not None and sm.group(1) in pointer_names:
                    stride_axes_by_array.setdefault(sm.group(1), {})[
                        int(sm.group(2))
                    ] = spec.dtype
        self._stride_axes_by_array = stride_axes_by_array

        # Precompute per-C-arg dispatch descriptors for ultra-fast invocation.
        # Kind codes:
        #   0 = pointer array (dense or Rows.values)
        #   1 = ragged offsets pointer (off_*)
        #   2 = inferred/solved size scalar (direct, affine, or explicit kwarg)
        #   3 = explicit scalar argument (real/int/bool)
        #   4 = element stride scalar (<arr>_stride<ax>)
        #   5 = complex scalar argument (expanded to (re, im) via C99 ABI shim)
        #   6 = promoted body-local heap temporary pointer (backed by HostScratchPool)
        dispatch: list[tuple[int, str, Any, bool, str, int, Any]] = []
        array_param_order: list[str] = []
        explicit_override_names: set[str] = set()
        required_size_params: list[str] = []
        for spec in c_params:
            if spec.is_pointer:
                if spec.name in self._offset_to_ragged:
                    explicit_override_names.add(spec.name)
                    dispatch.append(
                        (
                            1,
                            spec.name,
                            spec.dtype,
                            True,
                            self._offset_to_ragged[spec.name],
                            0,
                            ctypes.c_void_p,
                        )
                    )
                elif spec.name in self._heap_temps:
                    explicit_override_names.add(spec.name)
                    dispatch.append(
                        (
                            6,
                            spec.name,
                            spec.dtype,
                            False,
                            spec.name,
                            0,
                            ctypes.c_void_p,
                        )
                    )
                else:
                    is_const = spec.is_const and (spec.name not in self._written_names)
                    array_param_order.append(spec.name)
                    dispatch.append(
                        (
                            0,
                            spec.name,
                            spec.dtype,
                            is_const,
                            spec.name,
                            0,
                            ctypes.c_void_p,
                        )
                    )
            elif spec.name in self._size_sources:
                explicit_override_names.add(spec.name)
                required_size_params.append(spec.name)
                src_param, ax_idx = self._size_sources[spec.name]
                ctype = _DTYPE_NAME_TO_CTYPES[spec.dtype.name]
                dispatch.append(
                    (2, spec.name, spec.dtype, True, src_param, ax_idx, ctype)
                )
            else:
                sm = _STRIDE_PARAM_RE.match(spec.name)
                if (
                    sm is not None
                    and sm.group(1) in pointer_names
                    and spec.name not in self._size_expr_refs
                    and spec.name not in term_param_set
                ):
                    explicit_override_names.add(spec.name)
                    ctype = _DTYPE_NAME_TO_CTYPES[spec.dtype.name]
                    dispatch.append(
                        (
                            4,
                            spec.name,
                            spec.dtype,
                            True,
                            sm.group(1),
                            int(sm.group(2)),
                            ctype,
                        )
                    )
                elif spec.name not in term_param_set:
                    explicit_override_names.add(spec.name)
                    required_size_params.append(spec.name)
                    ctype = _DTYPE_NAME_TO_CTYPES[spec.dtype.name]
                    dispatch.append(
                        (2, spec.name, spec.dtype, True, spec.name, 0, ctype)
                    )
                elif spec.dtype.kind == "c":
                    ctype = (
                        ctypes.c_float
                        if spec.dtype.name == "complex64"
                        else ctypes.c_double
                    )
                    dispatch.append(
                        (5, spec.name, spec.dtype, True, spec.name, 0, ctype)
                    )
                else:
                    ctype = _DTYPE_NAME_TO_CTYPES[spec.dtype.name]
                    dispatch.append(
                        (3, spec.name, spec.dtype, True, spec.name, 0, ctype)
                    )

        self._dispatch = tuple(dispatch)
        self._array_param_order = tuple(array_param_order)
        self._explicit_override_names = frozenset(explicit_override_names)
        self._required_size_params = tuple(required_size_params)
        self._affine_scalar_deps = tuple(
            sorted(
                {
                    sym
                    for _p, _ax, coeffs, _const, _expr in self._affine_extents
                    for sym, _coeff in coeffs
                    if sym in term_param_set
                }
            )
        )
        self._call_names = frozenset(
            {
                *term_param_names,
                *explicit_override_names,
                *self._size_sources,
                *size_checks,
                *self._size_expr_refs,
                *self._const_values,
                *self._unused_names,
            }
        )
        # Shared CallPlan with bounded LRU layout table + compiled entry check
        self._entry_check_artifact = entry_check_artifact
        self._max_layout_entries = int(max_layout_entries)
        buf_c_positions: list[int] = []
        c_arg_pos = 0
        for kind, _cn, _dt, _ic, _sn, _ax, _ct in self._dispatch:
            if kind == 0:
                buf_c_positions.append(c_arg_pos)
                c_arg_pos += 1
            elif kind == 5:
                c_arg_pos += 2
            else:
                c_arg_pos += 1
        self._buf_c_arg_positions = tuple(buf_c_positions)
        size_scalar_user_params = tuple(
            nm
            for nm in term_param_names
            if nm in self._affine_scalar_deps
            or (
                nm in self._term_params
                and not isinstance(self._term_params[nm], ArrType)
                and nm in self._required_size_params
            )
        )
        from loopty.backends.call_plan import CallPlan
        from loopty.backends.hooks import CONTRACT_SINK

        self._contract_sink = CONTRACT_SINK
        self._call_plan = CallPlan(
            name=self.name,
            user_param_names=self._term_param_names,
            buffer_names=self._array_param_order,
            term_params=self._term_params,
            written_names=self._written_names,
            contract=self._contract,
            check_contract=self._check_contract,
            size_conditions=self._size_conditions,
            const_values=self._const_values,
            static_inputs=(
                frozenset(self._contract.once)
                if self._contract is not None
                else frozenset()
            ),
            lib=self._lib,
            entry_check_artifact=(
                entry_check_artifact
                if (not self._heap_temps and not self._offset_to_ragged)
                else None
            ),
            size_scalar_user_params=size_scalar_user_params,
            buf_c_arg_positions=self._buf_c_arg_positions,
            max_layout_entries=self._max_layout_entries,
        )
        self._fast_try_call = (
            self._call_plan._fast_plan.try_call
            if (
                self._call_plan._fast_plan is not None
                and not self._call_plan._has_once_value_checks
            )
            else None
        )
        # Most-recent LayoutEntry reference (updated on every hit/miss).
        self._last_shape_plan: Any = None

    @property
    def call_plan(self) -> Any:
        """Shared :class:`~loopty.backends.call_plan.CallPlan` for this kernel."""
        return self._call_plan

    @property
    def entry_check_c_source(self) -> str:
        """Generated companion C99 entry-check source, or empty string."""
        if self._entry_check_artifact is None:
            return ""
        return str(self._entry_check_artifact.c_source)

    def check_report(self) -> dict[str, Any]:
        """Structured report of classified checks and layout-table statistics."""
        return self._call_plan.report()

    @property
    def contract(self) -> CallContract | None:
        """Runtime :class:`~loopty.backends.device_contract.CallContract` (if attached).
        """
        return self._contract

    @property
    def scratch_pool(self) -> HostScratchPool:
        """Internal aligned :class:`HostScratchPool` backing body-local temps."""
        return self._scratch_pool

    def _clone_with_contract(
        self,
        contract: CallContract | None,
        *,
        check_contract: bool | None = None,
    ) -> NativeCKernel:
        clone = NativeCKernel(
            name=self.name,
            c_source=self.c_source,
            so_path=self.so_path,
            compile_flags=self.compile_flags,
            c_params=self.c_params,
            size_sources=self._size_sources,
            size_checks=dict(self._size_checks),
            offset_to_ragged_param=self._offset_to_ragged,
            term_param_names=self._term_param_names,
            term_params=self._term_params,
            ragged_map=self._ragged_map,
            written_names=self._written_names,
            heap_temps=self._heap_temps,
            lib=self._lib,
            c_fn=self._c_fn,
            contract=contract,
            check_contract=(
                self._check_contract
                if check_contract is None
                else bool(check_contract)
            ),
            scratch_pool=self._scratch_pool,
            size_conditions=self._size_conditions,
            affine_extents=self._affine_extents,
            size_expr_refs=self._size_expr_refs,
            const_values=self._const_values,
            unused_names=self._unused_names,
            wide_indices=self._wide_indices,
            entry_check_artifact=self._entry_check_artifact,
            max_layout_entries=self._max_layout_entries,
        )
        clone.basis = self.basis
        clone._unit = self._unit
        return clone

    def checking_once(self, *names: str) -> NativeCKernel:
        """Return a view checking ``names`` once per live buffer (weakref-backed)."""
        if self._contract is None:
            return self
        known = list(self._checked_params)
        target_names = names or tuple(known)
        unknown = [n for n in target_names if n not in known]
        if unknown:
            raise ValueError(
                f"{unknown[0]} is not an argument of {self.name} whose values "
                "a call checks; those are " + (", ".join(known) if known else "none")
            )
        return self._clone_with_contract(self._contract.checking_once(target_names))

    def auto_checking_once(self) -> NativeCKernel:
        """Return a view memoizing value checks for all read-only checked inputs."""
        if self._contract is None:
            return self
        ro_checked = tuple(
            n for n in self._checked_params if n not in self._written_names
        )
        if not ro_checked:
            return self
        return self._clone_with_contract(self._contract.checking_once(ro_checked))

    def _normalize_call_kwargs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        if not args:
            return kwargs
        if len(args) > len(self._term_param_names):
            raise TypeError(
                f"{self.name} accepts at most {len(self._term_param_names)} "
                f"positional arguments, got {len(args)}"
            )
        merged = dict(kwargs)
        for pname, val in zip(self._term_param_names, args, strict=False):
            if pname in merged:
                raise TypeError(
                    f"{self.name} received duplicate argument {pname!r}"
                )
            merged[pname] = val
        return merged

    def _check_names(self, kwargs: Mapping[str, Any]) -> None:
        """Refuse a name the kernel has not, and another value of a constant."""
        if not self._call_names.issuperset(kwargs):
            unknown = next(name for name in kwargs if name not in self._call_names)
            raise TypeError(
                f"{self.name} has no parameter {unknown}; its parameters are "
                f"{', '.join((*self._term_param_names, *self._const_values))}"
            )
        for name, value in self._const_values.items():
            if name in kwargs and kwargs[name] != value:
                raise TypeError(
                    f"{self.name} was compiled with {name}={value!r}, and this call "
                    f"gives {name}={kwargs[name]!r}. Compile that one too, with "
                    f".specialize({name}={kwargs[name]!r}) on the kernel or the "
                    "schedule before compile_c()"
                )

    def _supplied(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """The arguments by parameter, rows given in two parts put together."""
        from loopty.backends.compiled import Rows

        supplied: dict[str, Any] = {}
        for pname in self._term_param_names:
            if pname not in kwargs:
                continue
            val = kwargs[pname]
            if pname in self._ragged_map and not isinstance(val, Rows):
                off_name = self._ragged_map[pname]
                if off_name in kwargs and not (
                    hasattr(val, "is_ragged") and val.is_ragged
                ):
                    val = Rows(val, offsets=kwargs[off_name])
            supplied[pname] = val
        return supplied

    def _validate_contract(self, kwargs: Mapping[str, Any]) -> None:
        assert self._contract is not None
        contract = (
            self._contract.for_call(wide_indices=self._wide_indices)
            if self._wide_indices
            else self._contract
        )
        contract.check(
            self._term_params,
            self._supplied(kwargs),
            self._ragged_map,
            self._written_names,
        )

    def _detect_dtype_overrides(
        self, kwargs: Mapping[str, Any]
    ) -> tuple[tuple[tuple[str, np.dtype], ...], tuple[tuple[str, np.dtype], ...]]:
        """Detect polymorphic Fin index or count-free CSR offset width overrides."""
        if (
            self._unit is None
            or (not self._flex_index_dtypes and not self._flex_offset_dtypes)
        ):
            return (), ()
        import numpy as np

        from loopty.backends.compiled import _FLEX_INDEX_DTYPES

        idx_ov: dict[str, np.dtype] = {}
        off_ov: dict[str, np.dtype] = {}
        checked_arrays = frozenset(
            getattr(self._unit.schedule.term, "checked_arrays", ())
        )
        for pname, want_dt in self._flex_index_dtypes.items():
            if pname not in kwargs or pname in checked_arrays:
                continue
            arr, _off = _unwrap_host_array(kwargs[pname])
            if isinstance(arr, np.ndarray):
                got_dt = np.dtype(arr.dtype)
                if got_dt != want_dt and got_dt in _FLEX_INDEX_DTYPES:
                    idx_ov[pname] = got_dt
        for pname, (off_name, want_off_dt) in self._flex_offset_dtypes.items():
            if pname not in kwargs:
                continue
            off_arr = kwargs.get(off_name)
            if off_arr is None:
                _arr, off_arr = _unwrap_host_array(kwargs[pname])
            if isinstance(off_arr, np.ndarray):
                got_off = np.dtype(off_arr.dtype)
                if got_off != want_off_dt and got_off in (
                    np.dtype(np.int32),
                    np.dtype(np.int64),
                ):
                    prev = off_ov.get(off_name)
                    if prev is not None and prev != got_off:
                        raise TypeError(
                            f"ragged arguments sharing {off_name} have mixed "
                            f"offset dtypes ({prev} and {got_off})"
                        )
                    off_ov[off_name] = got_off
        return tuple(sorted(off_ov.items())), tuple(sorted(idx_ov.items()))

    def _variant_for(
        self,
        offset_overrides: tuple[tuple[str, np.dtype], ...],
        index_overrides: tuple[tuple[str, np.dtype], ...],
    ) -> NativeCKernel:
        """Lazily build and cache a polymorphic index/offset dtype C variant."""
        assert self._unit is not None
        key = (
            tuple((k, v.name) for k, v in offset_overrides),
            tuple((k, v.name) for k, v in index_overrides),
        )
        with self._variant_lock:
            cached = self._variants.get(key)
            if cached is not None:
                return cached
        import loopy as lp
        import numpy as np

        from loopty.backends.compiled import _with_variant
        from loopty.backends.disk_cache import native_lib_key
        from loopty.backends.executor import _off_the_stack, _resolve
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        base_unit = self._unit
        sched = base_unit.schedule
        term, kernel, lowering, _target = _resolve(sched, "c", running=False)
        kernel, _heap = _off_the_stack(kernel, term)
        kernel = _with_variant(kernel, (), offset_overrides, index_overrides)
        if self._stride_axes_by_array:
            entry = kernel.default_entrypoint
            new_args = []
            for arg in entry.args:
                if (
                    isinstance(arg, lp.ArrayArg)
                    and arg.name in self._stride_axes_by_array
                ):
                    stride_axes = set(self._stride_axes_by_array[arg.name])
                    ndim = _array_arg_ndim(arg)
                    if ndim >= 1:
                        orig_tags = getattr(arg, "dim_tags", None)
                        if isinstance(orig_tags, tuple) and len(orig_tags) == ndim:
                            new_tags = tuple(
                                "stride:auto" if ax in stride_axes else orig_tags[ax]
                                for ax in range(ndim)
                            )
                        else:
                            new_tags = tuple("stride:auto" for _ in range(ndim))
                        arg = arg.copy(dim_tags=new_tags)
                new_args.append(arg)
            kernel = kernel.with_kernel(entry.copy(args=new_args))
        with declining(), naming_the_fix(lowering):
            c_source = lp.generate_code_v2(kernel).device_code()
        name, c_params = parse_c_entrypoint(c_source)
        symbol, shim, argtypes = _called(name, c_params)
        flags = base_unit.flags
        var_unit = _Unit(
            schedule=sched,
            compiler=base_unit.compiler,
            c_source=c_source,
            c_params=c_params,
            name=name,
            symbol=symbol,
            compiled_source=c_source + shim,
            argtypes=argtypes,
            flags=flags,
            key=native_lib_key(
                cc=base_unit.compiler.compiler,
                c_source=c_source + shim,
                cflags=flags,
                libraries=("m",),
                fn_name=symbol,
                kind="native_c_so",
                extra={
                    "cpu": (
                        host_cpu_fingerprint()
                        if "-march=native" in flags
                        else "generic"
                    )
                },
            ),
        )
        loaded = (
            _in_this_process(var_unit)
            or _from_disk(var_unit)
            or _build_alone(var_unit)
        )
        wide = frozenset(
            pname for pname, dt in index_overrides if dt == np.dtype(np.int64)
        )
        variant = _handle(
            var_unit,
            loaded,
            checking_once=False,
            check_contract=self._check_contract,
            contract_override=self._contract,
            wide_indices=wide,
        )
        with self._variant_lock:
            self._variants[key] = variant
        return variant

    def _actual_axis_extent(
        self,
        pname: str,
        ax_idx: int,
        kwargs: Mapping[str, Any],
        unwrapped: Mapping[str, tuple[Any, Any | None]],
    ) -> int | None:
        if pname in unwrapped:
            arr, off = unwrapped[pname]
        elif pname in kwargs:
            arr, off = _unwrap_host_array(kwargs[pname])
        else:
            return None
        if ax_idx < 0:
            if off is not None:
                return max(0, int(off.shape[0]) - 1)
            return int(arr.shape[0])
        if ax_idx >= len(arr.shape):
            raise ValueError(
                f"argument {pname!r} of {self.name} has ndim="
                f"{len(arr.shape)}, expected at least {ax_idx + 1}"
            )
        return int(arr.shape[ax_idx])

    def _unresolved_sizes_message(self, missing: Sequence[str]) -> str:
        details: list[str] = []
        for sym in missing:
            refs = self._size_expr_refs.get(sym, ())
            if refs:
                where = ", ".join(
                    (
                        f"{pname}.shape[{ax_idx}] (extent `{expr_str}`)"
                        if ax_idx >= 0
                        else f"len({pname}) (extent `{expr_str}`)"
                    )
                    for pname, ax_idx, expr_str in refs
                )
                details.append(f"{sym} appears in {where}")
            else:
                details.append(
                    f"{sym} does not appear in any array parameter extent"
                )
        names_str = ", ".join(missing)
        pass_hint = ", ".join(f"{sym}=..." for sym in missing)
        plural = len(missing) > 1
        noun = "sizes" if plural else "size"
        pronoun = "them" if plural else "it"
        kw_phrase = "keyword arguments" if plural else "a keyword argument"
        return (
            f"cannot infer {noun} {names_str} for {self.name} from array shapes: "
            + "; ".join(details)
            + f". Pass {pronoun} explicitly as {kw_phrase}, e.g. "
            f"{self.name}(..., {pass_hint})."
        )

    def _resolve_inferred_sizes(
        self,
        kwargs: Mapping[str, Any],
        unwrapped: Mapping[str, tuple[Any, Any | None]],
    ) -> dict[str, int]:
        sizes: dict[str, int] = {}

        # 1. Bind explicit size kwargs and explicit integer scalar parameters.
        for sname in self._required_size_params:
            if sname in kwargs:
                sizes[sname] = int(kwargs[sname])
        for pname in self._term_param_names:
            if pname in kwargs and pname not in unwrapped:
                val = kwargs[pname]
                if isinstance(val, int) and not isinstance(val, bool):
                    sizes.setdefault(pname, int(val))
                elif (
                    hasattr(val, "item")
                    and type(val).__module__ == "numpy"
                    and getattr(val, "ndim", 0) == 0
                ):
                    item = val.item()
                    if isinstance(item, int) and not isinstance(item, bool):
                        sizes.setdefault(pname, int(item))

        # 2. Bind direct symbolic extents (`Fin[n]` -> `n = x.shape[0]`).
        for dim_name, (src_param, ax_idx) in self._size_sources.items():
            if dim_name in kwargs:
                sizes[dim_name] = int(kwargs[dim_name])
                continue
            ext = self._actual_axis_extent(src_param, ax_idx, kwargs, unwrapped)
            if ext is not None:
                sizes.setdefault(dim_name, ext)

        # 3. Iteratively solve affine extent equations `sum(c_i * S_i) + b == actual`.
        if self._affine_extents:
            eqs: list[
                tuple[str, int, tuple[tuple[str, int], ...], int, str, int]
            ] = []
            for pname, ax_idx, coeffs, const, expr_str in self._affine_extents:
                actual = self._actual_axis_extent(pname, ax_idx, kwargs, unwrapped)
                if actual is not None:
                    eqs.append((pname, ax_idx, coeffs, const, expr_str, actual))

            progressed = True
            while progressed:
                progressed = False
                for pname, ax_idx, coeffs, const, expr_str, actual in eqs:
                    unknowns: list[tuple[str, int]] = []
                    known_val = const
                    for sym, coeff in coeffs:
                        if sym in sizes:
                            known_val += coeff * sizes[sym]
                        else:
                            unknowns.append((sym, coeff))
                    if len(unknowns) == 1:
                        sym, coeff = unknowns[0]
                        rhs = actual - known_val
                        axis_label = (
                            f"{pname}.shape[{ax_idx}]"
                            if ax_idx >= 0
                            else f"len({pname})"
                        )
                        if rhs % coeff != 0:
                            raise ValueError(
                                f"cannot infer size {sym!r} in {self.name}: "
                                f"{axis_label}={actual} has no integer solution "
                                f"for extent {expr_str!r} "
                                f"({coeff}*{sym} + {known_val} = {actual})"
                            )
                        solved = rhs // coeff
                        if solved < 0:
                            raise ValueError(
                                f"cannot infer size {sym!r} in {self.name}: "
                                f"{axis_label}={actual} implies negative size "
                                f"{sym}={solved} for extent {expr_str!r}"
                            )
                        sizes[sym] = solved
                        progressed = True

            # 4. Verify all fully-determined affine extent equations are consistent.
            for pname, ax_idx, coeffs, const, expr_str, actual in eqs:
                if all(sym in sizes for sym, _coeff in coeffs):
                    expected = const + sum(
                        coeff * sizes[sym] for sym, coeff in coeffs
                    )
                    if expected != actual:
                        axis_label = (
                            f"{pname}.shape[{ax_idx}]"
                            if ax_idx >= 0
                            else f"len({pname})"
                        )
                        bound_desc = ", ".join(
                            f"{sym}={sizes[sym]}" for sym, _coeff in coeffs
                        )
                        raise ValueError(
                            f"extent mismatch in {self.name}: "
                            f"{axis_label}={actual}, expected "
                            f"{expr_str}={expected} ({bound_desc})"
                        )

        # 5. Any remaining unresolved required size symbol -> crisp TypeError.
        missing = [s for s in self._required_size_params if s not in sizes]
        if missing:
            raise TypeError(self._unresolved_sizes_message(missing))

        return sizes

    def _verify_size_consistency(
        self,
        unwrapped: Mapping[str, tuple[Any, Any | None]],
    ) -> None:
        for dim_name, occs in self._size_checks:
            expected: int | None = None
            first_label = ""
            for pname, ax_idx in occs:
                if pname not in unwrapped:
                    continue
                arr, off = unwrapped[pname]
                if ax_idx < 0:
                    if off is not None:
                        ext = max(0, int(off.shape[0]) - 1)
                    else:
                        ext = int(arr.shape[0])
                else:
                    if ax_idx >= len(arr.shape):
                        raise ValueError(
                            f"argument {pname!r} of {self.name} has ndim="
                            f"{len(arr.shape)}, expected at least {ax_idx + 1}"
                        )
                    ext = int(arr.shape[ax_idx])
                if expected is None:
                    expected = ext
                    first_label = f"{pname}.shape[{ax_idx}]"
                elif ext != expected:
                    raise ValueError(
                        f"dimension {dim_name!r} mismatch in {self.name}: "
                        f"{first_label}={expected} != "
                        f"{pname}.shape[{ax_idx}]={ext}"
                    )

    def _prepare_invocation(
        self,
        kwargs: Mapping[str, Any],
        *,
        for_bind: bool = False,
        skip_layout_cache: bool = False,
    ) -> tuple[list[Any], list[Any], list[tuple[Any, ...]]]:
        import numpy as np

        from loopty.backends.call_plan import (
            LayoutEntry,
            array_layout_key,
            check_address_overlap,
            compute_byte_span_rel,
            handle_entry_check_failure,
            run_compiled_entry_check_py,
        )
        from loopty.ir.contract import (
            argument_array,
            disjoint_arguments,
            no_tables,
            scalar_parameters,
            shape_checks,
            stated_shapes,
            stored_number,
            writeable_outputs,
        )

        if self._before_first is not None:
            before, self._before_first = self._before_first, None
            before()
        self._check_names(kwargs)

        # Unwrap host array / Rows / Arr arguments once and construct the
        # pure-value layout key BEFORE running any layout checks!
        unwrapped: dict[str, tuple[Any, Any | None]] = {}
        has_overrides = bool(self._explicit_override_names.intersection(kwargs))
        shape_sig_parts: list[Any] | None = (
            [] if (not has_overrides and not skip_layout_cache) else None
        )

        for pname in self._array_param_order:
            if pname not in kwargs:
                raise TypeError(
                    f"{self.name}() missing required argument {pname!r}"
                )
            val = kwargs[pname]
            arr, off = _unwrap_host_array(val)
            unwrapped[pname] = (arr, off)
            if shape_sig_parts is not None:
                lk = array_layout_key(arr, off, val)
                if lk is None:
                    shape_sig_parts = None
                else:
                    shape_sig_parts.append(lk)

        # Include all scalar parameter types/values that layout checks depend on.
        if shape_sig_parts is not None:
            for kind, _cname, expected_dt, _ic, src_name, _ax, _ct in self._dispatch:
                if kind in (3, 5):
                    if src_name not in kwargs:
                        shape_sig_parts = None
                        break
                    sv = kwargs[src_name]
                    if (
                        kind == 3
                        and expected_dt.kind == "f"
                        and type(sv) in (float, int)
                    ):
                        shape_sig_parts.append(("f", type(sv)))
                    elif kind == 5 and type(sv) in (complex, float, int):
                        shape_sig_parts.append(("c", type(sv)))
                    elif isinstance(sv, (int, bool, np.integer, np.bool_)):
                        shape_sig_parts.append(("i", type(sv), int(sv)))
                    else:
                        shape_sig_parts = None
                        break
            if shape_sig_parts is not None and self._affine_scalar_deps:
                dep_vals = []
                for s in self._affine_scalar_deps:
                    sv = kwargs.get(s)
                    if sv is None or isinstance(sv, (int, bool, np.integer, np.bool_)):
                        dep_vals.append((type(sv), int(sv) if sv is not None else None))
                    else:
                        shape_sig_parts = None
                        break
                if shape_sig_parts is not None:
                    shape_sig_parts.append(tuple(dep_vals))
            if shape_sig_parts is not None and self._const_values:
                shape_sig_parts.append(
                    tuple((k, kwargs.get(k)) for k in sorted(self._const_values))
                )

        # Step 2: Bounded thread-safe multi-slot LRU layout lookup BEFORE layout checks!
        plan = self._call_plan
        shape_sig = tuple(shape_sig_parts) if shape_sig_parts is not None else None
        hit_entry = (
            plan.layout_table.lookup(shape_sig)
            if (shape_sig is not None and not for_bind and not skip_layout_cache)
            else None
        )

        cached_scalars: Mapping[str, Any] | None = None
        sizes_map: dict[str, int]
        if hit_entry is not None:
            cached_scalars = hit_entry.cached_scalars
            sizes_map = dict(hit_entry.sizes)

            # ADDRESS-dependent check on EVERY call (never skipped!)
            buf_arrays_hit = [unwrapped[nm][0] for nm in self._array_param_order]
            ragged_offs_hit = [
                (nm, unwrapped[nm][1])
                for nm in self._array_param_order
                if unwrapped[nm][1] is not None
            ]
            if self._check_contract:
                check_address_overlap(
                    self._array_param_order,
                    buf_arrays_hit,
                    hit_entry.buf_spans,
                    plan.written_indices,
                    ragged_offsets=ragged_offs_hit,
                )

            # VALUE-dependent checks on EVERY call (unless explicitly static & proven!)
            if self._has_contract_checks:
                supplied_hit = self._supplied(kwargs)
                once_ok = True
                if self._contract is not None and self._contract.once:
                    from loopty.ir.contract import axis_extents

                    ext_hit = axis_extents(self._term_params, supplied_hit)
                    assumed_hit, _k = self._contract._assumed(
                        supplied_hit, self._ragged_map, (), sizes_map, ext_hit, False
                    )
                    for nm in self._contract.once:
                        if (
                            nm in supplied_hit
                            and self._contract.properties(nm)
                            and nm not in assumed_hit
                        ):
                            once_ok = False
                            break
                if not once_ok:
                    self._validate_contract(kwargs)
                elif plan._has_active_value_checks:
                    if (
                        hit_entry.direct_buffers_ok
                        and plan._ec_ctypes_fn is not None
                        and not self._offset_to_ragged
                    ):
                        ptrs_hit = [
                            _dummy_ptr(arr.dtype)
                            if sp[0] == 0
                            else int(arr.ctypes.data)
                            for arr, sp in zip(
                                buf_arrays_hit, hit_entry.buf_spans, strict=True
                            )
                        ]
                        rc = run_compiled_entry_check_py(
                            plan._ec_ctypes_fn,
                            ptrs_hit,
                            hit_entry.extents_flat,
                            hit_entry.strides_flat,
                            hit_entry.ec_sizes,
                        )
                        if rc != 0:
                            handle_entry_check_failure(
                                self.name,
                                rc,
                                slow_check=lambda: self._validate_contract(kwargs),
                                buf_names=self._array_param_order,
                                arrays=buf_arrays_hit,
                                written_indices=plan.written_indices,
                            )
                        else:
                            plan._record_value_check_runs()
                    else:
                        self._validate_contract(kwargs)
            self._last_shape_plan = hit_entry
            plan._last_entry = hit_entry
        else:
            # Layout MISS (or bind / overrides): run FULL slow reference validation!
            # Any failure raises before inserting into layout_table or touching C.
            no_tables(kwargs)
            if self._has_contract_checks:
                self._validate_contract(kwargs)
            elif self._check_contract:
                supplied_miss = self._supplied(kwargs)
                buf_only = {
                    nm: unwrapped[nm][0] for nm in self._array_param_order
                }
                disjoint_arguments(buf_only, self._written_names)
                writeable_outputs(self._term_params, buf_only, self._written_names)
                if self._term_params:
                    scalar_parameters(self._term_params, supplied_miss)
            if not has_overrides:
                self._verify_size_consistency(unwrapped)
            sizes_map = self._resolve_inferred_sizes(kwargs, unwrapped)
            supplied = self._supplied(kwargs)
            if self._const_values:
                stated_shapes(self._term_params, supplied, self._const_values)
            shape_checks(self._term_params, supplied, sizes_map)

            if self._size_conditions:
                from loopty.ir.contract import resolve_sizes
                from loopty.ir.size_conditions import check_size_conditions

                cond_sizes = dict(resolve_sizes(self._term_params, kwargs))
                cond_sizes.update(sizes_map)
                check_size_conditions(
                    self.name,
                    self._size_conditions,
                    cond_sizes,
                )

        c_args: list[Any] = []
        keepalive: list[Any] = []
        bound_arrays: dict[str, Any] = {}
        bound_buffers: list[tuple[Any, ...]] = []
        new_cached_scalars: dict[str, Any] | None = (
            {}
            if (shape_sig is not None and cached_scalars is None and not for_bind)
            else None
        )
        direct_buffers_ok = True
        buf_arrays_ordered: list[Any] = []
        buf_spans_ordered: list[tuple[int, int, int]] = []
        buf_ptrs_ordered: list[int] = []
        dummy_ptrs_ordered: list[int] = []
        i64_vals: list[int] = []
        f64_vals: list[float] = []

        for (
            kind,
            cname,
            expected_dt,
            is_const,
            src_name,
            ax_idx,
            ctype,
        ) in self._dispatch:
            if kind == 0:
                arr, _off = unwrapped[src_name]
                axes = self._stride_axes_by_array.get(src_name, {})
                if not (
                    type(arr) is np.ndarray
                    and arr.dtype == expected_dt
                    and (is_const or arr.flags.writeable)
                    and _strides_compatible(arr, axes)
                ):
                    direct_buffers_ok = False
                    arr = argument_array(
                        self.name, src_name, arr, expected_dt,
                        written=not is_const,
                        in_place=partial(_strides_compatible, stride_axes=axes),
                        held=for_bind,
                    )
                    keepalive.append(arr)
                bound_arrays[src_name] = arr
                if for_bind and arr.size > 0:
                    keepalive.append(arr)
                    bound_buffers.append(
                        (
                            arr,
                            int(arr.ctypes.data),
                            arr.shape,
                            arr.strides,
                            arr.dtype,
                            bool(arr.flags.writeable),
                            bool(arr.flags.writeable and arr.flags.c_contiguous),
                        )
                    )
                dptr = _dummy_ptr(expected_dt)
                dummy_ptrs_ordered.append(dptr)
                span = compute_byte_span_rel(arr.shape, arr.strides, arr.itemsize)
                ptr = dptr if span[0] == 0 else int(arr.ctypes.data)
                c_args.append(ptr)
                buf_arrays_ordered.append(arr)
                buf_spans_ordered.append(span)
                buf_ptrs_ordered.append(ptr)
            elif kind == 1:
                direct_buffers_ok = False
                if cname in kwargs:
                    off_arr = kwargs[cname]
                else:
                    _vals, off_arr = unwrapped[src_name]
                    if off_arr is None:
                        raise TypeError(
                            f"ragged parameter {src_name!r} of {self.name} expects "
                            f"loopty.Rows/Arr or explicit {cname!r}"
                        )
                if (
                    not isinstance(off_arr, np.ndarray)
                    or off_arr.dtype != expected_dt
                    or not off_arr.flags.c_contiguous
                ):
                    label = cname if cname in kwargs else f"{src_name}.offsets"
                    off_arr = argument_array(
                        self.name, label, off_arr, expected_dt,
                        written=False, held=for_bind,
                    )
                    keepalive.append(off_arr)
                if for_bind and off_arr.size > 0:
                    keepalive.append(off_arr)
                    bound_buffers.append(
                        (
                            off_arr,
                            int(off_arr.ctypes.data),
                            off_arr.shape,
                            off_arr.strides,
                            off_arr.dtype,
                            bool(off_arr.flags.writeable),
                            bool(
                                off_arr.flags.writeable and off_arr.flags.c_contiguous
                            ),
                        )
                    )
                ptr = (
                    _dummy_ptr(expected_dt)
                    if off_arr.size == 0
                    else int(off_arr.ctypes.data)
                )
                c_args.append(ptr)
            elif kind == 2:
                if cached_scalars is not None and cname in cached_scalars:
                    cval = cached_scalars[cname]
                    c_args.append(cval)
                    i64_vals.append(int(sizes_map[cname]))
                else:
                    sz = sizes_map[cname]
                    cval = ctype(sz)
                    if new_cached_scalars is not None:
                        new_cached_scalars[cname] = cval
                    c_args.append(cval)
                    i64_vals.append(int(sz))
            elif kind == 4:
                if cached_scalars is not None and cname in cached_scalars:
                    cval = cached_scalars[cname]
                    c_args.append(cval)
                    i64_vals.append(int(cval.value))
                else:
                    if cname in kwargs:
                        st_val = int(kwargs[cname])
                    else:
                        arr_s = bound_arrays[src_name]
                        if arr_s.size == 0 or arr_s.flags.c_contiguous:
                            st_val = int(math.prod(arr_s.shape[ax_idx + 1 :]))
                        else:
                            st_val = int(arr_s.strides[ax_idx]) // int(arr_s.itemsize)
                    cval = ctype(st_val)
                    if new_cached_scalars is not None:
                        new_cached_scalars[cname] = cval
                    c_args.append(cval)
                    i64_vals.append(int(st_val))
            elif kind == 5:
                if src_name not in kwargs:
                    raise TypeError(
                        f"{self.name}() missing required argument {src_name!r}"
                    )
                cpx_val = complex(kwargs[src_name])
                c_args.append(ctype(cpx_val.real))
                c_args.append(ctype(cpx_val.imag))
                f64_vals.extend((float(cpx_val.real), float(cpx_val.imag)))
            elif kind == 6:
                direct_buffers_ok = False
                if cname in kwargs:
                    tmp_arr = kwargs[cname]
                    if (
                        not isinstance(tmp_arr, np.ndarray)
                        or tmp_arr.dtype != expected_dt
                        or not tmp_arr.flags.c_contiguous
                    ):
                        raise ValueError(
                            f"temporary buffer {cname!r} of {self.name} must be a "
                            f"C-contiguous {expected_dt} ndarray"
                        )
                else:
                    axis_exprs, _tdt = self._heap_temps[cname]
                    missing_temp = sorted(
                        {
                            sym
                            for ax in axis_exprs
                            for sym in _extent_free_names(ax)
                            if sym not in sizes_map
                        }
                    )
                    if missing_temp:
                        raise TypeError(
                            self._unresolved_sizes_message(missing_temp)
                        )
                    tshape = tuple(
                        _eval_axis_extent(ax, sizes_map) for ax in axis_exprs
                    )
                    tmp_arr = self._scratch_pool.get(cname, tshape, expected_dt)
                bound_arrays[cname] = tmp_arr
                keepalive.append(tmp_arr)
                ptr = (
                    _dummy_ptr(expected_dt)
                    if tmp_arr.size == 0
                    else int(tmp_arr.ctypes.data)
                )
                c_args.append(ptr)
            else:
                if src_name not in kwargs:
                    raise TypeError(
                        f"{self.name}() missing required argument {src_name!r}"
                    )
                scalar_val = kwargs[src_name]
                if expected_dt.kind in ("i", "u"):
                    whole = stored_number(src_name, scalar_val, expected_dt)
                    c_args.append(ctype(whole))
                    i64_vals.append(int(whole))
                elif expected_dt.kind == "b":
                    bval = bool(scalar_val)
                    c_args.append(ctype(bval))
                    i64_vals.append(1 if bval else 0)
                else:
                    fval = float(scalar_val)
                    c_args.append(ctype(fval))
                    f64_vals.append(fval)

        # On a miss, also run compiled entry-check if available (fail-closed!),
        # then insert pure-value LayoutEntry into bounded LRU table.
        if new_cached_scalars is not None and shape_sig is not None:
            art = plan.entry_check_artifact
            extents_flat = tuple(
                int(d) for arr in buf_arrays_ordered for d in arr.shape
            )
            strides_flat = tuple(
                int(s) for arr in buf_arrays_ordered for s in arr.strides
            )
            ec_sizes = (
                tuple(int(sizes_map.get(nm, 0)) for nm in art.size_scalar_names)
                if art is not None
                else ()
            )
            if (
                plan._ec_ctypes_fn is not None
                and direct_buffers_ok
                and art is not None
                and len(extents_flat) == sum(art.buffer_ranks)
                and self._check_contract
            ):
                rc = run_compiled_entry_check_py(
                    plan._ec_ctypes_fn,
                    buf_ptrs_ordered,
                    extents_flat,
                    strides_flat,
                    ec_sizes,
                )
                if rc != 0:
                    handle_entry_check_failure(
                        self.name,
                        rc,
                        slow_check=lambda: None,
                        buf_names=self._array_param_order,
                        arrays=buf_arrays_ordered,
                        written_indices=plan.written_indices,
                    )
            new_entry = LayoutEntry(
                key=shape_sig,
                sizes=dict(sizes_map),
                cached_scalars=new_cached_scalars,
                buf_spans=tuple(buf_spans_ordered),
                direct_buffers_ok=direct_buffers_ok,
                extents_flat=extents_flat,
                strides_flat=strides_flat,
                ec_sizes=ec_sizes,
                i64_base=tuple(i64_vals),
                f64_base=tuple(f64_vals),
            )
            plan.layout_table.store(shape_sig, new_entry)
            plan._last_entry = new_entry
            self._last_shape_plan = new_entry
            if direct_buffers_ok:
                key_scalar_vals = tuple(
                    int(kwargs[nm]) if nm in kwargs else int(sizes_map[nm])
                    for nm in plan._key_scalar_order
                )
                plan.register_fast_layout(
                    new_entry,
                    buf_arrays_ordered,
                    key_scalar_vals,
                    dummy_ptrs_ordered,
                )

        if for_bind:
            self._last_bind_meta = (
                direct_buffers_ok,
                tuple(buf_arrays_ordered),
                tuple(dummy_ptrs_ordered),
                tuple(i64_vals),
                tuple(f64_vals),
                dict(sizes_map),
            )

        return c_args, keepalive, bound_buffers

    def bind(self, *args: Any, **kwargs: Any) -> BoundNativeCKernel:
        """Bind fixed host arrays once and return a zero-overhead callable.

        The callable reads and writes the arrays where they are, so it sees what is
        written into them later. An input that a call would convert, because its
        type or its strides are not the kernel's, is refused. Supports zero-copy
        same-layout swaps via ``bound(rhs=new_rhs)`` and ``bound.replace(...)``.
        """
        merged = self._normalize_call_kwargs(args, kwargs)
        off_ov, idx_ov = self._detect_dtype_overrides(merged)
        if off_ov or idx_ov:
            return self._variant_for(off_ov, idx_ov).bind(**merged)
        c_args, keepalive, bound_buffers = self._prepare_invocation(
            merged, for_bind=True
        )
        plan_bound: Any = None
        meta = getattr(self, "_last_bind_meta", None)
        if meta is not None and not self._heap_temps and not self._offset_to_ragged:
            direct_ok, buf_arrs, dummy_ptrs, i64_vals, f64_vals, sizes_map = meta
            if direct_ok and len(buf_arrs) == len(self._array_param_order):
                from loopty.backends.call_plan import BoundCallPlan

                plan = self._call_plan
                art = plan.entry_check_artifact
                extents_flat = tuple(int(d) for a in buf_arrs for d in a.shape)
                strides_flat = tuple(int(s) for a in buf_arrs for s in a.strides)
                ec_sizes = (
                    tuple(int(sizes_map.get(nm, 0)) for nm in art.size_scalar_names)
                    if art is not None
                    else ()
                )
                scalar_snapshot = {
                    k: v
                    for k, v in merged.items()
                    if k not in set(self._array_param_order)
                }

                def _slow_val(buf_map: Mapping[str, Any]) -> None:
                    self._prepare_invocation(
                        {**scalar_snapshot, **buf_map},
                        for_bind=True,
                        skip_layout_cache=True,
                    )

                once_tokens: list[tuple[str, Any]] = []
                if self._contract is not None and self._contract.once:
                    from loopty.backends.device_contract import (
                        _CHECK_CACHE_LOCK,
                        _owner_of,
                        _token_for_owner,
                    )

                    with _CHECK_CACHE_LOCK:
                        for nm in sorted(self._contract.once):
                            if self._contract.properties(nm) and nm in merged:
                                arr_u, _ = _unwrap_host_array(merged[nm])
                                tok = _token_for_owner(_owner_of(arr_u), create=True)
                                once_tokens.append((nm, tok))

                plan_bound = BoundCallPlan(
                    kernel=self,
                    call_plan=plan,
                    lib=self._lib,
                    c_fn=self._c_fn,
                    buf_names=self._array_param_order,
                    bound_arrays=buf_arrs,
                    written_names=self._written_names,
                    c_args=tuple(c_args),
                    keepalive=tuple(buf_arrs) + tuple(keepalive),
                    i64_args=i64_vals,
                    f64_args=f64_vals,
                    dummy_ptrs=dummy_ptrs,
                    extents_flat=extents_flat,
                    strides_flat=strides_flat,
                    ec_sizes=ec_sizes,
                    has_value_checks=plan._has_active_value_checks
                    and self._check_contract,
                    return_outputs=False,
                    slow_validator=_slow_val,
                    once_tokens=tuple(once_tokens),
                )
        return BoundNativeCKernel(
            self,
            tuple(c_args),
            bound_buffers,
            tuple(keepalive),
            plan_bound=plan_bound,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the compiled native-C kernel in place on host NumPy buffers."""
        fast = self._fast_try_call
        if (
            fast is not None
            and self._before_first is None
            and self._contract_sink.get() is None
        ):
            fast_rc = fast(*args, **kwargs) if kwargs else fast(*args)
            if fast_rc >= 0:
                plan = self._call_plan
                plan.layout_table.hits += 1
                entry = plan._slot_entries.get(fast_rc)
                if entry is not None:
                    plan._last_entry = entry
                    self._last_shape_plan = entry
                if plan._has_active_value_checks:
                    plan._record_value_check_runs()
                self.call_count += 1
                return
            if fast_rc <= -100:
                from loopty.backends.call_plan import handle_entry_check_failure

                merged_err = self._normalize_call_kwargs(args, kwargs)
                ec_code = -(fast_rc + 100)
                buf_list = [
                    _unwrap_host_array(merged_err[nm])[0]
                    for nm in self._array_param_order
                    if nm in merged_err
                ]
                handle_entry_check_failure(
                    self.name,
                    ec_code,
                    slow_check=lambda: self._prepare_invocation(
                        merged_err, for_bind=False, skip_layout_cache=True
                    ),
                    buf_names=self._array_param_order,
                    arrays=buf_list,
                    written_indices=self._call_plan.written_indices,
                )
            skip_cache = fast_rc == -2
        else:
            skip_cache = False

        merged = self._normalize_call_kwargs(args, kwargs)
        off_ov, idx_ov = self._detect_dtype_overrides(merged)
        if off_ov or idx_ov:
            variant = self._variant_for(off_ov, idx_ov)
            variant(**merged)
            self.call_count += 1
            return
        c_args, _keepalive, _buffers = self._prepare_invocation(
            merged, for_bind=False, skip_layout_cache=skip_cache
        )
        self._c_fn(*c_args)
        self.call_count += 1

    def __repr__(self) -> str:
        return f"<NativeCKernel {self.name!r} flags={list(self.compile_flags)!r}>"


# }}}


# {{{ Compilation & persistent disk caching


def _emit_schedule_c_source(
    sched: Schedule,
    *,
    strided: bool | Sequence[str] = False,
) -> str:
    """Emit C99 source for *sched*, optionally promoting selected args to strided."""
    if not strided:
        from loopty.backends.executor import emit_code

        return emit_code(sched)

    import loopy as lp

    from loopty.backends.executor import _off_the_stack, _resolve
    from loopty.verify.isl_reading import declining
    from loopty.verify.refusal import naming_the_fix

    sched.require_buildable()
    term, kernel, lowering, _target = _resolve(sched, "c", running=False)
    kernel, _heap = _off_the_stack(kernel, term)

    ragged_names = set(getattr(lowering, "ragged", {}) or {})
    if strided is True:
        target_names: set[str] | None = None
    elif isinstance(strided, str):
        target_names = {strided}
    else:
        target_names = set(strided)

    entry = kernel.default_entrypoint
    new_args = []
    for arg in entry.args:
        if (
            isinstance(arg, lp.ArrayArg)
            and arg.name not in ragged_names
            and (target_names is None or arg.name in target_names)
        ):
            ndim = _array_arg_ndim(arg)
            if ndim >= 1:
                arg = arg.copy(dim_tags=tuple("stride:auto" for _ in range(ndim)))
        new_args.append(arg)
    kernel = kernel.with_kernel(entry.copy(args=new_args))
    with declining(), naming_the_fix(lowering):
        return lp.generate_code_v2(kernel).device_code()


def _resolve_compile_flags(
    sched: Schedule,
    c_source: str,
    caps: CompilerCapabilities,
    *,
    native: bool | None,
    openmp: bool,
    contract: bool | None,
    opt_level: int,
    fast_math: bool | None,
    math_policy: Any,
    extra_flags: Sequence[str],
) -> tuple[str, ...]:
    """Compute validated C99 compiler flags honoring exactness and host capabilities."""
    from loopty.backends.fast_math import (
        MathPolicy,
        c_compiler_flags,
        math_policy_for,
        refuse_fast_math,
    )
    from loopty.backends.lower import allows_contraction
    from loopty.backends.toolchain import build_flags

    entry = getattr(getattr(sched, "kernel", None), "default_entrypoint", None)
    sched_opts = tuple(
        getattr(getattr(entry, "options", None), "build_options", ()) or ()
    )
    is_exact = ("-ffp-contract=off" in sched_opts) or (
        not allows_contraction(sched.term)
    )

    if math_policy is not None and not isinstance(math_policy, MathPolicy):
        raise TypeError(
            "math_policy must be a MathPolicy or None, "
            f"got {type(math_policy).__name__}"
        )

    want_native = ("-march=native" in sched_opts) if native is None else bool(native)
    flags: list[str] = [
        "-std=c99",
        f"-O{int(opt_level)}",
        *build_flags(caps.compiler),
        "-fno-trapping-math",
        "-shared",
        "-fPIC",
    ]
    if want_native and caps.supports_march_native:
        flags.append("-march=native")

    if openmp:
        has_parallel_omp = any(
            tok in c_source
            for tok in (
                "#pragma omp parallel",
                "#pragma omp for",
                "#pragma omp atomic",
            )
        )
        if has_parallel_omp and caps.supports_openmp:
            flags.append("-fopenmp")
        elif "#pragma omp simd" in c_source:
            if caps.supports_openmp_simd:
                flags.append("-fopenmp-simd")
            elif caps.supports_openmp:
                flags.append("-fopenmp")
        elif "#pragma omp" in c_source and caps.supports_openmp:
            flags.append("-fopenmp")

    if math_policy is not None:
        eff_policy = math_policy_for(
            sched, target="c", exactness=math_policy.exactness
        )
        for flag in c_compiler_flags(eff_policy):
            if flag not in flags:
                flags.append(flag)
    elif fast_math is True:
        eff_policy = math_policy_for(sched, target="c", exactness="approx")
        for flag in c_compiler_flags(eff_policy):
            if flag not in flags:
                flags.append(flag)
        if contract is False and caps.supports_fp_contract:
            flags.append("-ffp-contract=off")
    else:
        if contract is True and is_exact:
            raise ValueError("an exact output forbids floating-point contraction")
        allow_contract = (not is_exact) if contract is None else bool(contract)
        if is_exact and "-fno-fast-math" not in flags:
            flags.append("-fno-fast-math")
        if caps.supports_fp_contract:
            flags.append(
                "-ffp-contract=fast" if allow_contract else "-ffp-contract=off"
            )

    if caps.supports_cx_limited_range and not is_exact:
        if "-fcx-limited-range" not in flags:
            flags.append("-fcx-limited-range")

    for flag in extra_flags:
        s = str(flag)
        if s and s not in flags:
            flags.append(s)
    refuse_fast_math(sched, sched.term.name, flags)

    return tuple(flags)


def _constants_of(sched: Schedule) -> dict[str, Any]:
    """The values of the kernel's ``Const`` parameters in this schedule."""
    values = getattr(sched._source, "_effective_const_values", None)
    return {} if values is None else values()


def _build_contract(
    sched: Schedule,
    *,
    checking_once: Any,
    check_contract: bool,
) -> CallContract | None:
    if not check_contract:
        return None
    from loopty.backends.compiled import _normalize_checking_once
    from loopty.backends.device_contract import CallContract

    term_types = dict(sched.term.params)
    written = frozenset(getattr(sched.lowering, "results", ()) or ())
    base = CallContract(term_types, queue=None)
    once_key = _normalize_checking_once(checking_once)
    if once_key is True:
        ro_checked = tuple(
            name for name in term_types if name not in written and base.properties(name)
        )
        return base.checking_once(ro_checked) if ro_checked else base
    if once_key:
        return base.checking_once(once_key)
    return base


# {{{ from a schedule to a handle: its C, a library that holds it, and the call


@dataclass(frozen=True)
class _Unit:
    """The C of one schedule, and all that decides what a compiler makes of it."""

    schedule: Schedule
    compiler: CompilerCapabilities
    #: What ``emit_code`` gives, which the handle shows.
    c_source: str
    c_params: tuple[CParamSpec, ...]
    #: The kernel's name, and the function that is called: the kernel itself, or
    #: what puts its complex scalars together.
    name: str
    symbol: str
    compiled_source: str
    argtypes: tuple[Any, ...]
    flags: tuple[str, ...]
    #: Of the text, the flags, the compiler and the processor.
    key: str
    #: Companion compiled entry-check + uniform-ABI trampoline artifact (optional).
    entry_check_artifact: Any = None


#: A loaded library, its function, its file, and the flags it was built with.
_Loaded = tuple[Any, Any, Path, tuple[str, ...]]


def _unit_of(
    sched: Schedule,
    *,
    native: bool | None = True,
    openmp: bool = True,
    contract: bool | None = None,
    opt_level: int = 3,
    fast_math: bool | None = None,
    math_policy: Any = None,
    strided: bool | Sequence[str] = False,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
    backend: str = "loopy",
) -> _Unit:
    """Check and print a schedule, and choose its flags."""
    if backend not in ("loopy", "lir"):
        raise ValueError(
            f"compile_native_c(backend={backend!r}): expected 'loopy' or 'lir'"
        )
    if sched.target != "c":
        sched = sched.retarget("c")
    if backend == "loopy":
        ok, reason = sched.buildable
        if not ok:
            raise RuntimeError(f"Loopty C schedule is not buildable: {reason}")
    elif strided:
        raise NotImplementedError(
            "compile_native_c(backend='lir') does not support strided views yet; "
            "pass strided=False"
        )

    caps = probe_c_compiler(explicit_cc, env_vars=env_vars)
    if caps is None:
        raise NativeCUnavailableError(
            "No working C99 compiler found for native C execution; "
            "install gcc or clang, or set LOOPTY_CC/CC."
        )

    if backend == "lir":
        from loopty.backends.lir_lower import lower_schedule_to_lir
        from loopty.ir.lir import emit_c

        lir_kernel = lower_schedule_to_lir(sched, checked_by_calls=False)
        c_source = emit_c(lir_kernel, openmp=openmp)
    else:
        c_source = _emit_schedule_c_source(sched, strided=strided)
    name, c_params = parse_c_entrypoint(c_source)
    flags = _resolve_compile_flags(
        sched,
        c_source,
        caps,
        native=native,
        openmp=openmp,
        contract=contract,
        opt_level=opt_level,
        fast_math=fast_math,
        math_policy=math_policy,
        extra_flags=extra_flags,
    )
    symbol, shim, argtypes = _called(name, c_params)

    from loopty.backends.disk_cache import native_lib_key
    from loopty.backends.entry_check import build_entry_check_from_c_params
    from loopty.ir.size_conditions import assumed as _assumed_size_conds

    written_names = frozenset(getattr(sched.lowering, "results", ()) or ())
    ec_artifact = build_entry_check_from_c_params(
        name,
        c_params,
        term_params=dict(sched.term.params),
        written_names=written_names,
        size_conditions=_assumed_size_conds(sched.term, sched.assumptions),
        call_symbol=symbol,
        emit_trampoline=True,
    )
    compiled_source = c_source + shim + "\n" + ec_artifact.c_source

    return _Unit(
        schedule=sched,
        compiler=caps,
        c_source=c_source,
        c_params=c_params,
        name=name,
        symbol=symbol,
        compiled_source=compiled_source,
        argtypes=argtypes,
        flags=flags,
        key=native_lib_key(
            cc=caps.compiler,
            c_source=compiled_source,
            cflags=flags,
            libraries=("m",),
            fn_name=symbol,
            kind="native_c_so",
            extra={
                "cpu": (
                    host_cpu_fingerprint() if "-march=native" in flags else "generic"
                ),
                "backend": backend,
            },
        ),
        entry_check_artifact=ec_artifact,
    )


def _called(
    name: str, c_params: Sequence[CParamSpec]
) -> tuple[str, str, tuple[Any, ...]]:
    """The function a call uses, the C to add for it, and its argument types."""
    shim = _build_complex_scalar_shim(name, c_params)
    if shim is not None:
        symbol, code, argtypes = shim
        return symbol, code, tuple(argtypes)
    return name, "", tuple(
        ctypes.c_void_p if p.is_pointer else _DTYPE_NAME_TO_CTYPES[p.dtype.name]
        for p in c_params
    )


def _place(unit: _Unit) -> tuple[Any, ...]:
    from loopty.backends.disk_cache import cache_root

    root = cache_root()
    return (str(root) if root is not None else None, unit.key, unit.symbol)


def _in_this_process(unit: _Unit) -> _Loaded | None:
    with _CACHE_LOCK:
        return _LOADED_LIB_CACHE.get(_place(unit))


def _hold(
    unit: _Unit, lib: Any, symbol: str, path: Path, flags: tuple[str, ...]
) -> _Loaded:
    """Take the function of ``unit`` out of ``lib``, for this process."""
    c_fn = getattr(lib, symbol)
    c_fn.restype = None
    c_fn.argtypes = list(unit.argtypes)
    loaded = (lib, c_fn, path, flags)
    with _CACHE_LOCK:
        _LOADED_LIB_CACHE[_place(unit)] = loaded
    return loaded


def _from_disk(unit: _Unit) -> _Loaded | None:
    """The library an earlier process built for ``unit`` alone."""
    from loopty.backends.disk_cache import cache_root, get_native_lib

    if cache_root() is None:
        return None
    path = get_native_lib(unit.key, suffix=_SHARED_LIB_SUFFIX)
    if path is None:
        return None
    flags = unit.flags
    try:
        lib = ctypes.CDLL(str(path))
        meta_path = path.with_suffix(".meta.json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("effective_flags"), list):
                flags = tuple(str(f) for f in meta["effective_flags"])
    except OSError:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        return None
    return _hold(unit, lib, unit.symbol, path, flags)


def _run_compiler(
    unit: _Unit, command: Callable[[tuple[str, ...]], list[str]], cwd: Path
) -> tuple[subprocess.CompletedProcess[str], tuple[str, ...]]:
    """Compile with the unit's flags; the result, and the flags it was made with."""

    def run(flags: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command(flags), cwd=cwd, capture_output=True, text=True, check=False,
            timeout=120,
        )

    flags = unit.flags
    done = run(flags)
    if (
        done.returncode != 0
        and "-fopenmp-simd" in flags
        and unit.compiler.supports_openmp
    ):
        other = tuple("-fopenmp" if f == "-fopenmp-simd" else f for f in flags)
        again = run(other)
        if again.returncode == 0:
            return again, other
        done = again
    return done, flags


def _file_name(unit: _Unit) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", unit.name)[:48] or "kernel"


def _stored(
    key: str, built: Path, name: str, meta: dict[str, Any]
) -> tuple[ctypes.CDLL, Path]:
    """Load a built library from where later processes find it, or this one alone."""
    from loopty.backends.disk_cache import cache_root, put_native_lib

    if cache_root() is not None:
        kept = put_native_lib(key, built, suffix=_SHARED_LIB_SUFFIX, meta=meta)
        if kept is not None:
            # A small cache may have dropped it again, and another process may.
            with contextlib.suppress(OSError):
                return ctypes.CDLL(str(kept)), kept
    path = _ephemeral_build_dir() / f"{name}_{key[:16]}{_SHARED_LIB_SUFFIX}"
    shutil.copy2(built, path)
    return ctypes.CDLL(str(path)), path


def _build_alone(unit: _Unit) -> _Loaded:
    """Compile ``unit`` into a library of its own."""
    name = _file_name(unit)
    with tempfile.TemporaryDirectory(prefix="loopty_native_c_") as build_dir:
        source = Path(build_dir) / f"{name}.c"
        built = Path(build_dir) / f"{name}{_SHARED_LIB_SUFFIX}"
        source.write_text(unit.compiled_source, encoding="utf-8")
        done, flags = _run_compiler(
            unit,
            lambda flags: [
                unit.compiler.compiler, *flags, str(source), "-o", str(built), "-lm",
            ],
            Path(build_dir),
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"Native-C compilation failed for {unit.name!r} "
                f"with {' '.join(done.args)}:\n{done.stderr}"
            )
        lib, path = _stored(
            unit.key,
            built,
            name,
            {
                "fn_name": unit.symbol,
                "cc": unit.compiler.compiler,
                "effective_flags": list(flags),
            },
        )
    return _hold(unit, lib, unit.symbol, path, flags)


def _handle(
    unit: _Unit,
    loaded: _Loaded,
    *,
    checking_once: Any,
    check_contract: bool,
    contract_override: CallContract | None = None,
    wide_indices: frozenset[str] = frozenset(),
) -> NativeCKernel:
    """What a call needs beside the compiled function: sizes, checks and facts."""
    sched = unit.schedule
    lib, c_fn, so_path, eff_flags = loaded
    (
        size_sources,
        size_checks,
        affine_extents,
        size_expr_refs,
        offset_to_ragged,
        term_param_names,
        heap_temps,
        written_names,
    ) = _build_schedule_binding_metadata(sched, unit.c_params)

    call_contract = (
        contract_override
        if contract_override is not None
        else _build_contract(
            sched,
            checking_once=checking_once,
            check_contract=check_contract,
        )
    )

    from loopty.ir.size_conditions import assumed
    from loopty.verify.decided import basis_of

    made = NativeCKernel(
        name=unit.name,
        c_source=unit.c_source,
        so_path=so_path,
        compile_flags=eff_flags,
        c_params=unit.c_params,
        size_sources=size_sources,
        size_checks=size_checks,
        offset_to_ragged_param=offset_to_ragged,
        term_param_names=term_param_names,
        term_params=dict(sched.term.params),
        ragged_map=dict(getattr(sched.lowering, "ragged", {}) or {}),
        written_names=written_names,
        heap_temps=heap_temps,
        lib=lib,
        c_fn=c_fn,
        contract=call_contract,
        check_contract=check_contract,
        size_conditions=assumed(sched.term, sched.assumptions),
        affine_extents=affine_extents,
        size_expr_refs=size_expr_refs,
        const_values=_constants_of(sched),
        unused_names=(*sched.term.sizes, *(name for name, _ in sched.term.temporaries)),
        wide_indices=wide_indices,
        entry_check_artifact=unit.entry_check_artifact,
    )
    made.basis = basis_of(sched)
    made._unit = unit
    if cross_check_asked():
        from loopty.backends.cross_check import InUse, at_first_call

        flags = tuple(flag for flag in eff_flags if flag != "-shared")
        made._before_first = at_first_call(
            sched, InUse("c", unit.compiler.compiler, flags)
        )
    return made


# }}}


def compile_native_c(
    sched: Schedule,
    *,
    native: bool | None = True,
    openmp: bool = True,
    contract: bool | None = None,
    opt_level: int = 3,
    fast_math: bool | None = None,
    math_policy: Any = None,
    checking_once: Any = True,
    check_contract: bool = True,
    strided: bool | Sequence[str] = False,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
    backend: str = "loopy",
) -> NativeCKernel:
    """Compile a checked Loopty ``target='c'`` :class:`~loopty.Schedule` to native C.

    Reuses :mod:`loopty.backends.disk_cache` (Tier 1 ``native_libs/``) for instant
    cross-process cold starts and invokes compiled kernels zero-copy via
    :mod:`ctypes`.

    Parameters
    ----------
    sched:
        A buildable :class:`~loopty.Schedule` targeting ``'c'`` (retargeted
        automatically if currently on another target).
    native:
        Pass ``-march=native`` when supported by the host compiler (default
        ``True``). Pass ``False`` for a portable binary, or ``None`` to inherit
        from :meth:`~loopty.Schedule.with_host_isa`.
    openmp:
        Pass ``-fopenmp`` / ``-fopenmp-simd`` when emitted C contains OpenMP
        pragmas and the compiler supports them (default ``True``).
    contract:
        Floating-point FMA contraction override (``True`` / ``False`` / ``None``).
        Refused if ``True`` on an ``exact`` kernel.
    opt_level:
        C compiler optimization level (default ``3`` for ``-O3``).
    fast_math:
        Optional fast-math override (refused on ``exact`` kernels).
    math_policy:
        Optional :class:`~loopty.backends.fast_math.MathPolicy`.
    checking_once:
        Controls weakref-backed once-per-buffer contract validation: ``True``
        (default) automatically checks read-only checked inputs once per live
        buffer; ``False`` re-checks on every call; a parameter name or sequence
        of names checks those specific parameters once.
    check_contract:
        When ``True`` (default), enforce Loopty runtime contracts (index bounds,
        CSR offset monotonicity) on checked parameters.
    strided:
        ``False`` (default) compiles with the schedule's native layouts. Pass
        ``True`` or a sequence of array parameter names to emit runtime
        ``<arr>_stride<ax>`` parameters for zero-copy strided NumPy views.
    extra_flags:
        Additional C compiler flags appended to the compile command.
    explicit_cc:
        Optional explicit C compiler executable path.
    env_vars:
        Environment variable names checked for compiler discovery.
    """
    unit = _unit_of(
        sched,
        native=native,
        openmp=openmp,
        contract=contract,
        opt_level=opt_level,
        fast_math=fast_math,
        math_policy=math_policy,
        strided=strided,
        extra_flags=extra_flags,
        explicit_cc=explicit_cc,
        env_vars=env_vars,
        backend=backend,
    )
    loaded = _in_this_process(unit) or _from_disk(unit) or _build_alone(unit)
    return _handle(
        unit, loaded, checking_once=checking_once, check_contract=check_contract
    )


def cached_native_c_kernel(
    cache_key: tuple[Any, ...],
    schedule_builder: Callable[[], Schedule],
    *,
    native: bool | None = True,
    openmp: bool = True,
    contract: bool | None = None,
    opt_level: int = 3,
    fast_math: bool | None = None,
    math_policy: Any = None,
    checking_once: Any = True,
    check_contract: bool = True,
    strided: bool | Sequence[str] = False,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
) -> NativeCKernel:
    """Look up or compile a :class:`NativeCKernel` keyed by *cache_key*."""
    with _CACHE_LOCK:
        existing = _SCHEDULE_KERNEL_CACHE.get(cache_key)
    if existing is not None:
        _check_basis_again(existing)
        return existing
    sched = schedule_builder()
    compiled = compile_native_c(
        sched,
        native=native,
        openmp=openmp,
        contract=contract,
        opt_level=opt_level,
        fast_math=fast_math,
        math_policy=math_policy,
        checking_once=checking_once,
        check_contract=check_contract,
        strided=strided,
        extra_flags=extra_flags,
        explicit_cc=explicit_cc,
        env_vars=env_vars,
    )
    with _CACHE_LOCK:
        _SCHEDULE_KERNEL_CACHE[cache_key] = compiled
    return compiled


# {{{ one kernel, checked once for every process


def compile_kernel(
    kernel: Any,
    schedule: Any,
    options: Mapping[str, Any],
    *,
    kept_only: bool = False,
) -> NativeCKernel:
    """:meth:`loopty.Kernel.compile_c`: the kept kernel, or a new check and build."""
    from loopty.backends.disk_cache import cache_root
    from loopty.backends.kernel_key import NoKey, kernel_key

    if schedule is not None and not callable(schedule):
        raise TypeError(
            f"compile_c takes a function that is given the schedule and returns the "
            f"one to build, as in compile_c(lambda s: s.tile(...)), and was given "
            f"{schedule!r}. A schedule that is already made has its own "
            "compile_c(): my_schedule.compile_c()"
        )
    cc = find_c_compiler(
        options.get("explicit_cc"),
        env_vars=options.get("env_vars", ("LOOPTY_CC", "CC")),
    )

    def key() -> str:
        if cache_root() is None:
            raise NoKey("the disk cache is off")
        if cc is None:
            raise NoKey("there is no C compiler")
        return kernel_key(kernel, schedule, options, cc)

    why = "nothing was kept for it yet"
    entry: str | None = None
    try:
        entry = key()
    except NoKey as exc:
        why = f"its check cannot be kept: {exc}"
    # The cross-check needs the schedule, which a kept kernel has not.
    if entry is not None and (kept_only or not cross_check_asked()):
        kept = _load_kept(entry)
        if kept is not None:
            kept.basis = _check_basis_again(kept)
            return kept
    if kept_only:
        raise NotKept(why)

    from loopty.schedule import Schedule

    made = Schedule(kernel, target="c")
    if schedule is not None:
        made = schedule(made)
        if not isinstance(made, Schedule):
            raise TypeError(
                "the function given to compile_c returns the schedule to build, and "
                f"returned {made!r}. End it with the schedule, as in "
                "lambda s: s.tile(...)"
            )
    compiled = compile_native_c(made, **options)
    if entry is not None:
        # Read again: a check that changed what it was made from is not kept.
        try:
            if key() != entry:
                why = (
                    "its check cannot be kept: something the kernel uses changed "
                    "while it was checked"
                )
            elif not _keep(entry, compiled):
                why = "its check could not be written to the disk cache"
        except NoKey as exc:
            why = f"its check cannot be kept: {exc}"
    compiled.startup = f"checked and compiled by this process: {why}"
    return compiled


#: What a later process finds for itself: the library, its function, and the
#: contract, which is kept by its types.
_FOUND_AGAIN = frozenset({"so_path", "lib", "c_fn", "contract", "scratch_pool"})


def _part(kernel: NativeCKernel, name: str) -> Any:
    """What ``kernel`` was made with as its argument ``name``.

    An argument that is not found raises, so that a kernel is not kept without it.
    """
    if name == "offset_to_ragged_param":
        return kernel._offset_to_ragged
    if name == "size_checks":
        return dict(kernel._size_checks)
    held = f"_{name}"
    return getattr(kernel, held if hasattr(kernel, held) else name)


def _check_basis_again(kernel: NativeCKernel) -> Basis | None:
    """What a kernel checked earlier rests on, said or refused as a build would."""
    if kernel.basis is None:
        return None
    from loopty.verify.decided import check_kept_basis

    return check_kept_basis(kernel.basis)


def _keep(entry: str, kernel: NativeCKernel) -> bool:
    """Keep what a later process needs to call ``kernel``; whether it was kept."""
    from loopty.backends import build_cache
    from loopty.backends.disk_cache import get_native_lib, put_checked_kernel
    from loopty.verify.decided import kept_basis

    library = kernel.so_path
    contract = kernel._contract
    try:
        if get_native_lib(library.stem, suffix=_SHARED_LIB_SUFFIX) != library:
            return False  # built in a directory that goes with the process
        values = {
            name: _part(kernel, name)
            for name in inspect.signature(NativeCKernel).parameters
            if name not in _FOUND_AGAIN
        }
        values |= {
            "contract": None
            if contract is None
            else (contract.types, tuple(sorted(contract.once))),
            "library": (library.stem, _digest_of(library)),
            "symbol": kernel._c_fn.__name__,
            "basis": None if kernel.basis is None else kept_basis(kernel.basis),
        }
        data = _pickled(values)
        # A type that does not come back as it was is not kept.
        before = build_cache.digest(values)
        if before is None or build_cache.digest(pickle.loads(data)) != before:
            return False
    except Exception:  # noqa: BLE001 - what cannot be kept is checked next time
        return False
    return put_checked_kernel(entry, data)


def _pickled(values: Any) -> bytes:
    """``values`` pickled, with expressions by their fields.

    pymbolic's own reduction of an expression warns that it is deprecated.
    """
    import io

    from loopty.ir.expr import EXPR_NODE_TYPES

    class Pickler(pickle.Pickler):
        def reducer_override(self, obj: Any) -> Any:
            if isinstance(obj, EXPR_NODE_TYPES) and is_dataclass(obj):
                return type(obj), tuple(getattr(obj, f.name) for f in fields(obj))
            return NotImplemented

    out = io.BytesIO()
    Pickler(out, protocol=pickle.HIGHEST_PROTOCOL).dump(values)
    return out.getvalue()


def _load_kept(entry: str) -> NativeCKernel | None:
    """The kernel kept under ``entry``, or ``None`` when any part of it is not whole."""
    from loopty.backends.disk_cache import get_checked_kernel, get_native_lib

    data = get_checked_kernel(entry)
    if data is None:
        return None
    try:
        values = pickle.loads(data)
        stem, digest = values.pop("library")
        types_and_once = values.pop("contract")
        basis = values.pop("basis")
        library = get_native_lib(stem, suffix=_SHARED_LIB_SUFFIX)
        if library is None:
            return None
        if _digest_of(library) != digest:
            library.unlink(missing_ok=True)  # damaged, and no use to a build either
            return None
        # A library made for several kernels has names of its own for them.
        symbol = values.pop("symbol")
        _name, _shim, argtypes = _called(values["name"], values["c_params"])
        lib = ctypes.CDLL(str(library))
        c_fn = getattr(lib, symbol)
        c_fn.restype = None
        c_fn.argtypes = argtypes
        contract = None
        if types_and_once is not None:
            from loopty.backends.device_contract import CallContract

            contract = CallContract(types_and_once[0], once=types_and_once[1])
        kernel = NativeCKernel(
            **values, so_path=library, lib=lib, c_fn=c_fn, contract=contract
        )
    except Exception:  # noqa: BLE001 - an entry not read back is checked again
        return None
    kernel.startup = "loaded: an earlier process checked and compiled it"
    kernel.basis = basis
    return kernel


def _digest_of(path: Path) -> str:
    return hashlib.blake2b(path.read_bytes(), digest_size=24).hexdigest()


# }}}
