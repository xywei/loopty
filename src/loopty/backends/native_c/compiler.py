# SPDX-License-Identifier: MIT
"""C99 compiler discovery, capability probing, C signature parsing, and ABI shims."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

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
_DUMMY_BUF_LOCK = threading.Lock()
_DUMMY_BUFS: dict[str, Any] = {}
_EPHEMERAL_DIR: Path | None = None


def _pkg() -> Any:
    """Return the ``loopty.backends.native_c`` package module for monkeypatch lookup."""
    return sys.modules[__package__ or "loopty.backends.native_c"]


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
    c_name: str = ""

    @property
    def c_ident(self) -> str:
        """C99 identifier emitted in generated code (differs when sanitized)."""
        return self.c_name or self.name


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
    if explicit is not None:
        cc_spec = str(explicit).strip()
        if not cc_spec:
            return None
        return shutil.which(cc_spec)
    candidates: list[str] = []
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
    pkg = _pkg()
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
            proc = pkg.subprocess.run(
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
    pkg = _pkg()
    cc = pkg.find_c_compiler(explicit, env_vars=env_vars)
    if cc is None:
        return None
    with pkg._CACHE_LOCK:
        if cc in pkg._COMPILER_PROBE_CACHE:
            return pkg._COMPILER_PROBE_CACHE[cc]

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
        with pkg._CACHE_LOCK:
            pkg._COMPILER_PROBE_CACHE[cc] = None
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
    with pkg._CACHE_LOCK:
        pkg._COMPILER_PROBE_CACHE[cc] = caps
    return caps


def native_c_available(
    explicit_cc: str | None = None,
    *,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
) -> bool:
    """Return ``True`` when a working C99 compiler is available on the host."""
    return _pkg().probe_c_compiler(explicit_cc, env_vars=env_vars) is not None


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
    pkg = _pkg()
    with pkg._CACHE_LOCK:
        pkg._LOADED_LIB_CACHE.clear()
        diag_meta = getattr(pkg, "_LOADED_DIAG_META", None)
        if diag_meta is not None:
            diag_meta.clear()
        pkg._SCHEDULE_KERNEL_CACHE.clear()
        pkg._COMPILER_PROBE_CACHE.clear()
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
            for tok in right.split()
            if tok
            and tok not in ("const", "restrict", "__restrict__", "__restrict")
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


_C_ALIAS_COMMENT_RE = re.compile(r"(?m)^//\s*\(([^)\n]+)\)\s*$")
_C_ALIAS_PAIR_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+is\s+([^\s;]+)\s*$"
)


def _parse_c_name_aliases(c_source: str) -> dict[str, str]:
    """Extract ``{c_name: logical_name}`` aliases emitted by SafeNames / LIR."""
    aliases: dict[str, str] = {}
    for match in _C_ALIAS_COMMENT_RE.finditer(c_source):
        for part in match.group(1).split(";"):
            pm = _C_ALIAS_PAIR_RE.match(part)
            if pm is not None:
                aliases[pm.group(1)] = pm.group(2)
    return aliases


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
    aliases = _parse_c_name_aliases(c_source[: match.start()])
    parsed: list[CParamSpec] = []
    for part in param_blob.split(","):
        spec = _parse_c_param(part)
        logical = aliases.get(spec.name)
        if logical is not None and logical != spec.name:
            spec = CParamSpec(
                name=logical,
                dtype=spec.dtype,
                is_pointer=spec.is_pointer,
                is_const=spec.is_const,
                c_name=spec.name,
            )
        parsed.append(spec)
    return func_name, tuple(parsed)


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
    c_ident = spec.c_ident
    if spec.is_pointer:
        qual = " const" if spec.is_const else ""
        return f"{base}{qual} *__restrict__ {c_ident}"
    return f"{base} const {c_ident}"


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
        c_ident = p.c_ident
        if (not p.is_pointer) and p.dtype.kind == "c":
            is_f32 = p.dtype.name == "complex64"
            real_c = "float" if is_f32 else "double"
            cpx_c = "float _Complex" if is_f32 else "double _Complex"
            ctype = ctypes.c_float if is_f32 else ctypes.c_double
            re_name = f"__loopty_re_{c_ident}"
            im_name = f"__loopty_im_{c_ident}"
            u_name = f"__loopty_u_{c_ident}"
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
            call_args.append(c_ident)
        else:
            shim_params.append(_dtype_to_c_decl(p))
            argtypes.append(_DTYPE_NAME_TO_CTYPES[p.dtype.name])
            call_args.append(c_ident)

    shim_code = (
        f"\nvoid {abi_name}({', '.join(shim_params)})\n{{\n"
        + "\n".join(decls)
        + f"\n  {func_name}({', '.join(call_args)});\n}}\n"
    )
    return abi_name, shim_code, argtypes


# }}}
