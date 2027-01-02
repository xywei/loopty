# SPDX-License-Identifier: MIT
"""Persistent content-addressed disk cache for zero-``loopy`` LIR C99 builds.

Compiles verified Loopty :class:`~loopty.ir.lir.LIRKernel` / :class:`~loopty.Schedule`
objects through the zero-``loopy`` ``Schedule -> LIR -> optimize_lir() -> emit_c()``
pipeline into a content-addressed persistent shared-library cache:

- Default directory: ``~/.cache/loopty/aot_c_cache`` (or
  ``$LOOPTY_CACHE_DIR/aot_c_cache``; disabled when ``LOOPTY_NO_DISK_CACHE=1``
  or ``LOOPTY_CACHE_DIR=off``).
- Security invariants: ``0o700`` directory and shared-library permissions,
  ``0o600`` metadata permissions, strict symlink refusal (``os.lstat``),
  current-user ownership and non-group/world-writable checks, and same-directory
  atomic ``tempfile.mkstemp`` + ``os.replace``.
- Cache key: SHA-256 of ``(format_version, canonical_c_source, compiler_id,
  cflags, openmp, isa_tag, entry_name)``.
- Warm reload latency: ``< 2 ms`` via L1 in-process ``CDLL`` table and L2
  on-disk shared-library reload.
- **Zero ``loopy`` imports** anywhere in this module (eager or lazy) and zero
  eager ``islpy``, ``numpy``, or ``loopty.schedule`` imports at module load.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import inspect
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from loopty.backends._atomic_io import file_lock
from loopty.backends._checked_call_gate import CheckedCallGate
from loopty.backends._lir_call_plan import _build_term_contract, _CachedCKernelMixin

__all__ = [
    "C_CACHE_FORMAT_VERSION",
    "CachedCSharedLib",
    "CachedLIRCKernel",
    "LIRCFallbackNeeded",
    "UnsafeCCache",
    "c_cache_dir",
    "c_cache_key",
    "c_cache_stats",
    "clear_c_cache",
    "clear_c_cache_memory",
    "compile_c_source_cached",
    "compile_lir_c_cached",
]

#: Bumped whenever cache key structure or artifact layout changes.
C_CACHE_FORMAT_VERSION = 1

_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_ENV_CACHE_DIR = "LOOPTY_CACHE_DIR"
_ENV_NO_DISK_CACHE = "LOOPTY_NO_DISK_CACHE"

_LOCK = threading.RLock()
_MEM_LIB_CACHE: dict[
    tuple[str | None, str, str],
    tuple[ctypes.CDLL, Any, Path, tuple[str, ...], Path | None, str],
] = {}
_COMPILER_META_CACHE: dict[str, tuple[str, str, bool, bool, bool]] = {}
_COMPILER_PATH_CACHE: dict[tuple[str | None, str, str, str], str] = {}
_ISA_TAG_CACHE: str | None = None
_EPHEMERAL_DIR: Path | None = None
_DUMMY_BUFS: dict[str, Any] = {}
_WARNED_PATHS: set[str] = set()

_SESSION_STATS: dict[str, int] = {
    "hits": 0,
    "misses": 0,
    "mem_hits": 0,
    "disk_hits": 0,
    "writes": 0,
}

_LIR_DTYPE_TO_NUMPY: dict[str, str] = {
    "f64": "float64",
    "f32": "float32",
    "i64": "int64",
    "i32": "int32",
    "i16": "int16",
    "i8": "int8",
    "u64": "uint64",
    "u32": "uint32",
    "u16": "uint16",
    "u8": "uint8",
    "bool": "bool",
    "c128": "complex128",
    "c64": "complex64",
    "complex128": "complex128",
    "complex64": "complex64",
}

_NUMPY_TO_CTYPES: dict[str, Any] = {
    "float64": ctypes.c_double,
    "float32": ctypes.c_float,
    "int64": ctypes.c_int64,
    "int32": ctypes.c_int32,
    "int16": ctypes.c_int16,
    "int8": ctypes.c_int8,
    "uint64": ctypes.c_uint64,
    "uint32": ctypes.c_uint32,
    "uint16": ctypes.c_uint16,
    "uint8": ctypes.c_uint8,
    "bool": ctypes.c_bool,
}

_AFFINE_EXPR_RE = re.compile(
    r"^\s*\(?\s*([A-Za-z_][A-Za-z0-9_]*)\s*([+-])\s*(\d+)\s*\)?\s*$"
)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class UnsafeCCache(UserWarning):
    """Issued when the persistent C cache path is a symlink or group/world-writable."""


class LIRCFallbackNeeded(RuntimeError):
    """Raised internally when a schedule requires the lazy ``LoopyBackend``."""


@dataclass(frozen=True)
class CachedCSharedLib:
    """Compiled and loaded native C99 shared library from :mod:`c_cache`."""

    entry_name: str
    lib: ctypes.CDLL
    fn: Any
    so_path: Path
    cache_key: str
    cache_hit: bool
    cache_tier: Literal["memory", "disk", "miss"]
    compile_flags: tuple[str, ...]
    compiler_id: str
    isa_tag: str
    load_time_ms: float
    source_path: Path | None = None
    compiler_stderr: str = ""
    diagnostics_config: Any = None


# ---------------------------------------------------------------------------
# Cache Directory, Symlink-Safe Permission Checks & Key Computation
# ---------------------------------------------------------------------------


def _cache_disabled() -> bool:
    flag = os.environ.get(_ENV_NO_DISK_CACHE, "").strip().lower()
    if flag in _TRUE_TOKENS:
        return True
    named = os.environ.get(_ENV_CACHE_DIR, "").strip().lower()
    return named in ("0", "off")


def c_cache_dir() -> Path | None:
    """Return the persistent AOT C cache directory, or ``None`` if disabled.

    Resolves in order:
    1. ``$LOOPTY_CACHE_DIR/aot_c_cache`` when ``LOOPTY_CACHE_DIR`` is set
       (unless it already ends in ``aot_c_cache``).
    2. ``$XDG_CACHE_HOME/loopty/aot_c_cache`` when ``XDG_CACHE_HOME`` is set.
    3. ``~/.cache/loopty/aot_c_cache``.
    """
    if _cache_disabled():
        return None
    named = os.environ.get(_ENV_CACHE_DIR, "").strip()
    if named:
        p = Path(named).expanduser()
        return p if p.name == "aot_c_cache" else (p / "aot_c_cache")
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "loopty" / "aot_c_cache"
    return Path.home() / ".cache" / "loopty" / "aot_c_cache"


def _warn_unsafe_path(path: Path, reason: str) -> None:
    key = f"{path}:{reason}"
    with _LOCK:
        if key in _WARNED_PATHS:
            return
        _WARNED_PATHS.add(key)
    warnings.warn(
        f"loopty skips persistent C cache at {path}: {reason}. "
        f"Use a private 0o700 directory via {_ENV_CACHE_DIR} or set "
        f"{_ENV_NO_DISK_CACHE}=1.",
        UnsafeCCache,
        stacklevel=3,
    )


def _check_safe_path(
    path: Path, *, expect_dir: bool, create_dir: bool = False
) -> Path | None:
    """Verify ``path`` is not a symlink, is owned by this user, and is private."""
    if create_dir and expect_dir:
        # Refuse symlink at path or its immediate parent (e.g. LOOPTY_CACHE_DIR).
        try:
            for check_p in (path, path.parent):
                if check_p.is_symlink():
                    _warn_unsafe_path(check_p, "path is a symlink")
                    return None
            if not path.exists():
                missing: list[Path] = []
                cur = path
                while not cur.exists() and cur != cur.parent:
                    if cur.is_symlink():
                        _warn_unsafe_path(cur, "ancestor is a symlink")
                        return None
                    missing.append(cur)
                    cur = cur.parent
                if cur.is_symlink():
                    _warn_unsafe_path(cur, "ancestor is a symlink")
                    return None
                for m in reversed(missing):
                    m.mkdir(mode=0o700, exist_ok=True)
                    with contextlib.suppress(OSError):
                        os.chmod(m, 0o700)
        except OSError:
            return None

    try:
        st = os.lstat(path)
    except OSError:
        return None

    if stat.S_ISLNK(st.st_mode):
        _warn_unsafe_path(path, "path is a symlink")
        return None
    if expect_dir and not stat.S_ISDIR(st.st_mode):
        _warn_unsafe_path(path, "expected a directory")
        return None
    if not expect_dir and not stat.S_ISREG(st.st_mode):
        _warn_unsafe_path(path, "expected a regular file")
        return None

    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        if st.st_uid != getuid():
            _warn_unsafe_path(path, "owned by another user")
            return None
        if st.st_mode & 0o022:
            _warn_unsafe_path(path, "writable by group or other users")
            return None
    return path


def _ephemeral_dir() -> Path:
    global _EPHEMERAL_DIR
    with _LOCK:
        if _EPHEMERAL_DIR is None or not _EPHEMERAL_DIR.is_dir():
            tmp = Path(tempfile.mkdtemp(prefix="loopty_c_cache_ephemeral_"))
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o700)
            _EPHEMERAL_DIR = tmp
            atexit.register(lambda p=tmp: shutil.rmtree(p, ignore_errors=True))
        return _EPHEMERAL_DIR


def _canonical_c_source(c_source: str) -> str:
    """Normalize line endings and trailing whitespace for deterministic hashing."""
    lines = c_source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip() + "\n"


def _find_compiler(explicit_cc: str | None = None) -> str:
    if explicit_cc is not None:
        cc_spec = str(explicit_cc).strip()
        if not cc_spec:
            raise ValueError(
                "explicit_cc must be a non-empty C compiler path or executable name."
            )
        found = shutil.which(cc_spec)
        if found is None:
            raise FileNotFoundError(
                f"Requested C compiler explicit_cc={explicit_cc!r} was not found "
                "or is not executable."
            )
        return found

    env_loopty_cc = os.environ.get("LOOPTY_CC", "").strip()
    env_cc = os.environ.get("CC", "").strip()
    env_path = os.environ.get("PATH", "")
    cache_key = (None, env_loopty_cc, env_cc, env_path)
    with _LOCK:
        cached = _COMPILER_PATH_CACHE.get(cache_key)
        if cached is not None:
            return cached

    candidates: list[str] = []
    if env_loopty_cc:
        candidates.append(env_loopty_cc)
    if env_cc:
        candidates.append(env_cc)
    candidates.extend(("cc", "gcc", "clang"))
    for cand in candidates:
        found = shutil.which(cand)
        if found is not None:
            with _LOCK:
                _COMPILER_PATH_CACHE[cache_key] = found
            return found
    raise RuntimeError(
        "No C99 compiler found on PATH (tried LOOPTY_CC, CC, cc, gcc, clang)."
    )


def _probe_compiler(cc: str) -> tuple[str, str, bool, bool, bool]:
    """Return ``(resolved_cc, compiler_id, omp, native, fma)`` capabilities."""
    with _LOCK:
        cached = _COMPILER_META_CACHE.get(cc)
        if cached is not None:
            return cached

    resolved = os.path.realpath(cc)
    version_line = Path(resolved).name
    try:
        proc = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        if out:
            version_line = out[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        st = os.stat(resolved)
        size, mtime_ns = st.st_size, st.st_mtime_ns
    except OSError:
        size, mtime_ns = 0, 0
    compiler_id = f"{resolved}|{version_line}|{size}|{mtime_ns}"

    def _try_flags(extra: Sequence[str], body: str) -> bool:
        with tempfile.TemporaryDirectory(prefix="loopty_cc_probe_") as td:
            src = Path(td) / "probe.c"
            out_so = Path(td) / f"probe{_SHARED_LIB_SUFFIX}"
            src.write_text(body, encoding="utf-8")
            cmd = [
                resolved,
                "-std=c99",
                "-O2",
                "-shared",
                "-fPIC",
                *extra,
                str(src),
                "-o",
                str(out_so),
                "-lm",
            ]
            try:
                p = subprocess.run(
                    cmd, capture_output=True, text=True, check=False, timeout=20
                )
            except (OSError, subprocess.SubprocessError):
                return False
            return p.returncode == 0 and out_so.is_file()

    base_src = "void _loopty_cc_p(int n, double *x){for(int i=0;i<n;++i)x[i]+=1.0;}\n"
    omp_src = (
        "void _loopty_cc_omp(int n, double *x){\n"
        "#pragma omp parallel for\n"
        "for(int i=0;i<n;++i)x[i]+=1.0;\n}\n"
    )
    supports_omp = _try_flags(("-fopenmp",), omp_src)
    supports_native = _try_flags(("-march=native",), base_src)
    supports_fma = _try_flags(("-ffp-contract=fast",), base_src)

    result = (resolved, compiler_id, supports_omp, supports_native, supports_fma)
    with _LOCK:
        _COMPILER_META_CACHE[cc] = result
    return result


def _host_isa_tag(*, native: bool) -> str:
    global _ISA_TAG_CACHE
    machine = platform.machine() or "unknown"
    if not native:
        return f"portable-{machine}"
    with _LOCK:
        if _ISA_TAG_CACHE is not None:
            return _ISA_TAG_CACHE
    parts = [machine]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                low = line.lower()
                if low.startswith(("flags", "features", "model name")):
                    parts.append(line.strip())
                    if len(parts) >= 4:
                        break
        except OSError:
            pass
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]
    tag = f"native-{machine}-{digest}"
    with _LOCK:
        _ISA_TAG_CACHE = tag
    return tag


def c_cache_key(
    c_source: str,
    *,
    compiler_id: str,
    cflags: Sequence[str],
    openmp: bool,
    isa_tag: str,
    entry_name: str = "",
    diagnostics_key: str = "off",
) -> str:
    """Compute the SHA-256 content-addressed cache key for a C99 translation unit."""
    payload: dict[str, Any] = {
        "v": C_CACHE_FORMAT_VERSION,
        "c_source": _canonical_c_source(c_source),
        "compiler_id": compiler_id,
        "cflags": list(cflags),
        "openmp": bool(openmp),
        "isa_tag": isa_tag,
        "entry_name": entry_name,
    }
    if diagnostics_key and diagnostics_key != "off":
        payload["diagnostics"] = diagnostics_key
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Cache Management Utilities
# ---------------------------------------------------------------------------


_MEMORY_CLEAR_HOOKS: list[Any] = []


def clear_c_cache_memory() -> int:
    """Clear only the in-process ``CDLL`` cache (retaining on-disk artifacts)."""
    with _LOCK:
        count = len(_MEM_LIB_CACHE)
        _MEM_LIB_CACHE.clear()
    for hook in _MEMORY_CLEAR_HOOKS:
        with contextlib.suppress(Exception):
            hook()
    return count


def clear_c_cache() -> dict[str, int]:
    """Remove all in-process and on-disk persistent AOT C cache entries."""
    removed_mem = clear_c_cache_memory()
    removed_files = 0
    removed_bytes = 0
    root = c_cache_dir()
    if root is not None and root.exists() and not root.is_symlink():
        for entry in list(root.rglob("*")):
            if entry.is_symlink() or entry.is_file():
                try:
                    if not entry.is_symlink():
                        removed_bytes += entry.stat().st_size
                    entry.unlink()
                    removed_files += 1
                except OSError:
                    pass
        for sub in sorted(root.rglob("*"), reverse=True):
            if sub.is_dir() and not sub.is_symlink():
                with contextlib.suppress(OSError):
                    sub.rmdir()
    with _LOCK:
        for k in _SESSION_STATS:
            _SESSION_STATS[k] = 0
    return {
        "removed_memory": removed_mem,
        "removed_files": removed_files,
        "removed_bytes": removed_bytes,
    }


def c_cache_stats() -> dict[str, Any]:
    """Return persistent disk & in-process statistics for ``aot_c_cache``."""
    root = c_cache_dir()
    entries = 0
    total_bytes = 0
    if root is not None and root.is_dir() and not root.is_symlink():
        for p in root.rglob(f"*{_SHARED_LIB_SUFFIX}"):
            if p.is_file() and not p.is_symlink():
                entries += 1
                with contextlib.suppress(OSError):
                    total_bytes += p.stat().st_size
                meta = p.with_suffix(".meta.json")
                if meta.is_file() and not meta.is_symlink():
                    with contextlib.suppress(OSError):
                        total_bytes += meta.stat().st_size
    with _LOCK:
        sess = dict(_SESSION_STATS)
        mem_entries = len(_MEM_LIB_CACHE)
    return {
        "cache_dir": str(root) if root is not None else None,
        "enabled": root is not None,
        "entries": entries,
        "memory_entries": mem_entries,
        "bytes": total_bytes,
        **sess,
    }


# ---------------------------------------------------------------------------
# Low-Level Cached C99 Compilation & Atomic Disk Storage
# ---------------------------------------------------------------------------


def _atomic_write_bytes(target: Path, data: bytes, *, mode: int) -> bool:
    """Write ``data`` to ``target`` atomically via ``mkstemp`` + ``os.replace``."""
    parent = target.parent
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, mode)
        # Refuse to overwrite an existing symlink.
        try:
            st = os.lstat(target)
            if stat.S_ISLNK(st.st_mode):
                _warn_unsafe_path(target, "target is a symlink")
                return False
        except FileNotFoundError:
            pass
        os.replace(tmp_path, target)
        return True
    except OSError:
        return False
    finally:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()


def compile_c_source_cached(
    c_source: str,
    *,
    entry_name: str,
    openmp: bool = True,
    native: bool = True,
    opt_level: int = 3,
    extra_flags: Sequence[str] = (),
    link_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    cache: bool = True,
    fp_contract: bool | None = None,
    diagnostics: Any = None,
) -> CachedCSharedLib:
    """Compile C99 source to a shared lib with content-addressed disk caching."""
    t0 = time.perf_counter()
    from loopty.diagnostics import (
        apply_c_diagnostic_flags,
        ensure_sanitizer_loadable,
        read_cached_diag_meta,
        resolve_diagnostics,
    )

    diag_cfg = resolve_diagnostics(diagnostics)
    cc = _find_compiler(explicit_cc)
    resolved_cc, compiler_id, supports_omp, supports_native, supports_fma = (
        _probe_compiler(cc)
    )

    wants_omp = bool(openmp and supports_omp and "#pragma omp" in c_source)
    wants_native = bool(native and supports_native)
    isa_tag = _host_isa_tag(native=wants_native)

    from loopty.backends.toolchain import build_flags

    opt_flag = f"-O{max(0, min(3, int(opt_level)))}"
    cflags_list: list[str] = [
        "-std=c99",
        opt_flag,
        *build_flags(resolved_cc),
        "-fPIC",
        "-shared",
        "-Wno-unused-parameter",
        "-Wno-unknown-pragmas",
    ]
    if wants_native:
        cflags_list.append("-march=native")
    if fp_contract is False:
        cflags_list.append("-ffp-contract=off")
    elif supports_fma and opt_level >= 2:
        cflags_list.append("-ffp-contract=fast")
    if wants_omp:
        cflags_list.append("-fopenmp")
    cflags_list.extend(str(f) for f in extra_flags)
    cflags = apply_c_diagnostic_flags(cflags_list, resolved_cc, diag_cfg)
    links = tuple(str(lf) for lf in link_flags if str(lf))

    key = c_cache_key(
        c_source,
        compiler_id=compiler_id,
        cflags=(*cflags, *links),
        openmp=wants_omp,
        isa_tag=isa_tag,
        entry_name=entry_name,
        diagnostics_key=diag_cfg.cache_key(),
    )
    root = c_cache_dir() if cache else None
    mem_key = (str(root) if root is not None else None, key, entry_name)

    # 1. L1 in-process memory hit.
    if cache:
        with _LOCK:
            hit = _MEM_LIB_CACHE.get(mem_key)
            if hit is not None:
                lib, fn, so_path, stored_flags, src_p, c_stderr = hit
                _SESSION_STATS["hits"] += 1
                _SESSION_STATS["mem_hits"] += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return CachedCSharedLib(
                    entry_name=entry_name, lib=lib, fn=fn, so_path=so_path,
                    cache_key=key, cache_hit=True, cache_tier="memory",
                    compile_flags=stored_flags, compiler_id=compiler_id,
                    isa_tag=isa_tag, load_time_ms=dt_ms,
                    source_path=src_p if diag_cfg.keep_source else None,
                    compiler_stderr=c_stderr, diagnostics_config=diag_cfg,
                )

    # 2. L2 persistent on-disk hit.
    shard_dir: Path | None = None
    if root is not None:
        safe_root = _check_safe_path(root, expect_dir=True, create_dir=True)
        if safe_root is not None:
            shard_dir = _check_safe_path(
                safe_root / key[:2], expect_dir=True, create_dir=True
            )

    def _try_load_disk_hit(target_so: Path) -> CachedCSharedLib | None:
        safe_so = _check_safe_path(target_so, expect_dir=False)
        if safe_so is None:
            return None
        ensure_sanitizer_loadable(cflags, resolved_cc, so_path=safe_so)
        try:
            loaded_lib = ctypes.CDLL(str(safe_so))
            loaded_fn = getattr(loaded_lib, entry_name)
        except (OSError, AttributeError):
            return None
        src_p, c_stderr = read_cached_diag_meta(
            safe_so.with_suffix(".meta.json"), diag_cfg
        )
        if diag_cfg.keep_source and src_p is None and shard_dir is not None:
            cand_c = shard_dir / f"{key}.c"
            if _atomic_write_bytes(cand_c, c_source.encode("utf-8"), mode=0o600):
                src_p = cand_c
        with _LOCK:
            _MEM_LIB_CACHE[mem_key] = (
                loaded_lib, loaded_fn, safe_so, cflags, src_p, c_stderr
            )
            _SESSION_STATS["hits"] += 1
            _SESSION_STATS["disk_hits"] += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CachedCSharedLib(
            entry_name=entry_name, lib=loaded_lib, fn=loaded_fn, so_path=safe_so,
            cache_key=key, cache_hit=True, cache_tier="disk", compile_flags=cflags,
            compiler_id=compiler_id, isa_tag=isa_tag, load_time_ms=dt_ms,
            source_path=src_p if diag_cfg.keep_source else None,
            compiler_stderr=c_stderr, diagnostics_config=diag_cfg,
        )

    def _compile_to_bytes(keep_src: Path | None = None) -> tuple[bytes, str]:
        with tempfile.TemporaryDirectory(prefix="loopty_c_cache_build_") as tmpdir:
            if keep_src is not None:
                _atomic_write_bytes(keep_src, c_source.encode("utf-8"), mode=0o600)
                c_file = keep_src
            else:
                c_file = Path(tmpdir) / f"{entry_name}.c"
                c_file.write_text(c_source, encoding="utf-8")
            built_so = Path(tmpdir) / f"{entry_name}{_SHARED_LIB_SUFFIX}"
            cmd = [
                resolved_cc, *cflags, str(c_file), "-o", str(built_so), "-lm", *links,
            ]
            proc = subprocess.run(
                cmd, capture_output=True, text=True, check=False, timeout=120
            )
            if proc.returncode != 0 or not built_so.is_file():
                raise RuntimeError(
                    f"Zero-loopy C99 compilation failed for {entry_name!r} "
                    f"(exit {proc.returncode}):\n{proc.stderr}\n"
                    f"--- command ---\n{' '.join(cmd)}"
                )
            return built_so.read_bytes(), proc.stderr

    if cache and shard_dir is not None:
        disk_so = shard_dir / f"{key}{_SHARED_LIB_SUFFIX}"
        fast_hit = _try_load_disk_hit(disk_so)
        if fast_hit is not None:
            return fast_hit

    # 3. Cache miss -> serialize per-key across processes via flock, double-check,
    #    compile in a private tempdir, and atomically commit .so then .meta.json.
    final_so: Path
    kept_src: Path | None = None
    c_stderr = ""
    if cache and shard_dir is not None:
        disk_so = shard_dir / f"{key}{_SHARED_LIB_SUFFIX}"
        meta_path = shard_dir / f"{key}.meta.json"
        lock_path = shard_dir / f".{key}.lock"
        with file_lock(lock_path, best_effort=True):
            locked_hit = _try_load_disk_hit(disk_so)
            if locked_hit is not None:
                return locked_hit
            stale_so = _check_safe_path(disk_so, expect_dir=False)
            if stale_so is not None:
                with contextlib.suppress(OSError):
                    stale_so.unlink()
            kept_src = (shard_dir / f"{key}.c") if diag_cfg.keep_source else None
            so_bytes, c_stderr = _compile_to_bytes(kept_src)
            if _atomic_write_bytes(disk_so, so_bytes, mode=0o700):
                meta_obj: dict[str, Any] = {
                    "format_version": C_CACHE_FORMAT_VERSION,
                    "entry_name": entry_name,
                    "cache_key": key,
                    "compiler_id": compiler_id,
                    "cflags": list(cflags),
                    "openmp": wants_omp,
                    "isa_tag": isa_tag,
                }
                if kept_src is not None:
                    meta_obj["source_path"] = str(kept_src)
                if c_stderr:
                    meta_obj["compiler_stderr"] = c_stderr
                _atomic_write_bytes(
                    meta_path, json.dumps(meta_obj, sort_keys=True).encode("utf-8"),
                    mode=0o600,
                )
                final_so = disk_so
                with _LOCK:
                    _SESSION_STATS["writes"] += 1
            else:
                final_so = (
                    _ephemeral_dir() / f"{entry_name}_{key[:16]}{_SHARED_LIB_SUFFIX}"
                )
                _atomic_write_bytes(final_so, so_bytes, mode=0o700)
            ensure_sanitizer_loadable(cflags, resolved_cc, so_path=final_so)
            lib = ctypes.CDLL(str(final_so))
            fn = getattr(lib, entry_name)
    else:
        kept_src = (
            (_ephemeral_dir() / f"{entry_name}_{key[:16]}.c")
            if diag_cfg.keep_source
            else None
        )
        so_bytes, c_stderr = _compile_to_bytes(kept_src)
        final_so = _ephemeral_dir() / f"{entry_name}_{key[:16]}{_SHARED_LIB_SUFFIX}"
        _atomic_write_bytes(final_so, so_bytes, mode=0o700)
        ensure_sanitizer_loadable(cflags, resolved_cc, so_path=final_so)
        lib = ctypes.CDLL(str(final_so))
        fn = getattr(lib, entry_name)

    with _LOCK:
        _SESSION_STATS["misses"] += 1
        if cache:
            _MEM_LIB_CACHE[mem_key] = (lib, fn, final_so, cflags, kept_src, c_stderr)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return CachedCSharedLib(
        entry_name=entry_name, lib=lib, fn=fn, so_path=final_so, cache_key=key,
        cache_hit=False, cache_tier="miss", compile_flags=cflags,
        compiler_id=compiler_id, isa_tag=isa_tag, load_time_ms=dt_ms,
        source_path=kept_src, compiler_stderr=c_stderr, diagnostics_config=diag_cfg,
    )


# ---------------------------------------------------------------------------
# Zero-loopy Cached LIR C99 Callable
# ---------------------------------------------------------------------------


def _dummy_ptr(np_dtype_name: str) -> int:
    import numpy as np

    dt = np.dtype(np_dtype_name)
    key = dt.str
    buf = _DUMMY_BUFS.get(key)
    if buf is None:
        with _LOCK:
            buf = _DUMMY_BUFS.get(key)
            if buf is None:
                buf = np.zeros(1, dtype=dt)
                _DUMMY_BUFS[key] = buf
    return int(buf.ctypes.data)


def _solve_symbolic_sizes_from_shapes(
    lir_params: Sequence[Any],
    bound: Mapping[str, Any],
) -> dict[str, int]:
    """Infer implicit symbolic integer size parameters from NumPy buffer shapes."""
    from loopty.ir._lir_shapes import solve_lir_symbolic_sizes

    return solve_lir_symbolic_sizes(lir_params, bound)


class CachedLIRCKernel(_CachedCKernelMixin):
    """Zero-``loopy`` ``ctypes`` callable backed by :mod:`loopty.backends.c_cache`.

    Supports positional, keyword, and mixed argument invocation matching Loopty's
    ``Compiled`` / ``NativeCKernel`` interface, automatic symbolic size inference
    from NumPy array shapes, optional
    :class:`~loopty.backends.device_contract.CallContract` runtime validation
    (including ``static_inputs`` / ``checking_once``), and persistent disk-cached
    warm reloads in ``< 2 ms``.
    """

    def __init__(
        self,
        *,
        name: str,
        lir_kernel: Any,
        c_source: str,
        shared: CachedCSharedLib,
        user_param_names: tuple[str, ...],
        term_params: Mapping[str, Any] | None = None,
        written_names: frozenset[str] = frozenset(),
        contract: Any = None,
        static_inputs: frozenset[str] = frozenset(),
        size_conditions: tuple[Any, ...] = (),
        const_values: Mapping[str, Any] | None = None,
        entry_check_artifact: Any = None,
        max_layout_entries: int = 64,
        basis: Any = None,
        evidence: tuple[str, ...] = (),
        readback_report: Any = None,
        plain_readback_report: Any = None,
        preset: Any = None,
        callees: tuple[Any, ...] = (),
        bounds_checker: Any = None,
        call_gate: CheckedCallGate | None = None,
        diagnostics: Any = None,
        precision_floor: float | None = None,
    ) -> None:
        self.name = name
        self.lir_kernel = lir_kernel
        self.c_source = c_source
        self._shared = shared
        self.so_path = shared.so_path
        self.cache_key = shared.cache_key
        self.cache_hit = shared.cache_hit
        self.cache_tier = shared.cache_tier
        self.load_time_ms = shared.load_time_ms
        self.compile_flags = shared.compile_flags
        self.compiler_id = shared.compiler_id
        self.isa_tag = shared.isa_tag
        self.basis = basis
        self.evidence = tuple(evidence)
        self.readback_report = readback_report
        self.plain_readback_report = plain_readback_report
        self.preset = preset
        self.callees = tuple(callees)
        self._user_param_names = tuple(user_param_names)
        self._term_params = dict(term_params) if term_params is not None else {}
        self._written_names = frozenset(written_names)
        self._contract = contract
        self._static_inputs = frozenset(static_inputs)
        self._size_conditions = tuple(size_conditions)
        self._const_values = dict(const_values or {})
        self._entry_check_artifact = entry_check_artifact
        self._call_gate = (
            call_gate
            if call_gate is not None
            else CheckedCallGate.for_compiled_kernel(
                name,
                size_conditions=self._size_conditions,
                bounds_checker=bounds_checker,
            )
        )
        self._bounds_checker = self._call_gate.bounds_checker
        self.call_count: int = 0
        from loopty.diagnostics import build_kernel_diagnostics

        self.diagnostics = (
            diagnostics
            if diagnostics is not None
            else build_kernel_diagnostics(
                kernel_name=name, backend="lir_c",
                compiler=shared.compiler_id.split("|", 1)[0],
                compile_flags=shared.compile_flags,
                compile_time_ms=shared.load_time_ms,
                config=shared.diagnostics_config, source_path=shared.source_path,
                binary_path=shared.so_path, compiler_stderr=shared.compiler_stderr,
                evidence=self.evidence, precision_floor=precision_floor,
                cache_hit=shared.cache_hit, cache_tier=shared.cache_tier,
            )
        )
        self._record_telemetry = (
            self.diagnostics.telemetry if self.diagnostics.telemetry.enabled else None
        )

        # Configure ctypes argtypes & restype from LIR params.
        argtypes: list[Any] = []
        param_meta: list[tuple[str, bool, str, Any, bool]] = []
        buf_names: list[str] = []
        buf_dtypes: list[str] = []
        buf_c_arg_positions: list[int] = []
        size_scalar_user_params: list[str] = []
        for p in lir_kernel.params:
            dt_key = getattr(p.dtype, "scalar", str(p.dtype))
            np_dt = _LIR_DTYPE_TO_NUMPY.get(dt_key, "float64")
            if p.is_buffer:
                ctype = ctypes.c_void_p
                buf_c_arg_positions.append(len(argtypes))
                argtypes.append(ctype)
                buf_names.append(p.name)
                buf_dtypes.append(np_dt)
            elif np_dt in ("complex64", "complex128"):
                ctype = ctypes.c_float if np_dt == "complex64" else ctypes.c_double
                argtypes.extend((ctype, ctype))
            else:
                ctype = _NUMPY_TO_CTYPES.get(np_dt, ctypes.c_double)
                argtypes.append(ctype)
                if np_dt.startswith(("int", "uint")):
                    size_scalar_user_params.append(p.name)
            param_meta.append(
                (p.name, bool(p.is_buffer), np_dt, ctype, bool(p.readonly))
            )

        self._param_meta = tuple(param_meta)
        self._buf_dtypes = tuple(buf_dtypes)
        self._lir_param_names = frozenset(p.name for p in lir_kernel.params)
        self._allowed_kw_names = (
            frozenset(self._user_param_names)
            | self._lir_param_names
            | frozenset(self._const_values)
        )
        self._written_user_positions = tuple(
            (pname, idx)
            for idx, pname in enumerate(self._user_param_names)
            if pname in self._written_names
            or any(
                m[0] == pname and m[1] and not m[4] for m in self._param_meta
            )
        )
        fn = shared.fn
        fn.restype = None
        fn.argtypes = argtypes
        self._c_fn = fn

        from loopty.backends.call_plan import CallPlan
        from loopty.backends.hooks import CONTRACT_SINK

        self._contract_sink = CONTRACT_SINK
        self._call_plan = CallPlan(
            name=name,
            user_param_names=self._user_param_names,
            buffer_names=tuple(buf_names),
            term_params=self._term_params,
            written_names=self._written_names
            | frozenset(m[0] for m in self._param_meta if m[1] and not m[4]),
            contract=self._contract,
            check_contract=True,
            size_conditions=self._size_conditions,
            const_values=self._const_values,
            static_inputs=self._static_inputs,
            lib=shared.lib,
            entry_check_artifact=entry_check_artifact,
            size_scalar_user_params=tuple(size_scalar_user_params),
            buf_c_arg_positions=tuple(buf_c_arg_positions),
            max_layout_entries=max_layout_entries,
        )
        self._fast_try_call = self._call_gate.fast_try_call_for(self._call_plan)
        self._single_written = (
            self._written_user_positions[0]
            if len(self._written_user_positions) == 1
            else None
        )

        # Expose inspect.signature matching user-facing kernel parameters.
        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(pname, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for pname in self._user_param_names
            ]
        )

    def _clone_with_contract(
        self,
        new_contract: Any,
        static_names: Sequence[str],
    ) -> CachedLIRCKernel:
        clone = CachedLIRCKernel(
            name=self.name,
            lir_kernel=self.lir_kernel,
            c_source=self.c_source,
            shared=self._shared,
            user_param_names=self._user_param_names,
            term_params=self._term_params,
            written_names=self._written_names,
            contract=new_contract,
            static_inputs=self._static_inputs | frozenset(static_names),
            size_conditions=self._size_conditions,
            const_values=self._const_values,
            entry_check_artifact=self._entry_check_artifact,
            basis=self.basis,
            evidence=self.evidence,
            readback_report=self.readback_report,
            plain_readback_report=self.plain_readback_report,
            preset=self.preset,
            callees=self.callees,
            bounds_checker=self._bounds_checker,
            call_gate=self._call_gate,
            diagnostics=self.diagnostics,
        )
        size_hints = getattr(self, "_size_hints", None)
        if size_hints:
            clone._size_hints = dict(size_hints)
        ragged_offsets_map = getattr(self, "_ragged_offsets_map", None)
        if ragged_offsets_map:
            clone._ragged_offsets_map = dict(ragged_offsets_map)
        clone.__dict__["_built_from"] = self.__dict__.get("_built_from")
        return clone

    def checking_once(self, *names: str) -> CachedLIRCKernel:
        """Return a view checking ``names`` once per live buffer."""
        if self._contract is None:
            return self
        target_names = tuple(names) if names else tuple(self._term_params.keys())
        new_contract = self._contract.checking_once(target_names)
        return self._clone_with_contract(new_contract, target_names)

    def auto_checking_once(self) -> CachedLIRCKernel:
        """Return a view memoizing value checks for all read-only checked inputs."""
        if self._contract is None:
            return self
        written = self._written_names | frozenset(
            m[0] for m in self._param_meta if m[1] and not m[4]
        )
        ro_checked = tuple(
            n
            for n in self._term_params
            if n not in written and self._contract.properties(n)
        )
        if not ro_checked:
            return self
        return self._clone_with_contract(
            self._contract.checking_once(ro_checked),
            ro_checked,
        )


# ---------------------------------------------------------------------------
# High-Level Schedule / LIRSchedule / LIRKernel Compilation Entrypoint
# ---------------------------------------------------------------------------


def _build_lir_contract(
    schedule: Any,
    *,
    static_inputs: Any,
    checking_once: Any,
    auto_check_once: bool,
) -> tuple[Any, frozenset[str], frozenset[str]]:
    """Construct an optional ``CallContract`` for a Schedule (zero ``loopy``)."""
    return _build_term_contract(
        schedule,
        static_inputs=static_inputs,
        checking_once=checking_once,
        auto_check_once=auto_check_once,
        reject_ragged_exc=LIRCFallbackNeeded,
    )


def compile_lir_c_cached(
    target: Any,
    *,
    cache: bool = True,
    openmp: bool = True,
    native: bool = True,
    opt_level: int = 3,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    optimize: bool = True,
    check_soundness: bool = True,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    certify: bool = False,
    verify_readback: bool | Literal["strict"] = False,
    static_inputs: Any = (),
    checking_once: Any = (),
    auto_check_once: bool = False,
    preset_record: Any = None,
    diagnostics: Any = None,
) -> CachedLIRCKernel:
    """Lower a ``Schedule``, ``LIRSchedule``, or ``LIRKernel`` to disk-cached C99.

    Runs the full zero-``loopy`` pipeline:
    1. S2 ``check_basis`` + ISL ``proof_gate`` + optional L2 Lean ``certify()``
       (identical to ``LoopyBackend``).
    2. ``lower_schedule_to_lir()`` -> ``optimize_lir()`` -> ``emit_c()``.
    3. Optional L3 zero-``loopy`` C99 readback (``verify_readback=True | 'strict'``).
    4. Persistent SHA-256 content-addressed shared-library compilation & reload
       via :func:`compile_c_source_cached`.

    Raises :class:`LIRCFallbackNeeded` when ``target`` uses a legacy feature not
    yet supported by :func:`~loopty.backends.lir_lower.lower_schedule_to_lir`
    so callers can transparently fall back to lazy ``LoopyBackend``.
    """
    from loopty.backends.lir_lower import (
        _check_schedule_soundness,
        _lower_schedule_to_lir_with_cert,
        resolve_origin_schedule,
    )
    from loopty.ir.lir import LIRKernel, emit_c, optimize_lir, verify_lir

    evidence: list[str] = []
    callees: tuple[Any, ...] = ()
    basis: Any = None
    user_param_names: tuple[str, ...]
    term_params: dict[str, Any] = {}
    contract: Any = None
    static_set: frozenset[str] = frozenset()
    written: frozenset[str] = frozenset()
    # Preserve originating polyhedral Schedule (obligations, waivers, strictness)
    # before unwrapping a unified LIR-backed Schedule to its LIRSchedule.
    origin_sched = resolve_origin_schedule(target, strict_soundness=strict_soundness)
    if getattr(target, "_lir_schedule", None) is not None:
        target = target._lir_schedule

    is_schedule = (
        hasattr(target, "_term")
        and hasattr(target, "_layout")
        and hasattr(target, "_order")
        and hasattr(target, "_domains")
    )

    if is_schedule:
        # Reject schedule features handled by specialized wrappers/backends.
        if getattr(target._source, "is_generic", False):
            raise LIRCFallbackNeeded("Polymorphic generic DType schedule")
        if target.__dict__.get("_precision_runtime") is not None:
            raise LIRCFallbackNeeded("Mixed-precision runtime schedule")
        if getattr(target, "_parallel_reduce_temps", ()):
            raise LIRCFallbackNeeded("parallel_reduce schedule")
        if getattr(target, "_scoped_memory", None):
            raise LIRCFallbackNeeded("Explicit GPU scoped_memory schedule")
        if getattr(target, "_aliased", ()):
            raise LIRCFallbackNeeded("Explicit scratchpad aliasing schedule")
        if getattr(target, "_term", None) is not None and getattr(
            target._term, "tables", ()
        ):
            raise LIRCFallbackNeeded("Lookup tables in Term")

        contract, static_set, written = _build_lir_contract(
            target,
            static_inputs=static_inputs,
            checking_once=checking_once,
            auto_check_once=auto_check_once,
        )

        # Enforce S2 + proof_gate + optional L2 Lean certify BEFORE lowering!
        # Let soundness/certification failures propagate loudly (never fallback!).
        from loopty.schedule.schedule import _SKIP_LOOPY_BUILDABLE_CTX

        _skip_tok = _SKIP_LOOPY_BUILDABLE_CTX.set(True)
        lean_proved = False
        try:
            lir_kernel, lean_proved = _lower_schedule_to_lir_with_cert(
                target,
                check_soundness=check_soundness,
                checked_by_calls=False,
                strict_soundness=strict_soundness,
                minimum_proof=minimum_proof,
                certify=certify,
            )
        except (NotImplementedError,) as exc:
            raise LIRCFallbackNeeded(str(exc)) from exc
        except Exception as exc:
            # Check exact soundness exception types first.
            from loopty.verify.decided import (
                UndecidedBuild,
                basis_of,
                refuse_refuted_basis,
            )

            if isinstance(exc, UndecidedBuild):
                refuse_refuted_basis(exc.basis, context="LIR lowering")
                if not basis_of(target, checked_by_calls=True).open:
                    raise LIRCFallbackNeeded(
                        "runtime-checked in-bounds facts require Compiled fallback"
                    ) from exc
                raise
            # Never swallow soundness/proof/certify errors as fallback!
            msg = str(exc)
            if any(
                tok in msg
                for tok in (
                    "proof_gate",
                    "certif",
                    "soundness",
                    "refuted",
                    "Refused LIR lowering",
                    "out-of-bounds",
                    "undecided",
                    "waive",
                    "Basis",
                )
            ):
                raise
            raise LIRCFallbackNeeded(f"LIR lowering unsupported: {exc}") from exc
        finally:
            _SKIP_LOOPY_BUILDABLE_CTX.reset(_skip_tok)

        if check_soundness:
            from loopty.verify.decided import basis_of

            _skip_tok2 = _SKIP_LOOPY_BUILDABLE_CTX.set(True)
            try:
                basis = basis_of(target)
            finally:
                _SKIP_LOOPY_BUILDABLE_CTX.reset(_skip_tok2)
        evidence.append("ISL-decided")
        if certify and lean_proved:
            evidence.append("Lean-proved")
        term = target._term
        user_param_names = tuple(term.param_names)
        term_params = dict(term.params)
    elif hasattr(target, "kernel") and isinstance(target.kernel, LIRKernel):
        # LIRSchedule instance (duck-typed so we stay decoupled).
        if origin_sched is not None and check_soundness:
            from loopty.schedule.schedule import _SKIP_LOOPY_BUILDABLE_CTX
            from loopty.verify.decided import basis_of

            _skip_tok = _SKIP_LOOPY_BUILDABLE_CTX.set(True)
            try:
                lean_proved = _check_schedule_soundness(
                    origin_sched,
                    checked_by_calls=False,
                    strict_soundness=strict_soundness,
                    minimum_proof=minimum_proof,
                    certify=certify,
                )
                basis = basis_of(origin_sched)
            finally:
                _SKIP_LOOPY_BUILDABLE_CTX.reset(_skip_tok)
            evidence.append("ISL-decided")
            if certify and lean_proved:
                evidence.append("Lean-proved")
        elif certify:
            raise TypeError(
                "certify=True requires a Schedule with .certify(); "
                f"got {type(target).__name__} with no originating Schedule"
            )
        lir_kernel = target.kernel
        callees = tuple(getattr(target, "callees", ()))
        for rec in getattr(target, "history", ()):
            ev = getattr(rec, "evidence", None)
            if ev and ev not in evidence:
                evidence.append(ev)
        if not evidence:
            evidence.append("structural-checked")
        if origin_sched is not None:
            try:
                contract, static_set, written = _build_lir_contract(
                    origin_sched,
                    static_inputs=static_inputs,
                    checking_once=checking_once,
                    auto_check_once=auto_check_once,
                )
            except LIRCFallbackNeeded:
                written = frozenset(
                    p.name for p in lir_kernel.params if p.is_buffer and not p.readonly
                )
            term_params = dict(origin_sched._term.params)
            user_param_names = tuple(origin_sched._term.param_names)
        else:
            user_param_names = tuple(p.name for p in lir_kernel.params)
            written = frozenset(
                p.name for p in lir_kernel.params if p.is_buffer and not p.readonly
            )
    elif isinstance(target, LIRKernel):
        if certify:
            raise TypeError(
                "certify=True requires a Schedule with .certify(); "
                f"got {type(target).__name__}"
            )
        errors = verify_lir(target)
        if errors:
            raise ValueError(
                f"LIRKernel {target.name!r} failed verify_lir: {'; '.join(errors)}"
            )
        lir_kernel = target
        evidence.append("structural-checked")
        user_param_names = tuple(p.name for p in lir_kernel.params)
        written = frozenset(
            p.name for p in lir_kernel.params if p.is_buffer and not p.readonly
        )
    else:
        raise TypeError(
            "compile_lir_c_cached expects a Schedule, LIRSchedule, or LIRKernel; "
            f"got {type(target).__name__}"
        )

    if optimize:
        lir_kernel = optimize_lir(lir_kernel)
        if callees:
            callees = tuple(optimize_lir(c) for c in callees)
        errors = verify_lir(lir_kernel)
        if errors:
            raise ValueError(
                f"optimize_lir produced invalid LIR for {lir_kernel.name!r}: "
                + "; ".join(errors)
            )
        if "structural-checked" not in evidence:
            evidence.append("structural-checked")

    c_source = emit_c(
        lir_kernel,
        openmp=openmp,
        simd=True,
        unroll_pragmas=True,
        restrict=True,
        callees=callees,
        emit_callee_defs=bool(callees),
    )

    readback_report: Any = None
    plain_readback_report: Any = None
    if verify_readback:
        from loopty.verify.c_readback import verify_c_readback

        rb_sched_src = target if is_schedule else origin_sched
        rb_orig_term = rb_sched_src._term if rb_sched_src is not None else None
        rb_schedule = rb_sched_src
        readback_report = verify_c_readback(
            lir_kernel,
            c_source,
            original_term=rb_orig_term,
            schedule=rb_schedule,
        )
        verdict = getattr(readback_report, "verdict", "not read back")
        if verdict in ("accepted", "proved"):
            evidence.append("readback-checked")
            plain_readback_report = readback_report
        elif verdict in ("refused", "refuted"):
            raise ValueError(
                f"L3 C99 readback REFUSED emitted code for {lir_kernel.name!r}: "
                f"{getattr(readback_report, 'reason', '')}"
            )
        else:
            if verify_readback == "strict":
                raise ValueError(
                    f"L3 C99 readback strict mode refused verdict={verdict!r} for "
                    f"{lir_kernel.name!r}: {getattr(readback_report, 'reason', '')}"
                )
            # Pragma-annotated C99 is honestly marked "not read back"; also
            # verify the pragma-free plain C99 lowering for semantic soundness.
            plain_c = emit_c(
                lir_kernel,
                openmp=False,
                simd=False,
                unroll_pragmas=False,
                restrict=True,
                callees=callees,
                emit_callee_defs=bool(callees),
            )
            plain_readback_report = verify_c_readback(
                lir_kernel,
                plain_c,
                original_term=rb_orig_term,
                schedule=rb_schedule,
            )
            if getattr(plain_readback_report, "verdict", "") in ("refused", "refuted"):
                raise ValueError(
                    f"L3 plain-C99 readback REFUSED kernel {lir_kernel.name!r}: "
                    f"{getattr(plain_readback_report, 'reason', '')}"
                )

    if getattr(target, "ftz_enabled", False):
        from loopty.ir.lir._ftz_c import FTZ_EVIDENCE_LABEL, wrap_c_ftz_daz

        c_source = wrap_c_ftz_daz(c_source, entry_name=lir_kernel.name)
        if FTZ_EVIDENCE_LABEL not in evidence:
            evidence.append(FTZ_EVIDENCE_LABEL)

    size_conditions: tuple[Any, ...] = ()
    const_values: dict[str, Any] = {}
    meta_sched = target if is_schedule else origin_sched
    if meta_sched is not None:
        raw_sc = getattr(meta_sched, "_size_conditions", None)
        if raw_sc is not None and not callable(raw_sc):
            size_conditions = tuple(raw_sc)
        elif hasattr(meta_sched, "_term") and hasattr(meta_sched, "assumptions"):
            from loopty.ir.size_conditions import assumed as _assumed_size_conds

            size_conditions = tuple(
                _assumed_size_conds(meta_sched._term, meta_sched.assumptions)
            )
        src_obj = getattr(meta_sched, "_source", None)
        cv_fn = getattr(src_obj, "_effective_const_values", None)
        if callable(cv_fn):
            const_values = dict(cv_fn() or {})

    from loopty.backends.entry_check import build_entry_check_lir

    ec_artifact = build_entry_check_lir(
        lir_kernel.name,
        lir_kernel,
        term_params=term_params,
        written_names=written,
        size_conditions=size_conditions,
        static_inputs=static_set,
        emit_trampoline=True,
    )
    compiled_c_source = c_source + "\n" + ec_artifact.c_source

    from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL
    from loopty.ir.lir._foreign_c import (
        collect_foreign_calls,
        collect_foreign_cflags,
        collect_foreign_link_flags,
    )

    fcalls = collect_foreign_calls(lir_kernel, callees)
    ffi_cflags = collect_foreign_cflags(fcalls)
    ffi_links = collect_foreign_link_flags(fcalls)
    if fcalls:
        evidence = [
            ev
            for ev in evidence
            if ev not in ("ISL-decided", "Lean-proved", "structural-checked")
        ]
        if FOREIGN_EVIDENCE_LABEL not in evidence:
            evidence.append(FOREIGN_EVIDENCE_LABEL)

    shared = compile_c_source_cached(
        compiled_c_source,
        entry_name=lir_kernel.name,
        openmp=openmp,
        native=native,
        opt_level=opt_level,
        extra_flags=(*ffi_cflags, *extra_flags),
        link_flags=ffi_links,
        explicit_cc=explicit_cc,
        cache=cache,
        diagnostics=diagnostics,
    )

    from loopty.backends._runtime_bounds import build_runtime_bounds_checker
    from loopty.diagnostics import extract_schedule_precision_floor

    bounds_checker = build_runtime_bounds_checker(meta_sched, basis)

    return CachedLIRCKernel(
        name=lir_kernel.name, lir_kernel=lir_kernel, c_source=c_source,
        shared=shared, user_param_names=user_param_names, term_params=term_params,
        written_names=written, contract=contract, static_inputs=static_set,
        size_conditions=size_conditions, const_values=const_values,
        entry_check_artifact=ec_artifact, basis=basis, evidence=tuple(evidence),
        readback_report=readback_report, plain_readback_report=plain_readback_report,
        preset=preset_record, callees=callees, bounds_checker=bounds_checker,
        precision_floor=extract_schedule_precision_floor(meta_sched),
    )
