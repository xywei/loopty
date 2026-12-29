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
    tuple[str | None, str, str], tuple[ctypes.CDLL, Any, Path, tuple[str, ...]]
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
    env_loopty_cc = os.environ.get("LOOPTY_CC", "").strip()
    env_cc = os.environ.get("CC", "").strip()
    env_path = os.environ.get("PATH", "")
    cache_key = (explicit_cc, env_loopty_cc, env_cc, env_path)
    with _LOCK:
        cached = _COMPILER_PATH_CACHE.get(cache_key)
        if cached is not None:
            return cached

    candidates: list[str] = []
    if explicit_cc:
        candidates.append(explicit_cc)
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
) -> str:
    """Compute the SHA-256 content-addressed cache key for a C99 translation unit."""
    payload = {
        "v": C_CACHE_FORMAT_VERSION,
        "c_source": _canonical_c_source(c_source),
        "compiler_id": compiler_id,
        "cflags": list(cflags),
        "openmp": bool(openmp),
        "isa_tag": isa_tag,
        "entry_name": entry_name,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Cache Management Utilities
# ---------------------------------------------------------------------------


def clear_c_cache_memory() -> int:
    """Clear only the in-process ``CDLL`` cache (retaining on-disk artifacts)."""
    with _LOCK:
        count = len(_MEM_LIB_CACHE)
        _MEM_LIB_CACHE.clear()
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
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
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
) -> CachedCSharedLib:
    """Compile C99 source to a shared lib with content-addressed disk caching."""
    t0 = time.perf_counter()
    cc = _find_compiler(explicit_cc)
    resolved_cc, compiler_id, supports_omp, supports_native, supports_fma = (
        _probe_compiler(cc)
    )

    wants_omp = bool(openmp and supports_omp and "#pragma omp" in c_source)
    wants_native = bool(native and supports_native)
    isa_tag = _host_isa_tag(native=wants_native)

    opt_flag = f"-O{max(0, min(3, int(opt_level)))}"
    cflags_list: list[str] = [
        "-std=c99",
        opt_flag,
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
    cflags = tuple(cflags_list)
    links = tuple(str(lf) for lf in link_flags if str(lf))

    key = c_cache_key(
        c_source,
        compiler_id=compiler_id,
        cflags=(*cflags, *links),
        openmp=wants_omp,
        isa_tag=isa_tag,
        entry_name=entry_name,
    )
    root = c_cache_dir() if cache else None
    mem_key = (str(root) if root is not None else None, key, entry_name)

    # 1. L1 in-process memory hit.
    if cache:
        with _LOCK:
            hit = _MEM_LIB_CACHE.get(mem_key)
            if hit is not None:
                lib, fn, so_path, stored_flags = hit
                _SESSION_STATS["hits"] += 1
                _SESSION_STATS["mem_hits"] += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return CachedCSharedLib(
                    entry_name=entry_name,
                    lib=lib,
                    fn=fn,
                    so_path=so_path,
                    cache_key=key,
                    cache_hit=True,
                    cache_tier="memory",
                    compile_flags=stored_flags,
                    compiler_id=compiler_id,
                    isa_tag=isa_tag,
                    load_time_ms=dt_ms,
                )

    # 2. L2 persistent on-disk hit.
    shard_dir: Path | None = None
    if root is not None:
        safe_root = _check_safe_path(root, expect_dir=True, create_dir=True)
        if safe_root is not None:
            shard_dir = _check_safe_path(
                safe_root / key[:2], expect_dir=True, create_dir=True
            )

    if cache and shard_dir is not None:
        disk_so = shard_dir / f"{key}{_SHARED_LIB_SUFFIX}"
        safe_so = _check_safe_path(disk_so, expect_dir=False)
        if safe_so is not None:
            try:
                lib = ctypes.CDLL(str(safe_so))
                fn = getattr(lib, entry_name)
                with _LOCK:
                    _MEM_LIB_CACHE[mem_key] = (lib, fn, safe_so, cflags)
                    _SESSION_STATS["hits"] += 1
                    _SESSION_STATS["disk_hits"] += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return CachedCSharedLib(
                    entry_name=entry_name,
                    lib=lib,
                    fn=fn,
                    so_path=safe_so,
                    cache_key=key,
                    cache_hit=True,
                    cache_tier="disk",
                    compile_flags=cflags,
                    compiler_id=compiler_id,
                    isa_tag=isa_tag,
                    load_time_ms=dt_ms,
                )
            except (OSError, AttributeError):
                with contextlib.suppress(OSError):
                    safe_so.unlink()

    # 3. Cache miss -> compile C99 to shared library and store atomically.
    with tempfile.TemporaryDirectory(prefix="loopty_c_cache_build_") as tmpdir:
        c_file = Path(tmpdir) / f"{entry_name}.c"
        built_so = Path(tmpdir) / f"{entry_name}{_SHARED_LIB_SUFFIX}"
        c_file.write_text(c_source, encoding="utf-8")
        cmd = [resolved_cc, *cflags, str(c_file), "-o", str(built_so), "-lm", *links]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )
        if proc.returncode != 0 or not built_so.is_file():
            raise RuntimeError(
                f"Zero-loopy C99 compilation failed for {entry_name!r} "
                f"(exit {proc.returncode}):\n{proc.stderr}\n"
                f"--- command ---\n{' '.join(cmd)}"
            )
        so_bytes = built_so.read_bytes()

    final_so: Path
    if cache and shard_dir is not None:
        disk_so = shard_dir / f"{key}{_SHARED_LIB_SUFFIX}"
        meta_path = shard_dir / f"{key}.meta.json"
        if _atomic_write_bytes(disk_so, so_bytes, mode=0o700):
            meta_bytes = json.dumps(
                {
                    "format_version": C_CACHE_FORMAT_VERSION,
                    "entry_name": entry_name,
                    "cache_key": key,
                    "compiler_id": compiler_id,
                    "cflags": list(cflags),
                    "openmp": wants_omp,
                    "isa_tag": isa_tag,
                },
                sort_keys=True,
            ).encode("utf-8")
            _atomic_write_bytes(meta_path, meta_bytes, mode=0o600)
            final_so = disk_so
            with _LOCK:
                _SESSION_STATS["writes"] += 1
        else:
            final_so = _ephemeral_dir() / f"{entry_name}_{key[:16]}{_SHARED_LIB_SUFFIX}"
            _atomic_write_bytes(final_so, so_bytes, mode=0o700)
    else:
        final_so = _ephemeral_dir() / f"{entry_name}_{key[:16]}{_SHARED_LIB_SUFFIX}"
        _atomic_write_bytes(final_so, so_bytes, mode=0o700)

    lib = ctypes.CDLL(str(final_so))
    fn = getattr(lib, entry_name)
    with _LOCK:
        _SESSION_STATS["misses"] += 1
        if cache:
            _MEM_LIB_CACHE[mem_key] = (lib, fn, final_so, cflags)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return CachedCSharedLib(
        entry_name=entry_name,
        lib=lib,
        fn=fn,
        so_path=final_so,
        cache_key=key,
        cache_hit=False,
        cache_tier="miss",
        compile_flags=cflags,
        compiler_id=compiler_id,
        isa_tag=isa_tag,
        load_time_ms=dt_ms,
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


class CachedLIRCKernel:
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
        self.call_count: int = 0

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

        from loopty.backends._lir_call_plan import execute_lir_kernel
        from loopty.backends.call_plan import CallPlan
        from loopty.backends.hooks import CONTRACT_SINK

        self._execute_lir = execute_lir_kernel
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
        self._fast_try_call = (
            self._call_plan._fast_plan.try_call
            if (
                self._call_plan._fast_plan is not None
                and not self._call_plan._has_once_value_checks
            )
            else None
        )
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
    def static_inputs(self) -> frozenset[str]:
        """Parameter names validated once per live buffer via ``checking_once``."""
        return self._static_inputs

    @property
    def contract(self) -> Any:
        return self._contract

    def checking_once(self, *names: str) -> CachedLIRCKernel:
        """Return a view checking ``names`` once per live buffer."""
        if self._contract is None:
            return self
        target_names = tuple(names) if names else tuple(self._term_params.keys())
        new_contract = self._contract.checking_once(target_names)
        return CachedLIRCKernel(
            name=self.name,
            lir_kernel=self.lir_kernel,
            c_source=self.c_source,
            shared=self._shared,
            user_param_names=self._user_param_names,
            term_params=self._term_params,
            written_names=self._written_names,
            contract=new_contract,
            static_inputs=self._static_inputs | frozenset(target_names),
            size_conditions=self._size_conditions,
            const_values=self._const_values,
            entry_check_artifact=self._entry_check_artifact,
            basis=self.basis,
            evidence=self.evidence,
            readback_report=self.readback_report,
            plain_readback_report=self.plain_readback_report,
            preset=self.preset,
            callees=self.callees,
        )

    def _bind_args(
        self, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        if "queue" in kwargs:
            raise TypeError(
                f"{self.name} is a host C kernel and does not accept queue="
            )
        n_max = len(self._user_param_names)
        if len(args) > n_max:
            raise TypeError(
                f"{self.name}() takes at most {n_max} positional arguments "
                f"({len(args)} given)"
            )
        bound: dict[str, Any] = {}
        for pname, val in zip(self._user_param_names, args, strict=False):
            bound[pname] = val
        for k, v in kwargs.items():
            if k not in self._allowed_kw_names:
                raise TypeError(
                    f"{self.name}() got an unexpected keyword argument {k!r}; "
                    f"expected parameters: {', '.join(self._user_param_names)}"
                )
            if k in bound:
                raise TypeError(f"{self.name}() got multiple values for argument {k!r}")
            bound[k] = v
        return bound

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        """Bind fixed host arrays once and return a zero-overhead callable.

        Supports zero-copy same-layout buffer swaps via ``bound(rhs=new_rhs)``
        and ``bound.replace(rhs=new_rhs)``, re-running address overlap and
        value checks cleanly without copying.
        """
        from loopty.backends._lir_call_plan import bind_lir_kernel

        return bind_lir_kernel(self, args, kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        fast = self._fast_try_call
        fast_rc: int | None = None
        if fast is not None and self._contract_sink.get() is None:
            fast_rc = fast(*args, **kwargs) if kwargs else fast(*args)
            if fast_rc >= 0:
                plan = self._call_plan
                plan.layout_table.hits += 1
                if plan._has_active_value_checks:
                    plan._record_value_check_runs()
                self.call_count += 1
                sw = self._single_written
                if sw is not None:
                    nm, pos = sw
                    return {nm: args[pos] if pos < len(args) else kwargs[nm]}
                n_pos = len(args)
                return {
                    nm: args[pos] if pos < n_pos else kwargs[nm]
                    for nm, pos in self._written_user_positions
                }
        result = self._execute_lir(self, args, kwargs, fast_rc=fast_rc)
        self.call_count += 1
        return result

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        auto_events: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Host launch API matching :class:`~loopty.backends.compiled.Compiled`."""
        del wait_for, auto_events
        if queue is not None:
            raise TypeError(
                f"{self.name} is a host C kernel; pass queue=None to launch()"
            )
        return self(*args, **kwargs)

    def __repr__(self) -> str:
        return (
            f"CachedLIRCKernel(name={self.name!r}, cache_hit={self.cache_hit}, "
            f"tier={self.cache_tier!r}, load_ms={self.load_time_ms:.2f})"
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
    term = getattr(schedule, "_term", None) or getattr(schedule, "term", None)
    if term is None:
        return None, frozenset(), frozenset()

    written = frozenset(stmt.assignee.array for stmt in term.stmts)
    param_names = set(term.param_names)

    # Validate static_inputs / checking_once parameter names up front.
    once_names: set[str] = set()
    static_set: set[str] = set()

    def _parse_names(val: Any, label: str) -> set[str]:
        if not val:
            return set()
        if val is True or val == "auto":
            return {n for n in param_names if n not in written}
        if isinstance(val, str):
            names = [val]
        else:
            names = list(val)
        for nm in names:
            if nm not in param_names:
                raise ValueError(
                    f"{label}: {nm!r} is not a parameter of {term.name!r}; "
                    f"available: {sorted(param_names)}"
                )
        return set(names)

    s_names = _parse_names(static_inputs, "static_inputs")
    c_names = _parse_names(checking_once, "checking_once")
    static_set |= s_names
    once_names |= s_names | c_names
    if auto_check_once:
        ro = {n for n in param_names if n not in written}
        static_set |= ro
        once_names |= ro

    # Always construct the full CallContract for parity with compiled() —
    # checks shapes, disjointness, writeable outputs, scalars, and values.
    from loopty.backends.device_contract import CallContract
    from loopty.ir.term import ArrType

    params_map = dict(term.params)
    for typ in params_map.values():
        if isinstance(typ, ArrType) and any(typ.ragged):
            raise LIRCFallbackNeeded(
                "Ragged Arr parameters require LoopyBackend/Rows runtime"
            )

    contract = CallContract(params_map, queue=None, once=once_names)
    return contract, frozenset(static_set), written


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
    from loopty.backends.lir_lower import lower_schedule_to_lir
    from loopty.ir.lir import LIRKernel, emit_c, optimize_lir, verify_lir

    evidence: list[str] = []
    callees: tuple[Any, ...] = ()
    basis: Any = None
    user_param_names: tuple[str, ...]
    term_params: dict[str, Any] = {}
    contract: Any = None
    static_set: frozenset[str] = frozenset()
    written: frozenset[str] = frozenset()
    # Unwrap unified LIR-backed Schedule to its underlying LIRSchedule.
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
        try:
            lir_kernel = lower_schedule_to_lir(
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
            from loopty.verify.decided import UndecidedBuild, basis_of

            if isinstance(exc, UndecidedBuild):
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
        if certify:
            evidence.append("Lean-proved")
        term = target._term
        user_param_names = tuple(term.param_names)
        term_params = dict(term.params)
    elif hasattr(target, "kernel") and isinstance(target.kernel, LIRKernel):
        # LIRSchedule instance (duck-typed so we stay decoupled).
        lir_kernel = target.kernel
        callees = tuple(getattr(target, "callees", ()))
        for rec in getattr(target, "history", ()):
            ev = getattr(rec, "evidence", None)
            if ev and ev not in evidence:
                evidence.append(ev)
        if not evidence:
            evidence.append("structural-checked")
        user_param_names = tuple(p.name for p in lir_kernel.params)
        written = frozenset(
            p.name for p in lir_kernel.params if p.is_buffer and not p.readonly
        )
    elif isinstance(target, LIRKernel):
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

        rb_orig_term = target._term if is_schedule else None
        rb_schedule = target if is_schedule else None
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

    size_conditions: tuple[Any, ...] = ()
    const_values: dict[str, Any] = {}
    if is_schedule:
        size_conditions = tuple(getattr(target, "_size_conditions", ()) or ())
        src_obj = getattr(target, "_source", None)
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
    )

    return CachedLIRCKernel(
        name=lir_kernel.name,
        lir_kernel=lir_kernel,
        c_source=c_source,
        shared=shared,
        user_param_names=user_param_names,
        term_params=term_params,
        written_names=written,
        contract=contract,
        static_inputs=static_set,
        size_conditions=size_conditions,
        const_values=const_values,
        entry_check_artifact=ec_artifact,
        basis=basis,
        evidence=tuple(evidence),
        readback_report=readback_report,
        plain_readback_report=plain_readback_report,
        preset=preset_record,
        callees=callees,
    )
