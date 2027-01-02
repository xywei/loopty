"""Content-addressed persistent on-disk cache for Loopty.

Caches these cross-process tiers under ``$LOOPTY_CACHE_DIR`` (or
``$XDG_CACHE_HOME/loopty``, defaulting to ``~/.cache/loopty``), alongside
:mod:`loopty.backends.build_cache` (``builds/``):

1. **Tier 1 (``native_libs/``)** — Compiled native shared libraries
   (``.so``/``.dylib``/``.dll``) and ``.wasm`` binaries keyed by compiler
   identity, exact flags, target ABI, and C source digest.
2. **Tier 2 (``emitted_code/``)** — Lowered & emitted C / OpenCL / CUDA / Wasm
   source code and buildability metadata keyed by term digest, schedule recipe,
   target, options, and full source/package environment fingerprint.
3. **Tier 3 (``isl_verdicts/``)** — Pure-math Presburger ``isl`` oracle
   verdicts (exact discharged or refuted answers with witnesses) keyed by
   ``islpy`` version, digest of the code that decides, query kind, and canonical ISL
   operand strings.
4. **Tier 4 (``checked_kernels/``)** — What :meth:`loopty.Kernel.compile_c`
   needs to call a kernel's shared library, keyed before tracing
   (:mod:`loopty.backends.kernel_key`), so that a later process neither traces the
   kernel nor checks its schedule.
5. **Tier 5 (``compiler_checks/``)** — Which known faults each compiler has
   (:mod:`loopty.backends.known_faults`), so that it is tried only once.
6. **``isa_simd/`` and ``blas_sweep/``** — Hand-written C for AVX-512 and for tensor
   sweeps, compiled for one compiler, its flags and one processor.

Design invariants:
- Zero heavy top-level imports (stdlib only) to preserve ``loopty``'s lazy
  import boundary.
- Atomic, concurrent-safe writes (``tempfile.mkstemp`` in target directory +
  ``os.replace``), safe under ``pytest-xdist`` and multi-process writers.
- Owner-only permissions (``0o700`` dirs and native libs, ``0o600`` JSON) and
  owner-safety verification before loading any executable ``.so`` artifact.
- Bounded LRU eviction controlled by ``LOOPTY_CACHE_MAX_MB`` (default 512 MiB).
- Cleanly disabled when ``LOOPTY_NO_DISK_CACHE=1`` (or ``true``/``yes``/``on``).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import warnings
from collections import OrderedDict
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

__all__ = [
    "CACHE_FORMAT_VERSION",
    "DEFAULT_MAX_MB",
    "ENV_CACHE_DIR",
    "ENV_CACHE_MAX_MB",
    "ENV_NO_DISK_CACHE",
    "TIERS",
    "UnsafeDiskCache",
    "cache_root",
    "clear_disk_cache",
    "compiler_identity",
    "disk_cache_stats",
    "emitted_code_key",
    "evict_lru",
    "get_checked_kernel",
    "get_emitted_code",
    "get_isl_verdict",
    "get_native_lib",
    "get_wasm_bytes",
    "is_disabled",
    "isl_verdict_key",
    "max_cache_bytes",
    "native_lib_key",
    "own_directory",
    "private_dir",
    "put_checked_kernel",
    "put_emitted_code",
    "put_isl_verdict",
    "put_native_lib",
    "put_wasm_bytes",
    "reset_disk_cache_session_stats",
]

#: Bumped whenever on-disk entry layouts or key semantics change.
CACHE_FORMAT_VERSION = 1

#: Environment variable selecting the persistent cache root directory.
ENV_CACHE_DIR = "LOOPTY_CACHE_DIR"

#: Environment variable disabling the persistent disk cache when truthy.
ENV_NO_DISK_CACHE = "LOOPTY_NO_DISK_CACHE"

#: Environment variable setting the bounded LRU cache cap in MiB.
ENV_CACHE_MAX_MB = "LOOPTY_CACHE_MAX_MB"

#: Default maximum disk footprint across managed cache tiers (MiB).
DEFAULT_MAX_MB = 512.0

#: All subdirectories managed under :func:`cache_root`.
TIERS = (
    "builds",
    "native_libs",
    "emitted_code",
    "isl_verdicts",
    "checked_kernels",
    "compiler_checks",
    "isa_simd",
    "blas_sweep",
)

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_OFF_TOKENS = frozenset({"0", "false", "no", "off", "none", "unlimited"})

#: Lazily touch file mtimes at most once per interval to avoid thrashing mtime.
_TOUCH_INTERVAL_S = 60.0

#: Trigger a bounded LRU sweep every N writes (or when an entry is large).
_SWEEP_EVERY_WRITES = 32

#: In-process memory caches (bounded LRU) for fast repeat lookups.
_MEM_CAPACITY = 1024
_LOCK = threading.Lock()
_EMITTED_MEM: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_ISL_MEM: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_COMPILER_ID_CACHE: dict[tuple[str, str, int, int], tuple[str, str, int, int]] = {}
_ISL_ENV_CACHE: dict[str, Any] = {}
_WARNED_DIRS: set[str] = set()
_WRITE_COUNTER = 0

_SESSION_STATS: dict[str, dict[str, int]] = {
    "native_libs": {"hits": 0, "misses": 0, "writes": 0},
    "emitted_code": {"hits": 0, "misses": 0, "writes": 0},
    "isl_verdicts": {"hits": 0, "misses": 0, "writes": 0},
    "checked_kernels": {"hits": 0, "misses": 0, "writes": 0},
}


class UnsafeDiskCache(UserWarning):
    """The disk cache directory is writable by other users, so loopty skips it."""


# {{{ Configuration & safety helpers


def is_disabled() -> bool:
    """Return ``True`` when persistent disk caching is explicitly disabled."""
    flag = os.environ.get(ENV_NO_DISK_CACHE, "").strip().lower()
    if flag in _TRUE_TOKENS:
        return True
    named = os.environ.get(ENV_CACHE_DIR, "").strip().lower()
    return named in ("off", "0")


def cache_root() -> Path | None:
    """Return the root directory for Loopty's persistent disk cache, or ``None``."""
    if is_disabled():
        return None
    named = os.environ.get(ENV_CACHE_DIR, "").strip()
    if named:
        return Path(named).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    return Path(base).expanduser() / "loopty"


def max_cache_bytes() -> int | None:
    """Return the configured maximum cache size in bytes, or ``None`` if uncapped."""
    raw = os.environ.get(ENV_CACHE_MAX_MB, "").strip()
    if not raw:
        return int(DEFAULT_MAX_MB * 1024 * 1024)
    if raw.lower() in _OFF_TOKENS:
        return None
    try:
        mb = float(raw)
    except ValueError:
        return int(DEFAULT_MAX_MB * 1024 * 1024)
    if mb <= 0:
        return None
    return max(1, int(mb * 1024 * 1024))


def _owner_problem(st: os.stat_result) -> str | None:
    """Return why a stat result is not owned exclusively by this user, or ``None``."""
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return None
    if st.st_uid != getuid():
        return "belongs to another user"
    if st.st_mode & 0o022:
        return "may be written by other users"
    return None


def _warn_unsafe(where: Path, why: str) -> None:
    key = str(where)
    with _LOCK:
        if key in _WARNED_DIRS:
            return
        _WARNED_DIRS.add(key)
    warnings.warn(
        f"loopty skips persistent disk cache in {where}: {why}. "
        f"Fix permissions (chmod 700 {where}), set {ENV_CACHE_DIR} to a private "
        f"directory, or set {ENV_NO_DISK_CACHE}=1.",
        UnsafeDiskCache,
        stacklevel=3,
    )


def _check_safe_dir(where: Path, *, create: bool = False) -> Path | None:
    """Verify ``where`` is a private directory owned by the current user."""
    if create:
        try:
            where.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            return None
    try:
        st = os.stat(where)
    except OSError:
        return None
    why = _owner_problem(st)
    if why is not None:
        _warn_unsafe(where, f"the directory {why}")
        return None
    return where


def _safe_tier_dir(
    tier: str, *, shard: str | None = None, create: bool = False
) -> Path | None:
    root = cache_root()
    if root is None:
        return None
    if create:
        if _check_safe_dir(root, create=True) is None:
            return None
        tier_dir = _check_safe_dir(root / tier, create=True)
        if tier_dir is None:
            return None
        if shard is not None:
            return _check_safe_dir(tier_dir / shard, create=True)
        return tier_dir
    if _check_safe_dir(root, create=False) is None:
        return None
    tier_dir = _check_safe_dir(root / tier, create=False)
    if tier_dir is None:
        return None
    return tier_dir / shard if shard is not None else tier_dir


def private_dir(tier: str) -> Path:
    """Where compiled files of ``tier`` are kept and loaded from.

    With the cache off, or where other users can write to it, this is a directory of
    the process. It is never a place in ``/tmp`` whose name is known: a library that
    somebody else put there would be loaded.
    """
    return _safe_tier_dir(tier, create=True) or own_directory()


@cache
def own_directory() -> Path:
    """A new directory that only this process knows, removed when it ends."""
    made, owner = tempfile.mkdtemp(prefix="loopty-"), os.getpid()

    def remove() -> None:
        if os.getpid() == owner:  # and not a fork of it
            shutil.rmtree(made, ignore_errors=True)

    atexit.register(remove)
    return Path(made)


def _touch_lazy(path: Path, st: os.stat_result) -> None:
    """Refresh mtime for LRU tracking without disturbing recent timestamps."""
    if (time.time() - st.st_mtime) > _TOUCH_INTERVAL_S:
        try:
            os.utime(path, None)
        except OSError:
            pass


def _atomic_write_bytes(dest: Path, data: bytes, *, mode: int = 0o600) -> bool:
    """Atomically write ``data`` to ``dest`` via same-directory temp file."""
    parent = dest.parent
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=parent, prefix=f".{dest.stem[:12]}-", suffix=".tmp"
        )
    except OSError:
        return False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
        try:
            os.chmod(tmp_name, mode)
        except OSError:
            pass
        os.replace(tmp_name, dest)
    except Exception:  # noqa: BLE001 - cache writes must never break compilation
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        return False
    return True


def _atomic_copy_file(src: Path, dest: Path, *, mode: int = 0o700) -> bool:
    """Atomically copy ``src`` to ``dest`` via same-directory temp file."""
    parent = dest.parent
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=parent, prefix=f".{dest.stem[:12]}-", suffix=".tmp"
        )
    except OSError:
        return False
    try:
        with src.open("rb") as reader, os.fdopen(fd, "wb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
            writer.flush()
        try:
            os.chmod(tmp_name, mode)
        except OSError:
            pass
        os.replace(tmp_name, dest)
    except Exception:  # noqa: BLE001 - cache writes must never break compilation
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        return False
    return True


def _record_stat(tier: str, field: str) -> None:
    with _LOCK:
        _SESSION_STATS[tier][field] += 1


def _maybe_evict_after_write(written_bytes: int) -> None:
    global _WRITE_COUNTER
    limit = max_cache_bytes()
    if limit is None:
        return
    should_sweep = False
    with _LOCK:
        _WRITE_COUNTER += 1
        if _WRITE_COUNTER >= _SWEEP_EVERY_WRITES or written_bytes >= max(
            1, limit // 8
        ):
            _WRITE_COUNTER = 0
            should_sweep = True
    if should_sweep:
        evict_lru(limit)


# }}}


# {{{ Fingerprinting helpers


def _hash_payload(payload: Any) -> str:
    """Stable BLAKE2b-24 hex digest of a JSON-serializable canonical payload."""
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=24).hexdigest()


def python_abi_fingerprint() -> tuple[str, str, str, str]:
    """Return ``(platform, machine, ext_suffix, py_major_minor)``."""
    return (
        sys.platform,
        platform.machine(),
        sysconfig.get_config_var("EXT_SUFFIX") or "",
        f"{sys.version_info.major}.{sys.version_info.minor}",
    )


def _starts_another(path: str) -> bool:
    """Whether a compiler's file stays the same when the compiler is updated.

    A script, ``ccache`` and the like, and the compilers in ``/usr/bin`` on macOS
    start another program, which can be replaced behind them.
    """
    real = os.path.realpath(path)
    if os.path.basename(real).startswith(("ccache", "sccache", "distcc", "icecc")):
        return True
    if sys.platform == "darwin" and real.startswith("/usr/bin/"):
        return True
    try:
        with open(real, "rb") as file:
            return file.read(2) == b"#!"
    except OSError:
        return False


def compiler_identity(cc: str) -> tuple[str, str, int, int]:
    """Return ``(resolved_path, version_line, binary_size, binary_mtime_ns)``."""
    resolved = shutil.which(cc) or cc
    size = 0
    mtime_ns = 0
    try:
        st = os.stat(resolved)
        size = st.st_size
        mtime_ns = st.st_mtime_ns
    except OSError:
        pass
    cache_key = (cc, resolved, size, mtime_ns)
    with _LOCK:
        cached = _COMPILER_ID_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Fast on-disk lookup keyed by exact binary (path, size, mtime_ns) to avoid
    # spawning ``cc --version`` on every warm process startup.
    disk_key = f"{resolved}|{size}|{mtime_ns}"
    changes_unseen = _starts_another(resolved)
    tier_dir = None if changes_unseen else _safe_tier_dir("native_libs", create=False)
    comp_file = (tier_dir / ".compilers.json") if tier_dir is not None else None
    if comp_file is not None and size > 0:
        try:
            comp_map = json.loads(comp_file.read_text(encoding="utf-8"))
            if isinstance(comp_map, dict) and isinstance(comp_map.get(disk_key), str):
                ident = (resolved, comp_map[disk_key], size, mtime_ns)
                with _LOCK:
                    if len(_COMPILER_ID_CACHE) >= 64:
                        _COMPILER_ID_CACHE.clear()
                    _COMPILER_ID_CACHE[cache_key] = ident
                return ident
        except Exception:  # noqa: BLE001
            pass

    version_line = ""
    try:
        # Use Popen directly so tests spying on subprocess.run for compiler
        # invocations do not observe the cache's compiler-version probe.
        proc = subprocess.Popen(
            [resolved, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, stderr = proc.communicate(timeout=5)
        text = (stdout or stderr or "").strip()
        if text:
            version_line = text.splitlines()[0].strip()
    except Exception:  # noqa: BLE001 - fallback to path+stat identity
        version_line = ""
    ident = (resolved, version_line, size, mtime_ns)
    with _LOCK:
        if len(_COMPILER_ID_CACHE) >= 64:
            _COMPILER_ID_CACHE.clear()
        _COMPILER_ID_CACHE[cache_key] = ident
    if version_line and size > 0 and not changes_unseen:
        out_dir = _safe_tier_dir("native_libs", create=True)
        if out_dir is not None:
            cpath = out_dir / ".compilers.json"
            existing: dict[str, str] = {}
            try:
                loaded = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = {
                        str(k): str(v) for k, v in list(loaded.items())[-32:]
                    }
            except Exception:  # noqa: BLE001
                existing = {}
            existing[disk_key] = version_line
            _atomic_write_bytes(
                cpath,
                json.dumps(existing, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                ),
                mode=0o600,
            )
    return ident


def native_lib_key(
    *,
    cc: str,
    c_source: str,
    cflags: Sequence[str] = (),
    ldflags: Sequence[str] = (),
    libraries: Sequence[str] = (),
    library_dirs: Sequence[str] = (),
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    undefines: Sequence[str] = (),
    fn_name: str = "",
    debug: bool = False,
    source_suffix: str = "c",
    kind: str = "native_so",
    extra: Any = None,
) -> str:
    """Compute a content-addressed key for a compiled native or Wasm binary."""
    src_digest = hashlib.blake2b(
        c_source.encode("utf-8"), digest_size=24
    ).hexdigest()
    payload = {
        "v": CACHE_FORMAT_VERSION,
        "kind": kind,
        "abi": python_abi_fingerprint(),
        "compiler": compiler_identity(cc),
        "cflags": list(cflags),
        "ldflags": list(ldflags),
        "libraries": list(libraries),
        "library_dirs": list(library_dirs),
        "include_dirs": list(include_dirs),
        "defines": list(defines),
        "undefines": list(undefines),
        "fn_name": fn_name,
        "debug": bool(debug),
        "source_suffix": source_suffix,
        "src": src_digest,
        "extra": extra,
    }
    return _hash_payload(payload)


def emitted_code_key(
    term: Any,
    target: str,
    *,
    step_texts: Sequence[str] = (),
    layouts: Any = None,
    assumptions: Sequence[Any] = (),
    scoped_memory: Any = None,
    math_policy: Any = None,
    extra: Any = None,
) -> str | None:
    """Compute a content-addressed key for emitted target source code.

    Returns ``None`` when disk caching is disabled, sources changed mid-process,
    or the term/options cannot be canonically digested.
    """
    if cache_root() is None:
        return None
    from loopty.backends import build_cache

    try:
        versions = build_cache._versions()
        if versions is None:
            return None
        v_digest = build_cache._CODE.get("versions_digest")
        if (
            v_digest is None
            or build_cache._CODE.get("versions_digest_src") is not versions
        ):
            v_digest = build_cache._stream(versions)
            build_cache._CODE["versions_digest"] = v_digest
            build_cache._CODE["versions_digest_src"] = versions
        t_digest = build_cache._term_digest_bytes(term)
        if t_digest is None:
            return None
        library = build_cache._library()
        loopy_target = build_cache._target(target)
        # Assumptions may contain pymbolic expressions; repr() + type names are
        # deterministic across processes and capture exact AST structure.
        assump_canon = tuple(
            (type(a).__qualname__, repr(a)) for a in assumptions
        )
        layouts_canon = (
            dict(sorted(layouts.items())) if isinstance(layouts, dict) else layouts
        )
        scoped_canon = (
            tuple(sorted(scoped_memory.items()))
            if isinstance(scoped_memory, dict)
            else scoped_memory
        )
        digest = build_cache.digest(
            "emitted_code",
            CACHE_FORMAT_VERSION,
            t_digest,
            target,
            loopy_target,
            tuple(step_texts),
            layouts_canon,
            assump_canon,
            scoped_canon,
            math_policy,
            library,
            v_digest,
            extra,
        )
        return digest
    except Exception:  # noqa: BLE001 - unhashable objects cleanly skip cache
        return None


def _isl_judges() -> tuple[Path, ...]:
    """The files whose code gives a verdict that is kept."""
    verify = Path(__file__).resolve().parents[1] / "verify"
    return (
        verify / "oracle.py",
        verify / "isl_quota.py",
        *sorted((verify / "isl_fastpaths").glob("*.py")),
    )


def _signatures(paths: Sequence[Path]) -> tuple[tuple[int, int], ...]:
    """The size and the time of each file; :class:`OSError` where one is gone."""
    return tuple((st.st_size, st.st_mtime_ns) for st in map(os.stat, paths))


def _isl_env_fingerprint() -> tuple[Any, ...] | None:
    """Return ``(format_v, islpy_version, judges_digest)``, or ``None`` if edited."""
    now = time.monotonic()
    with _LOCK:
        cached = _ISL_ENV_CACHE.get("fp")
        judges: tuple[Path, ...] | None = _ISL_ENV_CACHE.get("judges")
        kept: tuple[tuple[int, int], ...] | None = _ISL_ENV_CACHE.get("signatures")
        checked_at: float = _ISL_ENV_CACHE.get("checked_at", 0.0)
        if cached is not None and (now - checked_at) < 5.0:
            return cached
        if cached is not None and judges is not None:
            try:
                if _signatures(judges) == kept:
                    _ISL_ENV_CACHE["checked_at"] = now
                    return cached
            except OSError:
                pass
            return None

    import importlib.metadata

    import loopty

    try:
        isl_ver = importlib.metadata.version("islpy")
    except Exception:  # noqa: BLE001
        try:
            import islpy

            isl_ver = getattr(islpy, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            isl_ver = "unknown"

    judges = _isl_judges()
    digest = hashlib.blake2b(digest_size=16)
    try:
        signatures = _signatures(judges)
        imported = getattr(loopty, "_IMPORTED_NS", None)
        if imported is not None and any(
            time_ns > imported for _, time_ns in signatures
        ):
            return None
        for path in judges:
            text = path.read_bytes()
            digest.update(f"{path.name}:{len(text)}:".encode())
            digest.update(text)
    except OSError:
        return None

    fp = (CACHE_FORMAT_VERSION, str(isl_ver), digest.hexdigest())
    with _LOCK:
        _ISL_ENV_CACHE["fp"] = fp
        _ISL_ENV_CACHE["judges"] = judges
        _ISL_ENV_CACHE["signatures"] = signatures
        _ISL_ENV_CACHE["checked_at"] = now
    return fp


def isl_verdict_key(op: str, canonical_inputs: Sequence[str]) -> str | None:
    """Compute a content-addressed key for a pure-math ISL oracle verdict."""
    if cache_root() is None:
        return None
    env_fp = _isl_env_fingerprint()
    if env_fp is None:
        return None
    return _hash_payload(
        {
            "env": list(env_fp),
            "op": op,
            "in": list(canonical_inputs),
        }
    )


# }}}


# {{{ Tier 1: Compiled native libraries (.so/.dylib/.dll) & Wasm binaries


def _has_valid_shared_lib_magic(path: Path) -> bool:
    """Verify the first 4 bytes look like an ELF, Mach-O, or PE shared library."""
    try:
        with path.open("rb") as f:
            head = f.read(4)
    except OSError:
        return False
    if len(head) < 4:
        return False
    if sys.platform.startswith("linux"):
        return head == b"\x7fELF"
    if sys.platform == "darwin":
        return head in (
            b"\xcf\xfa\xed\xfe",
            b"\xce\xfa\xed\xfe",
            b"\xfe\xed\xfa\xcf",
            b"\xfe\xed\xfa\xce",
            b"\xca\xfe\xba\xbe",
            b"\xbe\xba\xfe\xca",
        )
    if sys.platform == "win32":
        return head[:2] == b"MZ"
    return True


def get_native_lib(key: str, *, suffix: str = ".so") -> Path | None:
    """Return the owner-safe cached shared library path for ``key``, or ``None``."""
    tier_dir = _safe_tier_dir("native_libs", create=False)
    if tier_dir is None:
        return None
    path = tier_dir / f"{key}{suffix}"
    try:
        st = os.stat(path)
    except OSError:
        _record_stat("native_libs", "misses")
        return None
    if (
        st.st_size == 0
        or _owner_problem(st) is not None
        or not _has_valid_shared_lib_magic(path)
    ):
        _record_stat("native_libs", "misses")
        return None
    _touch_lazy(path, st)
    _record_stat("native_libs", "hits")
    return path


def put_native_lib(
    key: str,
    src_path: Path,
    *,
    suffix: str = ".so",
    meta: dict[str, Any] | None = None,
) -> Path | None:
    """Atomically store a compiled shared library in the persistent disk cache."""
    tier_dir = _safe_tier_dir("native_libs", create=True)
    if tier_dir is None:
        return None
    dest = tier_dir / f"{key}{suffix}"
    if not _atomic_copy_file(Path(src_path), dest, mode=0o700):
        return None
    written = 0
    try:
        written = dest.stat().st_size
    except OSError:
        pass
    if meta is not None:
        meta_payload = {"v": CACHE_FORMAT_VERSION, "key": key, **meta}
        meta_bytes = json.dumps(
            meta_payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        _atomic_write_bytes(tier_dir / f"{key}.meta.json", meta_bytes, mode=0o600)
        written += len(meta_bytes)
    _record_stat("native_libs", "writes")
    _maybe_evict_after_write(written)
    return dest


def get_wasm_bytes(key: str) -> tuple[bytes, str] | None:
    """Return cached ``(wasm_bytes, toolchain_kind)`` for ``key``, or ``None``."""
    tier_dir = _safe_tier_dir("native_libs", create=False)
    if tier_dir is None:
        return None
    wasm_path = tier_dir / f"{key}.wasm"
    meta_path = tier_dir / f"{key}.meta.json"
    try:
        st = os.stat(wasm_path)
        if st.st_size == 0 or _owner_problem(st) is not None:
            _record_stat("native_libs", "misses")
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("v") != CACHE_FORMAT_VERSION or meta.get("key") != key:
            _record_stat("native_libs", "misses")
            return None
        tc_kind = str(meta.get("toolchain", ""))
        data = wasm_path.read_bytes()
    except Exception:  # noqa: BLE001 - corrupt entry treated as miss
        _record_stat("native_libs", "misses")
        return None
    _touch_lazy(wasm_path, st)
    _record_stat("native_libs", "hits")
    return data, tc_kind


def put_wasm_bytes(key: str, wasm_bytes: bytes, toolchain_kind: str) -> bool:
    """Atomically store compiled ``.wasm`` bytes in the persistent disk cache."""
    tier_dir = _safe_tier_dir("native_libs", create=True)
    if tier_dir is None:
        return False
    wasm_path = tier_dir / f"{key}.wasm"
    meta_path = tier_dir / f"{key}.meta.json"
    meta_bytes = json.dumps(
        {"v": CACHE_FORMAT_VERSION, "key": key, "toolchain": toolchain_kind},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    ok = _atomic_write_bytes(wasm_path, wasm_bytes, mode=0o600) and _atomic_write_bytes(
        meta_path, meta_bytes, mode=0o600
    )
    if ok:
        _record_stat("native_libs", "writes")
        _maybe_evict_after_write(len(wasm_bytes) + len(meta_bytes))
    return ok


# }}}


# {{{ Tier 2: Lowered / emitted target code


def get_emitted_code(key: str) -> dict[str, Any] | None:
    """Return cached emitted-code payload for ``key``, or ``None``."""
    root = cache_root()
    if root is None:
        return None
    mem_key = (str(root), key)
    with _LOCK:
        hit = _EMITTED_MEM.get(mem_key)
        if hit is not None:
            _EMITTED_MEM.move_to_end(mem_key)
            _SESSION_STATS["emitted_code"]["hits"] += 1
            return hit

    shard_dir = _safe_tier_dir("emitted_code", shard=key[:2], create=False)
    if shard_dir is None:
        return None
    path = shard_dir / f"{key}.json"
    try:
        st = os.stat(path)
        if _owner_problem(st) is not None:
            _record_stat("emitted_code", "misses")
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - missing or corrupt entry is a clean miss
        _record_stat("emitted_code", "misses")
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("v") != CACHE_FORMAT_VERSION
        or payload.get("key") != key
        or not isinstance(payload.get("code"), str)
    ):
        _record_stat("emitted_code", "misses")
        return None
    _touch_lazy(path, st)
    with _LOCK:
        if len(_EMITTED_MEM) >= _MEM_CAPACITY:
            _EMITTED_MEM.popitem(last=False)
        _EMITTED_MEM[mem_key] = payload
        _SESSION_STATS["emitted_code"]["hits"] += 1
    return payload


def put_emitted_code(
    key: str,
    code: str,
    *,
    target: str = "",
    buildable: tuple[bool, str | None] | None = None,
    meta: dict[str, Any] | None = None,
) -> bool:
    """Atomically store emitted target source code in the persistent disk cache."""
    root = cache_root()
    if root is None:
        return False
    shard_dir = _safe_tier_dir("emitted_code", shard=key[:2], create=True)
    if shard_dir is None:
        return False
    payload: dict[str, Any] = {
        "v": CACHE_FORMAT_VERSION,
        "key": key,
        "target": target,
        "code": code,
    }
    if buildable is not None:
        payload["buildable"] = [bool(buildable[0]), buildable[1]]
    if meta:
        payload["meta"] = meta
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if not _atomic_write_bytes(shard_dir / f"{key}.json", raw, mode=0o600):
        return False
    mem_key = (str(root), key)
    with _LOCK:
        if len(_EMITTED_MEM) >= _MEM_CAPACITY:
            _EMITTED_MEM.popitem(last=False)
        _EMITTED_MEM[mem_key] = payload
        _SESSION_STATS["emitted_code"]["writes"] += 1
    _maybe_evict_after_write(len(raw))
    return True


# }}}


# {{{ Tier 3: Pure-math ISL oracle verdicts


def _encode_witness(witness: Any) -> tuple[str, Any]:
    """Encode an ISL witness (``None``, point tuple, or pair of point tuples)."""
    if witness is None:
        return "none", None
    if (
        isinstance(witness, tuple)
        and len(witness) == 2
        and all(isinstance(part, tuple) for part in witness)
    ):
        return "pair", [[int(c) for c in witness[0]], [int(c) for c in witness[1]]]
    if isinstance(witness, tuple):
        return "point", [int(c) for c in witness]
    raise TypeError(f"unencodable witness: {type(witness).__name__}")


def _decode_witness(kind: str, raw: Any) -> Any:
    if kind == "none":
        return None
    if kind == "point" and isinstance(raw, list):
        return tuple(int(c) for c in raw)
    if kind == "pair" and isinstance(raw, list) and len(raw) == 2:
        return (tuple(int(c) for c in raw[0]), tuple(int(c) for c in raw[1]))
    raise ValueError(f"invalid witness encoding: {kind!r}")


def get_isl_verdict(key: str) -> dict[str, Any] | None:
    """Return cached pure-math ISL verdict dict for ``key``, or ``None``."""
    root = cache_root()
    if root is None:
        return None
    mem_key = (str(root), key)
    with _LOCK:
        hit = _ISL_MEM.get(mem_key)
        if hit is not None:
            _ISL_MEM.move_to_end(mem_key)
            _SESSION_STATS["isl_verdicts"]["hits"] += 1
            return hit

    shard_dir = _safe_tier_dir("isl_verdicts", shard=key[:2], create=False)
    if shard_dir is None:
        return None
    path = shard_dir / f"{key}.json"
    try:
        st = os.stat(path)
        if _owner_problem(st) is not None:
            _record_stat("isl_verdicts", "misses")
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("v") != CACHE_FORMAT_VERSION
            or payload.get("key") != key
            or not isinstance(payload.get("ok"), bool)
        ):
            _record_stat("isl_verdicts", "misses")
            return None
        witness = _decode_witness(
            str(payload.get("wk", "none")), payload.get("w")
        )
        raw_params = payload.get("p")
        params = (
            {str(k): int(v) for k, v in raw_params.items()}
            if isinstance(raw_params, dict)
            else None
        )
        decoded = {
            "ok": payload["ok"],
            "witness": witness,
            "detail": str(payload.get("d", "")),
            "parameters": params,
        }
    except Exception:  # noqa: BLE001 - missing or corrupt entry is a clean miss
        _record_stat("isl_verdicts", "misses")
        return None
    _touch_lazy(path, st)
    with _LOCK:
        if len(_ISL_MEM) >= _MEM_CAPACITY:
            _ISL_MEM.popitem(last=False)
        _ISL_MEM[mem_key] = decoded
        _SESSION_STATS["isl_verdicts"]["hits"] += 1
    return decoded


def put_isl_verdict(
    key: str,
    *,
    ok: bool,
    witness: Any = None,
    detail: str = "",
    parameters: dict[str, int] | None = None,
) -> bool:
    """Atomically store an exact ISL decision (discharged or refuted) on disk."""
    root = cache_root()
    if root is None:
        return False
    shard_dir = _safe_tier_dir("isl_verdicts", shard=key[:2], create=True)
    if shard_dir is None:
        return False
    try:
        wk, w_enc = _encode_witness(witness)
    except (TypeError, ValueError):
        return False
    params_enc = (
        {str(k): int(v) for k, v in parameters.items()}
        if parameters is not None
        else None
    )
    payload = {
        "v": CACHE_FORMAT_VERSION,
        "key": key,
        "ok": bool(ok),
        "wk": wk,
        "w": w_enc,
        "d": str(detail),
        "p": params_enc,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if not _atomic_write_bytes(shard_dir / f"{key}.json", raw, mode=0o600):
        return False
    decoded = {
        "ok": bool(ok),
        "witness": witness,
        "detail": str(detail),
        "parameters": params_enc,
    }
    mem_key = (str(root), key)
    with _LOCK:
        if len(_ISL_MEM) >= _MEM_CAPACITY:
            _ISL_MEM.popitem(last=False)
        _ISL_MEM[mem_key] = decoded
        _SESSION_STATS["isl_verdicts"]["writes"] += 1
    _maybe_evict_after_write(len(raw))
    return True


# }}}


# {{{ Tier 4: Checked kernels


def get_checked_kernel(key: str) -> bytes | None:
    """The bytes kept for ``key``, whole and by this user alone; or ``None``."""
    tier_dir = _safe_tier_dir("checked_kernels", create=False)
    data = None
    if tier_dir is not None:
        path = tier_dir / f"{key}.kernel"
        try:
            with path.open("rb") as handle:
                st = os.fstat(handle.fileno())
                if _owner_problem(st) is None:
                    head, _, data = handle.read().partition(b"\n")
                    if head != _checked_kernel_head(key, data):
                        data = None
        except OSError:
            data = None
        if data is not None:
            _touch_lazy(path, st)
    _record_stat("checked_kernels", "misses" if data is None else "hits")
    return data


def put_checked_kernel(key: str, data: bytes) -> bool:
    """Keep ``data`` for ``key``, with a digest that shows a damaged file."""
    tier_dir = _safe_tier_dir("checked_kernels", create=True)
    if tier_dir is None:
        return False
    whole = _checked_kernel_head(key, data) + b"\n" + data
    if not _atomic_write_bytes(tier_dir / f"{key}.kernel", whole, mode=0o600):
        return False
    _record_stat("checked_kernels", "writes")
    _maybe_evict_after_write(len(whole))
    return True


def _checked_kernel_head(key: str, data: bytes) -> bytes:
    digest = hashlib.blake2b(data, digest_size=24).hexdigest()
    return f"loopty kernel {CACHE_FORMAT_VERSION} {key} {digest}".encode()


# }}}


# {{{ LRU eviction, inspection stats & clear helpers


def _iter_cache_entries(root: Path) -> list[tuple[int, int, str, list[Path]]]:
    """Return ``(mtime_ns, total_bytes, tier, paths)`` units across all tiers.

    A native library and its ``.meta.json`` sidecar are grouped into a single
    eviction unit so eviction never leaves dangling metadata.
    """
    units: list[tuple[int, int, str, list[Path]]] = []
    stale_cutoff = time.time() - 3600.0
    for tier in TIERS:
        tier_dir = root / tier
        if not tier_dir.is_dir():
            continue
        if tier == "native_libs":
            grouped: dict[str, list[Path]] = {}
            for dirpath, _dirnames, filenames in os.walk(tier_dir):
                for fname in filenames:
                    fpath = Path(dirpath) / fname
                    if fname.startswith(".") and fname.endswith((".tmp", ".part")):
                        try:
                            if fpath.stat().st_mtime < stale_cutoff:
                                fpath.unlink(missing_ok=True)
                        except OSError:
                            pass
                        continue
                    if fname == ".compilers.json":
                        continue
                    stem = (
                        fname[:-10]
                        if fname.endswith(".meta.json")
                        else fname.rsplit(".", 1)[0]
                    )
                    grouped.setdefault(stem, []).append(fpath)
            for paths in grouped.values():
                size = 0
                newest_mtime = 0
                alive: list[Path] = []
                for p in paths:
                    try:
                        st = os.stat(p)
                    except OSError:
                        continue
                    size += st.st_size
                    if st.st_mtime_ns > newest_mtime:
                        newest_mtime = st.st_mtime_ns
                    alive.append(p)
                if alive:
                    units.append((newest_mtime, size, tier, alive))
        else:
            for dirpath, _dirnames, filenames in os.walk(tier_dir):
                for fname in filenames:
                    fpath = Path(dirpath) / fname
                    if fname.startswith(".") and fname.endswith((".tmp", ".part")):
                        try:
                            if fpath.stat().st_mtime < stale_cutoff:
                                fpath.unlink(missing_ok=True)
                        except OSError:
                            pass
                        continue
                    try:
                        st = os.stat(fpath)
                    except OSError:
                        continue
                    units.append((st.st_mtime_ns, st.st_size, tier, [fpath]))
    return units


def evict_lru(max_bytes: int | None = None) -> dict[str, int]:
    """Evict oldest cache entries until total footprint is within ``max_bytes``."""
    root = cache_root()
    if root is None or not root.is_dir():
        return {"evicted_entries": 0, "freed_bytes": 0, "remaining_bytes": 0}
    limit = max_cache_bytes() if max_bytes is None else max_bytes
    units = _iter_cache_entries(root)
    total = sum(size for _mtime, size, _tier, _paths in units)
    if limit is None or total <= limit:
        return {"evicted_entries": 0, "freed_bytes": 0, "remaining_bytes": total}

    # Apply 15% hysteresis for large caches so eviction doesn't thrash every write.
    target = int(limit * 0.85) if limit >= 65536 else limit
    units.sort(key=lambda item: (item[0], str(item[3][0])))
    evicted_entries = 0
    freed_bytes = 0
    for _mtime, size, _tier, paths in units:
        if total <= target:
            break
        removed_any = False
        for p in paths:
            try:
                p.unlink()
                removed_any = True
            except FileNotFoundError:
                pass
            except OSError:
                pass
        if removed_any:
            evicted_entries += 1
            freed_bytes += size
            total = max(0, total - size)
    return {
        "evicted_entries": evicted_entries,
        "freed_bytes": freed_bytes,
        "remaining_bytes": total,
    }


def disk_cache_stats() -> dict[str, Any]:
    """Return on-disk sizes, entry counts, and in-process hit/miss stats."""
    root = cache_root()
    enabled = root is not None
    by_tier: dict[str, dict[str, int]] = {
        tier: {"entries": 0, "bytes": 0} for tier in TIERS
    }
    total_bytes = 0
    total_entries = 0
    if root is not None and root.is_dir():
        for _mtime, size, tier, _paths in _iter_cache_entries(root):
            by_tier[tier]["entries"] += 1
            by_tier[tier]["bytes"] += size
            total_entries += 1
            total_bytes += size
    with _LOCK:
        session = {tier: dict(counts) for tier, counts in _SESSION_STATS.items()}
    return {
        "enabled": enabled,
        "root": str(root) if root is not None else None,
        "max_bytes": max_cache_bytes(),
        "total_bytes": total_bytes,
        "total_entries": total_entries,
        "tiers": by_tier,
        "session": session,
    }


def clear_disk_cache(*, tiers: Sequence[str] | None = None) -> dict[str, Any]:
    """Remove cached entries on disk and in process memory across ``tiers``."""
    selected = tuple(TIERS if tiers is None else tiers)
    unknown = [t for t in selected if t not in TIERS]
    if unknown:
        raise ValueError(
            f"unknown cache tier(s): {', '.join(unknown)}; expected subset of {TIERS}"
        )
    root = cache_root()
    removed_files = 0
    freed_bytes = 0
    by_tier: dict[str, int] = {t: 0 for t in selected}

    with _LOCK:
        if "emitted_code" in selected:
            _EMITTED_MEM.clear()
        if "isl_verdicts" in selected:
            _ISL_MEM.clear()

    if "builds" in selected:
        try:
            from loopty.backends import build_cache

            build_cache._MEMORY_CACHE.clear()
        except Exception:  # noqa: BLE001
            pass

    if root is not None and root.is_dir():
        for tier in selected:
            tier_dir = root / tier
            if not tier_dir.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(tier_dir, topdown=False):
                for fname in filenames:
                    fpath = Path(dirpath) / fname
                    try:
                        size = fpath.stat().st_size
                        fpath.unlink()
                        removed_files += 1
                        freed_bytes += size
                        by_tier[tier] += 1
                    except OSError:
                        pass
                dpath = Path(dirpath)
                if dpath != tier_dir:
                    try:
                        dpath.rmdir()
                    except OSError:
                        pass

    return {
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
        "by_tier": by_tier,
    }


def reset_disk_cache_session_stats() -> None:
    """Zero in-process hit/miss/write telemetry counters."""
    with _LOCK:
        for counts in _SESSION_STATS.values():
            for k in counts:
                counts[k] = 0


# }}}


def add_parser(verbs: Any) -> None:
    """Register ``cache`` among the verbs of the ``loopty`` command."""
    cache_p = verbs.add_parser(
        "cache",
        help="inspect or clear Loopty's persistent on-disk cache",
    )
    cache_sub = cache_p.add_subparsers(dest="cache_action")
    cache_stats_p = cache_sub.add_parser(
        "stats", help="show persistent disk cache location, sizes, and entry counts"
    )
    cache_stats_p.add_argument(
        "--json", action="store_true", help="print stats as JSON"
    )
    cache_clear_p = cache_sub.add_parser(
        "clear", help="remove cached binaries, emitted code, ISL verdicts, and builds"
    )
    cache_clear_p.add_argument(
        "--tier",
        action="append",
        choices=(
            "builds", "native_libs", "emitted_code", "isl_verdicts",
            "checked_kernels", "compiler_checks", "isa_simd", "blas_sweep",
        ),
        default=None,
        help="specific tier(s) to clear (repeatable; default: all tiers)",
    )
    cache_clear_p.add_argument(
        "--json", action="store_true", help="print clear summary as JSON"
    )
