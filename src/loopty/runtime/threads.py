# SPDX-License-Identifier: MIT
"""OpenMP thread-count control (``set_num_threads`` / ``get_num_threads``).

Calls ``omp_set_num_threads`` / ``omp_get_max_threads`` via ``ctypes`` on the
active host OpenMP runtime (``libgomp``, ``libomp``, or ``libiomp5``) with safe
library discovery (including ``cc -print-file-name`` and ``/proc/self/maps``
fallbacks on Linux/NixOS) and a clean fallback counter when no OpenMP runtime
library is installed.

Can be used either imperatively::

    loopty.runtime.set_num_threads(4)

or as a restoring context manager::

    with loopty.runtime.set_num_threads(4):
        ...
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "NumThreadsGuard",
    "OpenMPRuntimeInfo",
    "get_num_threads",
    "num_threads",
    "openmp_runtime_info",
    "set_num_threads",
]

_LOCK = threading.RLock()
_OMP_HANDLE: tuple[ctypes.CDLL | None, str | None] | None = None
_FALLBACK_THREADS: int | None = None


@dataclass(frozen=True)
class OpenMPRuntimeInfo:
    """Introspection snapshot of the discovered host OpenMP runtime."""

    available: bool
    library: str | None
    num_threads: int


class NumThreadsGuard:
    """Return value and context manager for :func:`set_num_threads`.

    Applying :func:`set_num_threads` takes effect immediately; using the
    returned guard in a ``with`` block restores :attr:`previous` on exit.
    """

    __slots__ = ("_restored", "current", "previous")

    def __init__(self, *, previous: int, current: int) -> None:
        self.previous = int(previous)
        self.current = int(current)
        self._restored = False

    def __int__(self) -> int:
        return self.current

    def __enter__(self) -> NumThreadsGuard:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore()

    def restore(self) -> None:
        """Restore the thread count active prior to :func:`set_num_threads`."""
        if not self._restored:
            self._restored = True
            _apply_num_threads(self.previous)

    def __repr__(self) -> str:
        return (
            f"NumThreadsGuard(current={self.current}, previous={self.previous})"
        )


def _has_omp_symbols(lib: ctypes.CDLL) -> bool:
    return hasattr(lib, "omp_set_num_threads") and hasattr(lib, "omp_get_max_threads")


def _configure_omp_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.omp_set_num_threads.argtypes = [ctypes.c_int]
    lib.omp_set_num_threads.restype = None
    lib.omp_get_max_threads.argtypes = []
    lib.omp_get_max_threads.restype = ctypes.c_int
    return lib


def _candidate_library_names() -> list[str]:
    names: list[str] = []
    if sys.platform == "darwin":
        names.extend(("libomp.dylib", "libiomp5.dylib", "libgomp.1.dylib"))
    elif sys.platform == "win32":
        names.extend(("libiomp5md.dll", "libomp.dll", "vcomp140.dll", "libgomp-1.dll"))
    else:
        names.extend(
            ("libgomp.so.1", "libgomp.so", "libomp.so", "libomp.so.5", "libiomp5.so")
        )

    # Inspect already-mapped shared objects in the current Linux process first.
    proc_maps = Path("/proc/self/maps")
    if proc_maps.is_file():
        try:
            maps_text = proc_maps.read_text(encoding="utf-8", errors="ignore")
            for line in maps_text.splitlines():
                parts = line.split()
                if len(parts) < 6:
                    continue
                path_str = parts[-1]
                base = os.path.basename(path_str)
                if base.startswith(("libgomp.so", "libomp.so", "libiomp5.so")):
                    if path_str not in names:
                        names.insert(0, path_str)
        except OSError:
            pass

    for short in ("gomp", "omp", "iomp5"):
        found = ctypes.util.find_library(short)
        if found and found not in names:
            names.append(found)

    # Fallback for Linux/NixOS environments where gcc's libgomp is outside ldconfig.
    if sys.platform.startswith("linux"):
        for cc_cand in (
            os.environ.get("LOOPTY_CC", "").strip(),
            os.environ.get("CC", "").strip(),
            "cc",
            "gcc",
        ):
            if not cc_cand:
                continue
            cc_path = shutil.which(cc_cand)
            if cc_path is None:
                continue
            try:
                proc = subprocess.run(
                    [cc_path, "-print-file-name=libgomp.so.1"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            resolved = proc.stdout.strip()
            if (
                proc.returncode == 0
                and resolved
                and resolved != "libgomp.so.1"
                and os.path.isfile(resolved)
                and resolved not in names
            ):
                names.append(resolved)
            break

    return names


def _load_omp_runtime(
    *, refresh: bool = False
) -> tuple[ctypes.CDLL | None, str | None]:
    global _OMP_HANDLE
    with _LOCK:
        if _OMP_HANDLE is not None and not refresh:
            return _OMP_HANDLE

        # 1. Check process-global symbols first (if already linked / RTLD_GLOBAL).
        if sys.platform != "win32":
            try:
                proc_lib = ctypes.CDLL(None)
                if _has_omp_symbols(proc_lib):
                    _OMP_HANDLE = (_configure_omp_symbols(proc_lib), "<process>")
                    return _OMP_HANDLE
            except OSError:
                pass

        # 2. Load the platform OpenMP runtime library.
        for cand in _candidate_library_names():
            try:
                lib = ctypes.CDLL(cand)
            except OSError:
                continue
            if _has_omp_symbols(lib):
                _OMP_HANDLE = (_configure_omp_symbols(lib), cand)
                return _OMP_HANDLE

        _OMP_HANDLE = (None, None)
        return _OMP_HANDLE


def _default_fallback_threads() -> int:
    env_val = os.environ.get("OMP_NUM_THREADS", "").strip()
    if env_val:
        head = env_val.split(",", 1)[0].strip()
        if head.isdigit() and int(head) >= 1:
            return int(head)
    return max(1, int(os.cpu_count() or 1))


def _validate_num_threads(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"num_threads must be a positive integer >= 1, got {n!r}")
    return int(n)


def _apply_num_threads(n: int) -> None:
    global _FALLBACK_THREADS
    with _LOCK:
        lib, _ = _load_omp_runtime()
        if lib is not None:
            lib.omp_set_num_threads(int(n))
        _FALLBACK_THREADS = int(n)


def get_num_threads() -> int:
    """Return the active OpenMP thread count (via ``omp_get_max_threads``)."""
    global _FALLBACK_THREADS
    with _LOCK:
        lib, _ = _load_omp_runtime()
        if lib is not None:
            val = int(lib.omp_get_max_threads())
            if val >= 1:
                _FALLBACK_THREADS = val
                return val
        if _FALLBACK_THREADS is None:
            _FALLBACK_THREADS = _default_fallback_threads()
        return _FALLBACK_THREADS


def set_num_threads(n: int) -> NumThreadsGuard:
    """Set the active OpenMP thread count to ``n`` and return a restoring guard.

    When to use / Gotchas:
        - Use to control OpenMP concurrency at runtime without restarting the
          process or mutating ``OMP_NUM_THREADS``; prefers the context-manager
          form so nested solvers/benchmarks restore the prior thread count.
        - Calls ``omp_set_num_threads`` on the loaded host OpenMP runtime
          (``libgomp``/``libomp``/``libiomp5``), falling back cleanly to an
          internal counter if no OpenMP shared library is present.
        - Avoid oversubscription when mixing OpenMP kernels with BLAS calls
          by pinning ``OPENBLAS_NUM_THREADS=1`` / ``MKL_NUM_THREADS=1``.

    Example::

        import loopty.runtime

        with loopty.runtime.set_num_threads(4):
            compiled_kernel(a, b)

    Evidence:
        Runtime host control (no IR/mathematical proof impact; does not alter
        kernel semantics or verification status).
    """
    target = _validate_num_threads(n)
    with _LOCK:
        prev = get_num_threads()
        _apply_num_threads(target)
    return NumThreadsGuard(previous=prev, current=target)


def num_threads(n: int) -> NumThreadsGuard:
    """Alias for :func:`set_num_threads` tailored for ``with`` blocks."""
    return set_num_threads(n)


def openmp_runtime_info() -> OpenMPRuntimeInfo:
    """Return runtime metadata about the discovered OpenMP shared library."""
    lib, lib_name = _load_omp_runtime()
    return OpenMPRuntimeInfo(
        available=lib is not None,
        library=lib_name,
        num_threads=get_num_threads(),
    )
