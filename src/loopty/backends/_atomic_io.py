# SPDX-License-Identifier: MIT
"""Cross-process file locking and atomic file commit helpers for AOT & C-cache.

Provides POSIX ``fcntl.flock`` locking (with a Windows ``msvcrt`` fallback and
graceful best-effort shared-lock support for read-only directories) plus
same-directory ``tempfile.mkstemp`` + ``os.replace`` atomic commits.

Zero ``loopy`` imports and pure Python stdlib only.
"""

from __future__ import annotations

import contextlib
import os
import stat
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX (Windows / WASI)
    _fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None  # type: ignore[assignment]

__all__ = [
    "atomic_commit_staged",
    "atomic_write_bytes",
    "atomic_write_text",
    "file_lock",
]


@contextlib.contextmanager
def file_lock(
    lock_path: Path,
    *,
    shared: bool = False,
    best_effort: bool = False,
) -> Iterator[None]:
    """Acquire a cross-process advisory file lock on ``lock_path``.

    - On POSIX, uses ``fcntl.flock`` (``LOCK_SH`` when ``shared=True``, else
      ``LOCK_EX``). Lock files are intentionally never unlinked while held so
      concurrent openers always synchronize on the same inode.
    - On Windows, falls back to ``msvcrt.locking`` (exclusive byte lock with
      retry backoff).
    - When ``best_effort=True`` (intended for readers loading from potentially
      read-only installed package directories), an ``OSError`` while opening
      the lock file degrades gracefully to an unlocked read.
    """
    if _fcntl is not None:
        fd: int | None = None
        flags = os.O_CREAT | os.O_RDWR
        try:
            fd = os.open(str(lock_path), flags, 0o600)
        except OSError:
            if shared and best_effort:
                try:
                    fd = os.open(str(lock_path), os.O_RDONLY)
                except OSError:
                    yield
                    return
            elif best_effort:
                yield
                return
            else:
                raise
        try:
            op = _fcntl.LOCK_SH if shared else _fcntl.LOCK_EX
            _fcntl.flock(fd, op)
            try:
                yield
            finally:
                with contextlib.suppress(OSError):
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)
        return

    if _msvcrt is not None:  # pragma: no cover - Windows only
        fd_win: int | None = None
        try:
            fd_win = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        except OSError:
            if best_effort:
                yield
                return
            raise
        locked = False
        try:
            deadline = time.monotonic() + 120.0
            while True:
                try:
                    os.lseek(fd_win, 0, os.SEEK_SET)
                    _msvcrt.locking(fd_win, _msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        if best_effort:
                            break
                        raise
                    time.sleep(0.01)
            yield
        finally:
            if locked:
                with contextlib.suppress(OSError):
                    os.lseek(fd_win, 0, os.SEEK_SET)
                    _msvcrt.locking(fd_win, _msvcrt.LK_UNLCK, 1)
            with contextlib.suppress(OSError):
                os.close(fd_win)
        return

    # Fallback on exotic platforms lacking both fcntl and msvcrt.
    yield


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    mode: int = 0o600,
    refuse_symlink: bool = True,
) -> None:
    """Write ``data`` to ``target`` atomically via ``mkstemp`` + ``os.replace``."""
    parent = target.parent
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name[:16]}_", suffix=".tmp", dir=str(parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, mode)
        if refuse_symlink:
            try:
                st = os.lstat(target)
                if stat.S_ISLNK(st.st_mode):
                    raise OSError(f"Refusing to overwrite symlink target {target}")
            except FileNotFoundError:
                pass
        os.replace(tmp_path, target)
    finally:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()


def atomic_write_text(
    target: Path,
    text: str,
    *,
    mode: int = 0o644,
    encoding: str = "utf-8",
    refuse_symlink: bool = True,
) -> None:
    """Write UTF-8 text to ``target`` atomically via ``mkstemp`` + ``os.replace``."""
    atomic_write_bytes(
        target,
        text.encode(encoding),
        mode=mode,
        refuse_symlink=refuse_symlink,
    )


def atomic_commit_staged(
    staged_pairs: Sequence[tuple[Path, Path]],
    *,
    manifest_pair: tuple[Path, Path] | None = None,
) -> None:
    """Commit staged files into their destination paths via ``os.replace``.

    All non-manifest artifacts (``.so``, ``.a``, headers, sources, binaries) are
    replaced first, and ``manifest_pair`` (``manifest.json``) is replaced LAST
    so concurrent readers never see a manifest referencing an uncommitted file.
    """
    for staged_src, final_dst in staged_pairs:
        os.replace(staged_src, final_dst)
    if manifest_pair is not None:
        os.replace(manifest_pair[0], manifest_pair[1])
