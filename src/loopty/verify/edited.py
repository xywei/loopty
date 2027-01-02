"""No answer for a file that was edited while it was checked."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

__all__ = ["FileChanged", "answered", "follower", "source_changed", "unchanged"]


class FileChanged(Exception):  # noqa: N818 - the message is the whole answer
    """The file is no longer the one that was read."""


def answered[T](path: str, find: Callable[[], T]) -> T | None:
    """What ``find`` finds of the file ``path``, or ``None`` and a line on why."""
    try:
        with unchanged(path):
            return find()
    except source_changed() as exc:
        print(exc)
        return None


@contextlib.contextmanager
def unchanged(path: str) -> Iterator[None]:
    """Refuse what the block found of ``path`` where the file changes meanwhile.

    A Lanky with ``lanky.check.unchanged`` also follows the modules the file imports
    from beside it. With an older one only the file itself is read again.

    Raises:
        Exception: :func:`source_changed`, at the end of the block.
    """
    if (follow := follower()) is not None:
        with follow(path):
            yield
        return
    before = _digest(path)
    yield
    if _digest(path) != before:
        raise source_changed()(
            f"{path} changed while it was checked, so there is no answer for it. "
            "Check it again"
        )


def follower() -> Any:
    """``lanky.check.unchanged``, or ``None`` where this Lanky has none."""
    from lanky import check

    return getattr(check, "unchanged", None)


def source_changed() -> type[Exception]:
    """The exception that says a file changed during its check."""
    try:
        from lanky.sources import SourceChanged
    except ImportError:
        return FileChanged
    return SourceChanged


def _digest(path: str) -> bytes | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).digest()
    except OSError:
        return None
