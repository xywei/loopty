"""Ignoring a warning for the length of a block, also with several threads."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["ignored_warnings"]

#: Guards :data:`_OPEN`, and the filters it counts. The filters are the process's
#: before Python 3.14, so what threads do to them has to be counted under a lock.
_LOCK = threading.Lock()
_OPEN: dict[tuple[str, type[Warning], str], int] = {}


@contextmanager
def ignored_warnings(
    message: str = "", category: type[Warning] = Warning, module: str = ""
) -> Iterator[None]:
    """Ignore the warnings that ``warnings.filterwarnings`` would match with these.

    ``warnings.catch_warnings`` puts all filters back as it found them. If two threads
    leave it in another order than they came in, the filter of one stays for good.
    This adds one filter, however many threads ask, and the last to leave removes it.
    """
    key = (message, category, module)
    with _LOCK:
        if not _OPEN.get(key):
            warnings.filterwarnings("ignore", message, category, module)
        _OPEN[key] = _OPEN.get(key, 0) + 1
    try:
        yield
    finally:
        with _LOCK:
            _OPEN[key] -= 1
            if not _OPEN[key]:
                _remove(key)


def _remove(key: tuple[str, type[Warning], str]) -> None:
    for entry in list(warnings.filters):
        action, message, category, module, line = entry
        said = getattr(message, "pattern", ""), category, getattr(module, "pattern", "")
        if action == "ignore" and line == 0 and said == key:
            warnings.filters.remove(entry)  # type: ignore[attr-defined]
            return
