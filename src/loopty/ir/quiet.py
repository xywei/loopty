"""Ignoring a warning for the length of a block, also with several threads."""

from __future__ import annotations

import re
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

__all__ = ["ignored_warnings"]

#: Guards :data:`_OPEN`. The filters are the process's before Python 3.14, so what
#: threads do to them has to be counted under a lock.
_LOCK = threading.Lock()
_OPEN: dict[tuple[str, type[Warning], str], _Filter] = {}


class _Message:
    """A pattern that equals no other, and with it the filter that has it."""

    def __init__(self, pattern: str) -> None:
        self.match = re.compile(pattern, re.IGNORECASE).match


class _Filter:
    """One filter of loopty's, and the blocks that need it.

    ``warnings.filterwarnings`` would take away an equal filter of the user's. This
    one is equal to none, so ``list.remove`` finds it and nothing else.
    """

    def __init__(self, message: str, category: type[Warning], module: str) -> None:
        where = re.compile(module) if module else None
        self.entry: Any = ("ignore", _Message(message), category, where, 0)
        self.blocks = 0
        #: The lists it was put in. ``catch_warnings`` changes the list.
        self.lists: list[Any] = []

    def put_in(self) -> None:
        filters: Any = warnings.filters
        if self.entry not in filters:  # new, or taken out by resetwarnings()
            filters.insert(0, self.entry)
            self.lists.append(filters)

    def take_out(self) -> None:
        for filters in (*self.lists, warnings.filters):
            with suppress(ValueError):
                filters.remove(self.entry)


@contextmanager
def ignored_warnings(
    message: str = "", category: type[Warning] = Warning, module: str = ""
) -> Iterator[None]:
    """Ignore the warnings that ``warnings.filterwarnings`` would match with these.

    ``warnings.catch_warnings`` puts all filters back as it found them. If two threads
    leave it in another order than they came in, the filter of one stays for good.
    This adds one filter, however many threads ask, and the last to leave removes it.
    The filters of others stay as they are.
    """
    key = (message, category, module)
    with _LOCK:
        ours = _OPEN.get(key)
        if ours is None:
            ours = _OPEN[key] = _Filter(message, category, module)
        ours.put_in()
        ours.blocks += 1
    try:
        yield
    finally:
        with _LOCK:
            ours.blocks -= 1
            if not ours.blocks:
                del _OPEN[key]
                ours.take_out()
