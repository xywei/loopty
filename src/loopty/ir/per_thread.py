"""A stack that belongs to the thread that runs a body.

A body is plain Python. What it does (enter a loop, sum over a domain, call a kernel)
reaches its trace through a stack that a module holds. Each thread has its own here,
so several threads can trace and run kernels at once.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

__all__ = ["Stack", "separate_lankys_sums"]


class Stack(threading.local):
    """A list that every thread sees as its own, empty at first."""

    def __init__(self) -> None:
        self.items: list[Any] = []

    def append(self, item: Any) -> None:
        self.items.append(item)

    def pop(self) -> Any:
        return self.items.pop()

    def clear(self) -> None:
        self.items.clear()

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.items)

    def __getitem__(self, index: Any) -> Any:
        return self.items[index]

    def __setitem__(self, index: Any, value: Any) -> None:
        self.items[index] = value


def separate_lankys_sums() -> None:
    """Give each thread its own stack of the sums lanky is reading.

    lanky up to 0.11 has one list for the process, so that a sum in one thread takes
    the ``for`` clauses of a sum in another.
    """
    import lanky.terms

    if type(getattr(lanky.terms, "_TRACE_STACK", None)) is list:
        lanky.terms._TRACE_STACK = Stack()
