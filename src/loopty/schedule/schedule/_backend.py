"""Isolated backend boundary hooks for :class:`~loopty.schedule.Schedule`."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from loopty.backends import build_cache as build_cache

_FORCE_LOOPY_CTX: ContextVar[bool] = ContextVar("_loopty_force_loopy", default=False)
_SKIP_LOOPY_BUILDABLE_CTX: ContextVar[bool] = ContextVar(
    "_loopty_skip_loopy_buildable", default=False
)


def _lowering_error_cls() -> type[Exception]:
    from loopty.backends.lower import LoweringError

    return LoweringError


def _assume_sizes(*args: Any, **kwargs: Any) -> Any:
    from loopty.backends.widths import assume_sizes

    return assume_sizes(*args, **kwargs)


def _lower_native_exp2(*args: Any, **kwargs: Any) -> Any:
    from loopty.backends.backend import lower_native_exp2

    return lower_native_exp2(*args, **kwargs)
