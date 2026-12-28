"""Compatibility shim — moved to :mod:`loopty.runtime.physical`."""

from __future__ import annotations

import sys

from loopty.runtime import physical as _impl
from loopty.runtime.physical import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
