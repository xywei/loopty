"""Compatibility shim — moved to :mod:`loopty.runtime.timing`."""

from __future__ import annotations

import sys

from loopty.runtime import timing as _impl
from loopty.runtime.timing import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
