"""Compatibility shim — moved to :mod:`loopty.runtime.progress`."""

from __future__ import annotations

import sys

from loopty.runtime import progress as _impl
from loopty.runtime.progress import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
