"""Compatibility shim — moved to :mod:`loopty.runtime.observations`."""

from __future__ import annotations

import sys

from loopty.runtime import observations as _impl
from loopty.runtime.observations import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
