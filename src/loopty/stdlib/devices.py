"""Compatibility shim — moved to :mod:`loopty.runtime.devices`."""

from __future__ import annotations

import sys

from loopty.runtime import devices as _impl
from loopty.runtime.devices import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
