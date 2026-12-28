"""Compatibility shim — moved to :mod:`loopty.runtime.calibration`."""

from __future__ import annotations

import sys

from loopty.runtime import calibration as _impl
from loopty.runtime.calibration import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
