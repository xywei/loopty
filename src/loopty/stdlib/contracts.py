"""Compatibility shim — moved to :mod:`loopty.runtime.contracts`."""

from __future__ import annotations

import sys

from loopty.runtime import contracts as _impl
from loopty.runtime.contracts import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
