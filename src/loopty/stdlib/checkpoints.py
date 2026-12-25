"""Compatibility shim — moved to :mod:`loopty.runtime.checkpoints`."""

from __future__ import annotations

import sys

from loopty.runtime import checkpoints as _impl
from loopty.runtime.checkpoints import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
