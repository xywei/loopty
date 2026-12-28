"""Compatibility shim — moved to :mod:`loopty.schedule.recipes.partitions`."""

from __future__ import annotations

import sys

from loopty.schedule.recipes import partitions as _impl
from loopty.schedule.recipes.partitions import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
