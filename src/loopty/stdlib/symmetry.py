"""Compatibility shim — moved to :mod:`loopty.schedule.recipes.symmetry`."""

from __future__ import annotations

import sys

from loopty.schedule.recipes import symmetry as _impl
from loopty.schedule.recipes.symmetry import *  # noqa: F403

if hasattr(_impl, "__all__"):
    __all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
