"""Fusion, beside, pack, substitute, contract, and storage methods on Schedule."""

from __future__ import annotations

from loopty.schedule.private_axes import (
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (
    shrink_private_axes as shrink_private_axes,
)
from loopty.schedule.storage_ops.fusion import _ScheduleFusionMixin
from loopty.schedule.storage_ops.scratchpads import _ScheduleScratchpadMixin
from loopty.schedule.storage_ops.substitute import _ScheduleSubstituteMixin
from loopty.schedule.storage_ops.window import _ScheduleWindowMixin
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
)


class _ScheduleStorageMixin(
    _ScheduleFusionMixin,
    _ScheduleScratchpadMixin,
    _ScheduleSubstituteMixin,
    _ScheduleWindowMixin,
):
    """Combined fusion, scratchpad, substitution, and window-contraction mixin."""
