"""Math rewrite, streaming, caching, precompute, and tabulate methods on Schedule."""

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
from loopty.schedule.term_ops.cache import _ScheduleCacheMixin
from loopty.schedule.term_ops.cache_split import _ScheduleCacheSplitMixin
from loopty.schedule.term_ops.precompute import _SchedulePrecomputeMixin
from loopty.schedule.term_ops.reductions import _ScheduleReductionMixin
from loopty.schedule.term_ops.rewrite import (
    _expansion as _expansion,
)
from loopty.schedule.term_ops.rewrite import (
    _lower as _lower,
)
from loopty.schedule.term_ops.rewrite import (
    _named as _named,
)
from loopty.schedule.term_ops.rewrite import (
    _ScheduleRewriteMixin,
)
from loopty.schedule.term_ops.rewrite import (
    _theorem_names as _theorem_names,
)
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
)
from loopty.verify.isl_reading import declining_methods


@declining_methods
class _ScheduleTermMixin(
    _ScheduleRewriteMixin,
    _ScheduleReductionMixin,
    _ScheduleCacheMixin,
    _ScheduleCacheSplitMixin,
    _SchedulePrecomputeMixin,
):
    """Combined math rewrite, streaming, caching, precompute, and tabulate mixin."""
