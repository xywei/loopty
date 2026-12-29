"""Target buildability, axis, unroll, SIMD, and privatization checks."""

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
from loopty.schedule.records import (
    _C_TARGETS as _C_TARGETS,
)
from loopty.schedule.records import (
    _GPU_TARGETS as _GPU_TARGETS,
)
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
)

from .checks import (
    _axis_reason as _axis_reason,
)
from .checks import (
    _instruction_text as _instruction_text,
)
from .checks import (
    _lower as _lower,
)
from .checks import (
    _materialize_scoped_temps as _materialize_scoped_temps,
)
from .checks import (
    _privatized_reason as _privatized_reason,
)
from .checks import (
    _statement_of as _statement_of,
)
from .checks import (
    _target_reason as _target_reason,
)
from .checks import (
    _unbuildable_reason as _unbuildable_reason,
)
from .checks import (
    _vectorize_guard_reason as _vectorize_guard_reason,
)
from .checks import (
    _vectorize_stride_reason as _vectorize_stride_reason,
)
from .common import (
    _concurrent as _concurrent,
)
from .common import (
    _data_dependent_in as _data_dependent_in,
)
from .common import (
    _detach_independent_params as _detach_independent_params,
)
from .common import (
    _flow as _flow,
)
from .common import (
    _full_simd_lanes as _full_simd_lanes,
)
from .common import (
    _hardware_axis as _hardware_axis,
)
from .common import (
    _kernel_tags as _kernel_tags,
)
from .common import (
    _last_iteration_apart as _last_iteration_apart,
)
from .common import (
    _named as _named,
)
from .common import (
    _replicate_row_lengths as _replicate_row_lengths,
)
from .common import (
    _shown_tag as _shown_tag,
)
from .common import (
    _tags_text as _tags_text,
)
from .common import (
    as_isl,
    data_dependent_inames,
    domains_of,
    guarded_domain,
    with_domains,
)
from .rules import (
    _ATOMIC_DTYPES as _ATOMIC_DTYPES,
)
from .rules import (
    _atomic_kernel as _atomic_kernel,
)
from .rules import (
    _atomic_reason as _atomic_reason,
)
from .rules import (
    _bounds_depend_on as _bounds_depend_on,
)
from .rules import (
    _constant_width_offset as _constant_width_offset,
)
from .rules import (
    _enclosing_loops as _enclosing_loops,
)
from .rules import (
    _extent_reason as _extent_reason,
)
from .rules import (
    _extent_text as _extent_text,
)
from .rules import (
    _has_numeric_length as _has_numeric_length,
)
from .rules import (
    _linear_coeff as _linear_coeff,
)
from .rules import (
    _nest_reason as _nest_reason,
)
from .rules import (
    _privatizing as _privatizing,
)
from .rules import (
    _ragged_reason as _ragged_reason,
)
from .rules import (
    _reduction_reason as _reduction_reason,
)
from .rules import (
    _reduction_role as _reduction_role,
)
from .rules import (
    _scoped_opencl_reason as _scoped_opencl_reason,
)
from .rules import (
    _sum_place_reason as _sum_place_reason,
)
from .rules import (
    _sum_priorities as _sum_priorities,
)
from .rules import (
    _unbounded_extent as _unbounded_extent,
)
from .rules import (
    _unroll_reason as _unroll_reason,
)

__all__ = [
    "as_isl",
    "data_dependent_inames",
    "domains_of",
    "guarded_domain",
    "shrink_private_axes",
    "with_domains",
]
