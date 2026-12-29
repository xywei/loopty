"""Schedules: loop transformations as casts, checked one at a time.

:class:`Schedule` is the fluent facade over composable pass mixins:

- :class:`~loopty.schedule._loop_passes._ScheduleLoopMixin` (loop nest transforms)
- :class:`~loopty.schedule._parallel_passes._ScheduleParallelMixin` (parallel/GPU)
- :class:`~loopty.schedule._compile_passes._ScheduleCompileMixin` (compile/lower)
- :class:`~loopty.schedule._commit_passes._ScheduleCommitMixin` (dependences/commit)
- :class:`~loopty.schedule._witness_passes._ScheduleWitnessMixin` (witnesses/facts)
- :class:`~loopty.schedule.storage_ops._ScheduleStorageMixin` (fusion/storage)
- :class:`~loopty.schedule.term_ops._ScheduleTermMixin` (rewrites/streaming)
"""

from __future__ import annotations

from loopty.schedule._commit_passes import (  # noqa: F401
    _obligations_isl_only,
    _ScheduleCommitMixin,
)
from loopty.schedule._compile_passes import (  # noqa: F401
    _SCHEDULE_LAUNCH_LOCK,
    _ScheduleCompileMixin,
)
from loopty.schedule._loop_passes import _ScheduleLoopMixin as _ScheduleLoopMixin
from loopty.schedule._multistage_passes import (
    _ScheduleMultistageMixin as _ScheduleMultistageMixin,
)
from loopty.schedule._parallel_passes import (
    _ScheduleParallelMixin as _ScheduleParallelMixin,
)
from loopty.schedule._region_passes import _ScheduleRegionMixin as _ScheduleRegionMixin
from loopty.schedule._witness_passes import (
    _ScheduleWitnessMixin as _ScheduleWitnessMixin,
)
from loopty.schedule.buildable import (  # noqa: F401
    _ATOMIC_DTYPES,
    _atomic_kernel,
    _atomic_reason,
    _axis_reason,
    _concurrent,
    _constant_width_offset,
    _data_dependent_in,
    _detach_independent_params,
    _enclosing_loops,
    _extent_reason,
    _extent_text,
    _full_simd_lanes,
    _hardware_axis,
    _has_numeric_length,
    _instruction_text,
    _kernel_tags,
    _linear_coeff,
    _materialize_scoped_temps,
    _nest_reason,
    _privatized_reason,
    _privatizing,
    _ragged_reason,
    _reduction_reason,
    _reduction_role,
    _replicate_row_lengths,
    _scoped_opencl_reason,
    _shown_tag,
    _statement_of,
    _sum_place_reason,
    _sum_priorities,
    _tags_text,
    _target_reason,
    _unbounded_extent,
    _unbuildable_reason,
    _unroll_reason,
    _vectorize_stride_reason,
    data_dependent_inames,
)
from loopty.schedule.dependences import (  # noqa: F401
    _OTHER_WORK_ITEM,
    _accesses,
    _apart,
    _CarriedRead,
    _cross_check,
    _Dep,
    _dependences,
    _direct_axes,
    _grid_axis,
    _grid_base,
    _host_iterations,
    _index_text,
    _same_cell,
    _scoped_indices,
    _union,
    _unread,
    _updates,
    _updating,
    _widened,
    _within_instances,
    _work_items,
    _WorkItems,
    _zeros_ids,
    _zeros_tags,
)
from loopty.schedule.helpers import (  # noqa: F401
    _C_SIMD_TAGS,
    _EXACTNESS_ORDER,
    _HOST_SIMD_TAGS,
    _HOST_TAGS,
    _PAIRS_ASKED,
    _REPLAYED_AT,
    IllegalCast,
    UnbuildableSchedule,
    _apply_wg_tile,
    _assumption_text,
    _at_sizes,
    _author_namespace,
    _call_text,
    _called_at,
    _cell_text,
    _clamp_2d_tile,
    _computed_in,
    _dim_names,
    _element_exactness,
    _is_cpu_device,
    _joined,
    _key,
    _no_update_text,
    _not_pointwise,
    _parse_existential_assumption,
    _prev_pow2,
    _replaying,
    _resolve_device_object,
    _sizes_text,
    _slot_pair_text,
    _steps_text,
    _subscript_text,
    _unbuildable_fix_hint,
    _variables,
    _WorkgroupPlan,
    parallel_tag,
)
from loopty.schedule.private_axes import (  # noqa: F401
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (  # noqa: F401
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (  # noqa: F401
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (  # noqa: F401
    shrink_private_axes as shrink_private_axes,
)
from loopty.schedule.records import (  # noqa: F401
    _C_TARGETS,
    _GPU_TARGETS,
    _V1_FALLBACK,
    Cast,
    Defined,
    Step,
    Window,
    _article,
    _as_maps,
    _axis,
    _defined_at,
    _Definedness,
    _Draft,
    _expecting_v1_scheduler,
    _first_loops,
    _Gone,
    _inherited,
    _is_power_of_two,
    _is_reserved_name,
    _keep_text,
    _loopy_tag,
    _MadeLoops,
    _names_index,
    _normalize_target_name,
    _one_first_cell,
    _part,
    _reduction_nesting_of,
    _reductions_of_expr,
    _reindexing,
    _resolve_parallel_reduce_width,
    _Settled,
    _streaming_project,
    _streaming_shown,
    _streaming_top,
    _taken_loops,
    _term_of,
    _transformed,
    _unwrap_device,
    _with_priority,
    _WorkItemRefusal,
    definition_of,
)
from loopty.schedule.schedule._backend import (
    _FORCE_LOOPY_CTX as _FORCE_LOOPY_CTX,
)
from loopty.schedule.schedule._backend import (
    _SKIP_LOOPY_BUILDABLE_CTX as _SKIP_LOOPY_BUILDABLE_CTX,
)
from loopty.schedule.schedule.core import (
    Schedule,
)
from loopty.schedule.schedule.core import (
    _lower as _lower,
)
from loopty.schedule.schedule.core import (
    _plain as _plain,
)
from loopty.schedule.space import (  # noqa: F401
    _codegen_nests,
    _coefficients,
    _embed,
    _Layout,
    _nests,
    _step_map,
    _time_map,
)
from loopty.schedule.storage_ops import _ScheduleStorageMixin as _ScheduleStorageMixin
from loopty.schedule.term_ops import _ScheduleTermMixin as _ScheduleTermMixin
from loopty.schedule.transforms import (  # noqa: F401
    _check_factor,
    _prepare_opencl_local,
    _stepped,
)
from loopty.schedule.transforms import (  # noqa: F401
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (  # noqa: F401
    _counted as _counted,
)

__all__ = [
    "IllegalCast",
    "Schedule",
    "UnbuildableSchedule",
    "definition_of",
    "parallel_tag",
]
