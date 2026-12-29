"""Static analytical cost, occupancy, coalescing, and register-pressure model.

Sits in core :mod:`loopty` (zero imports from :mod:`loopty.perf.tools` or
:mod:`loopty.stdlib`) and imports ``loopy``, ``islpy``, ``pymbolic``, and
``pyopencl`` strictly lazily inside functions.
"""

from __future__ import annotations

from loopty.backends.hooks import PerformanceWarning  # noqa: F401
from loopty.perf.roofline import _eval_symbolic_int as _eval_int_expr  # noqa: F401

from .analyze import (  # noqa: F401
    _compute_score,
    _find_dynamic_private_array_indices,
    _iter_subkernels,
    _resolve_wg_size,
    analyze_tunit,
)
from .api import (  # noqa: F401
    _aggregate_phase_reports,
    _unbuildable_report,
    analyze_schedule,
    assert_perf_budget,
    emit_perf_warnings_for_kernel,
    rank_schedules,
)
from .metrics import (  # noqa: F401
    _affine_stride,
    _analyze_barriers,
    _analyze_wasm_subkernels,
    _check_subscript_stride,
    _check_unit_stride_along,
    _classify_global_subscript,
    _collect_reduction_nodes,
    _collect_subscripts,
    _collect_transcendental_calls,
    _contains_subscript_with_vars,
    _count_expr_flops,
    _dtype_is_inexact,
    _dtype_itemsize,
    _eval_shape_elems,
    _expr_is_dot_or_mac,
    _extract_iname_extents,
    _infer_tunit_exactness,
    _tile_registers,
    _unit_stride_axis,
)
from .profiles import (  # noqa: F401
    _CL_DEVICE_TYPE_CPU,
    _CL_DEVICE_TYPE_GPU,
    PERF_WARNINGS_ENV,
    CostModelReport,
    DeviceProfile,
    PerfDiagnostic,
    _perf_warnings_disabled,
    resolve_device_profile,
    warn_of_performance,
)

__all__ = [
    "PERF_WARNINGS_ENV",
    "CostModelReport",
    "DeviceProfile",
    "PerfDiagnostic",
    "PerformanceWarning",
    "warn_of_performance",
    "analyze_schedule",
    "assert_perf_budget",
    "rank_schedules",
]
