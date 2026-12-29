"""Zero-trust verification oracle for :mod:`loopty.migrate`.

Verifies a migrated Loopty ``@kernel`` / ``Schedule`` (or :class:`MigrationDraft`)
against a legacy Loopy ``TranslationUnit``, raw OpenCL C string, raw CUDA C
string, Julia source, or Python reference callable through four gates:
formal obligations, symbolic equivalence, differential parity, and static cost.

All ``loopy``, ``islpy``, ``pymbolic``, ``pyopencl``, and ``scipy`` imports are
kept strictly lazy inside functions.
"""

from __future__ import annotations

from .driver import (  # noqa: F401
    _detect_legacy_kind,
    _resolve_candidate,
    _resolve_legacy_runner,
    verify_migration,
)
from .metrics import (  # noqa: F401
    _check_formal_obligations,
    _compare_outputs,
    _count_loc,
    _default_tolerances,
    _run_cost_gate,
    _RunnerFn,
    _source_loc,
    _ulp_distance,
    _ulp_distance_real,
)
from .runners import (  # noqa: F401
    _OPENCL_CPU_PREAMBLE,
    _OPENCL_WG_RE,
    _c_scalar_numpy_dtype,
    _compute_opencl_global_size,
    _ctypes_for_numpy_dtype,
    _default_size_cases,
    _eval_axis_size,
    _extract_c_scalar_val,
    _extract_opencl_grid_axes,
    _has_extreme_reduction,
    _make_inputs,
    _mangle_c_extremes,
    _marshal_c_args,
    _needs_positive_inputs,
    _prepare_callable_runner,
    _prepare_loopy_runner,
    _prepare_opencl_c_runner,
    _run_candidate_case,
    _try_compile_python_source,
    _try_get_opencl_queue,
    _try_prepare_julia_runner,
    _try_prepare_opencl_c_cpu_runner,
    _written_array_names,
)
from .symbolic import (  # noqa: F401
    _canonicalize_expr,
    _check_symbolic_equivalence_loopy,
    _inline_scalar_temps,
    _isl_domain_for_inames,
    _rename_vars,
    _subst_vars,
)

__all__ = ["verify_migration"]
