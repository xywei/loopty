"""Timsort-style checked runtime + ISL specialization guards and dispatchers."""

from __future__ import annotations

from loopty.schedule.guards.codegen import (
    _NATIVE_C_LIB_CACHE as _NATIVE_C_LIB_CACHE,
)
from loopty.schedule.guards.codegen import (
    _NATIVE_C_LOCK as _NATIVE_C_LOCK,
)
from loopty.schedule.guards.codegen import (
    NativeCDispatch,
)
from loopty.schedule.guards.codegen import (
    _c_type_to_ctypes as _c_type_to_ctypes,
)
from loopty.schedule.guards.codegen import (
    _collect_dispatch_c_flags as _collect_dispatch_c_flags,
)
from loopty.schedule.guards.codegen import (
    _dispatch_schedule_build_options as _dispatch_schedule_build_options,
)
from loopty.schedule.guards.codegen import (
    _emit_dispatch_code as _emit_dispatch_code,
)
from loopty.schedule.guards.codegen import (
    _merge_preambles as _merge_preambles,
)
from loopty.schedule.guards.codegen import (
    _omp_flags_for_c_source as _omp_flags_for_c_source,
)
from loopty.schedule.guards.codegen import (
    _parse_c_param_names as _parse_c_param_names,
)
from loopty.schedule.guards.codegen import (
    _pointee as _pointee,
)
from loopty.schedule.guards.codegen import (
    _sanitize_c_ident as _sanitize_c_ident,
)
from loopty.schedule.guards.codegen import (
    _split_c_kernel_source as _split_c_kernel_source,
)
from loopty.schedule.guards.codegen import (
    _split_preamble_blocks as _split_preamble_blocks,
)
from loopty.schedule.guards.dispatch import (
    CompiledDispatch,
    DispatchSchedule,
    fast_path,
    specialize_when,
)
from loopty.schedule.guards.isl_verify import (
    _apply_guard_assumptions as _apply_guard_assumptions,
)
from loopty.schedule.guards.isl_verify import (
    _apply_guard_assumptions_and_gist as _apply_guard_assumptions_and_gist,
)
from loopty.schedule.guards.isl_verify import (
    _apply_specialized_transform as _apply_specialized_transform,
)
from loopty.schedule.guards.isl_verify import (
    _build_coverage_certificate as _build_coverage_certificate,
)
from loopty.schedule.guards.isl_verify import (
    _extract_conjunctive_presburger_atoms as _extract_conjunctive_presburger_atoms,
)
from loopty.schedule.guards.isl_verify import (
    _guard_to_isl_set as _guard_to_isl_set,
)
from loopty.schedule.guards.isl_verify import (
    _normalize_param_list as _normalize_param_list,
)
from loopty.schedule.guards.isl_verify import (
    _param_universe_set as _param_universe_set,
)
from loopty.schedule.guards.isl_verify import (
    _same_kernel_family as _same_kernel_family,
)
from loopty.schedule.guards.isl_verify import (
    _sample_param_point as _sample_param_point,
)
from loopty.schedule.guards.isl_verify import (
    _schedule_assumptions_isl_set as _schedule_assumptions_isl_set,
)
from loopty.schedule.guards.isl_verify import (
    _verify_branch_equivalence as _verify_branch_equivalence,
)
from loopty.schedule.guards.isl_verify import (
    covers_all,
    covers_all_witness,
    disjoint,
    disjoint_witness,
)
from loopty.schedule.guards.types import (
    _VALID_COMPARE_OPS as _VALID_COMPARE_OPS,
)
from loopty.schedule.guards.types import (
    Aligned,
    All,
    Any,
    Compare,
    DispatchBranch,
    Divisible,
    Eq,
    Guard,
    LinearGuard,
    Monotone,
    Not,
    RangeBound,
    StrideOne,
    UnsoundSpecialization,
)
from loopty.schedule.guards.types import (
    _check_params_cover as _check_params_cover,
)
from loopty.schedule.guards.types import (
    _lookup_int_binding as _lookup_int_binding,
)
from loopty.schedule.guards.types import (
    _unwrap_array_for_stride as _unwrap_array_for_stride,
)
from loopty.schedule.guards.types import (
    _validate_ident as _validate_ident,
)
from loopty.schedule.guards.types import (
    _validate_int as _validate_int,
)

__all__ = [
    "Aligned",
    "All",
    "Any",
    "Compare",
    "CompiledDispatch",
    "DispatchBranch",
    "DispatchSchedule",
    "Divisible",
    "Eq",
    "Guard",
    "LinearGuard",
    "Monotone",
    "NativeCDispatch",
    "Not",
    "RangeBound",
    "StrideOne",
    "UnsoundSpecialization",
    "covers_all",
    "covers_all_witness",
    "disjoint",
    "disjoint_witness",
    "fast_path",
    "specialize_when",
]
