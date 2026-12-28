"""Static hardware-pipe roofline, Little's Law, and polyhedral opportunity discovery.

Sits in core :mod:`loopty` with zero top-level imports of ``loopy``, ``islpy``,
``pymbolic``, ``pyopencl``, ``lanky``, ``loopty.perf.tools``, or ``loopty.stdlib``.
"""

from __future__ import annotations

from loopty.perf.roofline.analysis import (
    _access_footprint_elements as _access_footprint_elements,
)
from loopty.perf.roofline.analysis import (
    _array_shape_elements as _array_shape_elements,
)
from loopty.perf.roofline.analysis import (
    _compute_algorithmic_metrics as _compute_algorithmic_metrics,
)
from loopty.perf.roofline.analysis import (
    _compute_littles_law as _compute_littles_law,
)
from loopty.perf.roofline.analysis import (
    _estimate_grid_and_barriers as _estimate_grid_and_barriers,
)
from loopty.perf.roofline.analysis import (
    _estimate_scheduled_global_bytes as _estimate_scheduled_global_bytes,
)
from loopty.perf.roofline.analysis import (
    _projected_access_elements as _projected_access_elements,
)
from loopty.perf.roofline.analysis import (
    _unwrap_term_and_sched as _unwrap_term_and_sched,
)
from loopty.perf.roofline.analysis import (
    analyze_roofline as analyze_roofline,
)
from loopty.perf.roofline.ast_isl import (
    _EXPR_CHILD_ATTRS as _EXPR_CHILD_ATTRS,
)
from loopty.perf.roofline.ast_isl import (
    _EXPR_SEQ_ATTRS as _EXPR_SEQ_ATTRS,
)
from loopty.perf.roofline.ast_isl import (
    _NAMED_DTYPE_INFO as _NAMED_DTYPE_INFO,
)
from loopty.perf.roofline.ast_isl import (
    _TRANSCENDENTALS as _TRANSCENDENTALS,
)
from loopty.perf.roofline.ast_isl import (
    _collect_reductions_generic as _collect_reductions_generic,
)
from loopty.perf.roofline.ast_isl import (
    _collect_subscripts_generic as _collect_subscripts_generic,
)
from loopty.perf.roofline.ast_isl import (
    _count_expr_flops_generic as _count_expr_flops_generic,
)
from loopty.perf.roofline.ast_isl import (
    _count_term_expr_flops as _count_term_expr_flops,
)
from loopty.perf.roofline.ast_isl import (
    _default_for_param as _default_for_param,
)
from loopty.perf.roofline.ast_isl import (
    _dtype_itemsize_and_kind as _dtype_itemsize_and_kind,
)
from loopty.perf.roofline.ast_isl import (
    _eval_dim_with_defaults as _eval_dim_with_defaults,
)
from loopty.perf.roofline.ast_isl import (
    _eval_symbolic_int as _eval_symbolic_int,
)
from loopty.perf.roofline.ast_isl import (
    _expr_vars_generic as _expr_vars_generic,
)
from loopty.perf.roofline.ast_isl import (
    _fix_isl_set as _fix_isl_set,
)
from loopty.perf.roofline.ast_isl import (
    _isl_dim_extents as _isl_dim_extents,
)
from loopty.perf.roofline.ast_isl import (
    _isl_set_cardinality as _isl_set_cardinality,
)
from loopty.perf.roofline.ast_isl import (
    _walk_expr as _walk_expr,
)
from loopty.perf.roofline.pipes import (
    _ContractionInfo as _ContractionInfo,
)
from loopty.perf.roofline.pipes import (
    _detect_contractions as _detect_contractions,
)
from loopty.perf.roofline.pipes import (
    _detect_emitted_and_best_pipe as _detect_emitted_and_best_pipe,
)
from loopty.perf.roofline.pipes import (
    _handle_axis_name as _handle_axis_name,
)
from loopty.perf.roofline.pipes import (
    _schedule_step_names_and_kwargs as _schedule_step_names_and_kwargs,
)
from loopty.perf.roofline.pipes import (
    _temp_enclosing_inames as _temp_enclosing_inames,
)
from loopty.perf.roofline.profiles import (
    _CPU_BASE as _CPU_BASE,
)
from loopty.perf.roofline.profiles import (
    _HOPPER_GPU as _HOPPER_GPU,
)
from loopty.perf.roofline.profiles import (
    _PROFILE_ALIASES as _PROFILE_ALIASES,
)
from loopty.perf.roofline.profiles import (
    _WASM_SIMD128 as _WASM_SIMD128,
)
from loopty.perf.roofline.profiles import (
    HARDWARE_PROFILES as HARDWARE_PROFILES,
)
from loopty.perf.roofline.profiles import (
    HardwareProfile as HardwareProfile,
)
from loopty.perf.roofline.profiles import (
    _hardware_profile_from_calibrated as _hardware_profile_from_calibrated,
)
from loopty.perf.roofline.profiles import (
    _pos_float as _pos_float,
)
from loopty.perf.roofline.profiles import (
    _pos_int as _pos_int,
)
from loopty.perf.roofline.profiles import (
    _select_base_profile as _select_base_profile,
)
from loopty.perf.roofline.profiles import (
    resolve_hardware_profile as resolve_hardware_profile,
)
from loopty.perf.roofline.solver import (
    SolverRooflineReport as SolverRooflineReport,
)
from loopty.perf.roofline.solver import (
    SolverStage as SolverStage,
)
from loopty.perf.roofline.solver import (
    SolverStageAnalysis as SolverStageAnalysis,
)
from loopty.perf.roofline.solver import (
    analyze_solver_roofline as analyze_solver_roofline,
)
from loopty.perf.roofline.suggestions import (
    _accepted_mma_tile as _accepted_mma_tile,
)
from loopty.perf.roofline.suggestions import (
    _suggest_pipeline_fusion as _suggest_pipeline_fusion,
)
from loopty.perf.roofline.suggestions import (
    suggest_optimizations as suggest_optimizations,
)
from loopty.perf.roofline.types import (
    AlgorithmicLayer as AlgorithmicLayer,
)
from loopty.perf.roofline.types import (
    ISAPipeLayer as ISAPipeLayer,
)
from loopty.perf.roofline.types import (
    LittlesLawAnalysis as LittlesLawAnalysis,
)
from loopty.perf.roofline.types import (
    OptimizationOpportunity as OptimizationOpportunity,
)
from loopty.perf.roofline.types import (
    RooflineReport as RooflineReport,
)
from loopty.perf.roofline.types import (
    ScheduledLayer as ScheduledLayer,
)

__all__ = [
    "HARDWARE_PROFILES",
    "AlgorithmicLayer",
    "HardwareProfile",
    "ISAPipeLayer",
    "LittlesLawAnalysis",
    "OptimizationOpportunity",
    "RooflineReport",
    "ScheduledLayer",
    "SolverRooflineReport",
    "SolverStage",
    "SolverStageAnalysis",
    "analyze_roofline",
    "analyze_solver_roofline",
    "resolve_hardware_profile",
    "suggest_optimizations",
]
