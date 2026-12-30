"""Mixed-precision specifications, transforms, and stage-by-stage observability.

Zero heavy top-level imports (no ``loopy``, ``islpy``, ``pyopencl``, or
``lanky`` at import time), preserving Loopty's lazy import boundary.
"""

from __future__ import annotations

from .budget import (
    ArrayPrecisionFloor,
    PrecisionBudget,
    PrecisionBudgetViolation,
    propagate_precision_budget,
)
from .codecs import (
    FP8ScaledBlock,
    NVFP4Block,
    _round_bf16_f32,
    decode_fp8_e4m3,
    decode_nvfp4,
    encode_fp8_e4m3,
    encode_nvfp4,
    per_box_rescale,
    per_box_unscale,
    quantize_tensor,
)
from .conditioning import (
    ConditioningReport,
    _dtype_normal_exp_bounds,
    _ldexp_any,
    _radix2_ruiz_exponents,
    _safe_axis_norms,
    _safe_l2_norm,
    _slice_safe_shift_bounds,
    check_conditioning,
    check_sparse_pack,
)
from .higham import (
    _EXACT_ORACLE,
    check_precision_budget,
    dot_error_bound,
    dynamic_range_safe,
    gamma_n,
    select_minimal_precision,
)
from .intervals import (
    PrecisionReport,
    StagePrecisionReport,
)
from .mixed import (
    MixedPrecisionCompiled,
    MixedPrecisionSchedule,
    cast_precision,
)
from .spec import (
    PRECISION_SPECS,
    PrecisionBudgetError,
    PrecisionPlan,
    PrecisionSpec,
    get_precision_spec,
    recommend_precision,
)
from .tracer import (
    PrecisionTracer,
    PrecisionTraceReport,
    StagePrecisionStats,
    trace_precision,
)
from .transform import (
    pipeline_precision_report,
    schedule_precision_report,
    transform_pipeline_precision,
    transform_schedule_precision,
)

__all__ = [
    "PRECISION_SPECS",
    "ArrayPrecisionFloor",
    "ConditioningReport",
    "FP8ScaledBlock",
    "MixedPrecisionCompiled",
    "MixedPrecisionSchedule",
    "NVFP4Block",
    "PrecisionBudget",
    "PrecisionBudgetError",
    "PrecisionBudgetViolation",
    "PrecisionPlan",
    "PrecisionReport",
    "PrecisionSpec",
    "PrecisionTraceReport",
    "PrecisionTracer",
    "StagePrecisionReport",
    "StagePrecisionStats",
    "cast_precision",
    "check_conditioning",
    "check_precision_budget",
    "check_sparse_pack",
    "decode_fp8_e4m3",
    "decode_nvfp4",
    "dot_error_bound",
    "dynamic_range_safe",
    "encode_fp8_e4m3",
    "encode_nvfp4",
    "gamma_n",
    "get_precision_spec",
    "per_box_rescale",
    "per_box_unscale",
    "pipeline_precision_report",
    "propagate_precision_budget",
    "quantize_tensor",
    "recommend_precision",
    "schedule_precision_report",
    "select_minimal_precision",
    "trace_precision",
    "transform_pipeline_precision",
    "transform_schedule_precision",
]

# Keep internal helpers referenced by sibling packages / tests explicitly bound.
_INTERNAL_REEXPORTS = (
    _EXACT_ORACLE,
    _dtype_normal_exp_bounds,
    _ldexp_any,
    _radix2_ruiz_exponents,
    _round_bf16_f32,
    _safe_axis_norms,
    _safe_l2_norm,
    _slice_safe_shift_bounds,
)
