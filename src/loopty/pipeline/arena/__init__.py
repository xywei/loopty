"""Whole-pipeline single-entrypoint lowering and liveness-colored scratch arena.

Internal implementation module for :mod:`loopty.pipeline`. All public symbols
are re-exported by :mod:`loopty.pipeline`.
"""

from __future__ import annotations

import subprocess as subprocess

from loopty.pipeline.expr import (
    align_up as align_up,
)
from loopty.pipeline.expr import (
    eval_dim_expr as eval_dim_expr,
)
from loopty.pipeline.expr import (
    parse_dim as parse_dim,
)

from .analysis import (
    _PipelineAnalysisMixin as _PipelineAnalysisMixin,
)
from .builder import (
    _build_pipeline as _build_pipeline,
)
from .builder import (
    _find_c_compiler as _find_c_compiler,
)
from .builder import (
    _host_c_math_flags as _host_c_math_flags,
)
from .builder import (
    _pipeline_host_c_flags as _pipeline_host_c_flags,
)
from .builder import (
    compile_pipeline,
    pipeline_from_program,
)
from .codegen import (
    CompiledPipeline,
    emit_pipeline_c,
)
from .codegen import (
    _emit_pipeline_c_bundle as _emit_pipeline_c_bundle,
)
from .codegen import (
    _format_c_literal as _format_c_literal,
)
from .codegen import (
    _rewrite_stage_to_static_inline as _rewrite_stage_to_static_inline,
)
from .transforms import Pipeline
from .types import (
    _DTYPE_C_NAME as _DTYPE_C_NAME,
)
from .types import (
    _IDENT_RE as _IDENT_RE,
)
from .types import (
    _MATH_CALL_RE as _MATH_CALL_RE,
)
from .types import (
    _NON_IDENT_RE as _NON_IDENT_RE,
)
from .types import (
    _RW_PARAMS_CACHE as _RW_PARAMS_CACHE,
)
from .types import (
    _STAGE_C_CACHE as _STAGE_C_CACHE,
)
from .types import (
    ArenaAllocation,
    ArenaPlan,
    BufferSpec,
    IndexView,
    LoopStage,
    ReshapeView,
    SliceRef,
    Stage,
    SubView,
    TensorView,
)
from .types import (
    _check_view_buffer as _check_view_buffer,
)
from .types import (
    _check_view_int_or_str as _check_view_int_or_str,
)
from .types import (
    _check_view_shape as _check_view_shape,
)
from .types import (
    _eval_dim_expr as _eval_dim_expr,
)
from .types import (
    _FlatStage as _FlatStage,
)
from .types import (
    _is_concrete_dim as _is_concrete_dim,
)
from .types import (
    _numpy_dtype_to_c as _numpy_dtype_to_c,
)
from .types import (
    _numpy_dtype_to_ctypes as _numpy_dtype_to_ctypes,
)
from .types import (
    _resolve_numpy_dtype as _resolve_numpy_dtype,
)
from .types import (
    _shape_of as _shape_of,
)
from .types import (
    _stage_array_dtype as _stage_array_dtype,
)
from .types import (
    _stored_as_sort as _stored_as_sort,
)
from .views import (
    _binding_target as _binding_target,
)
from .views import (
    _check_pointer as _check_pointer,
)
from .views import (
    _normalize_buffer_specs as _normalize_buffer_specs,
)
from .views import (
    _resolve_binding_c_offset as _resolve_binding_c_offset,
)
from .views import (
    _shape_expr_to_c as _shape_expr_to_c,
)
from .views import (
    _shape_text as _shape_text,
)
from .views import (
    _sizes_at as _sizes_at,
)
from .views import (
    _stage_rw_params as _stage_rw_params,
)
from .views import (
    _stage_term as _stage_term,
)
from .views import (
    _subst_axis as _subst_axis,
)
from .views import (
    _subst_c_expr as _subst_c_expr,
)
from .views import (
    _try_eval_int as _try_eval_int,
)
from .views import (
    _try_eval_numel as _try_eval_numel,
)
from .views import (
    _validate_views as _validate_views,
)

__all__ = [
    "ArenaAllocation",
    "ArenaPlan",
    "BufferSpec",
    "CompiledPipeline",
    "IndexView",
    "LoopStage",
    "Pipeline",
    "ReshapeView",
    "SliceRef",
    "Stage",
    "SubView",
    "TensorView",
    "compile_pipeline",
    "emit_pipeline_c",
    "pipeline_from_program",
]
