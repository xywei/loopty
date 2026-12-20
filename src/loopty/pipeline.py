"""Asynchronous pipelines and whole-pipeline arena lowering.

This module is the public compatibility facade over two modular subsystems:

- :mod:`loopty._pipeline.protocol`: asynchronous TMA happens-before protocol
  checking (:class:`Protocol`, :class:`Step`, :class:`Buffer`, :func:`check`,
  :func:`require`, :func:`proved_by_lean`).
- :mod:`loopty._pipeline.arena`: whole-pipeline single-entrypoint C/Wasm
  lowering, liveness-colored scratch arena planning, and ISL backward demand
  slicing (:class:`Pipeline`, :class:`Stage`, :class:`LoopStage`,
  :class:`ArenaPlan`, :class:`SliceReport`, :func:`emit_pipeline_c`,
  :func:`compile_pipeline`, :func:`pipeline_from_program`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from loopty._pipeline.arena import (
    ArenaAllocation,
    ArenaPlan,
    BufferSpec,
    CompiledPipeline,
    LoopStage,
    Pipeline,
    ScratchBuffer,
    SliceRef,
    SliceReport,
    Stage,
    compile_pipeline,
    emit_pipeline_c,
    pipeline_from_program,
)
from loopty._pipeline.arena import (
    _align_sets as _align_sets,
)
from loopty._pipeline.arena import (
    _align_up_bytes as _align_up_bytes,
)
from loopty._pipeline.arena import (
    _binding_target as _binding_target,
)
from loopty._pipeline.arena import (
    _build_access_map as _build_access_map,
)
from loopty._pipeline.arena import (
    _demands_subset as _demands_subset,
)
from loopty._pipeline.arena import (
    _emit_pipeline_c_bundle as _emit_pipeline_c_bundle,
)
from loopty._pipeline.arena import (
    _empty_buffer_isl_set as _empty_buffer_isl_set,
)
from loopty._pipeline.arena import (
    _estimate_domain_points as _estimate_domain_points,
)
from loopty._pipeline.arena import (
    _estimate_term_work as _estimate_term_work,
)
from loopty._pipeline.arena import (
    _eval_dim_expr as _eval_dim_expr,
)
from loopty._pipeline.arena import (
    _find_c_compiler as _find_c_compiler,
)
from loopty._pipeline.arena import (
    _FlatStage as _FlatStage,
)
from loopty._pipeline.arena import (
    _format_c_literal as _format_c_literal,
)
from loopty._pipeline.arena import (
    _full_buffer_isl_set as _full_buffer_isl_set,
)
from loopty._pipeline.arena import (
    _host_c_math_flags as _host_c_math_flags,
)
from loopty._pipeline.arena import (
    _isl_param_prefix as _isl_param_prefix,
)
from loopty._pipeline.arena import (
    _narrow_expr_reductions as _narrow_expr_reductions,
)
from loopty._pipeline.arena import (
    _normalize_buffer_specs as _normalize_buffer_specs,
)
from loopty._pipeline.arena import (
    _normalize_scratch_specs as _normalize_scratch_specs,
)
from loopty._pipeline.arena import (
    _numpy_dtype_to_c as _numpy_dtype_to_c,
)
from loopty._pipeline.arena import (
    _numpy_dtype_to_ctypes as _numpy_dtype_to_ctypes,
)
from loopty._pipeline.arena import (
    _prune_dead_slices as _prune_dead_slices,
)
from loopty._pipeline.arena import (
    _rename_domain_to_stage_params as _rename_domain_to_stage_params,
)
from loopty._pipeline.arena import (
    _resolve_demand_axis as _resolve_demand_axis,
)
from loopty._pipeline.arena import (
    _resolve_numpy_dtype as _resolve_numpy_dtype,
)
from loopty._pipeline.arena import (
    _rewrite_stage_to_static_inline as _rewrite_stage_to_static_inline,
)
from loopty._pipeline.arena import (
    _shape_dim_to_isl as _shape_dim_to_isl,
)
from loopty._pipeline.arena import (
    _shape_expr_to_c as _shape_expr_to_c,
)
from loopty._pipeline.arena import (
    _slice_single_stage as _slice_single_stage,
)
from loopty._pipeline.arena import (
    _stage_rw_params as _stage_rw_params,
)
from loopty._pipeline.arena import (
    _stage_term as _stage_term,
)
from loopty._pipeline.arena import (
    _substitute_loop_var_in_nodes as _substitute_loop_var_in_nodes,
)
from loopty._pipeline.arena import (
    _substitute_loop_var_in_stage as _substitute_loop_var_in_stage,
)
from loopty._pipeline.arena import (
    _union_demands as _union_demands,
)
from loopty._pipeline.protocol import (
    _ACTIONS as _ACTIONS,
)
from loopty._pipeline.protocol import (
    _E as _E,
)
from loopty._pipeline.protocol import (
    _E2 as _E2,
)
from loopty._pipeline.protocol import (
    _NO_CASE as _NO_CASE,
)
from loopty._pipeline.protocol import (
    _PER_ARRAY as _PER_ARRAY,
)
from loopty._pipeline.protocol import (
    _PHASED as _PHASED,
)
from loopty._pipeline.protocol import (
    _PRIORITY as _PRIORITY,
)
from loopty._pipeline.protocol import (
    _PROVED as _PROVED,
)
from loopty._pipeline.protocol import (
    _STAGED as _STAGED,
)
from loopty._pipeline.protocol import (
    _THEOREMS as _THEOREMS,
)
from loopty._pipeline.protocol import (
    ACQUIRE as ACQUIRE,
)
from loopty._pipeline.protocol import (
    COPY as COPY,
)
from loopty._pipeline.protocol import (
    LAND as LAND,
)
from loopty._pipeline.protocol import (
    MAX_HANDOFFS as MAX_HANDOFFS,
)
from loopty._pipeline.protocol import (
    READ as READ,
)
from loopty._pipeline.protocol import (
    RELEASE as RELEASE,
)
from loopty._pipeline.protocol import (
    RETIRE as RETIRE,
)
from loopty._pipeline.protocol import (
    WAIT as WAIT,
)
from loopty._pipeline.protocol import (
    Buffer,
    PipelineError,
    PipelineReport,
    Protocol,
    Step,
    acquire,
    buffer,
    check,
    copy,
    proved_by_lean,
    read,
    release,
    require,
    retire,
    wait,
)
from loopty._pipeline.protocol import (
    _arithmetic_rows as _arithmetic_rows,
)
from loopty._pipeline.protocol import (
    _cited_rows as _cited_rows,
)
from loopty._pipeline.protocol import (
    _covering_row as _covering_row,
)
from loopty._pipeline.protocol import (
    _decided as _decided,
)
from loopty._pipeline.protocol import (
    _empty_map as _empty_map,
)
from loopty._pipeline.protocol import (
    _empty_set as _empty_set,
)
from loopty._pipeline.protocol import (
    _event as _event,
)
from loopty._pipeline.protocol import (
    _first_order_witness as _first_order_witness,
)
from loopty._pipeline.protocol import (
    _joined as _joined,
)
from loopty._pipeline.protocol import (
    _map as _map,
)
from loopty._pipeline.protocol import (
    _Model as _Model,
)
from loopty._pipeline.protocol import (
    _order_rows as _order_rows,
)
from loopty._pipeline.protocol import (
    _phase_reason as _phase_reason,
)
from loopty._pipeline.protocol import (
    _Placed as _Placed,
)
from loopty._pipeline.protocol import (
    _Renderer as _Renderer,
)
from loopty._pipeline.protocol import (
    _Row as _Row,
)
from loopty._pipeline.protocol import (
    _runs_before as _runs_before,
)
from loopty._pipeline.protocol import (
    _sentences as _sentences,
)
from loopty._pipeline.protocol import (
    _set as _set,
)
from loopty._pipeline.protocol import (
    _smallest_case as _smallest_case,
)
from loopty._pipeline.protocol import (
    _theorem_path as _theorem_path,
)
from loopty._pipeline.protocol import (
    _unwitnessed as _unwitnessed,
)
from loopty._pipeline.protocol import (
    _value as _value,
)
from loopty._pipeline.protocol import (
    _why as _why,
)
from loopty._pipeline.protocol import (
    _with_consequence as _with_consequence,
)
from loopty._pipeline.wasm_driver import (
    DynamicDimHook,
    WasmArenaLayout,
    WasmBufferSlot,
    WasmPipelineModule,
    compile_pipeline_wasm,
    emit_wasm_pipeline_driver,
    plan_wasm_arena,
)


def _pipeline_wasm_arena_layout(
    self: Pipeline,
    *,
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
) -> WasmArenaLayout:
    """Plan a static 16-byte-aligned Wasm linear-memory workspace layout."""
    return plan_wasm_arena(
        self,
        shape_hints=shape_hints,
        alignment=alignment,
        weights=weights,
    )


def _pipeline_compile_wasm(
    self: Pipeline,
    *,
    entry_name: str = "run_pipeline",
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
    weight_table_arg: bool = True,
    deduplicate_layers: bool = True,
    dim_hooks: Sequence[DynamicDimHook] = (),
    simd128: bool = True,
    relaxed_simd: bool = True,
    relaxed_dot_mode: str = "auto",
    opt_level: int = 3,
    fast_math: bool = True,
    stack_size: int = 65536,
) -> WasmPipelineModule:
    """Compile this pipeline into a freestanding WebAssembly module."""
    return compile_pipeline_wasm(
        self,
        entry_name=entry_name,
        shape_hints=shape_hints,
        alignment=alignment,
        weights=weights,
        weight_table_arg=weight_table_arg,
        deduplicate_layers=deduplicate_layers,
        dim_hooks=dim_hooks,
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode,
        opt_level=opt_level,
        fast_math=fast_math,
        stack_size=stack_size,
    )


Pipeline.wasm_arena_layout = _pipeline_wasm_arena_layout  # type: ignore[attr-defined]
Pipeline.compile_wasm = _pipeline_compile_wasm  # type: ignore[attr-defined]

__all__ = [
    "ArenaAllocation",
    "ArenaPlan",
    "Buffer",
    "BufferSpec",
    "CompiledPipeline",
    "DynamicDimHook",
    "LoopStage",
    "Pipeline",
    "PipelineError",
    "PipelineReport",
    "Protocol",
    "ScratchBuffer",
    "SliceRef",
    "SliceReport",
    "Stage",
    "Step",
    "WasmArenaLayout",
    "WasmBufferSlot",
    "WasmPipelineModule",
    "acquire",
    "buffer",
    "check",
    "compile_pipeline",
    "compile_pipeline_wasm",
    "copy",
    "emit_pipeline_c",
    "emit_wasm_pipeline_driver",
    "pipeline_from_program",
    "plan_wasm_arena",
    "proved_by_lean",
    "read",
    "release",
    "require",
    "retire",
    "wait",
]
