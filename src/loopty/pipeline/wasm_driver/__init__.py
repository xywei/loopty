"""Freestanding WebAssembly pipeline driver and static workspace arena compiler.

Synthesizes a freestanding ``wasm32`` entrypoint driver from a verified
:class:`~loopty.pipeline.Pipeline` IR with static liveness-colored arena
layout, layer kernel deduplication, loop rolling, and dynamic dim hooks.
Imports only stdlib at module load time.
"""

from __future__ import annotations

from loopty.pipeline.wasm_driver.codegen import (
    _emit_rolled_block_c,
    _is_arithmetic_progression,
    _LoweredStageInfo,
    _match_repeated_flat_block,
    _normalize_fn_body_for_dedup,
    _parse_const_pointer_params,
    _prepare_unique_stage_schedules,
    _RenderedArg,
    _resolve_hooks_by_stage,
    _resolve_stage_call_args,
)
from loopty.pipeline.wasm_driver.driver import (
    _emit_driver_internal,
    compile_pipeline_wasm,
    emit_wasm_pipeline_driver,
)
from loopty.pipeline.wasm_driver.layout import (
    _CONST_WORD_RE,
    _DTYPE_ITEMSIZE,
    _DTYPE_TO_C,
    _IDENT_RE,
    _NON_IDENT_RE,
    _VALID_ROLES,
    _WEIGHT_EXACT_NAMES,
    _WEIGHT_PREFIXES,
    _WEIGHT_SUFFIXES,
    DynamicDimHook,
    WasmArenaLayout,
    WasmBufferSlot,
    _align_up,
    _classify_weight_names,
    _dtype_name,
    _pipeline_kernel_temp_specs,
    _slots_overlap,
    plan_wasm_arena,
)
from loopty.pipeline.wasm_driver.runtime import (
    _NODE_ARENA_RUNNER,
    WasmPipelineModule,
    _run_pipeline_arena_wasm,
)

__all__ = [
    "DynamicDimHook",
    "WasmArenaLayout",
    "WasmBufferSlot",
    "WasmPipelineModule",
    "compile_pipeline_wasm",
    "emit_wasm_pipeline_driver",
    "plan_wasm_arena",
]

_INTERNAL_EXPORTS = (
    _CONST_WORD_RE,
    _DTYPE_ITEMSIZE,
    _DTYPE_TO_C,
    _IDENT_RE,
    _LoweredStageInfo,
    _NODE_ARENA_RUNNER,
    _NON_IDENT_RE,
    _RenderedArg,
    _VALID_ROLES,
    _WEIGHT_EXACT_NAMES,
    _WEIGHT_PREFIXES,
    _WEIGHT_SUFFIXES,
    _align_up,
    _classify_weight_names,
    _dtype_name,
    _emit_driver_internal,
    _emit_rolled_block_c,
    _is_arithmetic_progression,
    _match_repeated_flat_block,
    _normalize_fn_body_for_dedup,
    _parse_const_pointer_params,
    _pipeline_kernel_temp_specs,
    _prepare_unique_stage_schedules,
    _resolve_hooks_by_stage,
    _resolve_stage_call_args,
    _run_pipeline_arena_wasm,
    _slots_overlap,
)
