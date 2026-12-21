"""Asynchronous pipelines and whole-pipeline arena lowering.

This module is the public compatibility facade over four modular subsystems:

- :mod:`loopty._pipeline.protocol`: asynchronous TMA happens-before protocol
  checking (:class:`Protocol`, :class:`Step`, :class:`Buffer`, :func:`check`,
  :func:`require`, :func:`proved_by_lean`).
- :mod:`loopty._pipeline.arena`: whole-pipeline single-entrypoint C/Wasm
  lowering and liveness-colored scratch arena planning (:class:`Pipeline`,
  :class:`Stage`, :class:`LoopStage`, :class:`BufferSpec`, :class:`ArenaPlan`,
  :func:`emit_pipeline_c`, :func:`compile_pipeline`,
  :func:`pipeline_from_program`).
- :mod:`loopty._pipeline.slicing`: ISL backward demand slicing
  (:class:`SliceReport`).
- :mod:`loopty._pipeline.wasm_driver`: freestanding WebAssembly pipeline
  lowering and static linear-memory arena planning
  (:class:`WasmArenaLayout`, :class:`WasmBufferSlot`,
  :class:`WasmPipelineModule`, :class:`DynamicDimHook`,
  :func:`plan_wasm_arena`, :func:`emit_wasm_pipeline_driver`,
  :func:`compile_pipeline_wasm`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from loopty._pipeline.arena import (
    ArenaAllocation,
    ArenaPlan,
    BufferSpec,
    CompiledPipeline,
    IndexView,
    LoopStage,
    Pipeline,
    ReshapeView,
    SliceRef,
    Stage,
    SubView,
    TensorView,
    compile_pipeline,
    emit_pipeline_c,
    pipeline_from_program,
)
from loopty._pipeline.arena import (
    _binding_target as _binding_target,
)
from loopty._pipeline.arena import (
    _host_c_math_flags as _host_c_math_flags,
)
from loopty._pipeline.expr import eval_dim_expr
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
    _theorem_path as _theorem_path,
)
from loopty._pipeline.slicing import SliceReport
from loopty._pipeline.slicing import (
    _estimate_domain_points as _estimate_domain_points,
)
from loopty._pipeline.slicing import (
    _estimate_term_work as _estimate_term_work,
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

_eval_dim_expr = eval_dim_expr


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
    "IndexView",
    "LoopStage",
    "Pipeline",
    "PipelineError",
    "PipelineReport",
    "Protocol",
    "ReshapeView",
    "SliceRef",
    "SliceReport",
    "Stage",
    "Step",
    "SubView",
    "TensorView",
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
