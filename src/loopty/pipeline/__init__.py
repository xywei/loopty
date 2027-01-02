"""Asynchronous pipelines and whole-pipeline arena lowering.

Strictly lazy package facade: importing ``loopty.pipeline`` or any submodule
(such as ``loopty.pipeline.out_of_core``, ``loopty.pipeline.blocks``, or
``loopty.pipeline.wasm_driver``) loads zero heavy dependencies.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_SUBMODULES = frozenset(
    {
        "arena",
        "blocks",
        "conditioning",
        "cost_partition",
        "edge_scales",
        "effects",
        "execution",
        "expr",
        "instructions",
        "launches",
        "layouts",
        "mpi",
        "mpi_nd",
        "native_drivers",
        "out_of_core",
        "protocol",
        "slicing",
        "stage_rewrites",
        "transfers",
        "value_ranges",
        "wasm_driver",
    }
)

_EXPORTS: dict[str, tuple[str, str]] = {
    # arena (public types only; internal stage wiring lives in loopty.pipeline.arena)
    "ArenaAllocation": ("loopty.pipeline.arena", "ArenaAllocation"),
    "ArenaPlan": ("loopty.pipeline.arena", "ArenaPlan"),
    "BufferSpec": ("loopty.pipeline.arena", "BufferSpec"),
    "CompiledPipeline": ("loopty.pipeline.arena", "CompiledPipeline"),
    "IndexView": ("loopty.pipeline.arena", "IndexView"),
    "ReshapeView": ("loopty.pipeline.arena", "ReshapeView"),
    "SliceRef": ("loopty.pipeline.arena", "SliceRef"),
    "SubView": ("loopty.pipeline.arena", "SubView"),
    "TensorView": ("loopty.pipeline.arena", "TensorView"),
    "_binding_target": ("loopty.pipeline.arena", "_binding_target"),
    "_host_c_math_flags": ("loopty.pipeline.arena", "_host_c_math_flags"),
    # conditioning
    "PipelineConditioning": ("loopty.pipeline.conditioning", "PipelineConditioning"),
    "ScaleEdge": ("loopty.pipeline.conditioning", "ScaleEdge"),
    # cost_partition
    "CostBalancedResult": ("loopty.pipeline.cost_partition", "CostBalancedResult"),
    "CostChunk": ("loopty.pipeline.cost_partition", "CostChunk"),
    "CostPartition": ("loopty.pipeline.cost_partition", "CostPartition"),
    "partition_by_cost": ("loopty.pipeline.cost_partition", "partition_by_cost"),
    "run_cost_balanced": ("loopty.pipeline.cost_partition", "run_cost_balanced"),
    # expr
    "_eval_dim_expr": ("loopty.pipeline.expr", "eval_dim_expr"),
    "eval_dim_expr": ("loopty.pipeline.expr", "eval_dim_expr"),
    # native_drivers
    "CompiledCPipeline": ("loopty.pipeline.native_drivers", "CompiledCPipeline"),
    "CompiledOpenCLPipeline": (
        "loopty.pipeline.native_drivers",
        "CompiledOpenCLPipeline",
    ),
    "CudaPipelineDriver": ("loopty.pipeline.native_drivers", "CudaPipelineDriver"),
    "compile_pipeline_c": ("loopty.pipeline.native_drivers", "compile_pipeline_c"),
    "compile_pipeline_cuda": (
        "loopty.pipeline.native_drivers",
        "compile_pipeline_cuda",
    ),
    "compile_pipeline_opencl": (
        "loopty.pipeline.native_drivers",
        "compile_pipeline_opencl",
    ),
    "emit_cuda_driver": ("loopty.pipeline.native_drivers", "emit_cuda_driver"),
    # protocol
    "Buffer": ("loopty.pipeline.protocol", "Buffer"),
    "PipelineError": ("loopty.pipeline.protocol", "PipelineError"),
    "PipelineReport": ("loopty.pipeline.protocol", "PipelineReport"),
    "Protocol": ("loopty.pipeline.protocol", "Protocol"),
    "Step": ("loopty.pipeline.protocol", "Step"),
    "_theorem_path": ("loopty.pipeline.protocol", "_theorem_path"),
    "acquire": ("loopty.pipeline.protocol", "acquire"),
    "buffer": ("loopty.pipeline.protocol", "buffer"),
    "check": ("loopty.pipeline.protocol", "check"),
    "copy": ("loopty.pipeline.protocol", "copy"),
    "proved_by_lean": ("loopty.pipeline.protocol", "proved_by_lean"),
    "read": ("loopty.pipeline.protocol", "read"),
    "release": ("loopty.pipeline.protocol", "release"),
    "require": ("loopty.pipeline.protocol", "require"),
    "retire": ("loopty.pipeline.protocol", "retire"),
    "wait": ("loopty.pipeline.protocol", "wait"),
    # slicing
    "SliceReport": ("loopty.pipeline.slicing", "SliceReport"),
    "_estimate_domain_points": ("loopty.pipeline.slicing", "_estimate_domain_points"),
    "_estimate_term_work": ("loopty.pipeline.slicing", "_estimate_term_work"),
    # wasm_driver
    "DynamicDimHook": ("loopty.pipeline.wasm_driver", "DynamicDimHook"),
    "WasmArenaLayout": ("loopty.pipeline.wasm_driver", "WasmArenaLayout"),
    "WasmBufferSlot": ("loopty.pipeline.wasm_driver", "WasmBufferSlot"),
    "WasmPipelineModule": ("loopty.pipeline.wasm_driver", "WasmPipelineModule"),
    "compile_pipeline_wasm": (
        "loopty.pipeline.wasm_driver",
        "compile_pipeline_wasm",
    ),
    "emit_wasm_pipeline_driver": (
        "loopty.pipeline.wasm_driver",
        "emit_wasm_pipeline_driver",
    ),
    "plan_wasm_arena": ("loopty.pipeline.wasm_driver", "plan_wasm_arena"),
}

__all__ = [
    "ArenaAllocation",
    "ArenaPlan",
    "Buffer",
    "BufferSpec",
    "CompiledCPipeline",
    "CompiledOpenCLPipeline",
    "CompiledPipeline",
    "CostBalancedResult",
    "CostChunk",
    "CostPartition",
    "CudaPipelineDriver",
    "DynamicDimHook",
    "IndexView",
    "PipelineConditioning",
    "PipelineError",
    "PipelineReport",
    "Protocol",
    "ReshapeView",
    "ScaleEdge",
    "SliceRef",
    "SliceReport",
    "Step",
    "SubView",
    "TensorView",
    "WasmArenaLayout",
    "WasmBufferSlot",
    "WasmPipelineModule",
    "acquire",
    "buffer",
    "check",
    "compile_pipeline_c",
    "compile_pipeline_cuda",
    "compile_pipeline_opencl",
    "compile_pipeline_wasm",
    "copy",
    "emit_cuda_driver",
    "emit_wasm_pipeline_driver",
    "partition_by_cost",
    "plan_wasm_arena",
    "proved_by_lean",
    "read",
    "release",
    "require",
    "retire",
    "run_cost_balanced",
    "wait",
]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.pipeline.{name}")
        globals()[name] = mod
        return mod
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_SUBMODULES, *_EXPORTS})


if TYPE_CHECKING:
    from loopty.pipeline.arena import (
        ArenaAllocation as ArenaAllocation,
    )
    from loopty.pipeline.arena import (
        ArenaPlan as ArenaPlan,
    )
    from loopty.pipeline.arena import (
        BufferSpec as BufferSpec,
    )
    from loopty.pipeline.arena import (
        CompiledPipeline as CompiledPipeline,
    )
    from loopty.pipeline.arena import (
        IndexView as IndexView,
    )
    from loopty.pipeline.arena import (
        ReshapeView as ReshapeView,
    )
    from loopty.pipeline.arena import (
        SliceRef as SliceRef,
    )
    from loopty.pipeline.arena import (
        SubView as SubView,
    )
    from loopty.pipeline.arena import (
        TensorView as TensorView,
    )
    from loopty.pipeline.conditioning import (
        PipelineConditioning as PipelineConditioning,
    )
    from loopty.pipeline.conditioning import (
        ScaleEdge as ScaleEdge,
    )
    from loopty.pipeline.cost_partition import (
        CostBalancedResult as CostBalancedResult,
    )
    from loopty.pipeline.cost_partition import (
        CostChunk as CostChunk,
    )
    from loopty.pipeline.cost_partition import (
        CostPartition as CostPartition,
    )
    from loopty.pipeline.cost_partition import (
        partition_by_cost as partition_by_cost,
    )
    from loopty.pipeline.cost_partition import (
        run_cost_balanced as run_cost_balanced,
    )
    from loopty.pipeline.native_drivers import (
        CompiledCPipeline as CompiledCPipeline,
    )
    from loopty.pipeline.native_drivers import (
        CompiledOpenCLPipeline as CompiledOpenCLPipeline,
    )
    from loopty.pipeline.native_drivers import (
        CudaPipelineDriver as CudaPipelineDriver,
    )
    from loopty.pipeline.native_drivers import (
        compile_pipeline_c as compile_pipeline_c,
    )
    from loopty.pipeline.native_drivers import (
        compile_pipeline_cuda as compile_pipeline_cuda,
    )
    from loopty.pipeline.native_drivers import (
        compile_pipeline_opencl as compile_pipeline_opencl,
    )
    from loopty.pipeline.native_drivers import (
        emit_cuda_driver as emit_cuda_driver,
    )
    from loopty.pipeline.protocol import (
        Buffer as Buffer,
    )
    from loopty.pipeline.protocol import (
        PipelineError as PipelineError,
    )
    from loopty.pipeline.protocol import (
        PipelineReport as PipelineReport,
    )
    from loopty.pipeline.protocol import (
        Protocol as Protocol,
    )
    from loopty.pipeline.protocol import (
        Step as Step,
    )
    from loopty.pipeline.protocol import (
        acquire as acquire,
    )
    from loopty.pipeline.protocol import (
        buffer as buffer,
    )
    from loopty.pipeline.protocol import (
        check as check,
    )
    from loopty.pipeline.protocol import (
        copy as copy,
    )
    from loopty.pipeline.protocol import (
        proved_by_lean as proved_by_lean,
    )
    from loopty.pipeline.protocol import (
        read as read,
    )
    from loopty.pipeline.protocol import (
        release as release,
    )
    from loopty.pipeline.protocol import (
        require as require,
    )
    from loopty.pipeline.protocol import (
        retire as retire,
    )
    from loopty.pipeline.protocol import (
        wait as wait,
    )
    from loopty.pipeline.slicing import SliceReport as SliceReport
    from loopty.pipeline.wasm_driver import (
        DynamicDimHook as DynamicDimHook,
    )
    from loopty.pipeline.wasm_driver import (
        WasmArenaLayout as WasmArenaLayout,
    )
    from loopty.pipeline.wasm_driver import (
        WasmBufferSlot as WasmBufferSlot,
    )
    from loopty.pipeline.wasm_driver import (
        WasmPipelineModule as WasmPipelineModule,
    )
    from loopty.pipeline.wasm_driver import (
        compile_pipeline_wasm as compile_pipeline_wasm,
    )
    from loopty.pipeline.wasm_driver import (
        emit_wasm_pipeline_driver as emit_wasm_pipeline_driver,
    )
    from loopty.pipeline.wasm_driver import (
        plan_wasm_arena as plan_wasm_arena,
    )
