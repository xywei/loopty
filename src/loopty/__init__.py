"""loopty: loopy, with types.

loopty is loop + ty, for types: a typed polyhedral layer over loopy
(https://github.com/inducer/loopy). Kernels are decorated Python functions. Their
bodies run natively under plain ``python`` as the reference implementation and
are traced under loopty to build a typed term; nothing is parsed, because
annotations are evaluated and bodies are executed once against a generic point.

Types are isl objects. A statement's type is its iteration domain (an isl set)
together with its read, write, and accumulation footprints (isl maps), so type
checking is emptiness, subset, and bijectivity, and dependences are derived by
flow analysis rather than declared. Index types include ragged, dependent shapes,
so CSR-style data is a dependent sum and disjointness and in-bounds facts come
from the shape rather than from offset arithmetic. Loop transformations are casts
along bijections: any transformation may be applied, and a small isl checker
either accepts it or rejects it with a concrete pair of statement instances.
loopy generates the code (C, OpenCL, CUDA).

loopty is the first plugin for its sister project lanky (a Python-hosted proof
language over Lean 4; https://github.com/xywei/lanky): loopty's typing rules emit
facts into lanky's ledger, its isl oracle decides the Presburger ones, and the
residual obligations become lanky claims.

Status: in development, and honest about it; the README's status list is the
long form. A decorated kernel runs natively on numpy, traces to a term, states
its obligations as facts that ``lanky check`` prints with the oracle that
decided each one, lowers through loopy, and runs on the C target with its
result compared against the Python body at the tolerance its types state. Each
schedule step is checked as a cast and refused with a witness pair when it
would reorder a dependence, and asked separately whether the target can build
it at all. What is not here: a dependent sum deeper than two axes, and any
execution on a device from a development machine.

``import loopty`` imports nothing but this module. Each name below comes from its
own module the first time it is used, so the import costs no loopy and no islpy,
and a file that defines kernels and runs them natively never imports loopy.
islpy arrives with the first name that needs the tracer, such as ``kernel``.
"""

from __future__ import annotations

import importlib
import sys
import time
from types import ModuleType
from typing import TYPE_CHECKING
from typing import Any as _TypingAny

__version__ = "0.14.1"

#: When this process imported loopty, on the clock file times are kept in.
#: A source file changed after it may not be the code the process runs,
#: which the build cache asks (:mod:`loopty.build_cache`).
_IMPORTED_NS = time.time_ns()

#: The module each top-level name is defined in, imported on first use.
_EXPORTS = {
    "Access": "loopty.term",
    "All": "loopty.guards",
    "Any": "loopty.guards",
    "Arr": "loopty.arr",
    "ArrType": "loopty.term",
    "AutotuneResult": "loopty.autotune",
    "AutotuneSpace": "loopty.autotune",
    "AutotuneTrial": "loopty.autotune",
    "BlockQuant": "loopty.quantize",
    "Bool": "lanky.prelude",
    "BudgetPlan": "loopty.budget",
    "CalibratedDevice": "loopty.profiler",
    "ChunkPartition": "loopty.out_of_core",
    "ChunkSpec": "loopty.out_of_core",
    "CompiledDispatch": "loopty.guards",
    "CompilerFeedback": "loopty.profiler",
    "Complex": "lanky.prelude",
    "Const": "loopty.specialize",
    "ContractReport": "loopty.contracts",
    "ContractViolation": "loopty.contracts",
    "DType": "loopty.specialize",
    "DetectedDot": "loopty.dot_isa",
    "Dim": "lanky.terms",
    "DispatchBranch": "loopty.guards",
    "DispatchSchedule": "loopty.guards",
    "Distinct": "loopty.idx",
    "Divisible": "loopty.guards",
    "DomainContractCertificate": "loopty.tcb_gate",
    "DotSpec": "loopty.dot_isa",
    "DoubleBufferedStream": "loopty.launches",
    "Eq": "loopty.guards",
    "EvolutionEntry": "loopty.evolve",
    "EvolutionLedger": "loopty.evolve",
    "FP8ScaledBlock": "loopty.precision",
    "Fin": "loopty.idx",
    "FusedKernelResult": "loopty.fusion",
    "FusionError": "loopty.fusion",
    "Guard": "loopty.guards",
    "IllegalCast": "loopty.schedule",
    "IllegalRewrite": "loopty.rewriting",
    "IllegalStreaming": "loopty.streaming",
    "Int": "lanky.prelude",
    "Int4": "loopty.layout",
    "IslOracle": "loopty.oracle",
    "IslQuotaExceeded": "loopty._isl_quota",
    "Kernel": "loopty.kernel",
    "LaunchPlan": "loopty.launches",
    "LayoutTransform": "loopty.layout",
    "LegalMove": "loopty.evolve",
    "LittlesLawAnalysis": "loopty.roofline",
    "LoopStage": "loopty.pipeline",
    "MathPolicy": "loopty.fast_math",
    "MigrationCertificate": "loopty.migrate",
    "MigrationDraft": "loopty.migrate",
    "MixedPrecisionCompiled": "loopty.precision",
    "MixedPrecisionSchedule": "loopty.precision",
    "NVFP4Block": "loopty.precision",
    "Nat": "lanky.prelude",
    "Not": "loopty.guards",
    "OptimizationOpportunity": "loopty.roofline",
    "OutOfCoreStats": "loopty.out_of_core",
    "OutOfCoreStream": "loopty.out_of_core",
    "PackedWeights": "loopty.quantize",
    "ParityCheck": "loopty.evolve",
    "PerformanceContract": "loopty.contracts",
    "PerformanceContractError": "loopty.contracts",
    "PerformanceWarning": "loopty.cost_model",
    "Pipeline": "loopty.pipeline",
    "PrecisionBudgetError": "loopty.precision",
    "PrecisionPlan": "loopty.precision",
    "PrecisionSpec": "loopty.precision",
    "PrecisionTraceReport": "loopty.precision",
    "PrecisionTracer": "loopty.precision",
    "ProfileReport": "loopty.profiler",
    "Program": "loopty.kernel",
    "QuantBlockLayout": "loopty.layout",
    "QuantizedActivations": "loopty.quantize",
    "QuantizedSchedule": "loopty.quantize",
    "Ragged": "loopty.arr",
    "RangeBound": "loopty.guards",
    "Real": "lanky.prelude",
    "Reduction": "loopty.term",
    "RooflineDelta": "loopty.evolve",
    "RooflineReport": "loopty.roofline",
    "RowBlockLayout": "loopty.layout",
    "Rows": "loopty.compiled",
    "Schedule": "loopty.schedule",
    "ScopedTemp": "loopty.term",
    "Scratch": "loopty.arr",
    "Sigma": "loopty.domain",
    "SliceReport": "loopty.pipeline",
    "SolverRooflineReport": "loopty.roofline",
    "SolverStage": "loopty.roofline",
    "Stage": "loopty.pipeline",
    "StagePrecisionStats": "loopty.precision",
    "Stmt": "loopty.term",
    "StrideOne": "loopty.guards",
    "Table": "loopty.table",
    "Term": "loopty.term",
    "TilePackLayout": "loopty.layout",
    "TraceError": "loopty.trace",
    "UInt4": "loopty.layout",
    "UnbuildableSchedule": "loopty.schedule",
    "UnsupportedTemplateLowering": "loopty.tcb_gate",
    "VRAMBudgetExceeded": "loopty.out_of_core",
    "WasmCompiled": "loopty.wasm",
    "WasmModule": "loopty.wasm",
    "WaterfallSchedule": "loopty.waterfall",
    "WaterfallStrip": "loopty.waterfall",
    "Where": "loopty.domain",
    "WideningDotLowering": "loopty.dot_isa",
    "WorkloadCase": "loopty.evolve",
    "WorkloadSuite": "loopty.evolve",
    "analyze_roofline": "loopty.roofline",
    "analyze_solver_roofline": "loopty.roofline",
    "argmax": "loopty.reduction",
    "argmin": "loopty.reduction",
    "assert_isa": "loopty.contracts",
    "assert_max_barriers": "loopty.contracts",
    "assert_min_roofline_fraction": "loopty.contracts",
    "assert_tiled": "loopty.contracts",
    "assert_vector_width": "loopty.contracts",
    "assert_zero_spills": "loopty.contracts",
    "atomic_max": "loopty.arr",
    "atomic_min": "loopty.arr",
    "atomic_or": "loopty.arr",
    "attention_block": "loopty.blocks",
    "autotune": "loopty.autotune",
    "calibrate_device": "loopty.profiler",
    "cast_precision": "loopty.precision",
    "check_contracts": "loopty.contracts",
    "check_dot_obligations": "loopty.dot_isa",
    "check_precision_budget": "loopty.precision",
    "compile_pipeline": "loopty.pipeline",
    "compile_wasm": "loopty.wasm",
    "compile_wasm_module": "loopty.wasm",
    "covers_all": "loopty.guards",
    "declare_domain": "loopty.domain",
    "decode_fp8_e4m3": "loopty.precision",
    "decode_nvfp4": "loopty.precision",
    "default_isl_max_ops": "loopty._isl_quota",
    "detect_widening_dots": "loopty.dot_isa",
    "diff_roofline": "loopty.evolve",
    "dims": "lanky.terms",
    "disjoint": "loopty.guards",
    "domain_product": "loopty.domain",
    "dot_error_bound": "loopty.precision",
    "dynamic_range_safe": "loopty.precision",
    "emit_code": "loopty.executor",
    "emit_isa_dot_helper": "loopty.dot_isa",
    "emit_pipeline_c": "loopty.pipeline",
    "emit_wasm_c": "loopty.wasm",
    "encode_fp8_e4m3": "loopty.precision",
    "encode_nvfp4": "loopty.precision",
    "encoder_stack": "loopty.blocks",
    "enforce_contracts": "loopty.contracts",
    "facts_for": "loopty.typing",
    "fit_budget": "loopty.budget",
    "fp64_dmma_gemm_schedule": "loopty.cuda.dmma",
    "freestanding_math_preamble": "loopty.fast_math",
    "from_cuda": "loopty.migrate",
    "from_cython": "loopty.migrate",
    "from_jax": "loopty.migrate",
    "from_julia": "loopty.migrate",
    "from_loopy": "loopty.migrate",
    "from_numba": "loopty.migrate",
    "from_numpy": "loopty.migrate",
    "from_opencl": "loopty.migrate",
    "from_scipy": "loopty.migrate",
    "fuse_chain": "loopty.fusion",
    "fuse_kernels": "loopty.fusion",
    "gamma_n": "loopty.precision",
    "get_precision_spec": "loopty.precision",
    "inspect_compiler_feedback": "loopty.profiler",
    "invalidate_checked": "loopty.device_contract",
    "isl_quota": "loopty._isl_quota",
    "kernel": "loopty.kernel",
    "launch_plan": "loopty.launches",
    "layout": "loopty.layout",
    "legal_moves": "loopty.evolve",
    "let": "loopty.math",
    "library": "loopty.library",
    "linear_block": "loopty.blocks",
    "lower_widening_dot": "loopty.dot_isa",
    "math_policy_for": "loopty.fast_math",
    "mlp_block": "loopty.blocks",
    "pack_weights": "loopty.quantize",
    "parse_clang_rpass": "loopty.profiler",
    "parse_ptxas_output": "loopty.profiler",
    "partition_chunks": "loopty.out_of_core",
    "per_box_rescale": "loopty.precision",
    "per_box_unscale": "loopty.precision",
    "pipeline_from_program": "loopty.pipeline",
    "profile_kernel": "loopty.profiler",
    "program": "loopty.kernel",
    "quantize_activations_q8": "loopty.quantize",
    "quantize_kernel": "loopty.quantize",
    "quantize_layer_map": "loopty.quantize",
    "quantize_tensor": "loopty.precision",
    "recommend_precision": "loopty.precision",
    "reduce_max": "loopty.reduction",
    "reduce_min": "loopty.reduction",
    "reduce_sum": "loopty.reduction",
    "residual_norm_block": "loopty.blocks",
    "running_max": "loopty.streaming",
    "scope": "loopty.handles",
    "scratch": "loopty.arr",
    "select_minimal_precision": "loopty.precision",
    "specialize_when": "loopty.guards",
    "stream_batches": "loopty.launches",
    "stream_out_of_core": "loopty.out_of_core",
    "suggest_optimizations": "loopty.roofline",
    "table": "loopty.table",
    "tested": "loopty.tested",
    "tile_waterfall": "loopty.waterfall",
    "trace": "loopty.trace",
    "trace_precision": "loopty.precision",
    "upstream": "loopty.upstream",
    "verify_migration": "loopty.migrate",
    "verify_parity": "loopty.evolve",
    "verify_partition": "loopty.out_of_core",
    "verify_template_domain_contract": "loopty.tcb_gate",
    # Removed in 0.4: kept importable so that using it raises with the if to
    # write (loopty.trace.when), but omitted from __all__.
    "when": "loopty.trace",
}

#: Compatibility aliases, each to the exported name it stands for. ``sum`` is
#: the development API's name for ``reduce_sum``; new kernel code should use
#: ``reduce_sum``, which makes the operation's Loopty ownership explicit. It is
#: not in ``__all__``, so that ``from loopty import *`` leaves the builtin
#: ``sum`` alone.
_ALIASES = {"sum": "reduce_sum"}

__all__ = [
    "Access",
    "All",
    "Any",
    "Arr",
    "ArrType",
    "AutotuneResult",
    "AutotuneSpace",
    "AutotuneTrial",
    "BlockQuant",
    "Bool",
    "BudgetPlan",
    "CalibratedDevice",
    "ChunkPartition",
    "ChunkSpec",
    "CompiledDispatch",
    "CompilerFeedback",
    "Complex",
    "Const",
    "ContractReport",
    "ContractViolation",
    "DType",
    "DetectedDot",
    "Dim",
    "DispatchBranch",
    "DispatchSchedule",
    "Distinct",
    "Divisible",
    "DomainContractCertificate",
    "DotSpec",
    "DoubleBufferedStream",
    "Eq",
    "EvolutionEntry",
    "EvolutionLedger",
    "FP8ScaledBlock",
    "Fin",
    "FusedKernelResult",
    "FusionError",
    "Guard",
    "IllegalCast",
    "IllegalRewrite",
    "IllegalStreaming",
    "Int",
    "Int4",
    "IslOracle",
    "IslQuotaExceeded",
    "Kernel",
    "LaunchPlan",
    "LayoutTransform",
    "LegalMove",
    "LittlesLawAnalysis",
    "LoopStage",
    "MathPolicy",
    "MigrationCertificate",
    "MigrationDraft",
    "MixedPrecisionCompiled",
    "MixedPrecisionSchedule",
    "NVFP4Block",
    "Nat",
    "Not",
    "OptimizationOpportunity",
    "OutOfCoreStats",
    "OutOfCoreStream",
    "PackedWeights",
    "ParityCheck",
    "PerformanceContract",
    "PerformanceContractError",
    "PerformanceWarning",
    "Pipeline",
    "PrecisionBudgetError",
    "PrecisionPlan",
    "PrecisionSpec",
    "PrecisionTraceReport",
    "PrecisionTracer",
    "ProfileReport",
    "Program",
    "QuantBlockLayout",
    "QuantizedActivations",
    "QuantizedSchedule",
    "Ragged",
    "RangeBound",
    "Real",
    "Reduction",
    "RooflineDelta",
    "RooflineReport",
    "RowBlockLayout",
    "Rows",
    "Schedule",
    "ScopedTemp",
    "Scratch",
    "Sigma",
    "SliceReport",
    "SolverRooflineReport",
    "SolverStage",
    "Stage",
    "StagePrecisionStats",
    "Stmt",
    "StrideOne",
    "Table",
    "Term",
    "TilePackLayout",
    "TraceError",
    "UInt4",
    "UnbuildableSchedule",
    "UnsupportedTemplateLowering",
    "VRAMBudgetExceeded",
    "WasmCompiled",
    "WasmModule",
    "WaterfallSchedule",
    "WaterfallStrip",
    "Where",
    "WideningDotLowering",
    "WorkloadCase",
    "WorkloadSuite",
    "__version__",
    "analyze_roofline",
    "analyze_solver_roofline",
    "argmax",
    "argmin",
    "assert_isa",
    "assert_max_barriers",
    "assert_min_roofline_fraction",
    "assert_tiled",
    "assert_vector_width",
    "assert_zero_spills",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "attention_block",
    "autotune",
    "calibrate_device",
    "cast_precision",
    "check_contracts",
    "check_dot_obligations",
    "compile_pipeline",
    "compile_wasm",
    "compile_wasm_module",
    "covers_all",
    "declare_domain",
    "decode_fp8_e4m3",
    "decode_nvfp4",
    "default_isl_max_ops",
    "detect_widening_dots",
    "diff_roofline",
    "dims",
    "disjoint",
    "domain_product",
    "emit_code",
    "emit_isa_dot_helper",
    "emit_pipeline_c",
    "emit_wasm_c",
    "encode_fp8_e4m3",
    "encode_nvfp4",
    "encoder_stack",
    "enforce_contracts",
    "facts_for",
    "fit_budget",
    "fp64_dmma_gemm_schedule",
    "freestanding_math_preamble",
    "from_cuda",
    "from_cython",
    "from_jax",
    "from_julia",
    "from_loopy",
    "from_numba",
    "from_numpy",
    "from_opencl",
    "from_scipy",
    "fuse_chain",
    "fuse_kernels",
    "get_precision_spec",
    "inspect_compiler_feedback",
    "invalidate_checked",
    "isl_quota",
    "kernel",
    "launch_plan",
    "layout",
    "legal_moves",
    "let",
    "library",
    "linear_block",
    "lower_widening_dot",
    "math_policy_for",
    "mlp_block",
    "pack_weights",
    "parse_clang_rpass",
    "parse_ptxas_output",
    "partition_chunks",
    "per_box_rescale",
    "per_box_unscale",
    "pipeline_from_program",
    "profile_kernel",
    "program",
    "quantize_activations_q8",
    "quantize_kernel",
    "quantize_layer_map",
    "quantize_tensor",
    "recommend_precision",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
    "residual_norm_block",
    "running_max",
    "scope",
    "scratch",
    "specialize_when",
    "stream_batches",
    "stream_out_of_core",
    "suggest_optimizations",
    "table",
    "tested",
    "tile_waterfall",
    "trace",
    "trace_precision",
    "upstream",
    "verify_migration",
    "verify_parity",
    "verify_partition",
    "verify_template_domain_contract",
]


def __getattr__(name: str) -> _TypingAny:
    """Import a top-level name from its module the first time it is asked for."""
    exported = _ALIASES.get(name, name)
    module = _EXPORTS.get(exported)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(module)
    if not hasattr(mod, exported):
        if module == "lanky.terms" and exported in ("Dim", "dims"):
            raise ImportError(
                f"loopty.{name} requires lanky>=0.8.0 (missing {module}.{exported})"
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(mod, exported)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS, *_ALIASES})


class _Package(ModuleType):
    """The ``loopty`` module, which keeps ``kernel`` and ``trace`` the functions.

    Both names are also submodules, and importing a submodule binds it on its
    package under its own name. That used to happen before this module bound
    the functions, which it did eagerly. Now the submodule can be imported
    first, and lanky's plugin discovery does exactly that before it imports a
    kernel file, so ``from loopty import kernel`` would give the module and
    ``@kernel`` would fail. That one binding is dropped here, and the name is
    looked up through :func:`__getattr__` as every other one is.
    """

    def __setattr__(self, name: str, value: _TypingAny) -> None:
        if (
            name in _EXPORTS
            and isinstance(value, ModuleType)
            and value.__name__ == f"{__name__}.{name}"
        ):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package

if TYPE_CHECKING:
    from typing import Annotated, TypeVar

    from lanky.prelude import Bool, Complex, Int, Nat, Real
    from lanky.terms import Dim, dims

    from loopty._isl_quota import IslQuotaExceeded, default_isl_max_ops, isl_quota
    from loopty.arr import (
        Ragged,
        atomic_max,
        atomic_min,
        atomic_or,
        scratch,
    )
    from loopty.autotune import (
        AutotuneResult,
        AutotuneSpace,
        AutotuneTrial,
        autotune,
    )
    from loopty.blocks import (
        attention_block,
        encoder_stack,
        linear_block,
        mlp_block,
        residual_norm_block,
    )
    from loopty.budget import BudgetPlan, fit_budget
    from loopty.compiled import Rows
    from loopty.contracts import (
        ContractReport,
        ContractViolation,
        PerformanceContract,
        PerformanceContractError,
        assert_isa,
        assert_max_barriers,
        assert_min_roofline_fraction,
        assert_tiled,
        assert_vector_width,
        assert_zero_spills,
        check_contracts,
        enforce_contracts,
    )
    from loopty.cost_model import PerformanceWarning
    from loopty.device_contract import invalidate_checked
    from loopty.domain import Sigma, Where, declare_domain, domain_product
    from loopty.dot_isa import (
        DetectedDot,
        DotSpec,
        WideningDotLowering,
        check_dot_obligations,
        detect_widening_dots,
        emit_isa_dot_helper,
        lower_widening_dot,
    )
    from loopty.evolve import (
        EvolutionEntry,
        EvolutionLedger,
        LegalMove,
        ParityCheck,
        RooflineDelta,
        WorkloadCase,
        WorkloadSuite,
        diff_roofline,
        legal_moves,
        verify_parity,
    )
    from loopty.fast_math import (
        MathPolicy,
        freestanding_math_preamble,
        math_policy_for,
    )
    from loopty.fusion import (
        FusedKernelResult,
        FusionError,
        fuse_chain,
        fuse_kernels,
    )
    from loopty.guards import (
        All,
        Any,
        CompiledDispatch,
        DispatchBranch,
        DispatchSchedule,
        Divisible,
        Eq,
        Guard,
        Not,
        RangeBound,
        StrideOne,
        covers_all,
        disjoint,
        specialize_when,
    )
    from loopty.handles import scope
    from loopty.kernel import Kernel, Program, kernel, program
    from loopty.launches import (
        DoubleBufferedStream,
        LaunchPlan,
        launch_plan,
        stream_batches,
    )
    from loopty.layout import (
        Int4,
        LayoutTransform,
        QuantBlockLayout,
        RowBlockLayout,
        TilePackLayout,
        UInt4,
        layout,
    )
    from loopty.library import library
    from loopty.math import let
    from loopty.migrate import (
        MigrationCertificate,
        MigrationDraft,
        from_cuda,
        from_cython,
        from_jax,
        from_julia,
        from_loopy,
        from_numba,
        from_numpy,
        from_opencl,
        from_scipy,
        verify_migration,
    )
    from loopty.oracle import IslOracle
    from loopty.out_of_core import (
        ChunkPartition,
        ChunkSpec,
        OutOfCoreStats,
        OutOfCoreStream,
        VRAMBudgetExceeded,
        partition_chunks,
        stream_out_of_core,
        verify_partition,
    )
    from loopty.pipeline import (
        LoopStage,
        Pipeline,
        SliceReport,
        Stage,
        compile_pipeline,
        emit_pipeline_c,
        pipeline_from_program,
    )
    from loopty.precision import (
        FP8ScaledBlock,
        MixedPrecisionCompiled,
        MixedPrecisionSchedule,
        NVFP4Block,
        PrecisionBudgetError,
        PrecisionPlan,
        PrecisionSpec,
        PrecisionTracer,
        PrecisionTraceReport,
        StagePrecisionStats,
        cast_precision,
        decode_fp8_e4m3,
        decode_nvfp4,
        encode_fp8_e4m3,
        encode_nvfp4,
        get_precision_spec,
        per_box_rescale,
        per_box_unscale,
        quantize_tensor,
        recommend_precision,
        trace_precision,
    )
    from loopty.profiler import (
        CalibratedDevice,
        CompilerFeedback,
        ProfileReport,
        calibrate_device,
        inspect_compiler_feedback,
        parse_clang_rpass,
        parse_ptxas_output,
        profile_kernel,
    )
    from loopty.quantize import (
        BlockQuant,
        PackedWeights,
        QuantizedActivations,
        QuantizedSchedule,
        pack_weights,
        quantize_activations_q8,
        quantize_kernel,
        quantize_layer_map,
    )
    from loopty.reduction import argmax, argmin, reduce_max, reduce_min, reduce_sum
    from loopty.rewriting import IllegalRewrite
    from loopty.roofline import (
        LittlesLawAnalysis,
        OptimizationOpportunity,
        RooflineReport,
        SolverRooflineReport,
        SolverStage,
        analyze_roofline,
        analyze_solver_roofline,
        suggest_optimizations,
    )
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule
    from loopty.specialize import DType
    from loopty.streaming import IllegalStreaming, running_max
    from loopty.table import Table, table
    from loopty.tcb_gate import (
        DomainContractCertificate,
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )
    from loopty.term import Access, ArrType, Reduction, ScopedTemp, Stmt, Term
    from loopty.tested import tested
    from loopty.trace import TraceError, trace
    from loopty.typing import facts_for
    from loopty.upstream import upstream
    from loopty.wasm import (
        WasmCompiled,
        WasmModule,
        compile_wasm,
        compile_wasm_module,
        emit_wasm_c,
    )
    from loopty.waterfall import WaterfallSchedule, WaterfallStrip, tile_waterfall

    _ConstT = TypeVar("_ConstT")
    Const = Annotated[_ConstT, "Const"]
    # Dependent index/array annotation constructors accept symbolic value
    # expressions (Dim, Fin[n + 1], RaggedSpec, DType) inside [...]; exposing
    # them as Any keeps downstream kernel signatures clean under mypy/pyright
    # while runtime constructors (Arr.zeros, Arr.ragged, Fin.loop) remain usable.
    Arr: _TypingAny
    Scratch: _TypingAny
    Fin: _TypingAny
    Distinct: _TypingAny

    sum = reduce_sum
