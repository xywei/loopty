"""Modularity ratchet tests for Wave M6 decomposed subpackages (#964)."""

from __future__ import annotations

from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M6 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M6 of #964 (formerly ~2,850-4,550 LOC monoliths).
WAVE_M6_SUBPACKAGES: tuple[str, ...] = (
    "backends/lower",
    "backends/lir_emitters",
    "derive/predicates",
    "backends/native_c",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m6_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M6 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M6_SUBPACKAGES:
        pkg_dir = root / rel_pkg
        old_monolith = pkg_dir.with_suffix(".py")
        assert not old_monolith.exists(), (
            f"Legacy monolith file still exists: {old_monolith.relative_to(root)}"
        )
        assert (pkg_dir / "__init__.py").is_file(), (
            f"Decomposed subpackage missing __init__.py: {rel_pkg}"
        )

        py_files = sorted(pkg_dir.rglob("*.py"))
        assert len(py_files) >= 2, (
            f"Expected multiple submodules in {rel_pkg}, found {len(py_files)}"
        )
        for path in py_files:
            loc = _line_count(path)
            if loc >= DECOMPOSED_MAX_LOC:
                violations.append(
                    f"{path.relative_to(root)}: {loc} LOC (>= {DECOMPOSED_MAX_LOC})"
                )

    assert not violations, (
        "Wave M6 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m6_public_and_internal_exports_preserved() -> None:
    """All 4 decomposed subpackages preserve their public and internal APIs."""
    from loopty.backends import lir_emitters, lower, native_c
    from loopty.derive import predicates

    for name in (
        "COUNT_PARAM",
        "COUNT_PARAM_REFLECTED",
        "DEFAULT_MAX_STACK_BYTES",
        "GCC_NO_CONTRACTION_PRAGMA",
        "NO_CONTRACTION_FLAG",
        "NO_CONTRACTION_PRAGMAS",
        "OPENMP_FLAG",
        "OPENMP_SIMD_FLAG",
        "POWER_INCLUDES",
        "RESERVED_PREFIX",
        "RESERVED_WORDS",
        "C_FLAGS",
        "MATH_ERRNO_FLAG",
        "WRAP_FLAG",
        "CheckedOpenCLTarget",
        "ExpressionLowerer",
        "HostLanes",
        "HostThreads",
        "InKernelOpenCLTarget",
        "InProcessCTarget",
        "LaunchWithoutConditionals",
        "Lowering",
        "LoweringError",
        "SourceCTarget",
        "StackLimitWarning",
        "WasmCTarget",
        "allows_contraction",
        "array_dtype",
        "count_param_name",
        "count_param_names",
        "heap_temporaries",
        "is_library_name",
        "is_reserved",
        "lower",
        "lower_generic",
        "max_stack_bytes",
        "numpy_dtype",
        "pyopencl_installed",
        "require_pyopencl",
        "target_for",
        "with_host_flags",
        "guarded_on_its_loops",
        "movable_temporaries",
        "reductions_of",
        "lower_opencl_vector_axes",
        "cuda_arch_of",
        "_Builder",
        "_NullBuilder",
        "_CExpressions",
        "_OpenCLExpressions",
        "_CudaFastExp2",
        "_NativeExp2",
        "_RealExp2",
        "_kernel_name",
        "_nest_domains",
        "_process_compiler",
        "_ProcessCompiler",
    ):
        assert hasattr(lower, name), f"Missing loopty.backends.lower.{name}"

    for name in (
        "KernelFeatures",
        "LIRCapabilityError",
        "LIRTargetAdapter",
        "LIRVerificationError",
        "analyze_kernel_features",
        "emit_cuda",
        "emit_for_target",
        "emit_opencl",
        "emit_wasm_c",
        "emit_wasm_wat",
        "validate_target_compatibility",
        "_SplitComplexMixin",
        "_OpenCLEmitter",
        "_CUDAEmitter",
        "_WasmCEmitter",
        "_WasmWATEmitter",
    ):
        assert hasattr(lir_emitters, name), (
            f"Missing loopty.backends.lir_emitters.{name}"
        )

    for name in (
        "DerivedKernel",
        "OrthogonalPolyFamily",
        "SoundnessTier",
        "TransformEvidence",
        "barycentric_interp",
        "barycentric_nodes_and_weights",
        "branchless_bsearch",
        "christoffel_darboux",
        "exact_predicate_sign",
        "expansion_sign",
        "expansion_sum",
        "golub_welsch",
        "grow_expansion",
        "kahan_diff_of_products",
        "log_semiring",
        "orthogonal_family",
        "qr_least_squares",
        "scale_expansion",
        "shewchuk_predicate",
        "singularity_subtract",
        "two_diff",
        "two_prod",
        "two_sum",
    ):
        assert hasattr(predicates, name), f"Missing loopty.derive.predicates.{name}"

    for name in (
        "BoundNativeCKernel",
        "CParamSpec",
        "CompilerCapabilities",
        "HostScratchPool",
        "NativeCKernel",
        "NativeCUnavailableError",
        "NotKept",
        "cached_native_c_kernel",
        "clear_native_c_cache",
        "compile_kernel",
        "compile_native_c",
        "find_c_compiler",
        "host_cpu_fingerprint",
        "native_c_available",
        "parse_c_entrypoint",
        "probe_c_compiler",
        "_DTYPE_NAME_TO_CTYPES",
        "_LOADED_LIB_CACHE",
        "_Loaded",
        "_Unit",
        "_called",
        "_emit_schedule_c_source",
        "_resolve_compile_flags",
        "subprocess",
    ):
        assert hasattr(native_c, name), f"Missing loopty.backends.native_c.{name}"
