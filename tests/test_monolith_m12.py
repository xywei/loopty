"""Modularity ratchet tests for Wave M12 decomposed subpackages (#964)."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M12 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M12 of #964 (formerly 1,550-1,786 LOC monoliths).
WAVE_M12_SUBPACKAGES: tuple[str, ...] = (
    "backends/exprs",
    "backends/wasm",
    "backends/wasm/recognize",
    "backends/cuda/hw_layout",
    "migrate/verify",
    "migrate/python_lifter",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m12_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M12 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M12_SUBPACKAGES:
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
        "Wave M12 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m12_intra_package_imports_are_strictly_acyclic() -> None:
    """Every Wave M12 subpackage has a strictly acyclic intra-package import DAG."""
    root = Path(loopty.__file__).parent

    for rel_pkg in WAVE_M12_SUBPACKAGES:
        pkg_dir = root / rel_pkg
        pkg_dotted = "loopty." + rel_pkg.replace("/", ".")
        py_files = sorted(p for p in pkg_dir.glob("*.py") if p.name != "__init__.py")
        subpkg_names = {
            d.name
            for d in pkg_dir.iterdir()
            if d.is_dir() and (d / "__init__.py").is_file()
        }
        mod_names = {p.stem for p in py_files} | subpkg_names
        edges: dict[str, set[str]] = defaultdict(set)

        for path in py_files:
            src_mod = path.stem
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.level == 1:
                    if node.module:
                        tgt = node.module.split(".")[0]
                        if tgt in mod_names and tgt != src_mod:
                            edges[src_mod].add(tgt)
                    else:
                        for alias in node.names:
                            if alias.name in mod_names and alias.name != src_mod:
                                edges[src_mod].add(alias.name)
                elif node.level == 0 and node.module:
                    if node.module == pkg_dotted:
                        for alias in node.names:
                            if alias.name in mod_names and alias.name != src_mod:
                                edges[src_mod].add(alias.name)
                    elif node.module.startswith(pkg_dotted + "."):
                        tgt = node.module[len(pkg_dotted) + 1 :].split(".")[0]
                        if tgt in mod_names and tgt != src_mod:
                            edges[src_mod].add(tgt)

        # Kahn's topological sort — any remaining node indicates a cycle.
        in_degree = dict.fromkeys(mod_names, 0)
        for src_mod, targets in edges.items():
            for tgt in targets:
                in_degree[tgt] += 1
        ready = [m for m, deg in in_degree.items() if deg == 0]
        visited = 0
        while ready:
            cur = ready.pop()
            visited += 1
            for tgt in edges[cur]:
                in_degree[tgt] -= 1
                if in_degree[tgt] == 0:
                    ready.append(tgt)

        assert visited == len(mod_names), (
            f"Intra-package import cycle detected in {rel_pkg}: {dict(edges)}"
        )


def test_wave_m12_public_and_internal_exports_preserved() -> None:
    """All 6 Wave M12 decomposed modules preserve their public and internal APIs."""
    from loopty.backends import exprs, wasm
    from loopty.backends.cuda import hw_layout
    from loopty.backends.wasm import recognize
    from loopty.migrate import python_lifter, verify

    for name in (
        "ExpressionLowerer",
        "expr_children",
        "reductions_of",
        "walk",
        "_BITWISE_LOWER",
        "_INTRINSICS",
        "_Keys",
        "_Path",
        "_ReplaceExprByKey",
        "_SumsByName",
        "_arrays_read_in_loopy_expr",
        "_beyond_integers",
        "_children",
        "_converted",
        "_distinguish_scalars",
        "_expr_paths",
        "_hoist_lets",
        "_is_literal",
        "_is_trivial_let",
        "_loopy_reduction_inames",
        "_names_in",
        "_order_is_prefix",
        "_outermost_loopy_sums",
        "_read_where",
        "_real_absolute",
        "_real_isfinite",
        "_reduction_nesting",
        "_refuse_untyped",
        "_same_set",
        "_scalar_dag",
        "_share_scalars",
        "_shared_sums",
        "_subtracted_zero",
        "_untyped",
        "_untyped_message",
        "_without_widening",
    ):
        assert hasattr(exprs, name), f"Missing loopty.backends.exprs.{name}"

    for name in (
        "WasmLoweringMatch",
        "emit_recognized_wasm_body",
        "recognize_wasm_lowering",
        "replace_c_function_body",
        "_C_PARAM_NAME_RE",
        "_C_SIG_RE",
        "_GELU_CUBIC_COEFF",
        "_GELU_SQRT_2_OVER_PI",
        "_arr_shape_1d",
        "_arr_shape_2d",
        "_as_float",
        "_call_name",
        "_dim_str",
        "_extract_c_param_names",
        "_flatten_prod",
        "_flatten_sum",
        "_is_close",
        "_is_dense_term",
        "_is_neg_of",
        "_is_one",
        "_is_scalar_f32",
        "_is_sub_1d",
        "_is_sub_2d",
        "_is_zero",
        "_match_abs",
        "_match_clamp_127",
        "_match_cube",
        "_match_diff",
        "_match_gelu_expr",
        "_match_layernorm_body",
        "_match_quant_tail",
        "_row_ptr",
        "_same_expr",
        "_subscript_parts",
        "_try_elementwise_gelu_or_tanh",
        "_try_embedding_layernorm_quant",
        "_try_gelu_quant_row",
        "_try_layernorm_quant",
        "_try_quant_row_i8",
        "_unwrap_cast",
        "_var_name",
    ):
        assert hasattr(recognize, name), (
            f"Missing loopty.backends.wasm.recognize.{name}"
        )

    for name in (
        "WasmCompiled",
        "WasmKernelSig",
        "WasmLoweringMatch",
        "WasmModule",
        "WasmParam",
        "WasmToolchain",
        "compile_wasm",
        "compile_wasm_module",
        "detect_wasm_runtime",
        "detect_wasm_toolchain",
        "emit_wasm_c",
        "examine_wasm_toolchain",
        "inspect_wasm_binary",
        "postprocess_wasm_c",
        "recognize_wasm_lowering",
        "run_export",
        "_CHECK_BUILD_LIMIT",
        "_EXPORT_MJS",
        "_FAST_MATH_DELEGATED",
        "_INCLUDE_RE",
        "_MATH_DEPS",
        "_MATH_IMPLS",
        "_MAX_STAGE_CACHE",
        "_NODE_RUNNER_SCRIPT",
        "_OMP_ANY_RE",
        "_OMP_SIMD_RE",
        "_RAW_C_CACHE",
        "_SCHED_STAGE_CACHE",
        "_SIMD_MNEMONICS",
        "_SIMD_MNEMONICS_SPEC",
        "_STRIPPED_HEADERS",
        "_TERM_STAGE_CACHE",
        "_VOID_FN_RE",
        "_WASM_ITEM_CACHE",
        "_align_up",
        "_annotate_entrypoint",
        "_bind_wasm_arguments",
        "_build_math_preamble",
        "_cached_loopy_device_code",
        "_coerce_scalar",
        "_compile_c_to_wasm",
        "_compile_cached_c",
        "_contraction_flags",
        "_cross_checks",
        "_default_export_name",
        "_detect_template_kind",
        "_execute_lowered_wasm",
        "_expr_contains_tanh",
        "_extract_signature",
        "_fast_math_for",
        "_find_zig_binary",
        "_generate_bundle_c",
        "_generate_mjs",
        "_generate_worker_js",
        "_grow_wasmtime_memory",
        "_instantiate_wasmtime",
        "_is_identity_schedule",
        "_js_array_ctor",
        "_lower_simd128_dot_idioms",
        "_needed_math_symbols",
        "_normalize_bundle",
        "_read_u32_leb",
        "_resolve_for_wasm",
        "_resolve_stage_for_target",
        "_run_check",
        "_run_js_runner_script",
        "_run_wasm_invocation",
        "_run_wasm_invocation_timed",
        "_run_with_js_runtime",
        "_run_with_wasmtime",
        "_scan_code_body_simd",
        "_skip_sleb",
        "_split_helpers_and_body",
        "_strip_headers_and_pragmas",
        "_unwrap_sched_or_kernel",
    ):
        assert hasattr(wasm, name), f"Missing loopty.backends.wasm.{name}"

    for name in (
        "DECIDED_BY",
        "DMMA_M8N8K4_F64",
        "MMA_LAYOUTS",
        "MMA_M16N8K16_F16",
        "WGMMA_M64N64K16_F16",
        "WGMMA_M64N128K16_F16",
        "BankConflictReport",
        "FragmentLayout",
        "FragmentPartitionProof",
        "RingProtocolProof",
        "SwizzleProof",
        "SwizzleSpec",
        "WarpGroupRingSpec",
        "analyze_bank_conflicts",
        "check_swizzle_bijection",
        "dmma_m8n8k4_f64",
        "lane_coords",
        "mma_m16n8k16_f16",
        "owner_of",
        "recommend_swizzle",
        "verify_mma_fragment_partition",
        "verify_tma_ring_protocol",
        "wgmma_m64n64k16_f16",
        "wgmma_m64n128k16_f16",
        "_RingState",
        "_build_dmma_m8n8k4_f64",
        "_build_mma_m16n8k16_f16",
        "_build_wgmma_m64nNk16_f16",
        "_check_finite_closure",
        "_find_non_involution_witness",
        "_is_power_of_two",
        "_log2_exact",
        "_make_fact",
        "_operand_table",
        "_quad_a_coords",
        "_reconstruct_trace",
        "_record_wave_conflicts",
        "_set_idx",
        "_validate_int",
        "_validate_nonneg_int",
        "_validate_pos_int",
        "_verify_grid_bijection",
    ):
        assert hasattr(hw_layout, name), (
            f"Missing loopty.backends.cuda.hw_layout.{name}"
        )

    for name in (
        "verify_migration",
        "_OPENCL_CPU_PREAMBLE",
        "_OPENCL_WG_RE",
        "_RunnerFn",
        "_c_scalar_numpy_dtype",
        "_canonicalize_expr",
        "_check_formal_obligations",
        "_check_symbolic_equivalence_loopy",
        "_compare_outputs",
        "_compute_opencl_global_size",
        "_count_loc",
        "_ctypes_for_numpy_dtype",
        "_default_size_cases",
        "_default_tolerances",
        "_detect_legacy_kind",
        "_eval_axis_size",
        "_extract_c_scalar_val",
        "_extract_opencl_grid_axes",
        "_has_extreme_reduction",
        "_inline_scalar_temps",
        "_isl_domain_for_inames",
        "_make_inputs",
        "_mangle_c_extremes",
        "_marshal_c_args",
        "_needs_positive_inputs",
        "_prepare_callable_runner",
        "_prepare_loopy_runner",
        "_prepare_opencl_c_runner",
        "_rename_vars",
        "_resolve_candidate",
        "_resolve_legacy_runner",
        "_run_candidate_case",
        "_run_cost_gate",
        "_source_loc",
        "_subst_vars",
        "_try_compile_python_source",
        "_try_get_opencl_queue",
        "_try_prepare_julia_runner",
        "_try_prepare_opencl_c_cpu_runner",
        "_ulp_distance",
        "_ulp_distance_real",
        "_written_array_names",
    ):
        assert hasattr(verify, name), f"Missing loopty.migrate.verify.{name}"

    for name in (
        "from_cython",
        "from_jax",
        "from_numba",
        "from_numpy",
        "from_scipy",
        "_AST_AUGOPS",
        "_AST_BINOPS",
        "_AST_CMPOPS",
        "_CythonParamInfo",
        "_attr_tail",
        "_bound_token",
        "_dotted_name",
        "_emit_ast_expr",
        "_emit_guarded_reduction",
        "_eval_int_ast",
        "_extract_grid_cmp_bounds",
        "_extract_python_source",
        "_extract_stencil_slices",
        "_get_kw_bool",
        "_get_kw_int",
        "_has_loop_or_cuda_body",
        "_is_cuda_grid_call",
        "_is_cuda_thread_expr",
        "_is_range_call",
        "_lift_array_function",
        "_lift_loop_function",
        "_lift_python_frontend",
        "_match_py_sum_reduction",
        "_match_reduction_call",
        "_parse_einsum_subscripts",
        "_preprocess_cython",
        "_shape_ref",
    ):
        assert hasattr(python_lifter, name), (
            f"Missing loopty.migrate.python_lifter.{name}"
        )


def test_wave_m12_lazy_import_isolation() -> None:
    """Fresh-interpreter check: importing wasm/hw_layout/migrate loads no heavy deps."""
    probe = """
import sys
import loopty.backends.wasm
import loopty.backends.wasm.recognize
import loopty.backends.cuda.hw_layout
import loopty.migrate.verify
import loopty.migrate.python_lifter
forbidden = ("loopy", "islpy", "wasmtime", "ziglang", "pyopencl", "sympy")
found = [m for m in forbidden if m in sys.modules]
assert not found, f"Unexpectedly loaded at import time: {found}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
