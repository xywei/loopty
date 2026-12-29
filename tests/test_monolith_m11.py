"""Modularity ratchet tests for Wave M11 decomposed subpackages (#964)."""

from __future__ import annotations

import ast
from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M11 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M11 of #964 (formerly 1,845-2,094 LOC monoliths).
WAVE_M11_SUBPACKAGES: tuple[str, ...] = (
    "pipeline/launches",
    "pipeline/out_of_core",
    "verify/dataflow",
    "backends/dot_isa",
    "derive/clifford",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m11_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M11 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M11_SUBPACKAGES:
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
        "Wave M11 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m11_intra_package_imports_acyclic() -> None:
    """Each Wave M11 subpackage has a strictly acyclic intra-package runtime DAG."""
    root = Path(loopty.__file__).parent

    for rel_pkg in WAVE_M11_SUBPACKAGES:
        pkg_dir = root / rel_pkg
        graph: dict[str, set[str]] = {}
        for path in sorted(pkg_dir.glob("*.py")):
            if path.name == "__init__.py":
                continue
            tree = ast.parse(path.read_bytes())
            deps: set[str] = set()

            def visit(node: ast.AST, acc: set[str] = deps) -> None:
                if (
                    isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name)
                    and node.test.id == "TYPE_CHECKING"
                ):
                    return
                if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                    acc.add(node.module)
                for child in ast.iter_child_nodes(node):
                    visit(child, acc)

            visit(tree)
            graph[path.stem] = deps

        state: dict[str, int] = {}

        def dfs(
            mod: str,
            g: dict[str, set[str]] = graph,
            st: dict[str, int] = state,
            pkg: str = rel_pkg,
        ) -> None:
            st[mod] = 1
            for dep in g.get(mod, ()):
                assert st.get(dep) != 1, f"Intra-package cycle in {pkg}: {mod} -> {dep}"
                if st.get(dep, 0) == 0:
                    dfs(dep, g, st, pkg)
            st[mod] = 2

        for mod in graph:
            if state.get(mod, 0) == 0:
                dfs(mod)


def test_wave_m11_public_and_internal_exports_preserved() -> None:
    """All 5 decomposed subpackages preserve their public and internal APIs."""
    from loopty.backends import dot_isa
    from loopty.derive import clifford
    from loopty.pipeline import launches, out_of_core
    from loopty.verify import dataflow

    for name in (
        "DoubleBufferedStream",
        "Launch",
        "LaunchEvent",
        "LaunchPlan",
        "launch_plan",
        "stream_batches",
        "_CudaMultiPhaseCompiled",
        "_DeviceHost",
        "_DeviceTarget",
        "_MultiPhaseCompiled",
        "_PLAN_LAUNCH_CACHE",
        "_PLAN_LAUNCH_LOCK",
        "_PolymorphicMultiPhaseCompiled",
        "_SourceHost",
        "_SourceTarget",
        "_Unconditional",
        "_build_scheduled_plan",
        "_has_loop_transforms",
        "_host_array_or_none",
        "_is_gpu_device",
        "_launches",
        "_names_in_expr",
        "_partition",
        "_phase_terms",
        "_stmt_inames",
        "_stmt_names",
    ):
        assert hasattr(launches, name), f"Missing loopty.pipeline.launches.{name}"

    for name in (
        "ChunkPartition",
        "ChunkSpec",
        "OutOfCoreStats",
        "OutOfCoreStream",
        "VRAMBudgetExceeded",
        "partition_chunks",
        "stream_out_of_core",
        "verify_partition",
        "_as_host_contiguous",
        "_compute_effective_gbs",
        "_compute_overlap_efficiency",
        "_dedup_events_local",
        "_device_nbytes",
        "_event_elapsed_ms",
        "_is_array_like",
        "_is_device_array",
        "_normalize_backend",
        "_normalize_checking_once_local",
        "_normalize_halo",
        "_normalize_wait_for_local",
        "_require_int",
        "_shape_nbytes",
        "_spec_tail_nbytes",
        "_tail_nbytes",
        "_validate_chunk_bounds",
        "_verify_partition_interval",
        "_verify_partition_isl",
    ):
        assert hasattr(out_of_core, name), f"Missing loopty.pipeline.out_of_core.{name}"

    for name in (
        "APPLIED",
        "Application",
        "Applied",
        "Decision",
        "KIND",
        "LastWriterPiece",
        "Stores",
        "applicable",
        "application_facts",
        "applied_statement",
        "decide_postcondition",
        "exact",
        "program_stores",
        "real_names",
        "real_scalars",
        "scoped_real_postcondition",
        "single_assignment_id",
        "stores",
        "theorem_applications",
        "theorem_instances",
        "theorem_outcomes",
        "unapplied_facts",
        "_STAGES",
        "_applied_claim",
        "_claim",
        "_codomain",
        "_equation",
        "_final_pieces",
        "_integral",
        "_last_writes",
        "_match_on_subdomain",
        "_misfit",
        "_nothing_matched",
        "_reading_time",
        "_real",
        "_real_value",
        "_single_assignment",
        "_stored",
        "_unmatched_words",
        "_zeros_at_exit",
    ):
        assert hasattr(dataflow, name), f"Missing loopty.verify.dataflow.{name}"

    for name in (
        "DetectedDot",
        "DotSpec",
        "SUPPORTED_ISAS",
        "WideningDotLowering",
        "check_dot_obligations",
        "detect_widening_dots",
        "emit_isa_dot_helper",
        "longest_sum",
        "lower_widening_dot",
        "range_for_type",
        "_AVX2_HSUM_HELPER",
        "_ISA_ALIASES",
        "_ParsedFactor",
        "_U7_REQUIRED_ISAS",
        "_assert_obligations_decided",
        "_collect_term_reductions",
        "_const_acc_bits",
        "_default_helper_name",
        "_default_isa_for_source",
        "_detect_batch_row_iname",
        "_emit_arm_neon",
        "_emit_cuda_dp4a",
        "_emit_wasm_relaxed_simd",
        "_emit_wasm_simd128",
        "_emit_x86_avx2",
        "_emit_x86_avx512_vnni",
        "_emit_x86_avx_vnni",
        "_int_const",
        "_isl_iname_extent",
        "_linear_offset_in",
        "_normalize_isa",
        "_parse_product_pair",
        "_unwrap_factor",
        "_worst_product_extremes",
    ):
        assert hasattr(dot_isa, name), f"Missing loopty.backends.dot_isa.{name}"

    for name in (
        "BladePruningStats",
        "CliffordAlgebra",
        "DERIVE_METHODS",
        "LoweredCliffordExpr",
        "Multivector",
        "Signature",
        "derive_clifford_kernel",
        "lower_clifford_expr",
        "reflect",
        "rotate",
        "rotor_between",
        "rotor_from_plane",
        "verify_clifford_identities",
        "_as_poly",
        "_compute_cayley_sign",
        "_conjugate_sign",
        "_count_ops",
        "_expr_key",
        "_extract_cse",
        "_float_or_int",
        "_involute_sign",
        "_is_exact_neg_one",
        "_is_exact_one",
        "_is_exact_zero",
        "_is_numeric",
        "_is_symbolic",
        "_poly_to_expr",
        "_render_python_expr",
        "_resolve_input_masks",
        "_reverse_sign",
        "_scalar_add",
        "_scalar_cos",
        "_scalar_div",
        "_scalar_mul",
        "_scalar_neg",
        "_scalar_scale",
        "_scalar_sin",
        "_scalar_sqrt",
        "_scalar_sub",
        "_simplify_expr",
    ):
        assert hasattr(clifford, name), f"Missing loopty.derive.clifford.{name}"
