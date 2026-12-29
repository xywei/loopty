"""Modularity ratchet tests for Wave M10 decomposed subpackages (#964)."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M10 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M10 of #964 (formerly 2,001-2,586 LOC monoliths).
WAVE_M10_SUBPACKAGES: tuple[str, ...] = (
    "backends/loopy_outline",
    "perf/cost_model",
    "methods/tensor_sweep",
    "ir/layout",
    "derive/egraph_opt",
    "ir/term",
    "ir/flow",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m10_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M10 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M10_SUBPACKAGES:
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
        "Wave M10 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m10_intra_package_imports_are_strictly_acyclic() -> None:
    """Every Wave M10 subpackage has a strictly acyclic intra-package import DAG."""
    root = Path(loopty.__file__).parent

    for rel_pkg in WAVE_M10_SUBPACKAGES:
        pkg_dir = root / rel_pkg
        py_files = sorted(p for p in pkg_dir.glob("*.py") if p.name != "__init__.py")
        mod_names = {p.stem for p in py_files}
        edges: dict[str, set[str]] = defaultdict(set)

        for path in py_files:
            src_mod = path.stem
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                    tgt = node.module.split(".")[0]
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


def test_wave_m10_public_and_internal_exports_preserved() -> None:
    """All 7 Wave M10 decomposed subpackages preserve their public and internal APIs."""
    from loopty.backends import loopy_outline
    from loopty.derive import egraph_opt
    from loopty.ir import flow, layout, term
    from loopty.methods import tensor_sweep
    from loopty.perf import cost_model

    for name in (
        "LOOPY_CAPS",
        "AffineRegionCandidate",
        "HybridExecutionResult",
        "LoopyBackend",
        "OutlinedLIRProgram",
        "OutlinedRegion",
        "SpecializedLoopyRegion",
        "execute_hybrid_lir_loopy",
        "execute_lir_c",
        "find_affine_regions",
        "lir_to_loopy",
        "outline_affine_region",
        "outline_affine_regions",
        "register_loopy_backend",
        "specialize_region_with_loopy",
        "_BufferSpec",
        "_analyze_stmts_io",
        "_lir_expr_to_pymbolic",
        "_collect_param_index_assumptions",
    ):
        assert hasattr(loopy_outline, name), (
            f"Missing loopty.backends.loopy_outline.{name}"
        )

    for name in (
        "PERF_WARNINGS_ENV",
        "CostModelReport",
        "DeviceProfile",
        "PerfDiagnostic",
        "PerformanceWarning",
        "warn_of_performance",
        "analyze_schedule",
        "analyze_tunit",
        "assert_perf_budget",
        "emit_perf_warnings_for_kernel",
        "rank_schedules",
        "resolve_device_profile",
        "_aggregate_phase_reports",
        "_dtype_itemsize",
        "_eval_int_expr",
        "_eval_shape_elems",
        "_iter_subkernels",
        "_perf_warnings_disabled",
        "_compute_score",
    ):
        assert hasattr(cost_model, name), f"Missing loopty.perf.cost_model.{name}"

    for name in (
        "TensorSweep3DExecutor",
        "make_tensor_sweep_3d_kernel",
        "tensor_contract_3d",
        "_BLAS_OMP_C_TEMPLATE",
        "_build_parity_folded_sweep_body",
        "_build_standard_sweep_body",
        "_cached_executor",
        "_choose_register_tile",
        "_compile_blas_omp_driver",
        "_emit_tiled_gemm_2d",
        "_numpy_blas_sweep",
        "_validate_q",
    ):
        assert hasattr(tensor_sweep, name), (
            f"Missing loopty.methods.tensor_sweep.{name}"
        )

    for name in (
        "Int4",
        "Layout",
        "LayoutError",
        "LayoutTransform",
        "Level",
        "Piece",
        "Polynomial",
        "QuantBlockLayout",
        "RowBlockLayout",
        "SameLayout",
        "SubByteDType",
        "TilePackLayout",
        "UInt4",
        "components",
        "dim_tags",
        "layout",
        "polynomial",
        "_buffer_text",
        "_cell_at",
        "_explained",
        "_fixed",
        "_map_term_expr",
        "_prove_isl_bijection",
        "_rewrite_subscript_for_layout",
    ):
        assert hasattr(layout, name), f"Missing loopty.ir.layout.{name}"

    for name in (
        "EGraphKernelResult",
        "EGraphOptResult",
        "FallbackEGraph",
        "FallbackENode",
        "FallbackEquivalenceProof",
        "FallbackExpr",
        "FallbackProofStep",
        "FallbackSaturationStats",
        "FallbackVerificationResult",
        "HardwareExprCost",
        "arena_node_to_egraph_expr",
        "arena_to_egraph",
        "default_rules",
        "egraph_to_arena",
        "has_lanky_egraph",
        "optimize_expr_egraph",
        "optimize_kernel_egraph",
        "_load_lanky_egraph",
        "_optimize_fallback",
        "_verify_fallback_proof",
        "_verify_lanky_egraph_proof",
    ):
        assert hasattr(egraph_opt, name), f"Missing loopty.derive.egraph_opt.{name}"

    for name in (
        "COUNT_PARAM",
        "COUNT_PARAM_REFLECTED",
        "OFFSETS_CANDIDATES",
        "Access",
        "Argument",
        "ArrType",
        "Binder",
        "Call",
        "Callsite",
        "Difference",
        "ExpandedReduction",
        "ExplicitProduct",
        "Expression",
        "Fiber",
        "FiberSelector",
        "Hypothesis",
        "Reduction",
        "Requirement",
        "Scope",
        "ScopedTemp",
        "Stmt",
        "Term",
        "bounds_need",
        "commutes",
        "commuting_op",
        "count_param_names",
        "declared_layout",
        "declared_offsets",
        "expand_reduction_term",
        "free_name_sorts",
        "free_name_sorts_message",
        "held_sum_term",
        "numbered",
        "own_places",
        "placed",
        "plain_sums",
        "sequenced",
        "subtracted",
        "_expr_var_names",
        "_extract_top_sum",
        "_same_expr",
        "_shared",
    ):
        assert hasattr(term, name), f"Missing loopty.ir.term.{name}"

    for name in (
        "Definedness",
        "DirectBound",
        "Footprint",
        "ISL_KEYWORDS",
        "LayoutRead",
        "NonAffine",
        "access_relation",
        "assume_sizes",
        "bounds_dimension",
        "cell_set",
        "cells_text",
        "counts_families",
        "definedness",
        "dependences",
        "direct_bounds",
        "domain_set",
        "expr_text",
        "fiber_parameters",
        "footprints",
        "free_names",
        "holds_over",
        "implicit_rows",
        "independent_fibers",
        "index_coordinates",
        "instance_domain",
        "instance_space_depth",
        "is_isl_keyword",
        "layout_reads",
        "loops_outside",
        "pad_map",
        "program_order",
        "ragged_bound_params",
        "reading_accesses",
        "row_selections",
        "schedule_of",
        "size_names",
        "source_accesses",
        "statement_accesses",
        "variables_in",
        "_ISL_WORDS",
        "_assemble",
        "_bound_rows",
        "_constraint_text",
        "_fin_bound",
        "_names_in",
        "_sampled",
    ):
        assert hasattr(flow, name), f"Missing loopty.ir.flow.{name}"
