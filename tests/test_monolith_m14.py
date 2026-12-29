"""Modularity ratchet tests for Wave M14 decomposed schedule subpackages (#964)."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M14 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M14 of #964 (formerly 1,588-1,812 LOC monoliths).
WAVE_M14_SUBPACKAGES: tuple[str, ...] = (
    "schedule/ring_buffer",
    "schedule/buildable",
    "schedule/algebraic",
    "schedule/pack",
    "schedule/presets",
    "schedule/precompute",
    "schedule/transforms",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m14_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M14 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M14_SUBPACKAGES:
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
        "Wave M14 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m14_intra_package_imports_are_strictly_acyclic() -> None:
    """Every Wave M14 subpackage has a strictly acyclic intra-package import DAG."""
    root = Path(loopty.__file__).parent

    for rel_pkg in WAVE_M14_SUBPACKAGES:
        pkg_dir = root / rel_pkg
        pkg_prefix = "loopty." + rel_pkg.replace("/", ".") + "."
        py_files = sorted(p for p in pkg_dir.glob("*.py") if p.name != "__init__.py")
        mod_names = {p.stem for p in py_files}
        edges: dict[str, set[str]] = defaultdict(set)

        for path in py_files:
            src_mod = path.stem
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    tgt: str | None = None
                    if node.level == 1 and node.module:
                        tgt = node.module.split(".")[0]
                    elif (
                        node.level == 0
                        and node.module
                        and node.module.startswith(pkg_prefix)
                    ):
                        tgt = node.module[len(pkg_prefix) :].split(".")[0]
                    if tgt in mod_names and tgt != src_mod:
                        edges[src_mod].add(tgt)

        # Kahn's topological sort — any remaining node indicates a cycle.
        in_degree = dict.fromkeys(mod_names, 0)
        for _src_mod, targets in edges.items():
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


def test_wave_m14_presets_and_ring_buffer_lazy_import_invariants() -> None:
    """``schedule/presets`` avoids ``loopy``/``backends`` and keeps lazy startup."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for path in sorted((root / "schedule/presets").rglob("*.py")):
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (
                        alias.name == "loopy"
                        or alias.name.startswith("loopy.")
                        or alias.name == "loopty.backends"
                        or alias.name.startswith("loopty.backends.")
                    ):
                        rel = path.relative_to(root)
                        violations.append(f"{rel}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if (
                    node.module == "loopy"
                    or node.module.startswith("loopy.")
                    or node.module == "loopty.backends"
                    or node.module.startswith("loopty.backends.")
                ):
                    rel = path.relative_to(root)
                    violations.append(f"{rel}:{node.lineno} imports {node.module}")

    assert not violations, "Forbidden import(s) in schedule/presets:\n" + "\n".join(
        violations
    )

    probe = """
import sys
import loopty.schedule.presets
import loopty.schedule.ring_buffer
import loopty.schedule.algebraic
forbidden = ("loopy", "islpy", "numpy", "lanky", "pymbolic")
found = [m for m in forbidden if m in sys.modules]
assert not found, f"Unexpectedly loaded at import time: {found}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_wave_m14_public_and_internal_exports_preserved() -> None:
    """All 7 Wave M14 decomposed subpackages preserve public and internal APIs."""
    from loopty.schedule import (
        algebraic,
        buildable,
        pack,
        precompute,
        presets,
        ring_buffer,
        transforms,
    )

    for name in (
        "RingBufferAnalysis",
        "RingBufferMeta",
        "analyze_ring_buffer",
        "ring_buffer_schedule",
        "_MAX_REGISTER_SLICE_ELEMS",
        "_MAX_REGISTER_WINDOW",
        "_ReadSite",
        "_aff_coeff_on_dim",
        "_cell_text",
        "_check_isl_no_clobber",
        "_collect_reads",
        "_collect_stmt_reads",
        "_domain_dim_extreme_aff",
        "_domain_dim_max_aff",
        "_domain_dim_min_aff",
        "_embed_aff_into_space",
        "_extract_outer_domain",
        "_fresh_name",
        "_isl_pw_aff_bounds",
        "_lanky_Remainder",
        "_lanky_Subscript",
        "_lanky_Var",
        "_lower_modulo_term",
        "_lower_registers_term",
        "_over_sizes",
        "_resolve_axis_name",
        "_resolve_buf_name",
        "_rewrite_expr_subscripts",
        "_stmt_order_key",
        "_stmt_text",
        "_typed_zero",
        "_with_window_copy",
        "_without_settled_guards",
    ):
        assert hasattr(ring_buffer, name), f"Missing loopty.schedule.ring_buffer.{name}"

    for name in (
        "as_isl",
        "data_dependent_inames",
        "domains_of",
        "guarded_domain",
        "shrink_private_axes",
        "with_domains",
        "_ATOMIC_DTYPES",
        "_C_TARGETS",
        "_GPU_TARGETS",
        "_atomic_kernel",
        "_atomic_reason",
        "_axis_reason",
        "_bounds_depend_on",
        "_collapse_private_hw_axes",
        "_common_strides",
        "_concurrent",
        "_constant_width_offset",
        "_counted",
        "_data_dependent_in",
        "_detach_independent_params",
        "_enclosing_loops",
        "_extent_reason",
        "_extent_text",
        "_flow",
        "_full_simd_lanes",
        "_hardware_axis",
        "_has_numeric_length",
        "_instruction_text",
        "_kernel_tags",
        "_last_iteration_apart",
        "_linear_coeff",
        "_linear_terms",
        "_lower",
        "_materialize_scoped_temps",
        "_named",
        "_nest_reason",
        "_privatized_reason",
        "_privatizing",
        "_ragged_reason",
        "_reduction_reason",
        "_reduction_role",
        "_replicate_row_lengths",
        "_scoped_opencl_reason",
        "_shown_tag",
        "_shrink_private_local_axes",
        "_statement_of",
        "_sum_place_reason",
        "_sum_priorities",
        "_tags_text",
        "_target_reason",
        "_unbounded_extent",
        "_unbuildable_reason",
        "_unroll_reason",
        "_vectorize_guard_reason",
        "_vectorize_stride_reason",
    ):
        assert hasattr(buildable, name), f"Missing loopty.schedule.buildable.{name}"

    for name in (
        "SplitComplexMeta",
        "SymmetricFoldMeta",
        "SymmetryGuard",
        "SymmetryGuardedCompiled",
        "check_matrix_symmetry",
        "fold_symmetric_schedule",
        "join_complex_outputs",
        "split_complex_args",
        "split_complex_schedule",
        "_CENTRO_PARITIES",
        "_MatchedContraction",
        "_VALID_PARITIES",
        "_expr_uses_var",
        "_flatten_product",
        "_fold_symmetric_term",
        "_half_extent",
        "_make_product",
        "_match_contractions",
        "_mirror_index",
        "_rect_isl_set",
        "_replace_var_in_expr",
        "_symmetrise",
    ):
        assert hasattr(algebraic, name), f"Missing loopty.schedule.algebraic.{name}"

    for name in (
        "PackProof",
        "PanelPackSpec",
        "apply_panel_pack",
        "verify_packing_map",
        "verify_panel_packing_isl",
        "_GemmSpec",
        "_VALID_OMP_SCHEDULES",
        "_build_blis_packed_tu",
        "_c_dim_expr",
        "_check_positive_int",
        "_default_micro_tile",
        "_detect_gemm_structure",
        "_detect_host_simd_bits",
        "_emit_blis_driver_c",
        "_emit_blis_microkernel_c",
        "_emit_tls_buffer_c",
        "_isl_sample_str",
        "_resolve_array_name",
        "_resolve_scope_inames",
        "_resolve_tile_tuple",
    ):
        assert hasattr(pack, name), f"Missing loopty.schedule.pack.{name}"

    for name in (
        "PRESET_NAMES",
        "PresetReport",
        "PresetStepRecord",
        "TransformPreset",
        "apply_preset",
        "get_preset",
        "list_presets",
        "_PRESETS",
        "_apply_cpu_fast_schedule",
        "_apply_cpu_ragged_csr_lir",
        "_apply_cpu_recurrence_schedule",
        "_apply_cpu_tensor_sweep_schedule",
        "_apply_generic_lir_preset",
        "_apply_gpu_schedule",
        "_array_handle",
        "_attach_preset_report",
        "_find_lir_gather_and_ragged_loops",
        "_is_lir_schedule",
        "_is_schedule",
        "_loop_handle",
        "_make_inner_region_schedule_fn",
        "_normalize_tile_sizes",
        "_try_schedule_step",
    ):
        assert hasattr(presets, name), f"Missing loopty.schedule.presets.{name}"

    for name in (
        "Axis",
        "BITS",
        "IllegalPrecompute",
        "KIND",
        "Part",
        "PrecomputeRows",
        "Precomputed",
        "RecomputeRows",
        "Table",
        "axes_of",
        "bits_fact",
        "count_parts",
        "fresh_names",
        "inline_term",
        "precompute_term",
        "same",
        "same_statements",
        "statement_of",
        "structural_check",
        "table_facts",
        "_Group",
        "_Reads",
        "_SHOWN",
        "_Selection",
        "_cell",
        "_compiled",
        "_computes",
        "_equality_words",
        "_fill_problems",
        "_filled",
        "_holds_a_sum",
        "_index_tuple",
        "_inlined",
        "_is_difference",
        "_key",
        "_lean_term",
        "_over_words",
        "_part_dtype",
        "_short",
        "_shown",
        "_stored_word",
        "_subscript_nodes",
        "_sum_class",
        "_table_read",
        "_ulps",
    ):
        assert hasattr(precompute, name), f"Missing loopty.schedule.precompute.{name}"

    for name in (
        "as_isl",
        "domains_of",
        "with_domains",
        "_Inexpressible",
        "_Plan",
        "_affine_kernel",
        "_alongside",
        "_as_set",
        "_check_factor",
        "_common_strides",
        "_counted",
        "_cut_for",
        "_first",
        "_fused_plan",
        "_governing",
        "_image",
        "_image_of_params",
        "_image_set",
        "_inverse",
        "_leading",
        "_named",
        "_nested_domain_maps",
        "_one_basic_set",
        "_picking",
        "_prepare_opencl_local",
        "_ranked",
        "_shared_image",
        "_shared_plan",
        "_shifts",
        "_stepped",
        "_stepped_text",
        "_stride_of",
        "_substituted_kernel",
        "_substitution",
        "_unconverted_in_subscripts",
        "_with_bound_maps",
        "_zero_base_unrolled",
    ):
        assert hasattr(transforms, name), f"Missing loopty.schedule.transforms.{name}"
