"""Modularity ratchet tests for Wave M13 decomposed subpackages (#964)."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M13 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M13 of #964 (formerly 1,579-1,788 LOC monoliths).
WAVE_M13_SUBPACKAGES: tuple[str, ...] = (
    "ir/contract",
    "ir/handles",
    "ir/interpret",
    "pipeline/wasm_driver",
    "verify/hypotheses",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m13_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M13 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M13_SUBPACKAGES:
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
        "Wave M13 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m13_intra_package_imports_are_strictly_acyclic() -> None:
    """Every Wave M13 subpackage has a strictly acyclic intra-package import DAG."""
    root = Path(loopty.__file__).parent

    for rel_pkg in WAVE_M13_SUBPACKAGES:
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
                    elif node.level == 0 and node.module and node.module.startswith(
                        pkg_prefix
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


def test_wave_m13_ir_subpackages_have_zero_loopy_imports() -> None:
    """Decomposed ``ir/`` subpackages in Wave M13 have zero ``loopy`` AST imports."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in ("ir/contract", "ir/handles", "ir/interpret"):
        for path in sorted((root / rel_pkg).rglob("*.py")):
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "loopy" or alias.name.startswith("loopy."):
                            rel = path.relative_to(root)
                            violations.append(
                                f"{rel}:{node.lineno} imports {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "loopy" or node.module.startswith("loopy."):
                        rel = path.relative_to(root)
                        violations.append(
                            f"{rel}:{node.lineno} imports {node.module}"
                        )

    assert not violations, "Unexpected loopy import(s) in IR:\n" + "\n".join(violations)


def test_wave_m13_public_and_internal_exports_preserved() -> None:
    """All 5 Wave M13 decomposed subpackages preserve their public and internal APIs."""
    from loopty.ir import contract, handles, interpret
    from loopty.pipeline import wasm_driver
    from loopty.verify import hypotheses

    for name in (
        "CHECKED_STORAGE",
        "CONVERSIONS",
        "INDEX_RANGE",
        "INDEX_STORAGE",
        "INT64_RANGE",
        "INTEGRAL_RANGE",
        "INTEGRAL_STORAGE",
        "agreed_sizes",
        "argument_array",
        "array_storage",
        "axis_extents",
        "check_arguments",
        "checked_storage",
        "compiled_storage",
        "conversion_name",
        "convert_scalar",
        "counts_family",
        "counts_message",
        "disjoint_arguments",
        "distinct_message",
        "domain_arguments",
        "element_bound",
        "element_types",
        "explicit_offsets_message",
        "family_message",
        "given_sizes",
        "holds_natively",
        "inherited_storage",
        "integral_range",
        "integral_sort",
        "made_extents",
        "made_fibers",
        "native_copy",
        "native_scalar",
        "native_storage",
        "no_tables",
        "outside_message",
        "product_extents",
        "ragged_arguments",
        "read_storage",
        "resolve_sizes",
        "scalar_parameters",
        "shape_checks",
        "shared_sizes",
        "shared_storage_message",
        "sizes_not_negative",
        "sort_bound",
        "stated_shapes",
        "storage_wanted",
        "stored_array",
        "stored_number",
        "stored_row_counts",
        "truth_message",
        "truth_sort",
        "writeable_outputs",
        "written_storage",
        "_axis_extents_of",
        "_base_sort",
        "_buffer",
        "_cell_label",
        "_evaluate_bound",
        "_index_shape",
        "_index_sort",
        "_integers",
        "_integral_range_message",
        "_length_at",
        "_length_message",
        "_linear",
        "_matching_extent",
        "_not_an_integer",
        "_parsed_length",
        "_rounds",
        "_scalar",
        "_scalar_value",
        "_shown_sort",
        "_sizes_from_binders",
        "_sizes_from_piece",
        "_solve_lengths",
        "_values",
        "_variables_of",
    ):
        assert hasattr(contract, name), f"Missing loopty.ir.contract.{name}"

    for name in (
        "Array",
        "Call",
        "Condition",
        "Expression",
        "Handle",
        "Kept",
        "Loop",
        "LoopExpression",
        "Names",
        "Root",
        "ShadowedName",
        "Size",
        "SizeExpression",
        "Statement",
        "SumsKey",
        "array_binder_names",
        "array_binders",
        "binders_of",
        "callsites_of",
        "checked_points",
        "checks_of",
        "definition_names",
        "scope",
        "short_name",
        "statement_names",
        "underscored",
        "warn_shadowed",
        "_Arithmetic",
        "_ArrayNames",
        "_CALL_ATTRIBUTES",
        "_CLASS_API_NAMES",
        "_Index",
        "_IndexArithmetic",
        "_NAMED",
        "_NO_SHORT_FORM",
        "_PLURAL",
        "_Scoped",
        "_Several",
        "_TERM_INDEX",
        "_api_names",
        "_array_statements",
        "_arrays_of",
        "_call_statements",
        "_count",
        "_function_tree",
        "_index",
        "_joined",
        "_kernel",
        "_loop_or_several",
        "_missing",
        "_named",
        "_python",
        "_shadowed",
        "_short",
        "_shown",
        "_sum_binders_by_statement",
        "_targets",
        "_term",
        "_underscored",
        "_variables",
    ):
        assert hasattr(handles, name), f"Missing loopty.ir.handles.{name}"

    for name in (
        "CheckFailed",
        "InterpretError",
        "TABLE_POINTS",
        "TooLarge",
        "Touch",
        "interpret",
        "_BINARY",
        "_COMPARISONS",
        "_FUNCTIONS",
        "_Member",
        "_RULES",
        "_Run",
        "_UNSEEN",
        "_Unknown",
        "_access",
        "_box_volume",
        "_enumerate",
        "_fix_param",
        "_fold",
        "_innermost",
        "_intersected",
        "_is_row",
        "_itself",
        "_key",
        "_narrowing",
        "_product",
        "_read_apart",
        "_rule_of",
        "_storage",
        "_subscript",
        "_text",
        "_variable",
        "_volume",
        "_with_domains",
    ):
        assert hasattr(interpret, name), f"Missing loopty.ir.interpret.{name}"

    for name in (
        "DynamicDimHook",
        "WasmArenaLayout",
        "WasmBufferSlot",
        "WasmPipelineModule",
        "compile_pipeline_wasm",
        "emit_wasm_pipeline_driver",
        "plan_wasm_arena",
        "_CONST_WORD_RE",
        "_DTYPE_ITEMSIZE",
        "_DTYPE_TO_C",
        "_IDENT_RE",
        "_LoweredStageInfo",
        "_NODE_ARENA_RUNNER",
        "_NON_IDENT_RE",
        "_RenderedArg",
        "_VALID_ROLES",
        "_WEIGHT_EXACT_NAMES",
        "_WEIGHT_PREFIXES",
        "_WEIGHT_SUFFIXES",
        "_align_up",
        "_classify_weight_names",
        "_dtype_name",
        "_emit_driver_internal",
        "_emit_rolled_block_c",
        "_is_arithmetic_progression",
        "_match_repeated_flat_block",
        "_normalize_fn_body_for_dedup",
        "_parse_const_pointer_params",
        "_pipeline_kernel_temp_specs",
        "_prepare_unique_stage_schedules",
        "_resolve_hooks_by_stage",
        "_resolve_stage_call_args",
        "_run_pipeline_arena_wasm",
        "_slots_overlap",
    ):
        assert hasattr(wasm_driver, name), (
            f"Missing loopty.pipeline.wasm_driver.{name}"
        )

    for name in (
        "Discharge",
        "MAX_INSTANCES",
        "ROUNDS",
        "canonical_cells",
        "cells_in",
        "cells_in_pattern",
        "discharge",
        "free_in",
        "held_under",
        "linear",
        "linear_expr",
        "mentioned",
        "structural_key",
        "substitute",
        "theorem_instances",
        "_BINDING",
        "_Cells",
        "_FLIPPED",
        "_MIRRORED",
        "_Matcher",
        "_align",
        "_apply",
        "_apply_sort",
        "_assume",
        "_atom_key",
        "_atoms_of",
        "_base_of",
        "_bind",
        "_bound_apart",
        "_call_spine",
        "_candidates",
        "_canonical",
        "_cell",
        "_domain_condition",
        "_encode",
        "_foreign",
        "_formula_set",
        "_fresh",
        "_indices",
        "_instances",
        "_intersect",
        "_map_sort",
        "_names",
        "_rename_bound",
        "_room",
        "_run",
        "_same",
        "_sort_terms",
        "_substitute_sort",
        "_text",
    ):
        assert hasattr(hypotheses, name), (
            f"Missing loopty.verify.hypotheses.{name}"
        )
