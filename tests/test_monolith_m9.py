"""Modularity ratchet tests for Wave M9 decomposed schedule subpackages (#964)."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M9 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M9 of #964 (formerly 2,013-2,668 LOC monoliths).
WAVE_M9_SUBPACKAGES: tuple[str, ...] = (
    "schedule/guards",
    "schedule/term_ops",
    "schedule/schedule",
    "schedule/fusion",
    "schedule/rewrites",
    "schedule/certificate",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m9_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M9 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M9_SUBPACKAGES:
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
        "Wave M9 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m9_subpackages_have_acyclic_intra_package_dags() -> None:
    """Every Wave M9 subpackage has a strictly acyclic intra-package import DAG."""
    root = Path(loopty.__file__).parent

    for rel_pkg in WAVE_M9_SUBPACKAGES:
        pkg_dir = root / rel_pkg
        dotted_prefix = f"loopty.{rel_pkg.replace('/', '.')}."
        edges: dict[str, set[str]] = defaultdict(set)
        nodes: set[str] = set()

        for path in sorted(pkg_dir.glob("*.py")):
            if path.name == "__init__.py":
                continue
            src_mod = path.stem
            nodes.add(src_mod)
            tree = ast.parse(path.read_text(encoding="utf-8"))

            def _visit(node: ast.AST, *, _src: str = src_mod) -> None:
                if (
                    isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name)
                    and node.test.id == "TYPE_CHECKING"
                ):
                    return
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith(dotted_prefix):
                        tgt = node.module[len(dotted_prefix) :].split(".")[0]
                        if tgt != _src:
                            edges[_src].add(tgt)
                for child in ast.iter_child_nodes(node):
                    _visit(child, _src=_src)

            _visit(tree)

        color: dict[str, int] = {}
        cycles: list[list[str]] = []

        def _dfs(u: str, stack: list[str]) -> None:
            color[u] = 1
            for v in sorted(edges[u]):
                if color.get(v, 0) == 1:
                    cycles.append([*stack[stack.index(v) :], v])
                elif color.get(v, 0) == 0:
                    _dfs(v, [*stack, v])
            color[u] = 2

        for node in sorted(nodes):
            if color.get(node, 0) == 0:
                _dfs(node, [node])

        assert not cycles, f"Intra-package import cycle(s) in {rel_pkg}: {cycles}"


def test_wave_m9_public_and_internal_exports_preserved() -> None:
    """All 6 Wave M9 decomposed subpackages preserve public and internal APIs."""
    from loopty.schedule import (
        certificate,
        fusion,
        guards,
        rewrites,
        schedule,
        term_ops,
    )

    for name in (
        "Aligned",
        "All",
        "Any",
        "Compare",
        "CompiledDispatch",
        "DispatchBranch",
        "DispatchSchedule",
        "Divisible",
        "Eq",
        "Guard",
        "LinearGuard",
        "Monotone",
        "NativeCDispatch",
        "Not",
        "RangeBound",
        "StrideOne",
        "UnsoundSpecialization",
        "covers_all",
        "covers_all_witness",
        "disjoint",
        "disjoint_witness",
        "fast_path",
        "specialize_when",
        "_NATIVE_C_LIB_CACHE",
        "_NATIVE_C_LOCK",
        "_VALID_COMPARE_OPS",
        "_apply_guard_assumptions",
        "_build_coverage_certificate",
        "_emit_dispatch_code",
        "_guard_to_isl_set",
        "_verify_branch_equivalence",
    ):
        assert hasattr(guards, name), f"Missing loopty.schedule.guards.{name}"

    for name in (
        "_ScheduleTermMixin",
        "_expansion",
        "_lower",
        "_named",
        "_theorem_names",
        "_common_strides",
        "_counted",
        "shrink_private_axes",
    ):
        assert hasattr(term_ops, name), f"Missing loopty.schedule.term_ops.{name}"

    for name in (
        "IllegalCast",
        "Schedule",
        "UnbuildableSchedule",
        "definition_of",
        "parallel_tag",
        "_FORCE_LOOPY_CTX",
        "_SKIP_LOOPY_BUILDABLE_CTX",
        "_lower",
        "_plain",
        "_ScheduleCommitMixin",
        "_ScheduleCompileMixin",
        "_ScheduleLoopMixin",
        "_ScheduleParallelMixin",
        "_ScheduleStorageMixin",
        "_ScheduleTermMixin",
    ):
        assert hasattr(schedule, name), f"Missing loopty.schedule.schedule.{name}"

    for name in (
        "FusedKernelResult",
        "FusionError",
        "SOURCE_STARTS",
        "fuse_chain",
        "fuse_kernels",
        "_Body",
        "_BufferReplacer",
        "_ExprSubstitutor",
        "_FUSE_CACHE",
        "_MAX_FUSE_CACHE",
        "_SOURCE_HEAD",
        "_SYNTH_COUNTER",
        "_alpha_rename_reductions",
        "_check_cross_iteration_clobber",
        "_collect_buffer_reads",
        "_compile_kernel_from_source",
        "_render_expr",
    ):
        assert hasattr(fusion, name), f"Missing loopty.schedule.fusion.{name}"

    for name in (
        "INTEGER",
        "SAME",
        "Added",
        "Evidence",
        "Law",
        "Origin",
        "Refuted",
        "Rewrite",
        "bounded",
        "decided",
        "derived",
        "evidence_of",
        "kept",
        "kernel_of",
        "made_kernel",
        "reassociated",
        "replaced",
        "rescheduled",
        "rewritten",
        "scheduled",
        "_ANOTHER",
        "_Check",
        "_LANE",
        "_equal_index",
        "_ensure_loopy_base",
        "_loops_map",
        "_refuse",
        "_restated",
        "_same_field",
        "_undisputed",
    ):
        assert hasattr(rewrites, name), f"Missing loopty.schedule.rewrites.{name}"

    for name in (
        "AXIOMS",
        "Certificate",
        "Certified",
        "Image",
        "Move",
        "NO_RULE",
        "NoRule",
        "Place",
        "RULES",
        "Reason",
        "RoundingBound",
        "SHORTHAND",
        "Seen",
        "TRUSTED",
        "Verdict",
        "certify",
        "check",
        "written",
        "_ALWAYS",
        "_LOOP_STEPS",
        "_MODULES",
        "_Node",
        "_Site",
        "_Unordered",
        "_Writer",
        "_compiled",
        "_read",
        "_rounding_bounds_for",
        "_run_c_readback_for_schedule",
        "_sites",
        "_theorems",
    ):
        assert hasattr(certificate, name), f"Missing loopty.schedule.certificate.{name}"
