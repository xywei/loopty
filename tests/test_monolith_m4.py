"""Structural, cycle-freedom, and API compatibility tests for #964 Wave M4.

Verifies the modular decompositions of the 4 Wave M4 monoliths:
- ``loopty.derive.approx`` (formerly 3,297 LOC)
- ``loopty.derive.tricks`` (formerly 3,161 LOC)
- ``loopty.pipeline.arena`` (formerly 3,057 LOC)
- ``loopty.perf.rsi_loop`` (formerly 2,922 LOC)
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import loopty

SRC_ROOT = Path(loopty.__file__).parent
MAX_SUBMODULE_LOC = 1500

WAVE_M4_SUBPACKAGES: tuple[tuple[str, str], ...] = (
    ("derive/approx", "loopty.derive.approx"),
    ("derive/tricks", "loopty.derive.tricks"),
    ("pipeline/arena", "loopty.pipeline.arena"),
    ("perf/rsi_loop", "loopty.perf.rsi_loop"),
)

EXPECTED_EXPORTS: dict[str, frozenset[str]] = {
    "loopty.derive.approx": frozenset(
        {
            "DERIVE_METHODS",
            "ApproximationCertificationError",
            "DerivationError",
            "DerivedKernel",
            "DerivedResult",
            "DualInterval",
            "Interval",
            "TransformEvidence",
            "addition_chain",
            "base_change",
            "certify_max_error",
            "certify_polynomial_rounding",
            "granlund_montgomery_u32",
            "minimax_approx",
            "newton_refine",
            "pade_approx",
            "strength_reduce",
        }
    ),
    "loopty.derive.tricks": frozenset(
        {
            "DERIVE_METHODS",
            "DerivationError",
            "DerivedKernel",
            "DerivedResult",
            "TransformEvidence",
            "chan_parallel_merge",
            "decasteljau",
            "erfcx_tail_safe",
            "factor_butterfly",
            "gauss_3m",
            "kahan_heron_area",
            "kahan_vector_angle",
            "karatsuba_poly",
            "morton_decode",
            "morton_encode",
            "online_softmax",
            "stable_givens",
            "welford_variance",
            "winograd_conv1d",
        }
    ),
    "loopty.pipeline.arena": frozenset(
        {
            "ArenaAllocation",
            "ArenaPlan",
            "BufferSpec",
            "CompiledPipeline",
            "IndexView",
            "LoopStage",
            "Pipeline",
            "ReshapeView",
            "SliceRef",
            "Stage",
            "SubView",
            "TensorView",
            "compile_pipeline",
            "emit_pipeline_c",
            "pipeline_from_program",
        }
    ),
    "loopty.perf.rsi_loop": frozenset(
        {
            "FallbackEquivalenceProof",
            "FallbackProofStep",
            "FallbackProofVerification",
            "RSICandidate",
            "RSICostModel",
            "RSIReport",
            "Tier0Metrics",
            "Tier1CacheEntry",
            "TieredRSIOptimizer",
            "has_lanky_egraph",
            "structural_hash_arena",
        }
    ),
}

EXPECTED_INTERNALS: dict[str, tuple[str, ...]] = {
    "loopty.derive.approx": (
        "_build_poly_expr_horner",
        "_fit_rational_sk",
        "_scalar_erfcx",
        "_builtin_dual",
        "_eval_poly_dual",
    ),
    "loopty.derive.tricks": (
        "_INV_SQRT_PI",
        "_make_sub_expr",
        "_make_add",
        "_part1by1_expr",
    ),
    "loopty.pipeline.arena": (
        "_FlatStage",
        "_binding_target",
        "_check_pointer",
        "_eval_dim_expr",
        "_find_c_compiler",
        "_format_c_literal",
        "_host_c_math_flags",
        "_numpy_dtype_to_c",
        "_resolve_binding_c_offset",
        "_resolve_numpy_dtype",
        "_shape_expr_to_c",
        "_sizes_at",
        "_stage_rw_params",
        "_stage_term",
        "_subst_axis",
        "_subst_c_expr",
        "_validate_views",
        "align_up",
        "eval_dim_expr",
        "subprocess",
    ),
    "loopty.perf.rsi_loop": (
        "_load_lanky_egraph",
        "_rebuild_node",
        "_STRATEGY_LEMMAS",
    ),
}


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def _internal_import_graph(pkg_dir: Path, pkg_import: str) -> dict[str, set[str]]:
    files = {p.stem: p for p in sorted(pkg_dir.glob("*.py")) if p.stem != "__init__"}
    graph: dict[str, set[str]] = {name: set() for name in files}
    prefix = f"{pkg_import}."
    for name, path in files.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module:
                    target = node.module.split(".")[0]
                    if target in files and target != name:
                        graph[name].add(target)
                elif node.level == 0 and node.module and node.module.startswith(prefix):
                    target = node.module[len(prefix) :].split(".")[0]
                    if target in files and target != name:
                        graph[name].add(target)
    return graph


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str, trail: list[str]) -> list[str] | None:
        visiting.add(node)
        for dep in sorted(graph[node]):
            if dep in visiting:
                idx = trail.index(dep)
                return [*trail[idx:], dep]
            if dep not in visited:
                cycle = dfs(dep, [*trail, dep])
                if cycle is not None:
                    return cycle
        visiting.remove(node)
        visited.add(node)
        return None

    for mod in sorted(graph):
        if mod not in visited:
            cycle = dfs(mod, [mod])
            if cycle is not None:
                return cycle
    return None


@pytest.mark.parametrize(("rel_pkg", "_pkg_import"), WAVE_M4_SUBPACKAGES)
def test_wave_m4_subpackages_strictly_below_loc_cap(
    rel_pkg: str, _pkg_import: str
) -> None:
    """Every ``.py`` file in each Wave M4 subpackage is strictly < 1,500 LOC."""
    pkg_dir = SRC_ROOT / rel_pkg
    old_monolith = pkg_dir.with_suffix(".py")
    assert not old_monolith.exists(), f"old monolith still exists: {old_monolith}"
    assert (pkg_dir / "__init__.py").is_file(), f"missing __init__.py in {rel_pkg}"

    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) >= 4, f"expected >= 4 files in {rel_pkg}, got {len(py_files)}"
    oversized = [
        f"{p.relative_to(SRC_ROOT)}: {_line_count(p)} LOC (>= {MAX_SUBMODULE_LOC})"
        for p in py_files
        if _line_count(p) >= MAX_SUBMODULE_LOC
    ]
    assert not oversized, "\n".join(oversized)


@pytest.mark.parametrize(("rel_pkg", "pkg_import"), WAVE_M4_SUBPACKAGES)
def test_wave_m4_subpackages_have_no_circular_imports(
    rel_pkg: str, pkg_import: str
) -> None:
    """Intra-package submodule dependencies form a strict acyclic DAG."""
    graph = _internal_import_graph(SRC_ROOT / rel_pkg, pkg_import)
    cycle = _find_cycle(graph)
    assert cycle is None, f"circular import detected in {pkg_import}: {cycle}"


@pytest.mark.parametrize(("_rel_pkg", "pkg_import"), WAVE_M4_SUBPACKAGES)
def test_wave_m4_public_and_internal_exports_preserved(
    _rel_pkg: str, pkg_import: str
) -> None:
    """All original public ``__all__`` and internal helper exports remain intact."""
    mod = importlib.import_module(pkg_import)
    expected_public = EXPECTED_EXPORTS[pkg_import]
    assert expected_public <= set(mod.__all__)
    for sym in sorted(expected_public):
        assert hasattr(mod, sym), f"missing public symbol {sym} on {pkg_import}"
    for sym in EXPECTED_INTERNALS[pkg_import]:
        assert hasattr(mod, sym), f"missing internal symbol {sym} on {pkg_import}"


def test_pipeline_class_preserves_legacy_module_identity() -> None:
    """``Pipeline.__module__`` remains ``'loopty.pipeline.arena'``."""
    from loopty.pipeline.arena import Pipeline

    assert Pipeline.__module__ == "loopty.pipeline.arena"


def test_rsi_loop_submodules_preserve_import_isolation() -> None:
    """Importing ``loopty.perf.rsi_loop`` loads no loopy/islpy/lanky/numpy/pyopencl."""
    probe = (
        "import sys\n"
        "import loopty.perf.rsi_loop\n"
        "forbidden = ('loopy', 'islpy', 'lanky', 'pymbolic', 'numpy', 'pyopencl')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'unexpected eager imports: {loaded}'\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)
