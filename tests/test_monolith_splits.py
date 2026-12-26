"""Structural, cycle-freedom, and API compatibility tests for split monoliths.

Verifies the modular decompositions of:
- ``loopty.verify.precision`` (formerly 5,605 LOC monolith)
- ``loopty.diagnose`` (formerly 3,025 LOC monolith)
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
PRECISION_DIR = SRC_ROOT / "verify" / "precision"
DIAGNOSE_DIR = SRC_ROOT / "diagnose"

MAX_SUBMODULE_LOC = 1500

EXPECTED_PRECISION_PUBLIC: frozenset[str] = frozenset(
    {
        "PRECISION_SPECS",
        "ConditioningReport",
        "FP8ScaledBlock",
        "MixedPrecisionCompiled",
        "MixedPrecisionSchedule",
        "NVFP4Block",
        "PrecisionBudgetError",
        "PrecisionPlan",
        "PrecisionReport",
        "PrecisionSpec",
        "PrecisionTraceReport",
        "PrecisionTracer",
        "StagePrecisionReport",
        "StagePrecisionStats",
        "cast_precision",
        "check_conditioning",
        "check_precision_budget",
        "check_sparse_pack",
        "decode_fp8_e4m3",
        "decode_nvfp4",
        "dot_error_bound",
        "dynamic_range_safe",
        "encode_fp8_e4m3",
        "encode_nvfp4",
        "gamma_n",
        "get_precision_spec",
        "per_box_rescale",
        "per_box_unscale",
        "pipeline_precision_report",
        "quantize_tensor",
        "recommend_precision",
        "schedule_precision_report",
        "select_minimal_precision",
        "trace_precision",
        "transform_pipeline_precision",
        "transform_schedule_precision",
    }
)

EXPECTED_DIAGNOSE_PUBLIC: frozenset[str] = frozenset(
    {
        "AdviceList",
        "BackendDiagnosis",
        "BackendRun",
        "CastFinding",
        "CastStatus",
        "DEFAULT_BACKENDS",
        "DiagnosisClass",
        "FindingList",
        "PerfAdvice",
        "Severity",
        "advise_schedule",
        "check_cast_safety",
        "diagnose_backend_miscompile",
        "format_report",
    }
)


def _package_submodules(pkg_dir: Path) -> list[Path]:
    assert pkg_dir.is_dir(), f"expected subpackage directory {pkg_dir}"
    return sorted(pkg_dir.glob("*.py"))


def _internal_import_graph(pkg_dir: Path, pkg_import: str) -> dict[str, set[str]]:
    """Build directed graph of intra-package imports between sibling submodules."""
    files = {p.stem: p for p in _package_submodules(pkg_dir) if p.stem != "__init__"}
    graph: dict[str, set[str]] = {name: set() for name in files}
    for name, path in files.items():
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module:
                    target = node.module.split(".")[0]
                    if target in files and target != name:
                        graph[name].add(target)
                elif node.level == 0 and node.module:
                    prefix = f"{pkg_import}."
                    if node.module.startswith(prefix):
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


@pytest.mark.parametrize(
    ("pkg_dir", "old_file"),
    [
        (PRECISION_DIR, SRC_ROOT / "verify" / "precision.py"),
        (DIAGNOSE_DIR, SRC_ROOT / "diagnose.py"),
    ],
)
def test_monolith_replaced_by_bounded_submodules(
    pkg_dir: Path, old_file: Path
) -> None:
    """Every submodule under each split package is strictly below 1,500 LOC."""
    assert not old_file.exists(), f"old monolith {old_file} still exists"
    submodules = _package_submodules(pkg_dir)
    assert len(submodules) >= 4, f"expected modular subpackage in {pkg_dir}"

    oversized = []
    for path in submodules:
        loc = len(path.read_text().splitlines())
        if loc >= MAX_SUBMODULE_LOC:
            oversized.append(f"{path.name}: {loc} LOC (>= {MAX_SUBMODULE_LOC})")
    assert not oversized, "\n".join(oversized)


@pytest.mark.parametrize(
    ("pkg_dir", "pkg_import"),
    [
        (PRECISION_DIR, "loopty.verify.precision"),
        (DIAGNOSE_DIR, "loopty.diagnose"),
    ],
)
def test_subpackage_has_no_circular_imports(pkg_dir: Path, pkg_import: str) -> None:
    """Intra-package submodule dependencies form a strict acyclic DAG."""
    graph = _internal_import_graph(pkg_dir, pkg_import)
    cycle = _find_cycle(graph)
    assert cycle is None, f"circular import detected in {pkg_import}: {cycle}"


def test_every_submodule_imports_cleanly_in_isolation() -> None:
    """Each submodule can be imported standalone in a fresh Python interpreter."""
    mod_names = [
        f"loopty.verify.precision.{p.stem}"
        for p in _package_submodules(PRECISION_DIR)
        if p.stem != "__init__"
    ] + [
        f"loopty.diagnose.{p.stem}"
        for p in _package_submodules(DIAGNOSE_DIR)
        if p.stem != "__init__"
    ]
    probe = (
        "import importlib, sys\n"
        f"for name in {mod_names!r}:\n"
        "    importlib.import_module(name)\n"
        "heavy = [m for m in ('loopy', 'islpy', 'pyopencl', 'lanky') "
        "if m in sys.modules]\n"
        "assert not heavy, f'heavy eager imports loaded: {heavy}'\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_precision_public_api_100_percent_compatible() -> None:
    """``loopty.verify.precision`` exports every original public & internal symbol."""
    precision = importlib.import_module("loopty.verify.precision")
    assert EXPECTED_PRECISION_PUBLIC <= set(precision.__all__)
    for sym in sorted(EXPECTED_PRECISION_PUBLIC):
        assert hasattr(precision, sym), f"missing {sym} on loopty.verify.precision"

    # Top-level and loopty.verify re-exports must point to identical objects.
    assert precision.ConditioningReport is loopty.ConditioningReport
    assert precision.PrecisionBudgetError is loopty.PrecisionBudgetError
    assert precision.PrecisionReport is loopty.PrecisionReport
    assert precision.StagePrecisionReport is loopty.StagePrecisionReport
    assert precision.check_conditioning is loopty.check_conditioning
    assert precision.check_sparse_pack is loopty.check_sparse_pack
    assert precision.trace_precision is loopty.trace_precision

    # Internal helpers imported by sibling packages / tests remain available.
    for internal in (
        "_dtype_normal_exp_bounds",
        "_ldexp_any",
        "_radix2_ruiz_exponents",
        "_round_bf16_f32",
        "_safe_axis_norms",
        "_safe_l2_norm",
        "_slice_safe_shift_bounds",
    ):
        assert hasattr(precision, internal), f"missing helper {internal}"


def test_diagnose_public_api_100_percent_compatible() -> None:
    """``loopty.diagnose`` exports every original public symbol identically."""
    diagnose = importlib.import_module("loopty.diagnose")
    assert EXPECTED_DIAGNOSE_PUBLIC <= set(diagnose.__all__)
    for sym in sorted(EXPECTED_DIAGNOSE_PUBLIC):
        assert hasattr(diagnose, sym), f"missing {sym} on loopty.diagnose"

    assert diagnose.BackendDiagnosis is loopty.BackendDiagnosis
    assert diagnose.BackendRun is loopty.BackendRun
    assert diagnose.CastFinding is loopty.CastFinding
    assert diagnose.PerfAdvice is loopty.PerfAdvice
    assert diagnose.advise_schedule is loopty.advise_schedule
    assert diagnose.check_cast_safety is loopty.check_cast_safety
    assert diagnose.diagnose_backend_miscompile is loopty.diagnose_backend_miscompile
