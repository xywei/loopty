"""Enforce the 9-package architecture DAG, root cleanliness, and one-way boundaries."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import loopty

#: Strict 9-package layer order: lower layers must never eagerly import higher layers.
PACKAGE_LAYERS: dict[str, int] = {
    "ir": 0,
    "verify": 1,
    "backends": 2,
    "schedule": 3,
    "derive": 4,
    "pipeline": 4,
    "perf": 5,
    "runtime": 5,
    "migrate": 6,
    "stdlib": 6,
    "methods": 7,
    "linalg": 7,
    "special": 7,
}

#: Minimal allowed top-level Python files at ``src/loopty/`` root.
ALLOWED_ROOT_PY_FILES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "_skill.py",
        "cli.py",
        "diagnostics.py",
        "math.py",
        "plugin.py",
        "testing.py",
    }
)

#: Exact allowed top-level package/data directories at ``src/loopty/`` root.
ALLOWED_ROOT_DIRS: frozenset[str] = frozenset(
    {*PACKAGE_LAYERS.keys(), "diagnose", "_skills", "__pycache__"}
)


def _imported_names(path: Path, relative: Path) -> list[tuple[int, str, str]]:
    """Return ``(lineno, full_module_or_name, leaf_symbol)`` for all imports."""
    out: list[tuple[int, str, str]] = []
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            for item in node.names:
                out.append((node.lineno, item.name, item.name.rsplit(".", 1)[-1]))
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                prefix = ("loopty", *relative.parts[: -node.level])
                parent = ".".join((*prefix, parent)).rstrip(".")
            for item in node.names:
                full = f"{parent}.{item.name}" if parent else item.name
                out.append((node.lineno, full, item.name))
    return out


def _top_level_imports(path: Path, relative: Path) -> list[tuple[int, str]]:
    """Return ``(lineno, module_name)`` for eager module-scope imports."""
    tree = ast.parse(path.read_bytes())
    out: list[tuple[int, str]] = []

    def visit(stmts: list[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, ast.Import):
                for item in node.names:
                    out.append((node.lineno, item.name))
            elif isinstance(node, ast.ImportFrom):
                parent = node.module or ""
                if node.level:
                    prefix = ("loopty", *relative.parts[: -node.level])
                    parent = ".".join((*prefix, parent)).rstrip(".")
                if parent:
                    out.append((node.lineno, parent))
                for item in node.names:
                    full = f"{parent}.{item.name}" if parent else item.name
                    out.append((node.lineno, full))
            elif isinstance(node, ast.If):
                is_tc = (
                    isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
                )
                if not is_tc:
                    visit(node.body)
                    visit(node.orelse)

    visit(tree.body)
    return out


def test_root_layout_is_minimal_and_clean() -> None:
    """``src/loopty/`` root holds only minimal entrypoints + the 9 clean packages."""
    root = Path(loopty.__file__).parent
    root_py = {p.name for p in root.glob("*.py")}
    root_dirs = {p.name for p in root.iterdir() if p.is_dir()}

    extra_py = root_py - ALLOWED_ROOT_PY_FILES
    missing_py = ALLOWED_ROOT_PY_FILES - root_py
    extra_dirs = root_dirs - ALLOWED_ROOT_DIRS
    missing_pkgs = set(PACKAGE_LAYERS.keys()) - root_dirs

    assert not extra_py, (
        f"Unexpected flat files at src/loopty/ root: {sorted(extra_py)}"
    )
    assert not missing_py, f"Missing expected root files: {sorted(missing_py)}"
    assert not extra_dirs, (
        f"Unexpected directories at src/loopty/ root: {sorted(extra_dirs)}"
    )
    assert not missing_pkgs, f"Missing expected 9-package dirs: {sorted(missing_pkgs)}"


def test_nine_package_eager_dag() -> None:
    """Top-level eager imports across the 9 packages form a strict acyclic DAG."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if len(relative.parts) == 1:
            continue
        src_pkg = relative.parts[0]
        if src_pkg not in PACKAGE_LAYERS:
            continue
        src_layer = PACKAGE_LAYERS[src_pkg]
        for lineno, name in _top_level_imports(path, relative):
            if not name.startswith("loopty."):
                continue
            parts = name.split(".")
            if len(parts) < 2:
                continue
            tgt_pkg = parts[1]
            if tgt_pkg not in PACKAGE_LAYERS or tgt_pkg == src_pkg:
                continue
            tgt_layer = PACKAGE_LAYERS[tgt_pkg]
            if tgt_layer >= src_layer:
                violations.append(
                    f"{relative}:{lineno} ({src_pkg}[L{src_layer}] -> "
                    f"{tgt_pkg}[L{tgt_layer}]): {name}"
                )
    assert not violations, "\n".join(violations)


def test_import_direction() -> None:
    root = Path(loopty.__file__).parent
    violations: list[str] = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        rel_posix = relative.as_posix()
        top = relative.parts[0]
        forbidden = {"benchmarks", "examples", "tests", "egglog"}
        if top not in ("stdlib", "methods"):
            forbidden.add("loopty.stdlib")
        if top != "methods":
            forbidden.add("loopty.methods")
        if top != "linalg":
            forbidden.add("loopty.linalg")
        if top != "special":
            forbidden.add("loopty.special")
        if not rel_posix.startswith("perf/tools/"):
            forbidden.add("loopty.perf.tools")
        if top != "migrate" and rel_posix != "cli.py":
            forbidden.add("loopty.migrate")
        for lineno, name, _leaf in _imported_names(path, relative):
            if any(name == f or name.startswith(f + ".") for f in forbidden):
                violations.append(f"{relative}:{lineno} imports {name}")
    assert not violations, violations


def test_stdlib_uses_only_public_core_imports() -> None:
    """``loopty.stdlib`` must only import public (non-underscore) core symbols."""
    root = Path(loopty.__file__).parent
    stdlib_dir = root / "stdlib"
    violations: list[str] = []
    for path in stdlib_dir.rglob("*.py"):
        relative = path.relative_to(root)
        for lineno, full, leaf in _imported_names(path, relative):
            if not full.startswith("loopty."):
                continue
            # Intra-stdlib private helpers are allowed; core private imports are not.
            if full.startswith("loopty.stdlib."):
                continue
            if leaf.startswith("_") or any(
                part.startswith("_") for part in full.split(".")[1:]
            ):
                violations.append(f"{relative}:{lineno} imports private {full}")
    assert not violations, violations


def test_schedule_has_no_workload_frontend() -> None:
    # Run in a fresh interpreter so collecting tests cannot preload recipes or tools.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
import loopty
assert "loopy" not in sys.modules
from loopty import Schedule, kernel
from loopty.backends.compiled import AdaptiveCompiled, Compiled
from loopty.pipeline.launches import _MultiPhaseCompiled
forbidden_sched = {
    "gemms", "register_tile", "tune", "inspect", "check_against_native",
}
assert not forbidden_sched.intersection(vars(Schedule))
for cls in (Compiled, AdaptiveCompiled, _MultiPhaseCompiled):
    assert not {"inspect", "check_against_native"}.intersection(vars(cls)), cls
forbidden_mods = {"loopty.stdlib", "loopty.perf.tools", "benchmarks", "egglog"}
assert not forbidden_mods.intersection(sys.modules)
""",
        ],
        check=True,
    )


def test_top_level_surface_excludes_tools_and_evicted_symbols() -> None:
    expected_core = {
        "Arr",
        "Bool",
        "BufferSpec",
        "Complex",
        "Int",
        "LaunchPlan",
        "Nat",
        "Real",
        "Schedule",
        "SliceReport",
        "kernel",
        "launch_plan",
    }
    missing = expected_core - set(loopty.__all__)
    assert not missing, missing
    removed = {
        "when",
        "Scratch",
        "ScratchBuffer",
        "program",
        "Program",
        "Pipeline",
        "Stage",
        "LoopStage",
        "pipeline_from_program",
        "compile_pipeline",
        "emit_pipeline_c",
        "RaggedFamily",
        "store",
        "last_event",
        "scan_sum",
        "compact",
        "compact_indices",
        "csr_bin",
        "bench",
        "BenchResult",
        "RooflineEstimate",
        "compare_schedules",
        "CompareReport",
        "tune",
        "TuneCandidate",
        "TuneResult",
        "device_fingerprint",
        "clear_tune_cache",
        "InspectReport",
        "OutputParity",
        "ParityReport",
        "trace_launches",
        "LaunchTracer",
        "LaunchRecord",
        # Submodule-specific APIs live in their own modules, not top-level __all__.
        "PrecisionSpec",
        "cast_precision",
        "DispatchSchedule",
        "EvolutionLedger",
        "PerformanceContract",
        "from_cuda",
        "OutOfCoreStream",
        "DomainContractCertificate",
        "encoder_stack",
    }
    leaked = removed.intersection(loopty.__all__)
    assert not leaked, leaked
    for retired in (
        "Scratch",
        "when",
        "program",
        "Program",
        "Pipeline",
        "Stage",
        "LoopStage",
        "pipeline_from_program",
        "compile_pipeline",
        "emit_pipeline_c",
    ):
        assert not hasattr(loopty, retired), f"retired symbol still exposed: {retired}"
    assert len(loopty.__all__) <= 100


def test_tools_subpackage_exports_and_lazy_import() -> None:
    probe = """import sys
import loopty
import loopty.perf.tools
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
expected = {
    'bench', 'BenchResult', 'RooflineEstimate', 'compare_schedules', 'CompareReport',
    'tune', 'TuneCandidate', 'TuneResult', 'device_fingerprint', 'clear_tune_cache',
    'inspect', 'InspectReport', 'check_against_native', 'OutputParity', 'ParityReport',
    'trace_launches', 'LaunchTracer', 'LaunchRecord',
    'PerformanceWarning', 'CostModelReport', 'PerfDiagnostic', 'DeviceProfile',
    'analyze_schedule', 'rank_schedules', 'assert_perf_budget',
}
missing_tools = expected - set(loopty.perf.tools.__all__)
assert not missing_tools, missing_tools
for name in sorted(expected):
    getattr(loopty.perf.tools, name)
bad2 = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad2, bad2
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
