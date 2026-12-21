"""Enforce docs/layers.md: core stays one-way and free of stdlib/tools coupling."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import loopty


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


def test_import_direction() -> None:
    root = Path(loopty.__file__).parent
    violations: list[str] = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        top = relative.parts[0]
        forbidden = {"benchmarks", "examples", "tests", "egglog"}
        if top != "stdlib":
            forbidden.add("loopty.stdlib")
        if top != "tools":
            forbidden.add("loopty.tools")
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
from loopty.compiled import AdaptiveCompiled, Compiled
from loopty.launches import _MultiPhaseCompiled
forbidden_sched = {
    "gemms", "register_tile", "tune", "inspect", "check_against_native",
}
assert not forbidden_sched.intersection(vars(Schedule))
for cls in (Compiled, AdaptiveCompiled, _MultiPhaseCompiled):
    assert not {"inspect", "check_against_native"}.intersection(vars(cls)), cls
forbidden_mods = {"loopty.stdlib", "loopty.tools", "benchmarks", "egglog"}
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
        "Pipeline",
        "Real",
        "Schedule",
        "Stage",
        "launch_plan",
    }
    missing = expected_core - set(loopty.__all__)
    assert not missing, missing
    removed = {
        "when",
        "Scratch",
        "ScratchBuffer",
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
    # Scratch remains lazily importable until v0.15 removal (omitted from __all__).
    assert hasattr(loopty, "Scratch")
    assert len(loopty.__all__) <= 100


def test_tools_subpackage_exports_and_lazy_import() -> None:
    probe = """import sys
import loopty
import loopty.tools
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
assert expected <= set(loopty.tools.__all__), expected - set(loopty.tools.__all__)
for name in sorted(expected):
    getattr(loopty.tools, name)
bad2 = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad2, bad2
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
