"""Modularity ratchet tests for decomposed loopty subpackages (#964 Waves M1-M14)."""

from __future__ import annotations

from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a decomposed subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Waves M1-M14 of #964.
DECOMPOSED_SUBPACKAGES: tuple[str, ...] = (
    # Wave M1 (formerly >= 4,000 LOC monoliths)
    "derive/recurrence",
    "backends/c_isa_simd",
    "derive/accuracy",
    "backends/compiled",
    # Wave M2 (formerly 3,200-3,900 LOC monoliths)
    "schedule/streaming",
    "pipeline/mpi",
    "derive/pde_recurrence",
    "perf/roofline",
    "perf/profiler",
    # Wave M3 (verify/ monoliths)
    "verify/typing",
    "verify/obligations",
    "verify/rewriting",
    "verify/isl_fastpaths",
    # Wave M4 (derive/pipeline/perf monoliths)
    "derive/approx",
    "derive/tricks",
    "pipeline/arena",
    "perf/rsi_loop",
    # Wave M5 (backends/pipeline/ir/schedule monoliths)
    "backends/aot",
    "pipeline/mpi_nd",
    "ir/compose",
    "schedule/storage_ops",
    # Wave M6 (backends/derive monoliths)
    "backends/lower",
    "backends/lir_emitters",
    "derive/predicates",
    "backends/native_c",
    # Wave M7 (IR & LIR core monoliths)
    "ir/lir_schedule",
    "ir/lir",
    "ir/kernel",
    "ir/trace",
    "ir/lir_frontend",
    # Wave M8 (verify/derive/perf monoliths)
    "verify/c_readback",
    "perf/evolve",
    "derive/spectral",
    "derive/series",
    "verify/refusal",
    "derive/structured",
    # Wave M9 (schedule core monoliths)
    "schedule/guards",
    "schedule/term_ops",
    "schedule/schedule",
    "schedule/fusion",
    "schedule/rewrites",
    "schedule/certificate",
    # Wave M10 (IR, backends, perf, methods & derive monoliths)
    "backends/loopy_outline",
    "perf/cost_model",
    "methods/tensor_sweep",
    "ir/layout",
    "derive/egraph_opt",
    "ir/term",
    "ir/flow",
    # Wave M11 (pipeline/verify/backends/derive monoliths)
    "pipeline/launches",
    "pipeline/out_of_core",
    "verify/dataflow",
    "backends/dot_isa",
    "derive/clifford",
    # Wave M12 (backends & migrate monoliths)
    "backends/exprs",
    "backends/wasm",
    "backends/wasm/recognize",
    "backends/cuda/hw_layout",
    "migrate/verify",
    "migrate/python_lifter",
    # Wave M13 (IR contract/handles/interpret, pipeline wasm_driver & verify hypotheses)
    "ir/contract",
    "ir/handles",
    "ir/interpret",
    "pipeline/wasm_driver",
    "verify/hypotheses",
    # Wave M14 (remaining schedule monoliths)
    "schedule/ring_buffer",
    "schedule/buildable",
    "schedule/algebraic",
    "schedule/pack",
    "schedule/presets",
    "schedule/precompute",
    "schedule/transforms",
)

#: Upper bound on >= 1,500 LOC files in ``src/loopty/``
#: (73 -> 64 -> 52 -> 48 -> 42 -> 36 -> 31 -> 24 -> 18 -> 13 -> 7 -> 0).
MAX_REMAINING_LARGE_FILES = 0


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_decomposed_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in DECOMPOSED_SUBPACKAGES:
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
        "Decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_total_large_files_ratchet() -> None:
    """Total >= 1,500 LOC files in ``src/loopty/`` stays at 0 (down from 73)."""
    root = Path(loopty.__file__).parent
    large = sorted(
        (
            (_line_count(p), p.relative_to(root).as_posix())
            for p in root.rglob("*.py")
            if _line_count(p) >= DECOMPOSED_MAX_LOC
        ),
        reverse=True,
    )
    assert len(large) <= MAX_REMAINING_LARGE_FILES, (
        f"Expected <= {MAX_REMAINING_LARGE_FILES} files with >= {DECOMPOSED_MAX_LOC} "
        f"LOC in src/loopty/, found {len(large)}:\n"
        + "\n".join(f"  {loc:5d}  {rel}" for loc, rel in large[:15])
    )
