"""Modularity ratchet tests for Wave M5 decomposed subpackages (#964)."""

from __future__ import annotations

from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M5 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M5 of #964 (formerly ~3,000-3,254 LOC monoliths).
WAVE_M5_SUBPACKAGES: tuple[str, ...] = (
    "backends/aot",
    "pipeline/mpi_nd",
    "ir/compose",
    "schedule/storage_ops",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m5_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M5 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M5_SUBPACKAGES:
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
        "Wave M5 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m5_public_and_internal_exports_preserved() -> None:
    """All 4 decomposed subpackages preserve their public and internal APIs."""
    from loopty.backends import aot
    from loopty.ir import compose
    from loopty.pipeline import mpi_nd
    from loopty.schedule import storage_ops

    for name in (
        "AOTArena",
        "AOTBuildArtifact",
        "AOTBuildManifest",
        "AOTCompilationError",
        "AOTError",
        "AOTExternalCFunc",
        "AOTExternalCModule",
        "AOTExternalFuncEvidence",
        "AOTExternalFuncHandle",
        "AOTExternalModuleEvidence",
        "AOTKernelEvidence",
        "AOTKernelHandle",
        "AOTKernelSpec",
        "AOTLibrary",
        "AOTParamSpec",
        "AOTVerificationError",
        "build_binary",
        "build_library",
    ):
        assert hasattr(aot, name), f"Missing loopty.backends.aot.{name}"

    for name in (
        "BoxND",
        "CartesianProcessGrid",
        "DistributedReduction",
        "DomainDecompositionND",
        "HaloExchangeND",
        "HaloTransferND",
        "InProcessMPIComm",
        "LocalCopyND",
        "MPI4PyCommAdapter",
        "MPIRunStatsND",
        "PendingHaloExchangeND",
        "RankSubdomainND",
        "allgather_nd",
        "allreduce_nd",
        "emit_mpi_nd_halo_driver_c",
        "overlap_nd_halo",
        "verify_partition_nd",
    ):
        assert hasattr(mpi_nd, name), f"Missing loopty.pipeline.mpi_nd.{name}"

    for name in (
        "ProgramValue",
        "current_recorder",
        "rename_expr",
        "rename_set",
        "stopped_at",
        "trace_program",
        "record_program_param_dtypes",
        "_Call",
        "_Made",
        "_record_program_body",
        "_rename_type",
        "_rename_domain",
        "_same_domain",
        "_isl_text",
        "_stored_name",
        "_names_in",
        "_plus",
        "_same",
        "_shifted",
        "_tidy",
        "_theorem_standing",
    ):
        assert hasattr(compose, name), f"Missing loopty.ir.compose.{name}"

    for name in (
        "_ScheduleStorageMixin",
        "shrink_private_axes",
        "_collapse_private_hw_axes",
        "_linear_terms",
        "_shrink_private_local_axes",
        "_common_strides",
        "_counted",
    ):
        assert hasattr(storage_ops, name), f"Missing loopty.schedule.storage_ops.{name}"
