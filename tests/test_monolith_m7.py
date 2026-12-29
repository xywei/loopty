"""Modularity ratchet tests for Wave M7 decomposed IR & LIR subpackages (#964)."""

from __future__ import annotations

from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M7 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M7 of #964 (formerly 2,317-5,545 LOC monoliths).
WAVE_M7_SUBPACKAGES: tuple[str, ...] = (
    "ir/lir_schedule",
    "ir/lir",
    "ir/kernel",
    "ir/trace",
    "ir/lir_frontend",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m7_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M7 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M7_SUBPACKAGES:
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
        "Wave M7 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m7_public_and_internal_exports_preserved() -> None:
    """All 5 Wave M7 decomposed subpackages preserve their public and internal APIs."""
    from loopty.ir import kernel, lir, lir_frontend, lir_schedule, trace
    from loopty.ir.trace import proxies

    for name in (
        "EVIDENCE_LABELS",
        "CompiledLIRKernel",
        "DisjointWriteContract",
        "LIRAffineRegionInfo",
        "LIRLiftError",
        "LIRSchedule",
        "LIRTransformError",
        "LIRTransformRecord",
        "lift_region_to_schedule",
        "_discover_regions",
        "_can_lift_region_stmts",
    ):
        assert hasattr(lir_schedule, name), (
            f"Missing loopty.ir.lir_schedule.{name}"
        )

    for name in (
        "AddressSpace",
        "BOOL",
        "C64",
        "C128",
        "COMPLEX64",
        "COMPLEX128",
        "F32",
        "F64",
        "I32",
        "I64",
        "LIRAffineRegion",
        "LIRAlloc",
        "LIRAtomic",
        "LIRBarrier",
        "LIRBinary",
        "LIRCall",
        "LIRCast",
        "LIRConst",
        "LIRExpr",
        "LIRFor",
        "LIRIf",
        "LIRKernel",
        "LIRKernelCall",
        "LIRLet",
        "LIRLoad",
        "LIRParam",
        "LIRSelect",
        "LIRStmt",
        "LIRStore",
        "LIRType",
        "LIRUnary",
        "LIRVar",
        "LIRWhile",
        "arena_expr_to_lir",
        "emit_c",
        "is_affine_expr",
        "is_affine_region",
        "lower_term_to_lir",
        "lower_transformed_term_to_lir",
        "optimize_lir",
        "verify_lir",
        "_CEmitter",
        "_TermLowerer",
        "_MinimalSpecLowerer",
    ):
        assert hasattr(lir, name), f"Missing loopty.ir.lir.{name}"

    for name in (
        "Kernel",
        "KernelTheory",
        "cited_claim_facts",
        "ensure_registered",
        "kernel",
        "kernel_theory",
        "schedule_facts",
        "_Decorated",
        "_KEEPING",
    ):
        assert hasattr(kernel, name), f"Missing loopty.ir.kernel.{name}"
    assert hasattr(kernel.Kernel, "_composition_postcondition")
    assert hasattr(kernel.Kernel, "_decided")

    for name in (
        "MAX_ASKS",
        "MAX_RUNS",
        "NonPolyhedralError",
        "SymArr",
        "SymDom",
        "TraceError",
        "Tracer",
        "normalize_offset",
        "trace",
        "_run_every_path",
    ):
        assert hasattr(trace, name), f"Missing loopty.ir.trace.{name}"

    for name in (
        "SymArr",
        "SymDom",
        "_DomIterator",
        "_GatherView",
        "_PieceIterator",
        "_RowView",
        "_refuse_arithmetic",
        "_refuse_untyped_literals",
    ):
        assert hasattr(proxies, name), f"Missing loopty.ir.trace.proxies.{name}"

    for name in (
        "LIRLoweredKernel",
        "check_non_polyhedral_constructs",
        "kernel_requires_lir_frontend",
        "lower_kernel_ast_to_lir",
        "_ASTToLIRLowerer",
        "_BufMeta",
        "_axis_expr_to_lir",
        "_sort_to_lir_type",
    ):
        assert hasattr(lir_frontend, name), (
            f"Missing loopty.ir.lir_frontend.{name}"
        )
