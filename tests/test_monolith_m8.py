"""Modularity ratchet tests for Wave M8 decomposed subpackages (#964)."""

from __future__ import annotations

from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a Wave M8 subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M8 of #964 (formerly 2,388-3,678 LOC monoliths).
WAVE_M8_SUBPACKAGES: tuple[str, ...] = (
    "verify/c_readback",
    "perf/evolve",
    "derive/spectral",
    "derive/series",
    "verify/refusal",
    "derive/structured",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m8_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M8 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M8_SUBPACKAGES:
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
        "Wave M8 decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_wave_m8_public_and_internal_exports_preserved() -> None:
    """All 6 decomposed subpackages preserve their public and internal APIs."""
    from loopty.derive import series, spectral, structured
    from loopty.perf import evolve
    from loopty.verify import c_readback, refusal

    for name in (
        "CAlloc",
        "CAtomic",
        "CBarrier",
        "CBinary",
        "CCall",
        "CCast",
        "CConst",
        "CExpr",
        "CIf",
        "CKernel",
        "CLet",
        "CLoad",
        "CLoop",
        "CParam",
        "CReadbackMismatch",
        "CReadbackParseError",
        "CReadbackReport",
        "CSelect",
        "CStmt",
        "CStore",
        "CUnary",
        "CVar",
        "parse_c99_kernel",
        "report_from_legacy_read_back",
        "verify_c_readback",
        "_C99Parser",
        "_LIRReadbackChecker",
        "_ALL_CHECKED_PROPERTIES",
    ):
        assert hasattr(c_readback, name), f"Missing loopty.verify.c_readback.{name}"

    for name in (
        "EvolutionEntry",
        "EvolutionLedger",
        "EvolutionResult",
        "LegalMove",
        "ParityCheck",
        "RooflineDelta",
        "WorkloadCase",
        "WorkloadFitness",
        "WorkloadSuite",
        "crossover_dispatch",
        "diff_roofline",
        "evolve_fast_paths",
        "legal_moves",
        "mutate_dispatch",
        "score_dispatch_on_suite",
        "verify_parity",
        "_schedule_is_legally_valid",
    ):
        assert hasattr(evolve, name), f"Missing loopty.perf.evolve.{name}"

    for name in (
        "DERIVE_METHODS",
        "DerivedKernel",
        "TransformEvidence",
        "addition_theorem_factor",
        "canonicalize_wigner3j",
        "dct_bluestein_reduce",
        "euler_maclaurin",
        "functional_reduce",
        "oscillatory_quadrature",
        "poisson_ewald_split",
        "regge_racah_fold",
        "sl2z_fundamental_domain",
        "wavelet_lifting",
    ):
        assert hasattr(spectral, name), f"Missing loopty.derive.spectral.{name}"

    for name in (
        "CFRecipe",
        "DERIVE_METHODS",
        "IntervalGuard",
        "RegimeSpec",
        "SeriesDerivationResult",
        "SeriesRefusal",
        "SoundnessTierName",
        "accelerate",
        "agm_reduce",
        "bessel_j_olver",
        "bessel_ratio_cf",
        "carlson_rf",
        "continued_fraction",
        "de_quadrature",
        "derive_erfc_stitched",
        "derive_exp1_stitched",
        "economize",
        "erfc_cf",
        "exp1_cf",
        "horner_with_derivs",
        "incomplete_beta_cf",
        "incomplete_gamma_cf",
        "olver_recurrence",
        "real_fft_pack",
        "spherical_bessel_i_olver",
        "stitch_regimes",
        "two_real_fft",
    ):
        assert hasattr(series, name), f"Missing loopty.derive.series.{name}"

    for name in (
        "GuardNotRead",
        "NeedsHostValues",
        "Probe",
        "RefusedNatively",
        "Span",
        "Walk",
        "WrappedCondition",
        "access_check_sizes",
        "call_key",
        "condition_spans",
        "naming_the_fix",
        "refuse_where_native_does",
        "refuse_where_native_does_cached",
        "resting_accesses",
        "subscript_spans",
        "undecided_accesses",
        "walk",
        "walk_of",
        "wrapping_conditions",
        "wrapping_spans",
        "_NOT_REFUSED",
        "_VALUE_CHECKS",
        "_check_access_values",
        "_check_concrete_values",
        "_integer_overflow",
        "_leaves",
        "_span_fault",
    ):
        assert hasattr(refusal, name), f"Missing loopty.verify.refusal.{name}"

    for name in (
        "DERIVE_METHODS",
        "DerivedKernel",
        "PackedSparseBlock",
        "SparseCompressionError",
        "TransformEvidence",
        "cyclic_reduction",
        "householder_reflect",
        "iterative_refine",
        "levinson_toeplitz",
        "low_rank_update",
        "pack_sparse_verified",
        "sparse_matvec",
        "sparsify_table",
        "_adapt_derivation_method",
        "_build_evidence",
    ):
        assert hasattr(structured, name), f"Missing loopty.derive.structured.{name}"
