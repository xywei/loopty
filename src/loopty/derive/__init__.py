"""Checked mathematical derivations over Loopty ``@kernel`` specifications.

Clean 3-layer separation:

    Textbook ``@kernel`` -> ``loopty.derive`` -> ``Schedule`` -> Compiled

Provides the unified :class:`Derivation` interface (``evaluate``,
``recurrence``, ``stabilize``, ``approximate``, ``factor``, ``accelerate``,
``reduce_domain``, ``solve_structured``, ``integrate``, ``parallelize_math``)
plus pipeable :mod:`~loopty.derive.rules` composition (``derive(k) | r1 | r2``)
and lazy access to all Wave A--F and Clifford algebra submodules.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from loopty.derive._core import (
    Derivation,
    DerivationError,
    DerivationRefusal,
    DerivationReport,
    DerivationStep,
    ErrorBound,
    SoundnessTier,
    derive,
    register_derivation_method,
)

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "accuracy",
        "approx",
        "clifford",
        "downward",
        "dynamics",
        "integral_identity",
        "pde_recurrence",
        "piecewise_accuracy",
        "predicates",
        "recurrence",
        "rules",
        "series",
        "spectral",
        "structured",
        "tricks",
    }
)

_LAZY_EXPORTS: dict[str, str] = {
    # Wave A recurrence families & #715 per-point / multi-index growth analysis
    "AssocLegendreP": "loopty.derive.recurrence",
    "ChebyshevT": "loopty.derive.recurrence",
    "ChebyshevU": "loopty.derive.recurrence",
    "FourierCosSin": "loopty.derive.recurrence",
    "GrowthHotspot": "loopty.derive.recurrence",
    "GrowthReport": "loopty.derive.recurrence",
    "GrowthStepReport": "loopty.derive.recurrence",
    "LegendreP": "loopty.derive.recurrence",
    "LegendreQ": "loopty.derive.recurrence",
    "MonomialPower": "loopty.derive.recurrence",
    "PointDirectionReport": "loopty.derive.recurrence",
    "PointRecurrenceResult": "loopty.derive.recurrence",
    "RecurrenceFamily": "loopty.derive.recurrence",
    "SphericalBesselI": "loopty.derive.recurrence",
    "SphericalBesselK": "loopty.derive.recurrence",
    "analyze_point_direction": "loopty.derive.recurrence",
    "growth": "loopty.derive.recurrence",
    # The first index of a downward (Miller) recurrence
    "DownwardStart": "loopty.derive.downward",
    "downward_start": "loopty.derive.downward",
    # Divergence-theorem integral identities for homogeneous kernels (#721)
    "DerivativeRecurrence": "loopty.derive.integral_identity",
    "FaceContribution": "loopty.derive.integral_identity",
    "HomogeneousExpr": "loopty.derive.integral_identity",
    "HomogeneousTerm": "loopty.derive.integral_identity",
    "VolumeIntegralIdentity": "loopty.derive.integral_identity",
    "derive_derivative_integral_recurrence": "loopty.derive.integral_identity",
    "derive_homogeneous_integral_recurrence": "loopty.derive.integral_identity",
    # Pipeable rule types
    "Rule": "loopty.derive.rules",
    "RulePipeline": "loopty.derive.rules",
    # Wave C PDE recurrence highlights
    "PDEOperator": "loopty.derive.pde_recurrence",
    "derive_cone_dispersion": "loopty.derive.pde_recurrence",
    "derive_pde_taylor_recurrence": "loopty.derive.pde_recurrence",
    # Clifford algebra highlights
    "CliffordAlgebra": "loopty.derive.clifford",
    "Multivector": "loopty.derive.clifford",
    "Signature": "loopty.derive.clifford",
    "derive_clifford_kernel": "loopty.derive.clifford",
    # Verified sparse-operator compression & diagonal scale equilibration
    "EquilibratedOperator": "loopty.derive.accuracy",
    "EquilibratedOperatorPair": "loopty.derive.accuracy",
    "PackedSparseBlock": "loopty.derive.structured",
    "SparseCompressionError": "loopty.derive.structured",
    "equilibrate": "loopty.derive.accuracy",
    "equilibrate_operator": "loopty.derive.accuracy",
    "equilibrate_operator_pair": "loopty.derive.accuracy",
    "pack_sparse_verified": "loopty.derive.structured",
    "sparse_matvec": "loopty.derive.structured",
    "sparsify_table": "loopty.derive.structured",
    # Certified piecewise cancellation-free LIR synthesis (lanky >= 0.17)
    "AccuracyVerificationReport": "loopty.derive.piecewise_accuracy",
    "LoweredPiecewiseLIR": "loopty.derive.piecewise_accuracy",
    "PiecewiseAccuracyError": "loopty.derive.piecewise_accuracy",
    "PiecewiseBranchEvidence": "loopty.derive.piecewise_accuracy",
    "PiecewiseEvidence": "loopty.derive.piecewise_accuracy",
    "SynthesizedLIRKernel": "loopty.derive.piecewise_accuracy",
    "has_lanky_piecewise": "loopty.derive.piecewise_accuracy",
    "lower_piecewise_safe_to_lir": "loopty.derive.piecewise_accuracy",
    "synthesize_safe_lir_kernel": "loopty.derive.piecewise_accuracy",
}

__all__ = [
    "AccuracyVerificationReport",
    "AssocLegendreP",
    "ChebyshevT",
    "ChebyshevU",
    "CliffordAlgebra",
    "Derivation",
    "DerivationError",
    "DerivationRefusal",
    "DerivationReport",
    "DerivationStep",
    "DerivativeRecurrence",
    "DownwardStart",
    "EquilibratedOperator",
    "EquilibratedOperatorPair",
    "ErrorBound",
    "FaceContribution",
    "FourierCosSin",
    "GrowthHotspot",
    "GrowthReport",
    "GrowthStepReport",
    "HomogeneousExpr",
    "HomogeneousTerm",
    "LegendreP",
    "LegendreQ",
    "LoweredPiecewiseLIR",
    "MonomialPower",
    "Multivector",
    "PDEOperator",
    "PackedSparseBlock",
    "PiecewiseAccuracyError",
    "PiecewiseBranchEvidence",
    "PiecewiseEvidence",
    "PointDirectionReport",
    "PointRecurrenceResult",
    "RecurrenceFamily",
    "Rule",
    "RulePipeline",
    "Signature",
    "SoundnessTier",
    "SparseCompressionError",
    "SphericalBesselI",
    "SphericalBesselK",
    "SynthesizedLIRKernel",
    "VolumeIntegralIdentity",
    "accuracy",
    "analyze_point_direction",
    "approx",
    "clifford",
    "derive",
    "derive_clifford_kernel",
    "derive_cone_dispersion",
    "derive_derivative_integral_recurrence",
    "derive_homogeneous_integral_recurrence",
    "derive_pde_taylor_recurrence",
    "downward",
    "downward_start",
    "dynamics",
    "equilibrate",
    "equilibrate_operator",
    "equilibrate_operator_pair",
    "growth",
    "has_lanky_piecewise",
    "integral_identity",
    "lower_piecewise_safe_to_lir",
    "pack_sparse_verified",
    "pde_recurrence",
    "piecewise_accuracy",
    "predicates",
    "recurrence",
    "register_derivation_method",
    "rules",
    "series",
    "sparse_matvec",
    "sparsify_table",
    "spectral",
    "structured",
    "synthesize_safe_lir_kernel",
    "tricks",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"loopty.derive.{name}")
        globals()[name] = mod
        return mod
    modname = _LAZY_EXPORTS.get(name)
    if modname is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(modname)
    value = getattr(mod, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


if TYPE_CHECKING:
    from loopty.derive import (
        accuracy,
        approx,
        clifford,
        downward,
        dynamics,
        pde_recurrence,
        piecewise_accuracy,
        predicates,
        recurrence,
        rules,
        series,
        spectral,
        structured,
        tricks,
    )
    from loopty.derive.accuracy import (
        EquilibratedOperator,
        EquilibratedOperatorPair,
        equilibrate,
        equilibrate_operator,
        equilibrate_operator_pair,
    )
    from loopty.derive.clifford import (
        CliffordAlgebra,
        Multivector,
        Signature,
        derive_clifford_kernel,
    )
    from loopty.derive.downward import DownwardStart, downward_start
    from loopty.derive.pde_recurrence import (
        PDEOperator,
        derive_cone_dispersion,
        derive_pde_taylor_recurrence,
    )
    from loopty.derive.piecewise_accuracy import (
        AccuracyVerificationReport,
        LoweredPiecewiseLIR,
        PiecewiseAccuracyError,
        PiecewiseBranchEvidence,
        PiecewiseEvidence,
        SynthesizedLIRKernel,
        has_lanky_piecewise,
        lower_piecewise_safe_to_lir,
        synthesize_safe_lir_kernel,
    )
    from loopty.derive.recurrence import (
        AssocLegendreP,
        ChebyshevT,
        ChebyshevU,
        FourierCosSin,
        GrowthHotspot,
        GrowthReport,
        GrowthStepReport,
        LegendreP,
        LegendreQ,
        MonomialPower,
        PointDirectionReport,
        PointRecurrenceResult,
        RecurrenceFamily,
        SphericalBesselI,
        SphericalBesselK,
        analyze_point_direction,
        growth,
    )
    from loopty.derive.rules import Rule, RulePipeline
    from loopty.derive.structured import (
        PackedSparseBlock,
        SparseCompressionError,
        pack_sparse_verified,
        sparse_matvec,
        sparsify_table,
    )
