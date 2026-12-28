"""Family 1 derivations: recurrences, Clenshaw, Horner, Estrin, Paterson-Stockmeyer.

Provides :class:`RecurrenceFamily`, built-in stdlib recurrence families
(:data:`MonomialPower`, :data:`FourierCosSin`, :data:`ChebyshevT`,
:data:`ChebyshevU`, :data:`LegendreP`, :data:`AssocLegendreP`,
:data:`SphericalBesselK`, :data:`SphericalBesselI`), and the
mathematical derivation transforms wired onto :class:`~loopty.derive.Derivation`:

- :meth:`~loopty.derive.Derivation.to_recurrence`
- :meth:`~loopty.derive.Derivation.horner`
- :meth:`~loopty.derive.Derivation.estrin`
- :meth:`~loopty.derive.Derivation.paterson_stockmeyer`
- :meth:`~loopty.derive.Derivation.clenshaw`

Heavy dependencies (``islpy``, ``sympy``, ``numpy``, ``pymbolic``, ``lanky``)
remain strictly lazy to preserve Loopty's zero-heavy-import startup boundary.
"""

from __future__ import annotations

from .evaluation import (
    apply_clenshaw,
    apply_estrin,
    apply_horner,
    apply_paterson_stockmeyer,
)
from .families import (
    AssocLegendreP,
    ChebyshevT,
    ChebyshevU,
    FourierCosSin,
    LegendreP,
    LegendreQ,
    MonomialPower,
    RecurrenceFamily,
    SphericalBesselI,
    SphericalBesselK,
)
from .growth import (
    GrowthHotspot,
    GrowthReport,
    GrowthStepReport,
    growth,
)
from .point_eval import (
    PointDirectionReport,
    PointRecurrenceResult,
    analyze_point_direction,
)
from .to_recurrence import apply_to_recurrence
from .verify import (
    _fallback_verify_family_without_sympy,  # noqa: F401
    _fallback_verify_polynomial_scheme_without_sympy,  # noqa: F401
)

__all__ = [
    "AssocLegendreP",
    "ChebyshevT",
    "ChebyshevU",
    "FourierCosSin",
    "GrowthHotspot",
    "GrowthReport",
    "GrowthStepReport",
    "LegendreP",
    "LegendreQ",
    "MonomialPower",
    "PointDirectionReport",
    "PointRecurrenceResult",
    "RecurrenceFamily",
    "SphericalBesselI",
    "SphericalBesselK",
    "analyze_point_direction",
    "apply_clenshaw",
    "apply_estrin",
    "apply_horner",
    "apply_paterson_stockmeyer",
    "apply_to_recurrence",
    "growth",
]
