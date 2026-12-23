"""Checked mathematical derivations over Loopty ``@kernel`` specifications.

Clean 3-layer separation:

    Textbook ``@kernel`` -> ``loopty.derive`` -> ``Schedule`` -> Compiled

Exports:
- :func:`derive`, :class:`Derivation`, :class:`SoundnessTier`,
  :class:`DerivationStep`, :class:`DerivationReport`, :class:`ErrorBound`,
  :class:`DerivationError`, :class:`DerivationRefusal`,
  :func:`register_derivation_method`
- :class:`RecurrenceFamily` and built-in recurrence families:
  :data:`MonomialPower`, :data:`FourierCosSin`, :data:`ChebyshevT`,
  :data:`ChebyshevU`, :data:`LegendreP`, :data:`AssocLegendreP`,
  :data:`SphericalBesselK`, :data:`SphericalBesselI`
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

_LAZY_EXPORTS: dict[str, str] = {
    "AssocLegendreP": "loopty.derive.recurrence",
    "ChebyshevT": "loopty.derive.recurrence",
    "ChebyshevU": "loopty.derive.recurrence",
    "FourierCosSin": "loopty.derive.recurrence",
    "LegendreP": "loopty.derive.recurrence",
    "MonomialPower": "loopty.derive.recurrence",
    "RecurrenceFamily": "loopty.derive.recurrence",
    "SphericalBesselI": "loopty.derive.recurrence",
    "SphericalBesselK": "loopty.derive.recurrence",
}

__all__ = [
    "AssocLegendreP",
    "ChebyshevT",
    "ChebyshevU",
    "Derivation",
    "DerivationError",
    "DerivationRefusal",
    "DerivationReport",
    "DerivationStep",
    "ErrorBound",
    "FourierCosSin",
    "LegendreP",
    "MonomialPower",
    "RecurrenceFamily",
    "SoundnessTier",
    "SphericalBesselI",
    "SphericalBesselK",
    "derive",
    "register_derivation_method",
]


def __getattr__(name: str) -> Any:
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
    from loopty.derive.recurrence import (
        AssocLegendreP,
        ChebyshevT,
        ChebyshevU,
        FourierCosSin,
        LegendreP,
        MonomialPower,
        RecurrenceFamily,
        SphericalBesselI,
        SphericalBesselK,
    )
