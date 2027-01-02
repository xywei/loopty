"""What a kernel claims of its rounding: the clauses of ``@kernel(within=...)``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

__all__ = ["Tolerance"]


@dataclass(frozen=True)
class Tolerance:
    """What a kernel claims of its results, against the same kernel in real numbers.

    Attributes:
        within: Each real number the kernel writes is at most this far from its
            real-number value.
        tie_margin: Two numbers at most this far apart are a tie. Either answer of a
            comparison, an ``argmin`` or an ``argmax`` between them is right.
        bounds: The range of each input, for which the claim is made.
    """

    within: float | None = None
    tie_margin: float | None = None
    bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def of(cls, within: Any, tie_margin: Any, bounds: Any) -> Tolerance | None:
        """The clauses of ``@kernel(...)``, checked, or ``None`` without any."""
        if within is None and tie_margin is None:
            if bounds is not None:
                raise TypeError(
                    "@kernel(bounds=...) is the range within= and tie_margin= are "
                    "claimed for. State one of them too, or leave bounds out"
                )
            return None
        for name, value in (("within", within), ("tie_margin", tie_margin)):
            number = isinstance(value, int | float) and not isinstance(value, bool)
            if value is not None and not (number and 0 <= value < float("inf")):
                raise TypeError(
                    f"@kernel({name}=...) takes a number that is 0 or more, such as "
                    f"1e-6, not {value!r}"
                )
        if bounds is not None and not isinstance(bounds, Mapping):
            raise TypeError(
                "@kernel(bounds=...) takes the range of each input by its name, "
                f"such as {{'x': (-1, 1)}}, not {bounds!r}"
            )
        ranges = {
            str(name): _range(str(name), value)
            for name, value in (bounds or {}).items()
        }
        return cls(within, tie_margin, ranges)

    def check_names(self, names: Any, kernel: str) -> None:
        """Refuse a range for something that is no input."""
        for name in self.bounds:
            if name not in names:
                raise TypeError(
                    f"@kernel(bounds=...) gives a range for {name}, and {kernel} has "
                    f"no such argument. It has {', '.join(names)}"
                )


def _range(name: str, value: Any) -> tuple[float, float]:
    """``(low, high)``, or ``most`` for ``(-most, most)``."""
    pair = value if isinstance(value, tuple | list) else (None, value)
    try:
        low, high = pair
        high = float(high)
        low = -high if low is None else float(low)
    except (TypeError, ValueError):
        low, high = 1.0, 0.0
    if not (isfinite(low) and isfinite(high) and low <= high):
        raise TypeError(
            f"@kernel(bounds=...) gives {value!r} for {name}. Give the smallest and "
            "the largest number, such as (-1, 1)"
        )
    return low, high
