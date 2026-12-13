"""The numerical contract for postprocessing one dense FP64 product."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Epilogue:
    """Scale the finished product, add a length-N bias, then apply ReLU.

    Multiplication and addition round separately. ReLU replaces strictly
    negative values with positive zero, preserving NaNs and signed zero.
    Bias values are runtime inputs and may change between launches.
    """

    scale: float = 1.0
    bias: bool = False
    relu: bool = False

    def __post_init__(self):
        if type(self.bias) is not bool or type(self.relu) is not bool:
            raise ValueError("bias and relu must be boolean")
        if type(self.scale) not in (float, int):
            raise ValueError("scale must be a finite FP64 scalar")
        try:
            value = float(self.scale)
        except OverflowError as exc:
            raise ValueError("scale exceeds FP64 range") from exc
        if not math.isfinite(value) or value != self.scale:
            raise ValueError("scale must be exactly representable in finite FP64")
        object.__setattr__(self, "scale", value)

    @property
    def identity(self) -> bool:
        return self.scale == 1.0 and not self.bias and not self.relu

    def apply(self, xp, out, bias):
        """In-place array-library baseline for tuning and reference tests."""
        if self.bias != (bias is not None):
            raise ValueError("bias argument must match the epilogue")
        if self.scale != 1.0:
            xp.multiply(out, self.scale, out=out)
        if self.bias:
            xp.add(out, bias, out=out)
        if self.relu:
            xp.copyto(out, 0.0, where=out < 0.0)
        return out

    @property
    def steps(self):
        """Ordered nonidentity operations, including their parameters."""
        return tuple(
            (key, getattr(self, key))
            for key in ("scale", "bias", "relu")
            if getattr(self, key) != getattr(Epilogue(), key)
        )

    def partition(self, before):
        """Replay a proposed launch boundary against the ordered FP64 contract."""
        if before is None:
            return self, Epilogue()
        steps = self.steps
        if type(before) is not str or before not in dict(steps):
            raise ValueError("split_before must name an active epilogue operation")
        cut = next(i for i, (key, _) in enumerate(steps) if key == before)
        prefix = Epilogue(**dict(steps[:cut]))
        suffix = Epilogue(**dict(steps[cut:]))
        if prefix.steps + suffix.steps != steps:
            raise ValueError("epilogue partition changes operation order or parameters")
        return prefix, suffix
