"""How much a compiled kernel loses to rounding at given inputs.

:func:`check_rounding` runs the compiled double-precision kernel and the same
formulas in high precision, and says where the two are furthest apart.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from loopty.ir.expr import (
    POWER_TYPES,
    QUOTIENT_TYPES,
)
from loopty.ir.interpret import TooLarge
from loopty.verify.reference import _Lifted, _mpmath, reference

__all__ = ["RoundingReport", "WorstCell", "check_rounding"]


@dataclass(frozen=True)
class WorstCell:
    """The array entry whose compiled value is furthest from the exact one."""

    error: float
    array: str
    index: tuple[int, ...]
    computed: Any
    exact: Any

    def __float__(self) -> float:
        return self.error

    def __str__(self) -> str:
        at = ", ".join(str(k) for k in self.index)
        return f"{self.error:.2g} relative, in {self.array}[{at}]"


@dataclass(frozen=True)
class RoundingReport:
    """What :func:`check_rounding` found."""

    name: str
    digits: int
    #: The entry with the largest relative error, or ``None`` with no entries.
    worst: WorstCell | None
    #: The relative error of every entry of each array the kernel writes.
    errors: dict[str, np.ndarray] = field(repr=False)
    #: The high-precision values, as mpmath numbers.
    exact: dict[str, np.ndarray] = field(repr=False)
    #: How many entries did not settle to ``digits`` digits. Their errors are NaN.
    unsettled: int = 0
    #: Functions computed in double precision on both sides, whose own rounding
    #: the report cannot see.
    in_double: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.name}: {self.worst or 'no entries to compare'}"
        if self.unsettled:
            text += (
                f"; {self.unsettled} entries did not settle to {self.digits} digits "
                "and are left out"
            )
        if self.in_double:
            text += (
                f"; {', '.join(self.in_double)} had no high-precision version, so "
                "their rounding is not counted"
            )
        return text


class _AsWritten(_Lifted):
    """The kernel's formulas in high precision, its numbers as they are written."""

    def value(self, node: Any, env: Mapping[str, Any]) -> Any:
        mpmath = _mpmath()
        if isinstance(node, float | np.floating):
            if not np.isfinite(node):
                return mpmath.mpf(float(node))
            # 0.1 is a tenth, not the double nearest to it.
            return mpmath.mpf(np.format_float_scientific(node, unique=True))
        if isinstance(node, complex | np.complexfloating):
            return mpmath.mpc(self.value(node.real, env), self.value(node.imag, env))
        if isinstance(node, QUOTIENT_TYPES):
            # (b + 1) / (b + 2) of two integers is a double in Python.
            top = self.value(node.numerator, env)
            return _wide(top) / _wide(self.value(node.denominator, env))
        if isinstance(node, POWER_TYPES):
            base = self.value(node.base, env)
            exponent = self.value(node.exponent, env)
            if isinstance(exponent, int | np.integer) and exponent < 0:
                base = _wide(base)
            return base ** (
                int(exponent) if isinstance(exponent, np.integer) else exponent
            )
        return super().value(node, env)


def _wide(value: Any) -> Any:
    """``value`` as an mpmath number, exactly."""
    if isinstance(value, int | np.integer):
        return _mpmath().mpf(int(value))
    return value


def check_rounding(
    kernel: Any,
    inputs: Mapping[str, Any],
    *,
    digits: int = 40,
    limit: int | None = 2_000_000,
) -> RoundingReport:
    """Compare a compiled kernel with its formulas in high precision.

    ::

        report = check_rounding(kernel, dict(x=x, y=y), digits=40)
        print(report)          # kernel: 3.1e-14 relative, in y[17]

    ``kernel`` is a kernel, a program, or a :class:`~loopty.Schedule` of one,
    whose compiled C is then the one checked. ``inputs`` holds every argument
    by name, the arrays it writes included; they are copied, not changed.

    The input arrays and scalars are taken as exact. A number in the source,
    such as ``0.1``, is read as it is written. Each entry's error is relative to
    its own exact value; an entry that is exactly 0 is measured against the
    largest entry of its array. High precision runs in Python, so use small
    sizes: ``limit`` bounds the statement instances and terms it may visit.
    """
    from loopty.backends.executor import _copy
    from loopty.ir.contract import resolve_sizes
    from loopty.schedule import Schedule

    if isinstance(digits, bool) or not isinstance(digits, int) or digits < 20:
        raise ValueError(
            f"check_rounding needs digits of 20 or more, to have digits to spare "
            f"over the 16 of double precision; got {digits!r}"
        )
    plan = kernel if isinstance(kernel, Schedule) else Schedule(kernel)
    term = plan.term
    missing = [
        name
        for name, _ in term.params
        if name not in inputs and name not in term.scratch
    ]
    if missing:
        raise TypeError(
            f"check_rounding needs every argument of {term.name}, the arrays it "
            f"writes included; missing {', '.join(missing)}"
        )

    computed = {name: _copy(value) for name, value in inputs.items()}
    fast = plan.compile_c()
    sizes = {**resolve_sizes(dict(term.params), inputs), **inputs}
    needed = {p.name for p in fast.c_params if not p.is_pointer}
    unknown = sorted((needed & set(term.sizes)) - set(sizes))
    if unknown:
        raise TypeError(
            f"check_rounding cannot tell the size {', '.join(unknown)} of "
            f"{term.name} from the arrays; add it to the inputs by name"
        )
    fast(**computed)

    bits = math.ceil(digits * math.log2(10))
    try:
        exact = reference(
            term,
            inputs,
            precisions=(bits + 32, 2 * bits + 32, 4 * bits + 32),
            agreement=bits,
            limit=limit,
            evaluator=_AsWritten,
        )
    except TooLarge as exc:
        raise ValueError(
            f"{term.name} does more work at these sizes than check_rounding runs "
            f"in high precision ({exc}). Use smaller sizes, or pass a larger limit="
        ) from exc
    except ZeroDivisionError as exc:
        raise ValueError(
            f"{term.name} divides by zero at these inputs, so it has no exact value "
            "to compare with; leave out the inputs that do"
        ) from exc

    errors: dict[str, np.ndarray] = {}
    worst: WorstCell | None = None
    own = {name for name, _ in term.temporaries}
    values = {name: v for name, v in exact.values.items() if name not in own}
    for name, want in values.items():
        got = computed[name]
        got = np.asarray(got.numpy() if hasattr(got, "numpy") else got)
        if got.shape != want.shape:
            raise ValueError(
                f"check_rounding compares plain arrays, and {name} is stored as "
                f"{got.shape} with {want.shape} entries"
            )
        errors[name] = _relative(got, want, exact.stable[name])
        if np.isnan(errors[name]).all():
            continue
        index = np.unravel_index(int(np.nanargmax(errors[name])), want.shape)
        error = float(errors[name][index])
        if worst is None or error > worst.error:
            at = tuple(int(k) for k in index)
            worst = WorstCell(error, name, at, got[index].item(), want[index])
    return RoundingReport(
        name=term.name,
        digits=digits,
        worst=worst,
        errors=errors,
        exact=values,
        unsettled=int(sum(int(np.isnan(e).sum()) for e in errors.values())),
        in_double=exact.binary64,
    )


def _relative(got: np.ndarray, want: np.ndarray, settled: np.ndarray) -> np.ndarray:
    """The relative error of each entry, NaN where the exact one did not settle."""
    mpmath = _mpmath()
    out = np.full(want.shape, np.nan)
    cells = [index for index in np.ndindex(*want.shape) if settled[index]]
    largest = max((abs(want[index]) for index in cells), default=0)
    for index in cells:
        value = complex(got[index]) if got.dtype.kind == "c" else float(got[index])
        exact = want[index]
        if not np.isfinite(value):
            out[index] = 0.0 if value == exact else math.inf
            continue
        away = abs(mpmath.mpmathify(value) - exact)
        scale = abs(exact) or largest
        out[index] = 0.0 if away == 0 else float(away / scale) if scale else math.inf
    return out
