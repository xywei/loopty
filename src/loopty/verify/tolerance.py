"""What "the same result" means, per exactness class, for any two runs of a kernel."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import numpy as np

from loopty.ir.library import library_outputs
from loopty.ir.term import ArrType, Term
from loopty.ir.trace import EXACTNESS_ORDER, reductions_in

__all__ = [
    "ROUNDOFF",
    "TOLERANCE",
    "TOLERANCE_FLOOR",
    "described",
    "disagreement",
    "element_class",
    "output_class",
]

#: The relative tolerance each exactness class allows, per element. ``exact``
TOLERANCE = {"exact": 0.0, "reassoc": 1e-12, "approx": 1e-6}

#: The absolute floor added to an element's own magnitude before scaling by the
TOLERANCE_FLOOR = 1.0

#: A difference no larger than this, beside the magnitude it is measured
ROUNDOFF = TOLERANCE["reassoc"]


def described(difference: float, scale: float = 1.0) -> str | None:
    """A measured difference in words every machine prints alike, or ``None``."""
    if difference == 0:
        return "0"
    if difference <= ROUNDOFF * scale:
        return "at roundoff"
    return None


def element_class(dtype: Any) -> str:
    """The exactness class of an element type."""
    exactness = getattr(dtype, "exactness", None)
    if isinstance(exactness, str):
        return exactness
    try:
        kind = np.dtype(dtype).kind
    except TypeError:
        return "exact"
    return "approx" if kind in "fc" else "exact"


def output_class(
    term: Term,
    name: str,
    reassociated: Collection[str] = frozenset(),
    rewritten: Collection[str] = frozenset(),
) -> str:
    """The exactness class the comparison of one array of ``term`` is judged by."""
    classes = ["exact"]
    if name in reassociated:
        classes.append("reassoc")
    if name in rewritten or name in library_outputs(term):
        classes.append("approx")
    # A program's temporaries have element sorts too (see Term.temporaries),
    # and a Real one is no more exact for being nobody's argument.
    typ = term.array_types.get(name)
    if isinstance(typ, ArrType):
        classes.append(element_class(typ.dtype))
    for stmt in term.stmts:
        if stmt.assignee.array != name:
            continue
        for reduction in reductions_in(stmt.expr):
            classes.append(reduction.exactness)
        if stmt.exactness is not None:
            classes.append(stmt.exactness)
    known = [c for c in classes if c in EXACTNESS_ORDER]
    return max(known, key=EXACTNESS_ORDER.index)


def disagreement(got: Any, want: Any, exactness: str) -> np.ndarray:
    """The cells at which ``got`` does not agree with ``want``, as a mask."""
    got = np.asarray(got)
    want = np.asarray(want)
    if got.shape != want.shape or got.dtype != want.dtype:
        return np.ones(want.shape, dtype=bool)
    if want.dtype.kind not in "fc":
        return np.asarray(got != want, dtype=bool)
    # Each cell as its real parts: one for a float, two for a complex.
    parts = [
        np.stack([side.real, side.imag], axis=-1)
        if side.dtype.kind == "c"
        else side[..., np.newaxis]
        for side in (got, want)
    ]
    both_nan = np.isnan(parts[0]) & np.isnan(parts[1])
    if exactness == "exact":
        width = parts[1].dtype.itemsize
        bits = [
            np.ascontiguousarray(part).view(np.uint8).reshape(*part.shape, width)
            for part in parts
        ]
        differ = np.any(bits[0] != bits[1], axis=-1) & ~both_nan
        return np.any(differ, axis=-1)
    epsilon = TOLERANCE[exactness]
    with np.errstate(invalid="ignore", over="ignore"):
        matched = np.all((parts[0] == parts[1]) | both_nan, axis=-1)
        near = np.isfinite(want) & (
            np.abs(got - want) <= epsilon * (np.abs(want) + TOLERANCE_FLOOR)
        )
    return ~(matched | near)
