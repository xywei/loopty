"""What "the same result" means, per exactness class, for any two runs of a kernel.

Two comparisons judge a kernel by what its types promise. The differential test
(:meth:`loopty.executor.LoopyExecutor.differential`) compares a compiled run
with the native run, and the faithfulness fact (:mod:`loopty.faithful`)
compares the native run with the traced term, interpreted. Both read the
tolerance of an output off the same place, which is here, so that neither
depends on the other and the faithfulness fact does not need loopy.

The tolerance is per element, and depends on nothing but that element:

    exact                      a_k == b_k, bit for bit
    reassoc, approx            |a_k - b_k| <= eps_class * (|b_k| + FLOOR)

with ``b`` the expected output, ``eps_class`` from :data:`TOLERANCE` and
``FLOOR`` the absolute floor :data:`TOLERANCE_FLOOR`. How the faithfulness
fact applies it, NaN included, is :func:`disagreement`.

What a comparison measured is said in words every machine prints alike
(:func:`described`): ``0``, ``at roundoff``, or only that it is within the
allowance. The figure itself is in the fact's provenance, which ``--json``
writes and ``loopty run --verbose`` prints.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import numpy as np

from loopty.library import library_outputs
from loopty.term import ArrType, Term
from loopty.trace import EXACTNESS_ORDER, reductions_in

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
#: means the bits: no tolerance at all. ``reassoc`` is the room a different
#: summation order needs. ``approx`` is the class of a type that never promised
#: more than a few digits.
TOLERANCE = {"exact": 0.0, "reassoc": 1e-12, "approx": 1e-6}

#: The absolute floor added to an element's own magnitude before scaling by the
#: class epsilon. Without it an expected value of exactly zero would demand a
#: difference of exactly zero from a class that never promised one; with it, the
#: allowance for such a value is ``eps_class`` itself. It is not a free
#: parameter to tune away a failure: it sets the scale at which "near zero"
#: starts, and 1.0 is the scale of a normalized quantity.
TOLERANCE_FLOOR = 1.0

#: A difference no larger than this, beside the magnitude it is measured
#: against, is roundoff: within what the ``reassoc`` class allows, the room a
#: different order of the same arithmetic needs.
ROUNDOFF = TOLERANCE["reassoc"]


def described(difference: float, scale: float = 1.0) -> str | None:
    """A measured difference in words every machine prints alike, or ``None``.

    ``"0"`` where the two runs agree exactly, and ``"at roundoff"`` where the
    difference is within :data:`ROUNDOFF` of ``scale``, the magnitude it is
    measured against. The digits of a roundoff difference are the machine's
    and not the kernel's: numpy picks its summation loops by the processor,
    and the BLAS its kernels, so one machine measures 7.22e-16 where another
    measures 6.11e-16, and a transcript that printed the figure would hold on
    one of them only. The bound is four orders of magnitude above roundoff,
    so only a difference the math sets, which every machine measures alike
    to its leading digits, comes near it. The choice between ``"0"`` and
    ``"at roundoff"`` can still follow the machine where a kernel calls a
    libm function: numpy's vectorized ``exp`` and the C library's differ in
    the last bit on some processors and agree on others. The transcript
    check (``scripts/refresh_example_outputs.py``) reads the two alike for
    an approx output.

    Anything larger, and a difference that is not a number, is ``None``: the
    caller says only that it is within the allowance, or prints the figure
    of a disagreement, which is a claim about one cell. The figures are in
    the fact's provenance either way.
    """
    if difference == 0:
        return "0"
    if difference <= ROUNDOFF * scale:
        return "at roundoff"
    return None


def element_class(dtype: Any) -> str:
    """The exactness class of an element type.

    A lanky sort states it (``Real`` is ``approx``, ``Nat`` and ``Int`` are
    ``exact``). A bare numpy dtype does not, so floating point is read as
    ``approx`` and everything else as ``exact``: a term whose element type is a
    plain ``float64`` has promised nothing about the last bits, and pretending
    otherwise would make a comparison that passes say more than it knows.
    """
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
    """The exactness class the comparison of one array of ``term`` is judged by.

    The weakest of four: the class of the element sort, the class of every
    accumulation that writes the array, a sum or an update
    (:attr:`loopty.term.Stmt.exactness`), ``reassoc`` if ``name`` is
    among the ``reassociated`` outputs, which is what a schedule's
    ``realize(..., tree=True)``, or a step that reorders or runs at once the
    updates of an array, records, and ``approx`` if it is among the
    ``rewritten`` ones, whose expression a math step changed
    (:meth:`loopty.schedule.Schedule.rewrite`), or if a library function's
    value reaches it (:func:`loopty.library.library_outputs`), which the
    target's library and the Python reference round each their own way.
    Weakest wins because error does not cancel.
    """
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
    """The cells at which ``got`` does not agree with ``want``, as a mask.

    ``exact`` compares the bits of each cell, so ``-0.0`` and ``0.0`` differ.
    The one exception is NaN: two NaNs agree, whatever their sign and payload
    bits. IEEE 754 leaves those unspecified for the result of an operation,
    and two spellings of one operation set them differently: pymbolic writes
    ``-x`` as ``-1*x``, and for a NaN ``x`` negation flips the sign bit where
    the product keeps it. The other classes allow each cell
    ``eps_class * (|want| + FLOOR)``; a cell whose two values match (are
    equal, or are both NaN) agrees whatever its allowance, which is what keeps
    an infinity both runs computed from reading as a difference of NaN. An
    expected value that is not finite is matched or not, and has no allowance:
    ``eps_class * inf`` would excuse every value, a finite one or the infinity
    of the other sign. A complex cell matches part by part, so ``nan + 1j``
    and ``nan + 2j`` do not.

    The two arrays have one shape and one dtype, as two runs of a kernel on
    copies of one argument do; anything else is a disagreement at every cell.
    """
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
