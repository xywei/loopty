"""Powers of two applied to arrays without rounding, and norms that stay in range.

Scaling by a power of two is exact as long as no entry overflows and no entry that
was normal becomes subnormal. :func:`headroom` says how far each slice can go.

A slice is named by an index into ``axis``: with ``axis=1`` a matrix has one slice
per column, and with ``axis=None`` the array is one slice. Each slice is scaled by
its own power of two before anything is squared, so a column of entries near
``1e-170`` has a norm that is not 0, and one near ``1e200`` has a finite one.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

__all__ = [
    "balanced",
    "headroom",
    "log2_norms",
    "norms",
    "relative_errors",
    "scale_limit",
    "scaled",
    "spread",
    "unit_slices",
]

Norm = Literal["l2", "linf", "l1"]

#: Beyond every exponent of every format.
_FAR = 40_000


def _parts(values: np.ndarray) -> list[np.ndarray]:
    return [values.real, values.imag] if values.dtype.kind == "c" else [values]


def _slices(values: np.ndarray, axis: int | None) -> np.ndarray:
    """``values`` with one row per slice."""
    if axis is None:
        return values.reshape(1, -1)
    size = values.shape[axis]
    rest = values.size // size if size else 0
    return np.moveaxis(values, axis, 0).reshape(size, rest)


def _along(powers: np.ndarray, axis: int | None, ndim: int) -> np.ndarray:
    """One value per slice, shaped to meet the array it belongs to."""
    if axis is None:
        return powers.reshape((1,) * ndim)
    return powers.reshape([-1 if at == axis else 1 for at in range(ndim)])


def scaled(values: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """``values * 2**shift`` in their own type. The caller checks that it is exact."""
    with np.errstate(over="ignore", under="ignore"):
        if values.dtype.kind == "c":
            out = np.empty(np.broadcast_shapes(values.shape, shift.shape), values.dtype)
            out.real = np.ldexp(values.real, shift)
            out.imag = np.ldexp(values.imag, shift)
            return out
        return np.ldexp(values, shift).astype(values.dtype)


def scale_limit(dtype: np.dtype) -> int:
    """The largest ``k`` for which ``2**k`` and ``2**-k`` are both normal numbers."""
    info = np.finfo(dtype)
    return int(min(-info.minexp, info.maxexp - 1))


def headroom(values: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """The powers of two each slice along ``axis`` can take and stay as exact."""
    info = np.finfo(values.dtype)
    size = values.shape[axis]
    low, high = np.full(size, -_FAR), np.full(size, _FAR)
    for part in _parts(values):
        flat = _slices(part, axis)
        exponent = np.frexp(flat)[1].astype(np.int64)
        there = flat != 0
        top = np.where(there, exponent, -_FAR).max(axis=1, initial=-_FAR)
        least = np.where(there, exponent, _FAR).min(axis=1, initial=_FAR)
        high = np.minimum(high, info.maxexp - top)
        # An entry that is subnormal already may only grow.
        low = np.maximum(low, np.minimum(info.minexp + 1 - least, 0))
    return low, high


def unit_slices(
    values: np.ndarray, axis: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """``(unit, e)`` with ``values = unit * 2**e`` slice by slice.

    The largest part of each slice of ``unit`` lies in ``[1/2, 1)``.
    """
    top = np.max(
        [
            np.where(flat != 0, np.frexp(flat)[1], -_FAR).max(axis=1, initial=-_FAR)
            for flat in (_slices(part, axis) for part in _parts(values))
        ],
        axis=0,
    ).astype(np.int64)
    top[top == -_FAR] = 0
    return scaled(values, -_along(top, axis, values.ndim)), top


def _sizes(
    values: np.ndarray, axis: int | None, norm: Norm
) -> tuple[np.ndarray, np.ndarray]:
    """The norm of each slice as ``size * 2**e``, with ``size`` near 1."""
    unit, e = unit_slices(values, axis)
    entries = np.abs(_slices(unit, axis)).astype(np.float64)
    if norm == "l2":
        return np.sqrt(np.sum(entries**2, axis=1)), e
    if norm == "l1":
        return np.sum(entries, axis=1), e
    if norm == "linf":
        return np.max(entries, axis=1, initial=0.0), e
    raise ValueError(f"unknown norm {norm!r}; expected 'l2', 'linf', or 'l1'")


def norms(values: np.ndarray, axis: int | None, norm: Norm = "l2") -> np.ndarray:
    """The norm of each slice. It is 0 only where every entry of the slice is 0."""
    size, e = _sizes(values, axis, norm)
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(size, e)


def log2_norms(values: np.ndarray, axis: int | None, norm: Norm = "l2") -> np.ndarray:
    """The logarithm of each norm, and ``-inf`` where every entry is 0."""
    size, e = _sizes(values, axis, norm)
    with np.errstate(divide="ignore"):
        return np.log2(size) + e


def spread(values: np.ndarray, axis: int | None, norm: Norm = "l2") -> float:
    """The largest norm of a slice over the smallest one that is not 0."""
    size, e = _sizes(values, axis, norm)
    size, e = size[size > 0], e[size > 0]
    if size.size <= 1:
        return 1.0
    order = np.log2(size) + e
    least, most = int(np.argmin(order)), int(np.argmax(order))
    with np.errstate(over="ignore"):
        ratio = np.ldexp(size[most] / size[least], e[most] - e[least])
    return max(float(ratio), 1.0)


def relative_errors(
    values: np.ndarray, other: np.ndarray, axis: int | None
) -> np.ndarray:
    """``|values - other| / |values|`` in the 2-norm, slice by slice, rounded up.

    It is 0 only where the slices agree in every entry, and infinite where
    ``values`` is 0 and ``other`` is not.
    """
    common = np.result_type(values, other)
    values, other = values.astype(common), other.astype(common)
    unit, e = unit_slices(values, axis)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        near = scaled(other, -_along(e, axis, values.ndim))
        missing = _slices(unit - near, axis)
        size, there = _sizes(missing, 0, "l2")
        reference = _sizes(unit, axis, "l2")[0]
        slack = 1.0 + (missing.shape[1] + 8) * np.finfo(np.float64).eps
        found = np.ldexp(size, there) / np.where(reference > 0, reference, 1.0) * slack
    differ = np.any(_slices(values != other, axis), axis=1)
    found = np.where(np.isfinite(found), found, np.inf)
    found = np.maximum(found, np.where(differ, np.finfo(np.float64).tiny, 0.0))
    # Nothing is left of a slice: 1, or infinite where there was nothing.
    found = np.where(_slices(other != 0, axis).any(axis=1), found, 1.0 * differ)
    return np.where(differ & (reference == 0), np.inf, found)


def balanced(
    values: np.ndarray, *, norm: Norm = "l2", max_iters: int = 6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(rows, cols, work)`` with ``values = 2**rows[:, None] * work * 2**cols``.

    Rows and columns of ``work`` have norms near 1 after Ruiz's iteration. No step
    leaves the range where it is exact.
    """
    work = values.copy()
    limit = scale_limit(values.dtype)
    powers = [np.zeros(size, dtype=np.int64) for size in values.shape]
    for _ in range(max_iters):
        moved = False
        for axis in (1, 0):
            wanted = log2_norms(work, axis, norm)
            step = np.rint(np.where(np.isfinite(wanted), wanted, 0)).astype(np.int64)
            low, high = headroom(work, axis)
            step = np.clip(step, -high, -low)
            step = np.clip(powers[axis] + step, -limit, limit) - powers[axis]
            powers[axis] += step
            work = scaled(work, -_along(step, axis, 2))
            moved = moved or bool(np.any(step))
        if not moved:
            break
    return powers[0], powers[1], work
