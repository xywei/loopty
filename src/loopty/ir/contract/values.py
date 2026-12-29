"""Element-value checks, scalar parameter checks, and top-level argument entry."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from loopty.ir.arr import Arr
from loopty.ir.contract.shapes import (
    _compiled_only,
    axis_extents,
    no_tables,
    resolve_sizes,
    shape_checks,
    stated_shapes,
)
from loopty.ir.contract.storage import (
    INDEX_STORAGE,
    INTEGRAL_RANGE,
    INTEGRAL_STORAGE,
    _base_sort,
    _buffer,
    _index_sort,
    _shown_sort,
    _values,
    disjoint_arguments,
    element_bound,
    integral_range,
    integral_sort,
    native_storage,
    ragged_arguments,
    sort_bound,
    truth_sort,
    written_storage,
)
from loopty.ir.term import ArrType

#: The half-open range of the integers a float-stored element of an integral
#: sort is converted to: the native run reads such an array as ``int64`` (see
#: :meth:`loopty.ir.kernel.Kernel._storage_copies`). Both ends are floats that
#: ``float64`` holds exactly, and every whole float inside them converts
#: exactly.
INT64_RANGE = (-(2.0**63), 2.0**63)


def _not_an_integer(flat: np.ndarray) -> int | None:
    """The flat position of the first entry that is not a finite integer."""
    if flat.dtype.kind in "biu":
        return None
    low, high = INT64_RANGE
    whole = np.isfinite(flat) & (flat == np.rint(flat)) & (flat >= low) & (flat < high)
    offenders = np.flatnonzero(~whole)
    return int(offenders[0]) if offenders.size else None


def element_types(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    sizes: Mapping[str, int] | None = None,
    extents: tuple[tuple[Any, int], ...] | None = None,
    *,
    wide_indices: Iterable[str] = (),
) -> None:
    """Refuse an argument holding a value its declared element type excludes."""
    from loopty.ir.idx import Distinct

    sizes = resolve_sizes(types, supplied) if sizes is None else sizes
    extents = axis_extents(types, supplied) if extents is None else extents
    wide = frozenset(wide_indices)
    for name, typ in types.items():
        if not isinstance(typ, ArrType):
            continue
        value = supplied.get(name)
        flat = _values(value)
        if flat is None or not flat.size or flat.dtype.kind not in "biufc":
            continue
        if flat.dtype.kind == "c":
            storage = native_storage(typ.dtype)
            if storage is None or storage.kind == "c":
                continue
            if integral_sort(typ.dtype):
                # A complex entry is a whole number only when its imaginary
                # part is zero; anything else would be truncated by the cast
                # into the compiled kernel's integer dtype while the native run
                # refused it.
                whole = (
                    np.isfinite(flat)
                    & (flat.imag == 0)
                    & (flat.real == np.rint(flat.real))
                )
                offenders = np.flatnonzero(~whole)
                if offenders.size:
                    position = int(offenders[0])
                    raise ValueError(
                        f"{_cell_label(name, value, position)} is "
                        f"{flat[position]}, which is not a value of {typ.dtype}: "
                        f"an element of {name} has to be a finite whole number, "
                        "and a complex entry is one only when its imaginary part "
                        "is zero"
                    )
            # Any other sort that is not complex: the cast into the compiled
            # kernel's dtype drops the imaginary part, which the native run
            # computes with.
            offenders = np.flatnonzero(flat.imag != 0)
            if offenders.size:
                position = int(offenders[0])
                raise ValueError(
                    f"{_cell_label(name, value, position)} is {flat[position]}, "
                    f"which is not a value of {_shown_sort(typ.dtype)}: a complex "
                    "entry is one only when its imaginary part is zero. The "
                    f"compiled run converts {name} into the dtype it stores "
                    f"{_shown_sort(typ.dtype)} in, which drops the imaginary "
                    "part, while the native run computes with it"
                )
            flat = flat.real
        if truth_sort(typ.dtype) and flat.dtype.kind != "b":
            offenders = np.flatnonzero((flat != 0) & (flat != 1))
            if offenders.size:
                position = int(offenders[0])
                raise ValueError(
                    truth_message(
                        _cell_label(name, value, position), flat[position],
                        typ.dtype, name,
                    )
                )
        if integral_sort(typ.dtype):
            position = _not_an_integer(flat)
            if position is not None:
                raise ValueError(
                    f"{_cell_label(name, value, position)} is {flat[position]}, "
                    f"which is not a value of {typ.dtype}: an element of {name} "
                    "has to be a finite whole number, and one stored as a float "
                    "has to fit in a 64-bit integer. loopty discharges an "
                    "indirection through this array as in bounds *by type*, and "
                    "both runs read the element as an integer, so a fractional, "
                    "non-finite or unrepresentable entry is an index nobody "
                    "declared"
                )
        limits = element_bound(typ, sizes, extents)
        if limits is not None:
            low, high = limits
            outside = flat < low if high is None else (flat < low) | (flat >= high)
            offenders = np.flatnonzero(outside)
            if offenders.size:
                position = int(offenders[0])
                raise ValueError(
                    outside_message(
                        _cell_label(name, value, position), flat[position],
                        typ.dtype, name, low, high,
                    )
                )
        if isinstance(_base_sort(typ.dtype), Distinct):
            if any(typ.ragged) and not (isinstance(value, Arr) and value.is_ragged):
                raise ValueError(
                    f"{name} declares distinct ragged indices: pass an Arr.ragged "
                    "so its row layout is checked along with its values"
                )
            values, counts = np.unique(flat, return_counts=True)
            repeated = values[counts > 1]
            if repeated.size:
                raise ValueError(distinct_message(name, typ.dtype, repeated[0]))
        if integral_sort(typ.dtype):
            low, high = INTEGRAL_RANGE if name in wide else integral_range(typ.dtype)
            offenders = np.flatnonzero((flat < low) | (flat >= high))
            if offenders.size:
                position = int(offenders[0])
                raise ValueError(
                    _integral_range_message(
                        _cell_label(name, value, position),
                        flat[position],
                        typ.dtype,
                        f"the elements of {name}",
                    )
                )


def outside_message(
    where: str, value: Any, sort: Any, name: str, low: int, high: int | None
) -> str:
    """The refusal of an element outside the range its sort allows."""
    allowed = f"{low} <= v" if high is None else f"{low} <= v < {high}"
    return (
        f"{where} is {value}, which is not a value of "
        f"{sort}: an element of {name} has to satisfy {allowed}. "
        "loopty discharges an indirection through this array as in "
        "bounds *by type*, with no check in the generated code, so the "
        "element type has to hold of the data that is passed in"
    )


def truth_message(where: str, value: Any, sort: Any, name: str) -> str:
    """The refusal of an element of ``Bool`` stored as a number other than 0 or 1."""
    return (
        f"{where} is {value}, "
        f"which is not a value of {sort}: an element of {name} "
        "has to be a truth value, stored as a bool or as 0 or 1. The "
        f"compiled run stores {name} as bytes, and a byte holds a "
        "truth value as a bool does only when it is 0 or 1: C "
        "converts 0.5 into a byte as 0 and keeps 2 as 2, where a "
        "bool holds True for both"
    )


def distinct_message(name: str, sort: Any, repeated: Any) -> str:
    """The refusal of a ``Distinct`` index array with an index in two cells."""
    return f"{name} declares {sort}, but index {repeated} occurs in more than one cell"


def _integral_range_message(where: str, value: Any, sort: Any, held: str) -> str:
    """The refusal of a value of an integral sort outside :func:`integral_range`."""
    low, high = integral_range(sort)
    bits = 8 * (INDEX_STORAGE if _index_sort(sort) else INTEGRAL_STORAGE).itemsize
    if bits < 64:
        why = (
            f"the {bits}-bit integers the compiled run stores a value of {sort} "
            "in. The native run holds it in 64 bits, so it would run natively as "
            "it is and be narrowed by the compiled run's conversion"
        )
    else:
        why = (
            f"the {bits}-bit integers both runs compute with a value of {sort} "
            "in, which do not hold it: a uint64 array is read through an int64 "
            "copy, where such a value is a negative number"
        )
    number = int(value)
    if INTEGRAL_RANGE[0] <= number < INTEGRAL_RANGE[1] and bits < 64:
        numpy_sort = "np.int64"
    elif 0 <= number < 2**64:
        numpy_sort = "np.uint64"
    else:
        numpy_sort = None
    fix = "Pass a value inside that range"
    if numpy_sort is not None:
        fix += (
            f", or declare {held} as a numpy integer such as {numpy_sort}, which "
            "both runs store as it is"
        )
    return (
        f"{where} is {value}, which is outside {low} <= v < {high}, the range of "
        f"{why}, and the two runs would compute different things. {fix}"
    )


def _cell_label(name: str, value: Any, position: int) -> str:
    """``col[1, 0]``: where in an argument the flat offset ``position`` is."""
    if isinstance(value, Arr) and value.domain is not None:
        point = value.domain.points()[position]
        return f"{name}[{', '.join(str(k) for k in point)}]"
    if isinstance(value, Arr) and value.is_ragged:
        offsets = np.asarray(value.offsets)
        row = int(np.searchsorted(offsets, position, side="right") - 1)
        return f"{name}[{row}, {position - int(offsets[row])}]"
    buffer = _buffer(value)
    if buffer is not None and buffer.ndim > 1:
        index = ", ".join(str(int(k)) for k in np.unravel_index(position, buffer.shape))
        return f"{name}[{index}]"
    return f"{name}[{position}]"


def _scalar(value: Any) -> float | None:
    """An argument read as one number, or ``None`` when it is not one."""
    if isinstance(value, bool | np.bool_):
        return None
    if isinstance(value, int | float | np.integer | np.floating):
        return float(value)
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in "iuf":
        return float(value)
    return None


def scalar_parameters(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    sizes: Mapping[str, int] | None = None,
    extents: tuple[tuple[Any, int], ...] | None = None,
) -> None:
    """Refuse a scalar argument that its declared sort excludes."""
    sizes = resolve_sizes(types, supplied) if sizes is None else sizes
    extents = axis_extents(types, supplied) if extents is None else extents
    for name, sort in types.items():
        if isinstance(sort, ArrType) or name not in supplied:
            continue
        if not integral_sort(sort):
            _scalar_value(name, sort, supplied[name])
            continue
        value = supplied[name]
        if isinstance(value, bool | np.bool_):
            raise ValueError(
                f"the argument {name} is {value!r}, a boolean, which is not a "
                f"value of {sort}: a point of {sort} is a whole number, and a "
                "boolean would reach the compiled code as 0 or 1 without anybody "
                "having declared that index"
            )
        number = _scalar(value)
        if number is None:
            raise ValueError(
                f"the argument {name} is {value!r} of type "
                f"{type(value).__name__}, which is not a number and so not a "
                f"value of {sort}"
            )
        if np.asarray(value).dtype.kind == "f":
            whole = bool(np.isfinite(number) and number == np.rint(number))
            advice = (
                f"Pass int({name}) if the whole number is what you meant"
                if whole
                else "It is not a finite whole number either"
            )
            raise ValueError(
                f"the argument {name} is {value!r}, a float, which is not a "
                f"value of {sort}: an integral parameter has to be passed as an "
                "integer (a Python int, a numpy integer or a zero-dimensional "
                "integer array). The compiled run cannot pass a float to a C "
                f"integer argument, and the native run cannot index with one. {advice}"
            )
        limits = sort_bound(sort, sizes, extents)
        if limits is not None:
            low, high = limits
            if not (low <= number and (high is None or number < high)):
                allowed = (
                    f"{low} <= {name}" if high is None else f"{low} <= {name} < {high}"
                )
                raise ValueError(
                    f"the argument {name} is {supplied[name]}, which is not a value "
                    f"of {sort}: {name} has to satisfy {allowed}. loopty discharges "
                    f"an access indexed by {name} as in bounds *by type*, with no "
                    "check in the generated code, so the parameter's type has to "
                    "hold of the value that is passed in"
                )
        low, high = integral_range(sort)
        if not low <= int(value) < high:
            raise ValueError(
                _integral_range_message(f"the argument {name}", value, sort, name)
            )


def _scalar_value(name: str, sort: Any, value: Any) -> None:
    """Refuse a scalar of a sort that is not integral, if its conversion changes it."""
    want = native_storage(sort)
    if want is None or isinstance(value, bool | np.bool_):
        return
    try:
        number = np.asarray(value)
    except (TypeError, ValueError, OverflowError):
        return
    if number.dtype.kind not in "iufcb":
        return
    if number.ndim:
        raise ValueError(
            f"the argument {name} is an array of shape {number.shape}, and "
            f"{_shown_sort(sort)} is one number"
            + (f"; pass {name}.item()" if number.size == 1 else "")
        )
    if number.dtype.kind == "c" and want.kind != "c" and number.imag != 0:
        raise ValueError(
            f"the argument {name} is {value!r}, which is not a value of "
            f"{_shown_sort(sort)}: a complex number is one only when its "
            f"imaginary part is zero. Both runs convert {name} into the dtype "
            f"{_shown_sort(sort)} is stored in, which drops the imaginary part"
        )
    if truth_sort(sort) and np.real(number) not in (0, 1):
        raise ValueError(
            f"the argument {name} is {value!r}, which is not a value of {sort}: "
            f"{name} has to be a truth value, given as a bool or as 0 or 1. The "
            f"compiled run passes {name} as a byte, and a byte holds a truth "
            "value as a bool does only when it is 0 or 1: C converts 0.5 into a "
            "byte as 0 and keeps 2 as 2, where a bool holds True for both"
        )


def check_arguments(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    offsets_args: Mapping[str, str] | None = None,
    written: Iterable[str] | None = None,
    writes: Callable[[], Iterable[str] | None] | None = None,
    deferred_counts: Iterable[str] = (),
    *,
    checks: Any = None,
    consts: Mapping[str, Any] | None = None,
) -> None:
    """Everything an argument list owes a term, in one call."""
    if checks is not None:
        checks.check(types, supplied, offsets_args, written, deferred_counts)
        return
    _compiled_only(supplied)
    no_tables(supplied)
    disjoint_arguments(supplied, written if written is not None else writes)
    ragged_arguments(types, supplied, offsets_args, deferred_counts)
    sizes = resolve_sizes(types, supplied)
    if consts:
        stated_shapes(types, supplied, consts)
    pkg = sys.modules.get(__package__ or "")
    run_shape_checks = (
        getattr(pkg, "shape_checks", shape_checks) if pkg is not None else shape_checks
    )
    run_shape_checks(types, supplied, sizes)
    extents = axis_extents(types, supplied)
    element_types(types, supplied, sizes, extents)
    scalar_parameters(types, supplied, sizes, extents)
    if written is not None:
        written_storage(types, supplied, written)
