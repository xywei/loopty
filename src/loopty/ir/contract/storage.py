"""Storage dtypes, aliasing, ragged counts, and scalar conversions for contracts."""

from __future__ import annotations

import numbers
import sys
from array import array
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from loopty.ir.arr import Arr
from loopty.ir.expr import VAR_TYPES
from loopty.ir.term import ArrType


def _holds_natively(sort: Any, dtype: Any) -> bool:
    """Resolve ``holds_natively`` via the package so monkeypatches apply."""
    pkg = sys.modules.get(__package__ or "")
    fn = (
        getattr(pkg, "holds_natively", holds_natively)
        if pkg is not None
        else holds_natively
    )
    return bool(fn(sort, dtype))


def _buffer(value: Any) -> np.ndarray | None:
    """The numpy storage an argument owns, or ``None`` if it owns none."""
    if isinstance(value, Arr):
        return value.numpy()
    if isinstance(value, np.ndarray):
        return value
    return _read_as_array(value)


def _read_as_array(value: Any) -> np.ndarray | None:
    """What numpy makes of a list, a ``memoryview`` or another library's array.

    A run converts these the same way, so a check that passed them by would let any
    value through. An array on a device is not fetched.
    """
    if value is None or isinstance(value, numbers.Number | np.generic | str):
        return None
    if hasattr(value, "__cuda_array_interface__"):
        return None
    try:
        if callable(getattr(value, "numpy", None)):
            read = value.numpy()
        elif isinstance(value, list | tuple | memoryview | array) or any(
            hasattr(value, name) for name in ("__array_interface__", "__array__")
        ):
            read = np.asarray(value)
        else:
            return None
    except (TypeError, ValueError, RuntimeError):
        return None  # rows of several lengths, or numbers on a device
    return read if isinstance(read, np.ndarray) and read.dtype != object else None


def _values(value: Any) -> np.ndarray | None:
    """An argument's elements as one flat array, or ``None``."""
    if isinstance(value, Arr) and value.domain is not None:
        return value.cells()
    buffer = _buffer(value)
    return None if buffer is None else np.asarray(buffer).reshape(-1)


def _integers(value: Any) -> np.ndarray | None:
    """An argument read as a flat array of numbers, or ``None``."""
    buffer = _buffer(value)
    if buffer is None:
        return None
    flat = np.asarray(buffer).reshape(-1)
    return flat if flat.dtype.kind in "biufc" else None


def counts_family(typ: ArrType) -> str | None:
    """The counts array a ragged type names, or ``None`` if the type is dense."""
    for axis, ragged in enumerate(typ.ragged):
        if not ragged:
            continue
        size = typ.axes[axis]
        return size.name if isinstance(size, VAR_TYPES) else None
    return None


# {{{ aliasing


def disjoint_arguments(
    supplied: Mapping[str, Any],
    written: Iterable[str] | Callable[[], Iterable[str] | None] | None = None,
) -> None:
    """Refuse a call in which two distinct array parameters share storage."""
    buffers = [
        (name, buffer)
        for name, buffer in ((n, _buffer(v)) for n, v in supplied.items())
        if buffer is not None and buffer.size
    ]
    known: set[str] | None = None
    asked = False
    for position, (first, left) in enumerate(buffers):
        for second, right in buffers[position + 1 :]:
            if not np.shares_memory(left, right):
                continue
            if not asked:
                asked = True
                names = written() if callable(written) else written
                known = None if names is None else set(names)
            if known is not None and first not in known and second not in known:
                continue
            raise ValueError(shared_storage_message(first, second))


def shared_storage_message(first: str, second: str) -> str:
    """The refusal of two array arguments that share storage, one of them written."""
    return (
        f"the arguments {first} and {second} share storage. loopty "
        "assumes two distinct array parameters are two distinct "
        "buffers where the kernel writes either: dependences are "
        "computed per array name, so nothing between them is ever "
        "reported and a schedule may run them in parallel. Pass "
        "separate arrays, or write the kernel with one parameter for "
        "the buffer they share"
    )


# }}}


# {{{ ragged arguments and their counts


def stored_row_counts(
    owner: str, supplied: Mapping[str, Any], written: Iterable[str]
) -> np.ndarray:
    """Capture physical lengths for a program's checked ragged call."""
    value = supplied[owner]
    if not isinstance(value, Arr) or not value.is_ragged:
        raise ValueError(f"the ragged argument {owner} needs its physical row offsets")
    for name in written:
        buffer = _buffer(supplied.get(name))
        if buffer is not None and np.shares_memory(buffer, value.offsets):
            raise ValueError(
                f"the writable argument {name} shares storage with the physical "
                f"row offsets of {owner}. Give it a separate array so those offsets "
                "remain available for checking the later ragged call"
            )
    return value.counts


def ragged_arguments(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    offsets_args: Mapping[str, str] | None = None,
    deferred_counts: Iterable[str] = (),
) -> None:
    """Check every ragged argument against the counts family its type names."""
    offsets_args = offsets_args or {}
    deferred = set(deferred_counts)
    families: dict[str, list[tuple[str, np.ndarray]]] = {}
    for name, typ in types.items():
        if not isinstance(typ, ArrType):
            continue
        value = supplied.get(name)
        if not (isinstance(value, Arr) and value.is_ragged):
            continue
        family = counts_family(typ)
        if family is None:
            continue
        families.setdefault(family, []).append((name, np.asarray(value.offsets)))
        declared = _integers(supplied.get(family))
        if declared is None or family in deferred:
            continue
        counts = np.asarray(value.counts)
        if counts.shape != declared.shape or not np.array_equal(counts, declared):
            raise ValueError(counts_message(name, counts, family, declared))

    for family, members in families.items():
        first_name, first = members[0]
        for name, offsets in members[1:]:
            if first.shape == offsets.shape and np.array_equal(first, offsets):
                continue
            raise ValueError(
                family_message(first_name, name, family, first, offsets)
            )
        for name, offsets in members:
            explicit = offsets_args.get(name)
            if explicit is None or explicit not in supplied:
                continue
            given = _integers(supplied[explicit])
            if given is None:
                continue
            if given.shape == offsets.shape and np.array_equal(given, offsets):
                continue
            raise ValueError(explicit_offsets_message(explicit, given, name, offsets))


def counts_message(
    name: str, counts: np.ndarray, family: str, declared: np.ndarray
) -> str:
    """The refusal of a ragged argument whose row counts are not its family's."""
    return (
        f"the ragged argument {name} has row counts "
        f"{np.asarray(counts).tolist()}, but the counts array its type names, "
        f"{family}, holds {np.asarray(declared).tolist()}. The type "
        f"{name}: Arr[..., Fin[{family}], ...] says those are the same "
        f"numbers: the generated loop over a row is bounded by "
        f"{family}[r] while the access into {name} is flattened through "
        "its offsets, so a disagreement reads past the end of a row"
    )


def family_message(
    first_name: str, name: str, family: str, first: np.ndarray, offsets: np.ndarray
) -> str:
    """The refusal of two ragged arguments of one family with different offsets."""
    return (
        f"the ragged arguments {first_name} and {name} are both laid "
        f"out over the counts family {family} but have different "
        f"offsets, {np.asarray(first).tolist()} and "
        f"{np.asarray(offsets).tolist()}. They are "
        "flattened through one offsets argument, so one of the two "
        "would be indexed by the other's row starts"
    )


def explicit_offsets_message(
    explicit: str, given: np.ndarray, name: str, offsets: np.ndarray
) -> str:
    """The refusal of an offsets argument that is not a ragged argument's own."""
    return (
        f"the offsets argument {explicit} holds {np.asarray(given).tolist()}, "
        f"but the ragged argument {name} it flattens carries "
        f"{np.asarray(offsets).tolist()}. The two are the same layout written "
        "twice and have to agree; pass one of them, or make them equal"
    )


# }}}


# {{{ storage dtypes, ranges, and conversions


#: The dtype the lowering stores ``Nat`` and ``Int`` in, and Python's ``int``:
#: 64 bits, the integers numpy computes in by default, so that an integer
#: result the native run computes is the one the compiled run computes, up to
#: the limit numpy has too (#101). See :func:`compiled_storage`.
INTEGRAL_STORAGE = np.dtype(np.int64)

#: The dtype the lowering stores an index type ``Fin[m]`` in: 32 bits, which is
#: what an index into an array is on every target loopy generates for. ``m``
#: bounds the values, so an array of indices stays compact; arithmetic on one
#: is computed in :data:`INTEGRAL_STORAGE` (:mod:`loopty.ir.promotion`).
INDEX_STORAGE = np.dtype(np.int32)

#: The half-open range of the values ``Nat`` and ``Int`` hold compiled, those
#: of :data:`INTEGRAL_STORAGE`. The native run holds such a value in 64 bits
#: as well (:func:`native_storage`), and a value outside, ``2**63`` of a
#: ``uint64`` array, would be read natively through an ``int64`` copy as a
#: negative number. The contract refuses it (:func:`element_types`,
#: :func:`scalar_parameters`).
INTEGRAL_RANGE = (
    int(np.iinfo(INTEGRAL_STORAGE).min),
    int(np.iinfo(INTEGRAL_STORAGE).max) + 1,
)

#: The half-open range of the values ``Fin[m]`` holds compiled, those of
#: :data:`INDEX_STORAGE`. The native run holds such a value in 64 bits, so one
#: outside would run natively as it is and be narrowed by the compiled run's
#: conversion: ``2**32 + 5`` is ``5`` compiled. ``m`` bounds a point of the
#: sort first, so this is reached only for an ``m`` past it.
INDEX_RANGE = (
    int(np.iinfo(INDEX_STORAGE).min),
    int(np.iinfo(INDEX_STORAGE).max) + 1,
)


def _base_sort(sort: Any) -> Any:
    """A refinement's base sort; anything else unchanged."""
    from lanky.prelude import Refined

    return sort.base if isinstance(sort, Refined) else sort


def _index_sort(sort: Any) -> bool:
    """Whether ``sort`` is an index type ``Fin[m]``, a refinement's base included."""
    from lanky.prelude import FinType

    return isinstance(_base_sort(sort), FinType)


def integral_sort(sort: Any) -> bool:
    """Whether the points of ``sort`` are integers, so a value of it has to be one."""
    from lanky.prelude import FinType

    sort = _base_sort(sort)
    if isinstance(sort, FinType):
        return True
    return getattr(sort, "name", None) in ("Nat", "Int")


def truth_sort(sort: Any) -> bool:
    """Whether the points of ``sort`` are truth values compiled code keeps in a byte."""
    base = _base_sort(sort)
    return base is bool or getattr(base, "name", None) == "Bool"


def integral_range(sort: Any) -> tuple[int, int]:
    """The half-open range of the values an integral sort holds compiled."""
    return INDEX_RANGE if _index_sort(sort) else INTEGRAL_RANGE


def _shown_sort(sort: Any) -> str:
    """A sort as a message says it: a numpy scalar type by its dtype's name."""
    if isinstance(sort, type) and issubclass(sort, np.generic):
        return np.dtype(sort).name
    return str(sort)


def _matching_extent(bound: Any, extents: tuple[tuple[Any, int], ...]) -> int | None:
    """The extent of an axis written exactly as ``bound``, or ``None``."""
    from lanky.terms import structurally_equal

    matches = [
        extent for expr, extent in extents if structurally_equal(expr, bound)
    ]
    return min(matches) if matches else None


def _evaluate_bound(bound: Any, sizes: Mapping[str, int]) -> int | None:
    """``bound`` as an integer under ``sizes``, or ``None`` when a name is missing."""
    from lanky.terms import evaluate, free_variables

    try:
        free = free_variables(bound)
    except Exception:
        return None
    if not free or not free <= set(sizes):
        return None
    try:
        value = evaluate(bound, {name: int(sizes[name]) for name in free})
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        return None
    return int(value)


def sort_bound(
    sort: Any,
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...] = (),
) -> tuple[int, int | None] | None:
    """The half-open range a value of ``sort`` has to lie in, if the sort says."""
    from lanky.prelude import FinType

    sort = _base_sort(sort)
    if isinstance(sort, FinType):
        bound = sort.bound
        if isinstance(bound, int | np.integer):
            return (0, int(bound))
        if isinstance(bound, VAR_TYPES) and bound.name in sizes:
            return (0, int(sizes[bound.name]))
        # ``Fin[n + 1]``: an affine bound is evaluated under the resolved sizes.
        # When a size is missing the upper end is unknown, not absent: a point
        # of *some* ``Fin`` is still never negative, so the floor stays.
        high = _evaluate_bound(bound, sizes)
        if high is None:
            high = _matching_extent(bound, extents)
        return (0, high)
    if getattr(sort, "name", None) == "Nat":
        return (0, None)
    return None


def element_bound(
    typ: ArrType,
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...] = (),
) -> tuple[int, int | None] | None:
    """The range an element of ``typ`` has to lie in: :func:`sort_bound` of its sort."""
    return sort_bound(typ.dtype, sizes, extents)


def compiled_storage(sort: Any) -> np.dtype | None:
    """The dtype the compiled run stores ``sort`` in, or ``None`` for no sort."""
    if isinstance(sort, np.dtype):
        return sort
    if isinstance(sort, type) and issubclass(sort, np.generic):
        return np.dtype(sort)
    if sort is float:
        return np.dtype(np.float64)
    if sort is complex:
        return np.dtype(np.complex128)
    if sort is int:
        return INTEGRAL_STORAGE
    if sort is bool:
        return np.dtype(np.int8)
    base = getattr(sort, "base", None)  # a lanky refinement T & prop
    if base is not None and base is not sort:
        return compiled_storage(base)
    name = getattr(sort, "name", None)
    if name == "Real":
        return np.dtype(np.float64)
    if name == "Complex":
        return np.dtype(np.complex128)
    if name in ("Nat", "Int"):
        return INTEGRAL_STORAGE
    if name == "Bool":
        return np.dtype(np.int8)
    if hasattr(sort, "bound") or hasattr(sort, "size"):  # an index type Fin[m]
        return INDEX_STORAGE
    return None


def stored_array(name: str, values: Any, dtype: Any) -> np.ndarray:
    """``values`` as a contiguous array of ``dtype``, the one compiled code reads.

    A copy where they are stored otherwise. Whole numbers that ``dtype`` does not
    hold are refused, and so are other numbers where it holds whole ones.
    """
    array = np.asarray(values)
    want = np.dtype(dtype)
    if array.dtype.kind == "c" and want.kind != "c":
        if np.any(array.imag != 0):
            raise TypeError(
                f"the argument {name} holds complex numbers ({array.dtype}), and "
                f"compiled code reads it as {want}"
            )
        array = array.real
    if want.kind in "iu" and array.dtype != want and array.size:
        kind = array.dtype.kind
        whole = (
            kind in "iub"
            or (kind == "f" and np.all(np.isfinite(array) & (array == np.floor(array))))
            # numbers past 64 bits
            or (kind == "O" and all(isinstance(v, int) for v in array.flat))
        )
        if not whole:
            raise TypeError(
                f"the argument {name} holds values of {array.dtype} that are not "
                f"whole numbers, and compiled code reads it as {want}"
            )
        limits = np.iinfo(want)
        for value in (int(array.min()), int(array.max())):
            if not limits.min <= value <= limits.max:
                raise ValueError(
                    f"the argument {name} holds {value}, and compiled code stores "
                    f"its elements as {want}, from {limits.min} to {limits.max}"
                )
    return np.ascontiguousarray(array, dtype=want)


def stored_number(name: str, value: Any, dtype: Any) -> Any:
    """:func:`stored_array` for a scalar argument, as a Python number."""
    return stored_array(name, value, dtype).item()


def argument_array(
    kernel: str,
    name: str,
    value: Any,
    dtype: Any,
    *,
    written: bool,
    copied_back: bool = False,
    in_place: Callable[[np.ndarray], bool] | None = None,
    held: bool = False,
) -> np.ndarray:
    """The array that compiled code gets for the argument ``name`` of ``kernel``.

    Every call of compiled code on host arrays takes its arrays from here, since
    the code reads the bytes at an address as ``dtype`` whatever is there. An
    input is the caller's array, or a converted copy (:func:`stored_array`). An
    array that is ``written`` has to be of ``dtype``, and is never a copy, except
    where the caller of this function copies the result back (``copied_back``).
    ``in_place`` says whether the code can read an array with its strides; the
    default is that it has to be contiguous. Where the code is run again on the
    address (``held``), an input that needs a copy is refused, since the copy would
    not see what the caller writes into the array later.
    """
    want = np.dtype(dtype)
    if value is None:
        raise TypeError(
            f"argument {name!r} of {kernel} expects an array, got None"
        )
    if hasattr(value, "numpy"):
        value = value.numpy()

    def converted() -> np.ndarray:
        if not held:
            return stored_array(name, value, want)
        have = type(value).__name__
        if isinstance(value, np.ndarray):
            strides = "" if value.flags.c_contiguous else " with strides"
            have = f"{value.dtype}{strides}"
        raise ValueError(
            f"{kernel}.bind keeps the address of {name}, which the kernel reads as "
            f"contiguous {want}, and the argument passed is {have}: a copy would "
            f"not see later changes to it. Pass {name} as a contiguous {want} array, "
            f"or call {kernel}(...) without bind, which converts it at each call"
        )

    if not isinstance(value, np.ndarray):
        if written:
            raise ValueError(
                f"output argument {name!r} of {kernel} must be a writeable {want} "
                f"ndarray, got {type(value).__name__}"
            )
        return converted()
    if written and not value.flags.writeable:
        raise ValueError(f"output argument {name!r} of {kernel} must be writeable")
    fits = value.flags.c_contiguous if in_place is None else in_place(value)
    if value.dtype == want and fits:
        return value
    if not written:
        return converted()
    if value.dtype == want and copied_back:
        return np.ascontiguousarray(value)
    raise ValueError(
        f"output argument {name!r} of {kernel} must be a C-contiguous {want} ndarray"
        + (" (or compiled with strided=True)" if in_place is not None else "")
        + f", got dtype={value.dtype} c_contiguous={value.flags.c_contiguous}"
    )


#: The dtype an integral array that a program's checked point reads is stored
#: in compiled, whatever its sort: 64 bits, as the native run holds it
#: (:func:`checked_storage` refuses a native array of fewer), so that the
#: checked point reads the value written and not one the store narrowed
#: (:attr:`loopty.ir.term.Term.checked_arrays`, #128). ``Nat`` and ``Int`` are
#: stored so anyway (:data:`INTEGRAL_STORAGE`); an index type ``Fin[m]``,
#: :data:`INDEX_STORAGE` elsewhere, is widened.
CHECKED_STORAGE = np.dtype(np.int64)


def array_storage(term: Any, name: str, sort: Any) -> np.dtype | None:
    """The dtype the compiled run stores the array ``name`` of ``term`` in."""
    if integral_sort(sort) and name in getattr(term, "checked_arrays", ()):
        return CHECKED_STORAGE
    return compiled_storage(sort)


def checked_storage(term: Any, supplied: Mapping[str, Any]) -> None:
    """Refuse an integral array a checked point reads, passed narrower than 64 bits."""
    checked = getattr(term, "checked_arrays", frozenset())
    if not checked:
        return
    types = term.array_types
    made_like = dict(term.temporaries_like)
    for name in sorted(checked):
        if not integral_sort(getattr(types.get(name), "dtype", None)):
            continue
        source = made_like.get(name, name)
        buffer = _buffer(supplied.get(source))
        if buffer is None:
            continue
        got = buffer.dtype
        if got.kind == "i" and got.itemsize >= CHECKED_STORAGE.itemsize:
            continue
        if source == name:
            what = f"the argument {name} is stored as {got}"
            fix = f"Pass {name} as {CHECKED_STORAGE}"
        else:
            what = (
                f"the argument {source} is stored as {got}, and the program "
                f"makes {name} with Arr.zeros_like from it, which natively is "
                f"an array of {got} too"
            )
            fix = (
                f"Give that Arr.zeros_like dtype={CHECKED_STORAGE}, or pass "
                f"{source} as {CHECKED_STORAGE}"
            )
        raise ValueError(
            f"{what}, and a checked point of the program reads {name} between "
            "two calls: the compiled program stores it in 64 bits, so that the "
            "check reads what the earlier call wrote, and the native run would "
            "narrow what is written into it, so the two runs would check two "
            f"values. {fix}"
        )


def native_storage(sort: Any) -> np.dtype | None:
    """The dtype a native array of ``sort`` holds values in as the compiled one does."""
    base = _base_sort(sort)
    if isinstance(base, np.dtype):
        return base
    if isinstance(base, type) and issubclass(base, np.generic):
        return np.dtype(base)
    if base is bool or getattr(base, "name", None) == "Bool":
        return np.dtype(np.bool_)
    if base is int or integral_sort(base):
        return np.dtype(np.int64)
    if base is float or getattr(base, "name", None) == "Real":
        return np.dtype(np.float64)
    if base is complex or getattr(base, "name", None) == "Complex":
        return np.dtype(np.complex128)
    return None


def holds_natively(sort: Any, dtype: Any) -> bool:
    """Whether a native array of ``dtype`` holds ``sort`` as the compiled one does."""
    want = native_storage(sort)
    if want is None:
        return True
    try:
        got = np.dtype(dtype)
    except TypeError:
        return False
    if _index_sort(sort):
        return got.kind == "i" and got.itemsize >= 4
    return got == want


def storage_wanted(sort: Any) -> str:
    """How :func:`holds_natively` says the native storage of ``sort``, in words."""
    if _index_sort(sort):
        return "a signed integer of 32 bits or more"
    return str(native_storage(sort))


def inherited_storage(
    types: Mapping[str, Any],
    like: Iterable[tuple[str, str]],
    supplied: Mapping[str, Any],
) -> None:
    """Refuse a parameter whose dtype a program's temporary inherits, if it is wrong."""
    for temporary, name in like:
        sort = getattr(types.get(temporary), "dtype", None)
        want = native_storage(sort)
        value = supplied.get(name)
        if want is None or value is None:
            continue
        got = np.asarray(value.numpy() if isinstance(value, Arr) else value).dtype
        if _holds_natively(sort, got):
            continue
        fix = f"Give that Arr.zeros_like dtype={want}"
        own = native_storage(getattr(types.get(name), "dtype", None))
        if own is not None and np.can_cast(own, want, casting="safe"):
            fix += f", or pass {name} as {want}"
        raise ValueError(
            f"the argument {name} is stored as {got}, and the program makes "
            f"{temporary} with Arr.zeros_like from it, which natively is an "
            f"array of {got} too; the kernels {temporary} is passed to declare "
            f"its elements {_shown_sort(sort)}, which the native run has to "
            f"store as {storage_wanted(sort)} to hold them as the compiled "
            f"program does, so the two runs would compute {temporary} "
            f"differently. {fix}"
        )


def writeable_outputs(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    written: Iterable[str],
) -> None:
    """Refuse a read-only array for a parameter the compiled run writes in place."""
    written = set(written)
    for name, typ in types.items():
        if name not in written or not isinstance(typ, ArrType):
            continue
        buffer = _buffer(supplied.get(name))
        if buffer is None or buffer.flags.writeable:
            continue
        raise ValueError(
            f"the argument {name} is read-only (its numpy array is not "
            f"writeable), and the kernel writes {name}: the native run is "
            "refused there, and the compiled run would write into it. Pass a "
            f"writeable array, such as a copy of it, {name}.copy()"
        )


def written_storage(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    written: Iterable[str],
) -> None:
    """Refuse an array argument that is written and not stored as its sort is."""
    written = set(written)
    for name, typ in types.items():
        if name not in written or not isinstance(typ, ArrType):
            continue
        buffer = _buffer(supplied.get(name))
        if buffer is None:
            continue
        sort = typ.dtype
        want = native_storage(sort)
        if want is None or _holds_natively(sort, buffer.dtype):
            continue
        raise ValueError(
            f"the argument {name} is stored as {buffer.dtype}, and {name} is "
            f"written: its elements are {_shown_sort(sort)}, which the native "
            f"run has to store as {storage_wanted(sort)} to hold what is written "
            "into them as the compiled run does, so the two runs would compute "
            f"{name} differently. Pass {name} as {want}"
        )


def read_storage(sort: Any, dtype: Any) -> np.dtype | None:
    """The dtype the native run reads an array of ``sort`` stored as ``dtype`` in."""
    want = native_storage(sort)
    if want is None:
        return None
    try:
        got = np.dtype(dtype)
    except TypeError:
        return None
    if got.kind not in "biufc" or got == want:
        return None
    return want


def native_copy(value: Any, dtype: np.dtype) -> Any:
    """A copy of an array argument in ``dtype``: what :func:`read_storage` asks for."""
    buffer = value.numpy() if isinstance(value, Arr) else np.asarray(value)
    if buffer.dtype.kind == "c" and dtype.kind != "c":
        buffer = buffer.real
    converted = buffer.astype(dtype)
    return value._replaced(converted) if isinstance(value, Arr) else converted


#: The conversions of a scalar into a numpy type, by the name a term's call
#: gives each, ``np.float32``: what a kernel called inside another kernel's
#: loop does to a scalar it is given, as :func:`native_scalar` does natively
#: (:meth:`loopty.ir.calls._Inlining.converted`). The interpreter computes each
#: with :func:`convert_scalar`, and the lowering writes it as a cast
#: (:meth:`loopty.backends.lower.ExpressionLowerer._conversion`). ``float16`` is not
#: here: the compiled kernel has no such type.
CONVERSIONS: dict[str, np.dtype] = {
    f"np.{np.dtype(kind).type.__name__}": np.dtype(kind)
    for kind in (
        np.bool_, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16,
        np.uint32, np.uint64, np.float32, np.float64, np.complex64, np.complex128,
    )
}


def conversion_name(dtype: np.dtype) -> str:
    """The name a term's call of the conversion into ``dtype`` has, ``np.float32``."""
    return f"np.{dtype.type.__name__}"


def convert_scalar(dtype: np.dtype, value: Any) -> Any:
    """``value`` as a numpy scalar of ``dtype``, as a kernel's contract converts it."""
    if isinstance(value, np.generic) and value.dtype == dtype:
        return value
    if dtype.kind == "b":
        return np.bool_(np.real(value))
    if np.iscomplexobj(value) and dtype.kind != "c":
        value = np.real(value)
    return dtype.type(value)


def native_scalar(sort: Any, value: Any) -> Any:
    """A scalar argument as the native run computes with it, for ``sort``."""
    want = native_storage(sort)
    if want is None:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        # A Python int past uint64 has no dtype of numpy's, which makes an
        # object array of it, and is a number of a real sort all the same.
        got = np.dtype(np.int64)
    else:
        try:
            got = np.asarray(value).dtype
        except (TypeError, ValueError, OverflowError):
            return value
    if np.ndim(value) or got.kind not in "biufc":
        return value
    return convert_scalar(want, value)


# }}}
