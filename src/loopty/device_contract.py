"""The argument contract of a compiled call, checked where its arrays are.

A compiled call (:mod:`loopty.compiled`) takes its arrays where they already
are: numpy arrays for a C schedule, device arrays for an OpenCL one. They owe
the term what every call's arguments owe it (:mod:`loopty.contract`), and they
are checked where they are, so that no device array is copied to the host to
be checked:

* an element of an index array, ``Fin[m]`` or ``Nat``, lies in its range: one
  reduction counts the elements outside bounds evaluated from the sizes on the
  host. An integral sort needs an integral dtype on the device, and a float
  array is refused by its dtype, where the host reads every value and accepts
  whole numbers;
* an element of ``Bool`` is 0 or 1: one reduction;
* ``Distinct[Fin[m]]``: each element adds one, atomically, to its cell of a
  zeroed buffer of ``m`` counts, and one reduction takes their maximum, so the
  check is linear on the device where the host sorts;
* the rows of a :class:`~loopty.compiled.Rows`: its offsets start at 0, never
  decrease, end at the number of values, and give each row the length the
  counts array of its type holds, all in one reduction; two ragged arguments of
  one family, and an offsets argument passed beside one, hold the same offsets,
  one reduction each where they are not one buffer;
* two arguments share no storage where the kernel writes either, read off the
  extents of their buffers on the host;
* scalars and sizes are checked on the host, as for every call. The checks
  that read shapes alone are the host's own function,
  :func:`loopty.contract.shape_checks`, which reads a device array's and a
  :class:`~loopty.compiled.Rows`' extents without their values, so a check
  added there reaches every compiled call too.

Only counts come back, one number per check, all read after a single wait.
The messages are the host checks' own (:func:`loopty.contract.outside_message`
and its neighbours, :mod:`loopty.arr`'s for offsets), and building one reads
back the few values it names, on a call that is refused and on no other.

A C call's arrays are numpy arrays, and the host checks run on them as they
are (:func:`loopty.contract.check_arguments`), a :class:`Rows` as the ragged
:class:`~loopty.arr.Arr` over the same buffers.

:meth:`loopty.compiled.Compiled.checking_once` names arguments to check on
the first call that passes a buffer, and to assume unchanged on the calls
after that pass the same one: a tree built once and applied many times is
checked once. What a check reads is remembered by identity, with the bounds
it was checked against; a new array, a new companion (the counts array, an
offsets array) or new bounds is checked again. The row
:meth:`~loopty.compiled.Compiled.facts` gives such an argument says that
it is assumed.

The checks on a device are plain pyopencl reductions and elementwise kernels,
not loopty kernels, so that what checks a kernel's arguments is not itself
something loopty compiled.
"""

from __future__ import annotations

import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

import loopty.contract
from loopty.arr import (
    DECREASING_OFFSETS,
    Arr,
    offsets_end_message,
    offsets_start_message,
)
from loopty.compiled import Rows, on_a_device
from loopty.contract import (
    INDEX_RANGE,
    _base_sort,
    _index_sort,
    _integral_range_message,
    axis_extents,
    counts_family,
    counts_message,
    disjoint_arguments,
    distinct_message,
    element_bound,
    element_types,
    explicit_offsets_message,
    family_message,
    integral_sort,
    no_tables,
    outside_message,
    ragged_arguments,
    resolve_sizes,
    scalar_parameters,
    shared_storage_message,
    truth_message,
    truth_sort,
    writeable_outputs,
)
from loopty.term import ArrType

__all__ = ["CallContract", "integral_dtype_message", "offsets_shared_message"]


def integral_dtype_message(name: str, dtype: Any, sort: Any) -> str:
    """The refusal of an array of an integral sort stored as floats on a device.

    The host reads such an array value by value and accepts whole numbers
    (:func:`loopty.contract._not_an_integer`); on the device the values stay
    where they are, and the dtype is what is asked.
    """
    return (
        f"the argument {name} holds {np.dtype(dtype)}, and its elements are "
        f"values of {sort}, which are whole numbers. A compiled call reads "
        f"{name} where it is and does not convert it, so an index array is "
        "passed as integers: an array of the dtype the kernel reads it as"
    )


def offsets_shared_message(name: str, owner: str) -> str:
    """The refusal of a written argument that shares storage with a row layout."""
    return (
        f"the argument {name} shares storage with the offsets of the ragged "
        f"argument {owner}, and the kernel writes {name}: a write would move "
        f"the rows of {owner} while they are read. Pass separate arrays"
    )


def _reference(value: Any) -> Callable[[], Any]:
    """A reference to ``value`` that does not keep it alive, where one can be made."""
    try:
        return weakref.ref(value)
    except TypeError:
        return lambda: value


def _properties(typ: Any, family_given: bool) -> list[str]:
    """What the contract checks of the values of an argument of type ``typ``."""
    if not isinstance(typ, ArrType):
        return []
    found: list[str] = []
    if any(typ.ragged):
        found.append("rows laid out by its offsets")
        family = counts_family(typ)
        if family is not None and family_given:
            found.append(f"rows as long as {family} says")
    sort = typ.dtype
    from loopty.idx import Distinct

    if isinstance(_base_sort(sort), Distinct):
        found.append("in bounds, distinct")
    elif _index_sort(sort):
        found.append("in bounds")
    elif getattr(_base_sort(sort), "name", None) == "Nat":
        found.append("non-negative")
    elif truth_sort(sort):
        found.append("truth values (0 or 1)")
    return found


class CallContract:
    """The argument contract of one compiled call, checked where the arrays are.

    Made by :class:`loopty.compiled.Compiled` and handed to
    :func:`loopty.contract.check_arguments` as ``checks``. ``queue`` is the
    call's (``None`` for a C call); ``once`` names the arguments
    :meth:`~loopty.compiled.Compiled.checking_once` checks on first use of a
    buffer. ``wait_for`` is set by the call for the length of one check, the
    events the device checks wait for. :attr:`runs` counts, by argument,
    the calls that checked its values.
    """

    def __init__(
        self,
        types: Mapping[str, Any],
        queue: Any = None,
        once: Iterable[str] = (),
    ) -> None:
        self.types = dict(types)
        self.queue = queue
        self.once = frozenset(once)
        self.wait_for: Any = None
        #: By argument, how many calls checked its values.
        self.runs: Counter[str] = Counter()
        self._seen: dict[str, tuple[tuple[Callable[[], Any], ...], tuple]] = {}

    def checking_once(self, names: Iterable[str]) -> CallContract:
        """A contract like this one that checks ``names`` once per buffer."""
        return CallContract(self.types, self.queue, self.once | frozenset(names))

    # {{{ what is checked, in words

    def properties(self, name: str) -> list[str]:
        """What is checked of ``name``'s values, in words; empty for none."""
        typ = self.types.get(name)
        family = counts_family(typ) if isinstance(typ, ArrType) else None
        return _properties(typ, family is not None and family in self.types)

    # }}}

    # {{{ once per buffer

    def _companions(
        self,
        name: str,
        supplied: Mapping[str, Any],
        offsets_args: Mapping[str, str],
        sizes: Mapping[str, int],
        extents: tuple[tuple[Any, int], ...],
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """The arrays a check of ``name`` reads, and the bounds it checks against."""
        value = supplied.get(name)
        typ = self.types[name]
        arrays: list[Any] = []
        if isinstance(value, Rows):
            arrays += [value.values, value.offsets]
        elif isinstance(value, Arr):
            arrays.append(value.numpy())
            if value.is_ragged:
                arrays.append(value.offsets)
        else:
            arrays.append(value)
        family = counts_family(typ)
        for other in (family, offsets_args.get(name)):
            if other is not None and other in supplied:
                arrays.append(supplied[other])
        if family is not None:
            for member, member_type in self.types.items():
                if member == name or not isinstance(member_type, ArrType):
                    continue
                if counts_family(member_type) == family:
                    sibling = supplied.get(member)
                    if isinstance(sibling, Rows):
                        arrays.append(sibling.offsets)
                    elif isinstance(sibling, Arr) and sibling.is_ragged:
                        arrays.append(sibling.offsets)
        bounds = element_bound(typ, sizes, extents)
        return tuple(arrays), (bounds,)

    def _assumed(
        self,
        supplied: Mapping[str, Any],
        offsets_args: Mapping[str, str],
        sizes: Mapping[str, int],
        extents: tuple[tuple[Any, int], ...],
    ) -> tuple[frozenset[str], dict[str, Any]]:
        """The ``once`` arguments checked before on these very arrays, and the keys.

        Returns the names whose checks are assumed on this call, and the key
        of every ``once`` argument passed, to remember once the call's checks
        have passed.
        """
        assumed: set[str] = set()
        keys: dict[str, Any] = {}
        for name in self.once:
            if not isinstance(self.types.get(name), ArrType) or name not in supplied:
                continue
            arrays, bounds = self._companions(
                name, supplied, offsets_args, sizes, extents
            )
            keys[name] = (arrays, bounds)
            seen = self._seen.get(name)
            if (
                seen is not None
                and seen[1] == bounds
                and len(seen[0]) == len(arrays)
                and all(
                    ref() is array
                    for ref, array in zip(seen[0], arrays, strict=True)
                )
            ):
                assumed.add(name)
        return frozenset(assumed), keys

    def _remember(self, keys: Mapping[str, Any]) -> None:
        for name, (arrays, bounds) in keys.items():
            self._seen[name] = (tuple(_reference(array) for array in arrays), bounds)

    # }}}

    def check(
        self,
        types: Mapping[str, Any],
        supplied: Mapping[str, Any],
        offsets_args: Mapping[str, str] | None,
        written: Iterable[str] | None,
        deferred_counts: Iterable[str] = (),
    ) -> None:
        """Check ``supplied`` against ``types`` where the arrays are; raise if not."""
        offsets_args = dict(offsets_args or {})
        written = None if written is None else tuple(written)
        no_tables(supplied)
        sizes = resolve_sizes(types, supplied)
        extents = axis_extents(types, supplied)
        assumed, keys = self._assumed(supplied, offsets_args, sizes, extents)
        device = any(
            on_a_device(value.values if isinstance(value, Rows) else value)
            for value in supplied.values()
        )
        checked = [
            name
            for name, typ in types.items()
            if isinstance(typ, ArrType) and name in supplied and name not in assumed
        ]
        if device:
            _on_the_device(
                self, types, supplied, offsets_args, written, deferred_counts,
                assumed, sizes, extents,
            )
        else:
            _on_the_host(
                types, supplied, offsets_args, written, deferred_counts,
                assumed, sizes, extents,
            )
        for name in checked:
            if self.properties(name):
                self.runs[name] += 1
        self._remember(keys)


# {{{ the host, for a C call


def _host_view(value: Any) -> Any:
    """A :class:`Rows` of numpy arrays as the ragged :class:`Arr` over them."""
    if isinstance(value, Rows):
        return Arr(value.values, value.offsets)
    return value


def _on_the_host(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    offsets_args: Mapping[str, str],
    written: tuple[str, ...] | None,
    deferred_counts: Iterable[str],
    assumed: frozenset[str],
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...],
) -> None:
    """:func:`loopty.contract.check_arguments`' checks of a C call's numpy arrays.

    An argument ``assumed`` is left out of the checks of values; one of its
    family stays in the comparison of offsets wherever another member is
    checked.
    """
    buffers = {
        name: value.values if isinstance(value, Rows) else value
        for name, value in supplied.items()
    }
    disjoint_arguments(buffers, written)
    _offsets_unshared(supplied, written, np.shares_memory)
    families: dict[str, set[str]] = {}
    for name, typ in types.items():
        if isinstance(typ, ArrType) and (family := counts_family(typ)) is not None:
            families.setdefault(family, set()).add(name)
    ragged = {
        name: typ
        for name, typ in types.items()
        if name not in assumed
        or any(name in members and members - assumed for members in families.values())
    }
    view = {
        name: _host_view(value) if name in ragged else value
        for name, value in supplied.items()
    }
    ragged_arguments(ragged, view, offsets_args, deferred_counts)
    # the host's own shape checks, so that a compiled call makes every one
    loopty.contract.shape_checks(types, supplied, sizes)
    element_types(
        {name: typ for name, typ in types.items() if name not in assumed},
        view, sizes, extents,
    )
    scalar_parameters(types, supplied, sizes, extents)
    if written is not None:
        writeable_outputs(types, buffers, written)


def _offsets_unshared(
    supplied: Mapping[str, Any],
    written: tuple[str, ...] | None,
    overlap: Callable[[Any, Any], bool],
) -> None:
    """Refuse a written argument whose storage is some ragged argument's offsets."""
    offsets = [
        (owner, value.offsets)
        for owner, value in supplied.items()
        if isinstance(value, Rows)
    ]
    if not offsets:
        return
    for name, value in supplied.items():
        if written is not None and name not in written:
            continue
        buffer = value.values if isinstance(value, Rows) else value
        if not (isinstance(buffer, np.ndarray) or on_a_device(buffer)):
            continue
        if not getattr(buffer, "size", 0):
            continue
        for owner, rows in offsets:
            if rows is buffer or not getattr(rows, "size", 0):
                continue
            if overlap(buffer, rows):
                raise ValueError(offsets_shared_message(name, owner))


# }}}


# {{{ the device, for an OpenCL call


def _extent(array: Any) -> tuple[Any, int, int] | None:
    """``(buffer, start, stop)`` in bytes of a device array; ``None`` if empty."""
    base = getattr(array, "base_data", None)
    if base is None or not array.nbytes:
        return None
    start = int(getattr(array, "offset", 0))
    parent = getattr(base, "associated_memobject", None)
    if parent is not None:
        start += int(getattr(base, "offset", 0))
        base = parent
    return getattr(base, "int_ptr", id(base)), start, start + int(array.nbytes)


def _device_overlap(left: Any, right: Any) -> bool:
    """Whether two device arrays share any byte of storage."""
    a, b = _extent(left), _extent(right)
    if a is None or b is None or a[0] != b[0]:
        return False
    return a[1] < b[2] and b[1] < a[2]


def _disjoint_on_device(
    supplied: Mapping[str, Any], written: tuple[str, ...] | None
) -> None:
    """:func:`loopty.contract.disjoint_arguments` of device arrays, in its words.

    Two parameters' buffers overlap when they are one OpenCL buffer and their
    byte ranges meet, which is read off each array's ``base_data``,
    ``offset`` and ``nbytes``; nothing is read from the device.
    """
    buffers = [
        (name, value.values if isinstance(value, Rows) else value)
        for name, value in supplied.items()
        if on_a_device(value.values if isinstance(value, Rows) else value)
    ]
    known = None if written is None else set(written)
    for position, (first, left) in enumerate(buffers):
        for second, right in buffers[position + 1 :]:
            if not _device_overlap(left, right):
                continue
            if known is not None and first not in known and second not in known:
                continue
            raise ValueError(shared_storage_message(first, second))
    _offsets_unshared(supplied, written, _device_overlap)


class _Kernels:
    """The check kernels of one context, built on first use and kept."""

    _made: dict[tuple[Any, ...], Any] = {}

    def __init__(self, context: Any) -> None:
        self.context = context

    def _get(self, key: tuple[Any, ...], make: Callable[[], Any]) -> Any:
        full = (self.context, *key)
        kernel = self._made.get(full)
        if kernel is None:
            kernel = make()
            self._made[full] = kernel
        return kernel

    def outside(self, dtype: np.dtype) -> Any:
        """Count the elements of ``x`` outside ``[lo, hi)`` (``hi`` when ``has_hi``)."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b",
                map_expr="((x[i] < lo) || (has_hi && x[i] >= hi)) ? 1 : 0",
                arguments=(
                    f"__global const {dtype_to_ctype(dtype)} *x, long lo, long hi, "
                    "int has_hi"
                ),
            )

        return self._get(("outside", dtype), make)

    def first_outside(self, dtype: np.dtype) -> Any:
        """The least position of an element of ``x`` outside ``[lo, hi)``."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="LONG_MAX", reduce_expr="min(a, b)",
                map_expr=(
                    "((x[i] < lo) || (has_hi && x[i] >= hi)) ? (long) i : LONG_MAX"
                ),
                arguments=(
                    f"__global const {dtype_to_ctype(dtype)} *x, long lo, long hi, "
                    "int has_hi"
                ),
            )

        return self._get(("first_outside", dtype), make)

    def untruthful(self, dtype: np.dtype) -> Any:
        """Count the elements of ``x`` that are neither 0 nor 1."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b",
                map_expr="(x[i] != 0 && x[i] != 1) ? 1 : 0",
                arguments=f"__global const {dtype_to_ctype(dtype)} *x",
            )

        return self._get(("untruthful", dtype), make)

    def first_untruthful(self, dtype: np.dtype) -> Any:
        """The least position of an element of ``x`` neither 0 nor 1."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="LONG_MAX", reduce_expr="min(a, b)",
                map_expr="(x[i] != 0 && x[i] != 1) ? (long) i : LONG_MAX",
                arguments=f"__global const {dtype_to_ctype(dtype)} *x",
            )

        return self._get(("first_untruthful", dtype), make)

    def hits(self, dtype: np.dtype) -> Any:
        """Add one to ``hits[x[i]]`` for each element in ``[0, m)``, atomically."""
        from pyopencl.elementwise import ElementwiseKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ElementwiseKernel(
                self.context,
                f"__global const {dtype_to_ctype(dtype)} *x, "
                "__global int *hits, long m",
                "if (x[i] >= 0 && x[i] < m) atomic_inc(&hits[x[i]])",
                name="loopty_distinct_hits",
            )

        return self._get(("hits", dtype), make)

    def most_hits(self) -> Any:
        """The largest count in ``hits``."""
        from pyopencl.reduction import ReductionKernel

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int32, neutral="0", reduce_expr="max(a, b)",
                map_expr="hits[i]", arguments="__global const int *hits",
            )

        return self._get(("most_hits",), make)

    def first_repeated(self) -> Any:
        """The least index hit more than once."""
        from pyopencl.reduction import ReductionKernel

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="LONG_MAX", reduce_expr="min(a, b)",
                map_expr="hits[i] > 1 ? (long) i : LONG_MAX",
                arguments="__global const int *hits",
            )

        return self._get(("first_repeated",), make)

    def rows(self, offsets: np.dtype, counts: np.dtype) -> Any:
        """The ways the offsets ``off`` fail to lay out rows, as bits.

        1: ``off[0]`` is not 0; 2: an offset is less than the one before it;
        4: the last offset is not ``nvalues``; 8 (with ``with_counts``): a
        row's length is not its entry of ``cnt``.
        """
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int32, neutral="0", reduce_expr="a|b",
                map_expr=(
                    "((i == 0 && off[0] != 0) ? 1 : 0)"
                    " | ((i > 0 && off[i] < off[i - 1]) ? 2 : 0)"
                    " | ((i == nrows && off[i] != nvalues) ? 4 : 0)"
                    " | ((with_counts && i < nrows"
                    " && (long) (off[i + 1] - off[i]) != (long) cnt[i]) ? 8 : 0)"
                ),
                arguments=(
                    f"__global const {dtype_to_ctype(offsets)} *off, "
                    f"__global const {dtype_to_ctype(counts)} *cnt, "
                    "long nrows, long nvalues, int with_counts"
                ),
            )

        return self._get(("rows", offsets, counts), make)

    def differing(self, left: np.dtype, right: np.dtype) -> Any:
        """Count the positions at which ``a`` and ``b`` hold different numbers."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b",
                map_expr="((long) a[i] != (long) b[i]) ? 1 : 0",
                arguments=(
                    f"__global const {dtype_to_ctype(left)} *a, "
                    f"__global const {dtype_to_ctype(right)} *b"
                ),
            )

        return self._get(("differing", left, right), make)

    def starts_at_most(self, dtype: np.dtype) -> Any:
        """Count the offsets at most ``position``: one more than its row."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b",
                map_expr="(off[i] <= position) ? 1 : 0",
                arguments=f"__global const {dtype_to_ctype(dtype)} *off, long position",
            )

        return self._get(("starts_at_most", dtype), make)

    def row_lengths(self, offsets: np.dtype, out: np.dtype) -> Any:
        """``lengths[i] = off[i + 1] - off[i]``."""
        from pyopencl.elementwise import ElementwiseKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ElementwiseKernel(
                self.context,
                f"__global {dtype_to_ctype(out)} *lengths, "
                f"__global const {dtype_to_ctype(offsets)} *off",
                "lengths[i] = off[i + 1] - off[i]",
                name="loopty_row_lengths",
            )

        return self._get(("row_lengths", offsets, out), make)


def _element(array: Any, position: int) -> Any:
    """One element of a device array, read back: what a message names."""
    return array[position : position + 1].get()[0]


def _host_copy(array: Any) -> np.ndarray:
    """A device array on the host, for a refusal that prints it whole."""
    return array.get() if on_a_device(array) else np.asarray(array)


def row_lengths(queue: Any, rows: Rows, dtype: np.dtype) -> Any:
    """The length of each row of ``rows``, computed on its device, in ``dtype``."""
    import pyopencl.array as cla

    lengths = cla.empty(queue, rows.nrows, dtype)
    if rows.nrows:
        _Kernels(queue.context).row_lengths(rows.offsets.dtype, np.dtype(dtype))(
            lengths, rows.offsets, queue=queue
        )
    return lengths


class _Pending:
    """Checks enqueued on a device, read back together and judged in order."""

    def __init__(self, queue: Any, wait_for: Any) -> None:
        self.queue = queue
        self.wait_for = list(wait_for) if wait_for else None
        self.kernels = _Kernels(queue.context)
        self.stages: dict[str, list[tuple[Any, Callable[[Any], None]]]] = {
            "rows": [],
            "elements": [],
        }

    def add(self, stage: str, result: Any, judge: Callable[[Any], None]) -> None:
        self.stages[stage].append((result, judge))

    def judge(self, stage: str) -> None:
        for result, judge in self.stages[stage]:
            judge(result.get()[()] if hasattr(result, "get") else result)

    def reduce(self, kernel: Any, *args: Any) -> Any:
        return kernel(*args, queue=self.queue, wait_for=self.wait_for)


def _cell(
    pending: _Pending, name: str, value: Any, position: int
) -> str:
    """``lst[3, 1]``: where in a device argument the flat ``position`` is.

    :func:`loopty.contract._cell_label` of a device array or a :class:`Rows`:
    the row of a ragged argument is counted on the device.
    """
    if isinstance(value, Rows):
        offsets = value.offsets
        count = pending.reduce(
            pending.kernels.starts_at_most(offsets.dtype), offsets, position
        )
        row = int(count.get()[()]) - 1
        return f"{name}[{row}, {position - int(_element(offsets, row))}]"
    shape = tuple(value.shape)
    if len(shape) > 1:
        index = ", ".join(str(int(k)) for k in np.unravel_index(position, shape))
        return f"{name}[{index}]"
    return f"{name}[{position}]"


def _flat(value: Any) -> Any:
    """The flat device array of an argument's elements."""
    array = value.values if isinstance(value, Rows) else value
    return array.reshape(-1) if len(array.shape) > 1 else array


def _check_rows(
    pending: _Pending,
    name: str,
    rows: Rows,
    family: str | None,
    counts: Any,
) -> None:
    """Enqueue the layout of ``rows``, and its agreement with ``counts`` if given."""
    nrows = rows.nrows
    nvalues = int(rows.values.shape[0])
    offsets = rows.offsets

    def counts_refusal() -> None:
        host = _host_copy(offsets)
        raise ValueError(
            counts_message(name, np.diff(host), family, _host_copy(counts).reshape(-1))
        )

    if counts is not None and tuple(counts.shape) != (nrows,):
        counts_refusal()
    with_counts = counts is not None
    result = pending.reduce(
        pending.kernels.rows(offsets.dtype, (counts if with_counts else offsets).dtype),
        offsets, counts if with_counts else offsets, nrows, nvalues, int(with_counts),
    )

    def judge(bits: Any) -> None:
        bits = int(bits)
        if bits & 2:
            raise ValueError(DECREASING_OFFSETS)
        if bits & 1:
            raise ValueError(offsets_start_message(int(_element(offsets, 0))))
        if bits & 4:
            last = int(_element(offsets, nrows))
            raise ValueError(offsets_end_message(last, nvalues))
        if bits & 8:
            counts_refusal()

    pending.add("rows", result, judge)


def _check_same(
    pending: _Pending,
    left: Any,
    right: Any,
    refusal: Callable[[], str],
) -> None:
    """Enqueue the comparison of two offsets arrays, unless they are one array."""
    if left is right or (
        _extent(left) is not None
        and _extent(left) == _extent(right)
        and left.dtype == right.dtype
    ):
        return
    if tuple(left.shape) != tuple(right.shape):
        raise ValueError(refusal())
    if not left.size:
        return
    differing = pending.kernels.differing(left.dtype, right.dtype)
    result = pending.reduce(differing, left, right)

    def judge(count: Any) -> None:
        if int(count):
            raise ValueError(refusal())

    pending.add("rows", result, judge)


def _check_elements(
    pending: _Pending,
    name: str,
    typ: ArrType,
    value: Any,
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...],
) -> None:
    """Enqueue the checks of ``name``'s elements against its sort."""
    from loopty.idx import Distinct

    sort = typ.dtype
    flat = _flat(value)
    n = int(flat.size)
    if not n:
        return
    dtype = np.dtype(flat.dtype)
    if integral_sort(sort) and dtype.kind not in "iu":
        raise ValueError(integral_dtype_message(name, dtype, sort))
    kernels = pending.kernels
    if truth_sort(sort) and dtype.kind != "b":
        result = pending.reduce(kernels.untruthful(dtype), flat)

        def judge_truth(count: Any) -> None:
            if not int(count):
                return
            first = pending.reduce(kernels.first_untruthful(dtype), flat)
            position = int(first.get()[()])
            raise ValueError(
                truth_message(
                    _cell(pending, name, value, position),
                    _element(flat, position), sort, name,
                )
            )

        pending.add("elements", result, judge_truth)
    if not integral_sort(sort):
        return
    limits = element_bound(typ, sizes, extents)
    if limits is not None:
        low, high = limits
        bounds = (low, 0 if high is None else high, int(high is not None))
        result = pending.reduce(kernels.outside(dtype), flat, *bounds)

        def judge_range(count: Any) -> None:
            if not int(count):
                return
            first = pending.reduce(kernels.first_outside(dtype), flat, *bounds)
            position = int(first.get()[()])
            raise ValueError(
                outside_message(
                    _cell(pending, name, value, position),
                    _element(flat, position), sort, name, low, high,
                )
            )

        pending.add("elements", result, judge_range)
    if isinstance(_base_sort(sort), Distinct):
        _check_distinct(pending, name, sort, flat, limits)
    if _index_sort(sort) and dtype.itemsize * 8 > 32:
        low, high = INDEX_RANGE
        bounds = (low, high, 1)
        result = pending.reduce(kernels.outside(dtype), flat, *bounds)

        def judge_width(count: Any) -> None:
            if not int(count):
                return
            first = pending.reduce(kernels.first_outside(dtype), flat, *bounds)
            position = int(first.get()[()])
            raise ValueError(
                _integral_range_message(
                    _cell(pending, name, value, position),
                    _element(flat, position), sort, f"the elements of {name}",
                )
            )

        pending.add("elements", result, judge_width)


def _check_distinct(
    pending: _Pending,
    name: str,
    sort: Any,
    flat: Any,
    limits: tuple[int, int | None] | None,
) -> None:
    """Enqueue the count of hits per index, and its maximum."""
    import pyopencl.array as cla

    kernels = pending.kernels
    high = None if limits is None else limits[1]
    if high is None:
        # No size gives the extent of the indices: their largest one does.
        high = int(cla.max(flat, queue=pending.queue).get()[()]) + 1
    if high <= 0:
        return
    hits = cla.zeros(pending.queue, high, np.int32)
    kernels.hits(np.dtype(flat.dtype))(
        flat, hits, high, queue=pending.queue, wait_for=pending.wait_for
    )
    result = pending.reduce(kernels.most_hits(), hits)

    def judge(most: Any) -> None:
        if int(most) <= 1:
            return
        first = pending.reduce(kernels.first_repeated(), hits)
        raise ValueError(distinct_message(name, sort, int(first.get()[()])))

    pending.add("elements", result, judge)


def _on_the_device(
    contract: CallContract,
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    offsets_args: Mapping[str, str],
    written: tuple[str, ...] | None,
    deferred_counts: Iterable[str],
    assumed: frozenset[str],
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...],
) -> None:
    """:func:`loopty.contract.check_arguments`' checks, on the device, in its order.

    Every check that reads values is enqueued first, and their counts are read
    after one wait; they are then judged in the host's order: the rows, the
    sizes (on the host), the elements, and the scalars (on the host).
    """
    queue = contract.queue
    if queue is None:
        queue = next(
            value.queue
            for value in (
                v.values if isinstance(v, Rows) else v for v in supplied.values()
            )
            if on_a_device(value) and value.queue is not None
        )
    _disjoint_on_device(supplied, written)
    pending = _Pending(queue, contract.wait_for)
    deferred = set(deferred_counts)
    families: dict[str, list[tuple[str, Rows]]] = {}
    for name, typ in types.items():
        value = supplied.get(name)
        if not isinstance(typ, ArrType) or not isinstance(value, Rows):
            continue
        family = counts_family(typ)
        if family is not None:
            families.setdefault(family, []).append((name, value))
        if name in assumed:
            continue
        counts = supplied.get(family) if family is not None else None
        if family in deferred or not on_a_device(counts):
            counts = None
        _check_rows(pending, name, value, family, counts)
    for family, members in families.items():
        first_name, first = members[0]
        for name, rows in members[1:]:
            if first_name in assumed and name in assumed:
                continue
            _check_same(
                pending, first.offsets, rows.offsets,
                lambda f=first, r=rows, n=name, fn=first_name, fam=family: (
                    family_message(
                        fn, n, fam, _host_copy(f.offsets), _host_copy(r.offsets)
                    )
                ),
            )
        for name, rows in members:
            explicit = offsets_args.get(name)
            if explicit is None or explicit not in supplied or name in assumed:
                continue
            given = supplied[explicit]
            if not on_a_device(given):
                continue
            _check_same(
                pending, given, rows.offsets,
                lambda g=given, r=rows, n=name, e=explicit: explicit_offsets_message(
                    e, _host_copy(g), n, _host_copy(r.offsets)
                ),
            )
    for name, typ in types.items():
        if not isinstance(typ, ArrType) or name in assumed or name not in supplied:
            continue
        value = supplied[name]
        if isinstance(value, Rows) or on_a_device(value):
            _check_elements(pending, name, typ, value, sizes, extents)
    pending.judge("rows")
    # the host's own shape checks, so that a compiled call makes every one
    loopty.contract.shape_checks(types, supplied, sizes)
    pending.judge("elements")
    scalar_parameters(types, supplied, sizes, extents)


# }}}
