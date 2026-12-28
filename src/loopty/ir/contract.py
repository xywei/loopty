"""What an argument list owes a term, checked before anything runs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from loopty.ir.arr import Arr
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)
from loopty.ir.idx import is_affine
from loopty.ir.term import ArrType

__all__ = [
    "CHECKED_STORAGE",
    "CONVERSIONS",
    "INDEX_RANGE",
    "INDEX_STORAGE",
    "INT64_RANGE",
    "INTEGRAL_RANGE",
    "INTEGRAL_STORAGE",
    "agreed_sizes",
    "argument_array",
    "array_storage",
    "axis_extents",
    "check_arguments",
    "checked_storage",
    "counts_message",
    "compiled_storage",
    "conversion_name",
    "convert_scalar",
    "counts_family",
    "disjoint_arguments",
    "distinct_message",
    "domain_arguments",
    "element_bound",
    "element_types",
    "explicit_offsets_message",
    "family_message",
    "given_sizes",
    "holds_natively",
    "inherited_storage",
    "integral_range",
    "integral_sort",
    "made_extents",
    "made_fibers",
    "native_copy",
    "native_scalar",
    "native_storage",
    "outside_message",
    "product_extents",
    "ragged_arguments",
    "read_storage",
    "resolve_sizes",
    "scalar_parameters",
    "shape_checks",
    "stated_shapes",
    "shared_sizes",
    "shared_storage_message",
    "sizes_not_negative",
    "sort_bound",
    "storage_wanted",
    "stored_array",
    "stored_number",
    "truth_message",
    "truth_sort",
    "written_storage",
]


def _buffer(value: Any) -> np.ndarray | None:
    """The numpy storage an argument owns, or ``None`` if it owns none."""
    if isinstance(value, Arr):
        return value.numpy()
    if isinstance(value, np.ndarray):
        return value
    return None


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


# {{{ refined element types


def resolve_sizes(
    types: Mapping[str, Any], supplied: Mapping[str, Any]
) -> dict[str, int]:
    """The concrete value of every size name the arguments determine."""
    from lanky.terms import evaluate, free_variables

    sizes: dict[str, int] = {}
    for name, typ in types.items():
        value = supplied.get(name)
        if value is None:
            continue
        if not isinstance(typ, ArrType):
            if isinstance(value, int | np.integer) and not isinstance(value, bool):
                sizes.setdefault(name, int(value))
            continue
        if typ.domain is not None:
            # An array over a domain was built at sizes of its own, by name; a
            # name the declared domain shares is that size of the call.
            if isinstance(value, Arr) and value.domain is not None:
                declared = typ.domain.size_names()
                for size_name, extent in value.sizes.items():
                    if size_name in declared:
                        sizes.setdefault(size_name, extent)
                _sizes_from_binders(typ.domain, value, sizes)
            continue
        for size, extent in _axis_extents_of(value, typ):
            if isinstance(size, VAR_TYPES):
                sizes.setdefault(size.name, extent)
    # Second pass, so that a bare axis always wins over a solved one.
    for size, extent in axis_extents(types, supplied):
        try:
            free = free_variables(size)
        except Exception:
            continue
        if len(free) != 1:
            continue
        (name,) = free
        if name in sizes or not _linear(size):
            continue
        try:
            offset = evaluate(size, {name: 0})
            slope = evaluate(size, {name: 1}) - offset
        except Exception:
            continue
        if not isinstance(slope, int | np.integer) or slope == 0:
            continue
        if (extent - offset) % slope:
            continue
        solved = (extent - offset) // slope
        if solved >= 0:
            sizes[name] = int(solved)
    return sizes


def agreed_sizes(
    owner: str,
    lengths: Iterable[tuple[str, int, Any, int]],
    given: Mapping[str, int] | None = None,
    hints: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """The sizes of a call, where the arrays and the caller agree on every one.

    ``lengths`` lists ``(array, axis, declared length, length)``. ``given`` are sizes
    that the caller passes by name. ``hints`` fill in what neither determines, and
    never replace a length. A length that differs from the declared one is refused.
    """
    named = [
        (array, axis, _parsed_length(declared), int(length))
        for array, axis, declared, length in lengths
    ]
    sizes = {name: int(value) for name, value in (given or {}).items()}
    source = {name: f"the call says {name} = {value}" for name, value in sizes.items()}
    _solve_lengths(named, sizes, source)
    open_hints = {k: int(v) for k, v in (hints or {}).items() if k not in sizes}
    if open_hints:
        sizes.update(open_hints)
        source.update(
            {name: f"size_hints says {name} = {v}" for name, v in open_hints.items()}
        )
        _solve_lengths(named, sizes, source)
    for array, axis, declared, length in named:
        expected = _length_at(declared, sizes)
        if expected is not None and expected != length:
            raise ValueError(_length_message(
                owner, array, axis, declared, length, expected, source
            ))
    return sizes


def given_sizes(supplied: Mapping[str, Any]) -> dict[str, int]:
    """The integers a call passes by name."""
    return {
        name: int(value)
        for name, value in supplied.items()
        if isinstance(value, int | np.integer) and not isinstance(value, bool)
    }


def _parsed_length(declared: Any) -> Any:
    """A declared length over lanky's names."""
    from lanky.terms import Var

    from loopty.ir.compose import rename_expr
    from loopty.ir.flow import variables_in

    if not isinstance(declared, EXPR_NODE_TYPES):
        return declared
    return rename_expr(declared, {}, {n: Var(n) for n in variables_in(declared)})


def _length_at(declared: Any, sizes: Mapping[str, int]) -> int | None:
    """A declared length at ``sizes``, or ``None`` where a size is missing."""
    from lanky.terms import evaluate

    from loopty.ir.flow import variables_in

    if isinstance(declared, int | np.integer):
        return int(declared)
    names = set(variables_in(declared))
    if not names <= set(sizes):
        return None  # or a row of an array: its counts have a check of their own
    return _evaluate_bound(declared, sizes) if names else int(evaluate(declared, {}))


def _rounds(expr: Any) -> bool:
    """Whether ``expr`` divides, takes a maximum or chooses between two values."""
    from lanky.terms import init_args

    if isinstance(expr, ADD_TYPES | PRODUCT_TYPES):
        return any(_rounds(child) for child in expr.children)
    if isinstance(expr, EXPR_NODE_TYPES) and not isinstance(expr, VAR_TYPES):
        return bool(init_args(expr))
    return False


def _solve_lengths(
    lengths: Iterable[tuple[str, int, Any, int]],
    sizes: dict[str, int],
    source: dict[str, str],
) -> None:
    """Add the sizes to ``sizes`` that a declared length determines by itself."""
    from lanky.terms import free_variables

    for array, _axis, declared, length in lengths:
        if isinstance(declared, VAR_TYPES) and declared.name not in sizes:
            sizes[declared.name] = length
            source[declared.name] = f"{array} gives {declared.name} = {length}"
    found = True
    while found:
        found = False
        for array, _axis, declared, length in lengths:
            if isinstance(declared, int | np.integer) or _rounds(declared):
                continue
            unknown = free_variables(declared) - set(sizes)
            if len(unknown) != 1:
                continue
            (name,) = unknown
            values = [_length_at(declared, {**sizes, name: at}) for at in range(4)]
            if any(value is None for value in values):
                continue
            slope = values[1] - values[0]
            if not slope or any(
                value != values[0] + at * slope for at, value in enumerate(values)
            ):
                continue
            # A remainder is reported by the comparison of all lengths.
            sizes[name] = max((length - values[0]) // slope, 0)
            source[name] = f"{array} gives {name} = {sizes[name]}"
            found = True


def _length_message(
    owner: str, array: str, axis: int, declared: Any, length: int, expected: int,
    source: Mapping[str, str],
) -> str:
    from lanky.terms import free_variables, render

    text = f"{owner}: {array} has length {length} along axis {axis}"
    if isinstance(declared, int | np.integer):
        return f"{text}, and length {expected} is declared"
    why = ", ".join(
        source[name] for name in sorted(free_variables(declared)) if name in source
    )
    is_name = isinstance(declared, VAR_TYPES)
    declared = render(declared)
    return (
        f"{text}, declared as {declared}, but {why}"
        + ("" if is_name else f", so {declared} = {expected}")
        + ". Arrays that share a size have to agree on it"
    )


def _sizes_from_binders(declared: Any, value: Any, sizes: dict[str, int]) -> None:
    """Solve a declared domain's sizes from the bounds of an argument's binders."""
    from loopty.ir.domain import Polyhedron, Union

    given = value.domain.domain
    if isinstance(declared, Union) and isinstance(given, Union):
        if len(declared.pieces) != len(given.pieces):
            return
        for mine, theirs in zip(declared.pieces, given.pieces, strict=True):
            _sizes_from_piece(mine, theirs, value.sizes, sizes)
    elif isinstance(declared, Polyhedron) and isinstance(given, Polyhedron):
        _sizes_from_piece(declared, given, value.sizes, sizes)


def _sizes_from_piece(
    declared: Any, given: Any, at: Mapping[str, int], sizes: dict[str, int]
) -> None:
    """:func:`_sizes_from_binders` of one polyhedron, the argument's at ``at``."""
    from lanky.terms import evaluate

    if declared.ndim != given.ndim:
        return
    for (_name, mine), (_other, theirs) in zip(
        declared.binders, given.binders, strict=True
    ):
        try:
            mentioned = {
                getattr(node, "name", None) for node in _variables_of(theirs)
            }
            if mentioned & set(given.names):
                continue
            extent = int(evaluate(theirs, dict(at)))
        except Exception:  # noqa: BLE001 - a bound that cannot be read fixes nothing
            continue
        if isinstance(mine, VAR_TYPES):
            sizes.setdefault(mine.name, extent)
        elif isinstance(mine, ADD_TYPES) and len(mine.children) == 2:
            name, constant = mine.children
            if isinstance(constant, VAR_TYPES):
                name, constant = constant, name
            if isinstance(name, VAR_TYPES) and isinstance(constant, int):
                sizes.setdefault(name.name, extent - constant)


def _variables_of(expr: Any) -> list[Any]:
    """The variable nodes of an expression."""
    from lanky.terms import init_args

    if isinstance(expr, VAR_TYPES):
        return [expr]
    if isinstance(expr, EXPR_NODE_TYPES):
        return [found for arg in init_args(expr) for found in _variables_of(arg)]
    return []


def _axis_extents_of(value: Any, typ: ArrType) -> list[tuple[Any, int]]:
    """Every dense axis of one array argument, with the extent it has."""
    shape = _index_shape(value, typ)
    if shape is None:
        return []
    return [
        (size, int(shape[axis]))
        for axis, (size, ragged) in enumerate(zip(typ.axes, typ.ragged, strict=True))
        if not ragged and axis < len(shape)
    ]


def axis_extents(
    types: Mapping[str, Any], supplied: Mapping[str, Any]
) -> tuple[tuple[Any, int], ...]:
    """Every axis written as an expression, with the extent the call gives it."""
    return tuple(
        (size, extent)
        for name, typ in types.items()
        if isinstance(typ, ArrType) and supplied.get(name) is not None
        for size, extent in _axis_extents_of(supplied[name], typ)
        if not isinstance(size, VAR_TYPES | int | np.integer)
    )


def sizes_not_negative(
    types: Mapping[str, Any], supplied: Mapping[str, Any]
) -> None:
    """Refuse an array shorter than its type allows for any value of its sizes."""
    from lanky.terms import evaluate, free_variables, render

    for name, typ in types.items():
        value = supplied.get(name)
        if not isinstance(typ, ArrType) or value is None:
            continue
        for size, extent in _axis_extents_of(value, typ):
            if isinstance(size, VAR_TYPES | int | np.integer):
                continue
            try:
                free = free_variables(size)
            except Exception:
                continue
            if len(free) != 1 or not _linear(size):
                continue
            (size_name,) = free
            try:
                offset = evaluate(size, {size_name: 0})
                slope = evaluate(size, {size_name: 1}) - offset
            except Exception:
                continue
            if not isinstance(slope, int | np.integer) or slope == 0:
                continue
            if (extent - offset) % slope or (extent - offset) // slope >= 0:
                continue
            raise ValueError(
                f"{name} has {extent} cells along an axis its type says is "
                f"{render(size)} long, which would make the size {size_name} "
                f"{(extent - offset) // slope}. A size counts cells and is never "
                "negative, and every fact about the kernel is decided with its "
                "sizes non-negative, so the argument is too short for its type"
            )


def product_extents(
    types: Mapping[str, Any], supplied: Mapping[str, Any], sizes: Mapping[str, int]
) -> None:
    """Refuse an axis written as a product whose extent the other axes contradict."""
    for name, typ in types.items():
        if isinstance(typ, ArrType) and typ.domain is None and name in supplied:
            for expr, extent in _axis_extents_of(supplied[name], typ):
                if not is_affine(expr):
                    expected = _evaluate_bound(expr, sizes)
                    if expected is not None and extent != expected:
                        raise ValueError(
                            f"{name} has extent {extent} on its axis {expr}, "
                            f"which the other arguments give extent {expected}"
                        )


def made_extents(
    temporaries: Iterable[tuple[str, Any]], sizes: Mapping[str, int]
) -> None:
    """Refuse sizes that give an array a program makes a negative length."""
    from lanky.terms import evaluate, free_variables, render

    from loopty.ir.domain import Union

    for name, typ in temporaries:
        if not isinstance(typ, ArrType):
            continue
        if typ.domain is None:
            extents = [(f"axis {k}", axis) for k, axis in enumerate(typ.axes)]
        else:
            domain = typ.domain
            pieces = domain.pieces if isinstance(domain, Union) else (domain,)
            extents = [
                (f"the bound of {binder}", bound)
                for piece in pieces
                for binder, bound in getattr(piece, "binders", ())
            ]
        for what, extent in extents:
            if isinstance(extent, int | np.integer):
                continue
            try:
                free = free_variables(extent)
                if not free or not free <= set(sizes):
                    continue
                value = evaluate(extent, dict(sizes))
            except Exception:  # noqa: BLE001 - a length the sizes do not fix
                continue
            if isinstance(value, int | np.integer) and value < 0:
                at = ", ".join(f"{size} = {sizes[size]}" for size in sorted(free))
                raise ValueError(
                    f"the program makes {name} with {what} of length "
                    f"{render(extent)}, which is {int(value)} at {at}: natively "
                    "numpy refuses a negative length when the program makes it, "
                    "and so is the compiled run"
                )


def made_fibers(fibers: Iterable[Any], sizes: Mapping[str, int]) -> None:
    """Refuse sizes at which a fiber a program reads a size off does not exist."""
    from lanky.terms import evaluate, free_variables, render

    for fiber in fibers:
        for axis, (index, extent) in enumerate(
            zip(fiber.index, fiber.extents, strict=True)
        ):
            free: set[str] = set()
            value = extent
            if not isinstance(extent, int | np.integer):
                try:
                    free = set(free_variables(extent))
                    if not free <= set(sizes):
                        continue
                    value = evaluate(extent, dict(sizes))
                except Exception:  # noqa: BLE001 - an extent the sizes do not fix
                    continue
            if not isinstance(value, int | np.integer) or index < value:
                continue
            at = ", ".join(f"{size} = {sizes[size]}" for size in sorted(free))
            length = (
                f"{render(extent)}, which is {int(value)} at {at}"
                if free
                else f"{int(value)}"
            )
            raise IndexError(
                f"the program makes {fiber.made} at {fiber.where} with "
                f"{fiber.spelled}.size, and axis {axis} of {fiber.array} has "
                f"no index {index}: its length is {length}. Natively "
                f"{fiber.spelled} raises IndexError when the program makes "
                f"{fiber.made}, and so does the compiled run"
            )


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


def _index_sort(sort: Any) -> bool:
    """Whether ``sort`` is an index type ``Fin[m]``, a refinement's base included."""
    from lanky.prelude import FinType

    return isinstance(_base_sort(sort), FinType)


def integral_range(sort: Any) -> tuple[int, int]:
    """The half-open range of the values an integral sort holds compiled."""
    return INDEX_RANGE if _index_sort(sort) else INTEGRAL_RANGE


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
        if holds_natively(sort, got):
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
        if want is None or holds_natively(sort, buffer.dtype):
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


def _shown_sort(sort: Any) -> str:
    """A sort as a message says it: a numpy scalar type by its dtype's name."""
    if isinstance(sort, type) and issubclass(sort, np.generic):
        return np.dtype(sort).name
    return str(sort)


def _linear(expr: Any) -> bool:
    """Whether ``expr`` is an integer combination of names plus a constant."""
    if isinstance(expr, FLOORDIV_TYPES | REMAINDER_TYPES):
        return False
    if isinstance(expr, ADD_TYPES | PRODUCT_TYPES):
        return is_affine(expr) and all(_linear(child) for child in expr.children)
    return is_affine(expr)


def _index_shape(value: Any, typ: ArrType) -> tuple[int, ...] | None:
    """The extents of an argument in its *index* axes, not in flat storage."""
    if isinstance(value, Arr):
        if value.is_ragged:
            return (int(np.asarray(value.offsets).size - 1),)
        return tuple(int(s) for s in value.numpy().shape)
    if isinstance(value, np.ndarray):
        if any(typ.ragged):
            return None
        return tuple(int(s) for s in value.shape)
    from loopty.backends.compiled import Rows, on_a_device

    if isinstance(value, Rows):
        return (value.nrows,)
    if on_a_device(value) and not any(typ.ragged):
        return tuple(int(s) for s in value.shape)
    return None


def _base_sort(sort: Any) -> Any:
    """A refinement's base sort; anything else unchanged."""
    from lanky.prelude import Refined

    return sort.base if isinstance(sort, Refined) else sort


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


def element_bound(
    typ: ArrType,
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...] = (),
) -> tuple[int, int | None] | None:
    """The range an element of ``typ`` has to lie in: :func:`sort_bound` of its sort."""
    return sort_bound(typ.dtype, sizes, extents)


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


# }}}


def domain_arguments(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    sizes: Mapping[str, int] | None = None,
) -> None:
    """Refuse an argument that is not an array over its declared domain."""
    from loopty.ir.domain import compatible_ranks, fixed_set, same_points

    sizes = resolve_sizes(types, supplied) if sizes is None else sizes
    for name, typ in types.items():
        if not isinstance(typ, ArrType) or name not in supplied:
            continue
        value = supplied[name]
        if typ.domain is None:
            if isinstance(value, Arr) and value.domain is not None:
                raise ValueError(
                    f"the argument {name} is an array over {value.domain!r}, and "
                    f"{name}'s type has no domain: its cells are a box, or ragged "
                    "rows, and an array over a domain has only the domain's"
                )
            continue
        if not (isinstance(value, Arr) and value.domain is not None):
            what = (
                "an array with no domain"
                if isinstance(value, Arr | np.ndarray)
                else f"{value!r}"
            )
            raise ValueError(
                f"the argument {name} is {what}, and {name}: Arr[{typ.domain}, "
                "...] is an array over a domain, which says which cells are the "
                "array's. Build it with Arr.zeros(domain, ...) or "
                "Arr.from_cells(domain, values, ...), passing the sizes by name; "
                "the kernel's own domain is kernel.arg_types"
                f"[{name!r}].domain"
            )
        given = value.domain.domain
        if given.ndim == typ.domain.ndim and not compatible_ranks(given, typ.domain):
            raise ValueError(
                f"the argument {name} is over {given}, and its type expects "
                f"{typ.domain}: their pieces take different numbers of indices"
            )
        needed = typ.domain.size_names()
        missing = sorted(needed - set(sizes))
        if missing:
            raise ValueError(
                f"the call does not determine {', '.join(missing)}, which the "
                f"domain {typ.domain} of {name} names, so the points {name} has "
                "to have are not known. Pass an array whose axis is that size, "
                f"or build {name} over the kernel's own domain, whose sizes "
                "have those names"
            )
        fixed = {size: sizes[size] for size in needed}
        negative = sorted(
            size for size in typ.domain.extent_names() if fixed[size] < 0
        )
        if negative:
            raise ValueError(
                f"the call gives {negative[0]} = {fixed[negative[0]]}, a size a "
                f"bound of the domain {typ.domain} of {name} runs up to. Such a "
                "size is an extent and is never negative: the in-bounds facts "
                "and the layouts are stated with it non-negative, as a loop "
                "nest's sizes are"
            )
        same, witness = same_points(
            fixed_set(typ.domain, fixed), value.domain.isl_points()
        )
        if same:
            continue
        if witness is None:
            differ = (
                f"the one has {value.domain.ndim} axes and the other "
                f"{typ.domain.ndim}"
            )
        elif value.domain.contains(witness[:value._point_rank(witness)]) and not any(
            witness[value._point_rank(witness):]
        ):
            differ = (
                f"{list(witness)} is a point of the argument's and not of the "
                "declared one"
            )
        else:
            differ = (
                f"{list(witness)} is a point of the declared domain and not of "
                "the argument's"
            )
        declared = ", ".join(f"{size}={fixed[size]}" for size in sorted(fixed))
        raise ValueError(
            f"the argument {name} is over {value.domain!r}, and its type says "
            f"{typ.domain} at {declared or 'no sizes'}: {differ}. Both runs "
            f"index {name} at the declared "
            "domain's points through a layout computed from it, and the "
            "in-bounds facts are about that domain, so an array over other "
            "points would be read and written through a layout that is not "
            "its own"
        )


def no_tables(supplied: Mapping[str, Any]) -> None:
    """Refuse a constant table (:mod:`loopty.ir.table`) passed as an argument."""
    from loopty.ir.table import Table, passed_message

    for name, value in supplied.items():
        if isinstance(value, Table):
            raise ValueError(passed_message(name, value))


def shared_sizes(
    types: Mapping[str, Any], supplied: Mapping[str, Any], sizes: Mapping[str, int]
) -> None:
    """Every axis has the extent that the call gives its size, or ``(n + 3) // 4``."""
    from lanky.terms import free_variables, render

    first: dict[str, str] = {}
    for name, typ in types.items():
        if name not in supplied:
            continue
        if not isinstance(typ, ArrType):
            if name in sizes:
                first.setdefault(name, name)
            continue
        if typ.domain is not None:
            continue
        for expr, extent in _axis_extents_of(supplied[name], typ):
            if isinstance(expr, int | np.integer):
                continue
            if not isinstance(expr, VAR_TYPES):
                expected = _length_at(expr, sizes)
                if expected is not None and extent != max(expected, 0):
                    named = sorted(free_variables(expr))
                    given = ", ".join(f"{size} = {sizes[size]}" for size in named)
                    raise ValueError(
                        f"shape mismatch: {name} has extent {extent} on its axis "
                        f"{render(expr)}, which is {expected} where {given}"
                    )
                continue
            expected = sizes.get(expr.name)
            if expected is None:
                continue
            if extent != expected:
                source = first.get(expr.name, "another argument")
                raise ValueError(
                    f"shape mismatch: {name} has extent {extent} on its axis "
                    f"{expr.name}, where {source} gives {expr.name} = {expected}; "
                    "arguments that share a size must agree on it"
                )
            first.setdefault(expr.name, name)


def stated_shapes(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    consts: Mapping[str, Any] | None = None,
) -> None:
    """Refuse an array with other axes, or another length, than its type states.

    ``consts`` are the kernel's compile-time constants, which the message names.
    """
    for name, typ in types.items():
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        value = supplied.get(name)
        shape = _index_shape(value, typ)
        # domain_arguments refuses an array over a domain in words of its own.
        if shape is None or (isinstance(value, Arr) and value.domain is not None):
            continue
        if len(shape) != len(typ.axes) and not any(typ.ragged):
            raise ValueError(
                f"shape mismatch: {name} has {len(shape)} axes, {shape}, and its "
                f"type states {len(typ.axes)}"
            )
        # Of ragged rows the shape is their number, and the other axes follow.
        for axis, (stated, extent) in enumerate(zip(typ.axes, shape, strict=False)):
            if isinstance(stated, int | np.integer) and extent != stated:
                at = ", ".join(
                    f"{const}={value}"
                    for const, value in (consts or {}).items()
                    if type(value) is int
                )
                raise ValueError(
                    f"shape mismatch: {name} has extent {extent} on its axis {axis}, "
                    f"and its type states {stated}{f' (with {at})' if at else ''}"
                )


def shape_checks(
    types: Mapping[str, Any], supplied: Mapping[str, Any], sizes: Mapping[str, int]
) -> None:
    """The checks of an argument list that read shapes alone, never a value."""
    stated_shapes(types, supplied)
    sizes_not_negative(types, supplied)
    product_extents(types, supplied, sizes)
    shared_sizes(types, supplied, sizes)
    domain_arguments(types, supplied, sizes)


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
    from loopty.backends.compiled import compiled_only

    if checks is not None:
        checks.check(types, supplied, offsets_args, written, deferred_counts)
        return
    compiled_only(supplied)
    no_tables(supplied)
    disjoint_arguments(supplied, written if written is not None else writes)
    ragged_arguments(types, supplied, offsets_args, deferred_counts)
    sizes = resolve_sizes(types, supplied)
    if consts:
        stated_shapes(types, supplied, consts)
    shape_checks(types, supplied, sizes)
    extents = axis_extents(types, supplied)
    element_types(types, supplied, sizes, extents)
    scalar_parameters(types, supplied, sizes, extents)
    if written is not None:
        written_storage(types, supplied, written)
