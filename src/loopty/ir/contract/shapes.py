"""Size resolution, axis/domain checks, and shape contract enforcement."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from loopty.ir.arr import Arr
from loopty.ir.contract.storage import _evaluate_bound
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


def _compiled_only(supplied: Mapping[str, Any]) -> None:
    """Bridge to ``loopty.backends.compiled.compiled_only`` (single upward edge)."""
    from loopty.backends.compiled import compiled_only

    compiled_only(supplied)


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
        if name in supplied and supplied[name] is None:
            raise TypeError(
                f"argument {name!r} expects an array ({typ}), got None"
            )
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
