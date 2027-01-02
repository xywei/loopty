"""``Arr``: the runtime array, dense or ragged, backed by numpy."""

from __future__ import annotations

import keyword
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module

if TYPE_CHECKING:
    import numpy as np

    from loopty.ir.domain import Fixed
    from loopty.ir.layout import Layout
    from loopty.ir.term import ArrType
else:
    np: Any = _lazy_module("numpy", globals(), "np")

_domain: Any = _lazy_module("loopty.ir.domain", globals(), "_domain")
_idx: Any = _lazy_module("loopty.ir.idx", globals(), "_idx")
_term: Any = _lazy_module("loopty.ir.term", globals(), "_term")

__all__ = [
    "Arr",
    "ArrSpec",
    "Dom",
    "LayoutError",
    "Ragged",
    "RaggedSpec",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "local",
    "local_scratch",
    "normalize_annotation",
    "scratch",
]


#: The refusal of offsets that go down somewhere, in the words a ragged array
#: built here and a :class:`loopty.backends.compiled.Rows` checked on a device share.
DECREASING_OFFSETS = "offsets must be non-decreasing"


def offsets_start_message(first: int) -> str:
    """The refusal of offsets that do not start at 0."""
    return (
        f"offsets must start at 0, not {first}: row r "
        "occupies values[offsets[r]:offsets[r + 1]] of the flat "
        "buffer, so the first row starts at its beginning"
    )


def offsets_end_message(last: int, size: int) -> str:
    """The refusal of offsets whose last entry is not the number of values."""
    return f"offsets end at {last} but there are {size} values"


def _for_names(frame: Any) -> tuple[str, ...] | None:
    """The names the ``for`` asking ``frame``'s domain for points binds, or ``None``."""
    from loopty.ir.bytecode import for_targets

    try:
        return for_targets(frame.f_code, frame.f_lasti)
    except Exception:  # pragma: no cover - bytecode reading is best effort
        return None


class LayoutError(IndexError):
    """A row of a ragged array read through a layout that puts it off its buffer."""

    def __init__(self, message: str, array: str | None = None) -> None:
        super().__init__(message)
        self.array = array


def _validate_ragged_family(family: Any, *, caller: str) -> str:
    """Validate a named count-free ragged family identifier."""
    if not isinstance(family, str):
        raise TypeError(
            f"{caller} family name must be a string, got {type(family).__name__}"
        )
    if not family or not family.isidentifier() or keyword.iskeyword(family):
        raise ValueError(
            f"{caller} family name must be a valid non-empty Python identifier, "
            f"got {family!r}"
        )
    return family


@dataclass(frozen=True)
class RaggedSpec:
    """Written form ``Ragged``, ``Ragged("fam")``, ``Ragged["fam"]``, or ``Ragged[s]``.
    """

    family: str | None = None
    explicit: bool = False

    def __repr__(self) -> str:
        if self.family is None:
            return "Ragged"
        if self.explicit:
            return f"Ragged[{self.family}]"
        return f"Ragged[{self.family!r}]"


class _RaggedType:
    """A count-free CSR ragged fiber axis: ``Arr[Fin[n], Ragged, Real]``."""

    def __call__(self, family: str) -> RaggedSpec:
        name = _validate_ragged_family(family, caller="Ragged(...)")
        return RaggedSpec(family=name, explicit=False)

    def __getitem__(self, item: Any) -> RaggedSpec:
        if isinstance(item, RaggedSpec):
            return item
        if isinstance(item, str):
            name = _validate_ragged_family(item, caller="Ragged[...]")
            return RaggedSpec(family=name, explicit=False)
        attr_name = getattr(item, "name", None)
        if (
            isinstance(attr_name, str)
            and attr_name.isidentifier()
            and not keyword.iskeyword(attr_name)
        ):
            return RaggedSpec(family=attr_name, explicit=True)
        raise TypeError(
            "Ragged[...] expects a family name (str), RaggedSpec, or offsets "
            f"parameter name, got {item!r}"
        )

    def __repr__(self) -> str:
        return "Ragged"


#: Count-free CSR ragged fiber axis token and family constructor.
Ragged: _RaggedType = _RaggedType()


def _is_bare_dim_expr(axis: Any) -> bool:
    """Whether ``axis`` is bare dimension shorthand (int, Var/Dim, or term)."""
    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        PRODUCT_TYPES,
        REMAINDER_TYPES,
        VAR_TYPES,
    )

    if isinstance(axis, bool | np.bool_):
        return False
    if isinstance(axis, int | np.integer):
        return True
    if isinstance(axis, VAR_TYPES):
        return True
    if isinstance(axis, ADD_TYPES | PRODUCT_TYPES):
        return all(_is_bare_dim_expr(child) for child in axis.children)
    if isinstance(axis, FLOORDIV_TYPES | REMAINDER_TYPES):
        return _is_bare_dim_expr(axis.numerator) and _is_bare_dim_expr(axis.denominator)
    return False


def _normalize_axis(axis: Any) -> Any:
    """Normalize bare dimension shorthand in ``Arr[...]`` to ``Fin[...]``."""
    from lanky.prelude import Fin as LankyFin
    from lanky.prelude import FinType, SumType

    if (
        axis is Ragged
        or isinstance(
            axis, FinType | RaggedSpec | _domain.Polyhedron | _domain.Union | SumType
        )
    ):
        return axis
    if isinstance(axis, bool | np.bool_):
        return axis
    if isinstance(axis, int | np.integer):
        return LankyFin[int(axis)]
    if _is_bare_dim_expr(axis):
        return LankyFin[axis]
    return axis


@dataclass(frozen=True, eq=False)
class ArrSpec:
    """The written form ``Arr[Fin[n], Fin[cnt], Real]`` of an array type."""

    axes: tuple[Any, ...]
    dtype: Any
    layout: Layout | None = None
    #: Written ``Scratch[...]``: the kernel's own array, which no caller passes.
    scratch: bool = False
    #: Optional memory order tag (``"C"``, ``"F"``, or ``"any"``) for FFI contracts.
    order: str | None = None
    #: Written ``Optional[Arr[...]]`` or ``Arr[...] | None``: nullable at specialize.
    optional: bool = False

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArrSpec):
            return NotImplemented
        from lanky.terms import structurally_equal

        return (
            self.scratch == other.scratch
            and self.layout == other.layout
            and self.order == other.order
            and self.optional == other.optional
            and structurally_equal(self.dtype, other.dtype)
            and structurally_equal(self.axes, other.axes)
        )

    def __hash__(self) -> int:
        return hash((
            self.axes, self.dtype, self.layout, self.scratch, self.order, self.optional
        ))

    def __or__(self, other: Any) -> ArrSpec:
        if other is None or other is type(None):
            return ArrSpec(
                self.axes, self.dtype, self.layout, self.scratch, self.order, True
            )
        return NotImplemented

    def __ror__(self, other: Any) -> ArrSpec:
        return self.__or__(other)

    def __repr__(self) -> str:
        inner = ", ".join(repr(a) for a in (*self.axes, self.dtype))
        if self.layout is not None:
            inner += f", {self.layout.name}"
        if self.order is not None:
            inner += f", {self.order!r}"
        base = f"Arr[{inner}]"
        return f"Optional[{base}]" if self.optional else base


class _ArrMeta(type):
    """Metaclass enabling typed value-level ``Arr[Fin[n], ..., Real]`` indexing."""

    def __getitem__(cls, item: Any) -> ArrSpec:
        """``Arr[Fin[n], ..., Real]`` or ``Arr[n, m, Real, "F"]``: axes, sort, order."""
        from loopty.ir.layout import Layout

        parts = item if isinstance(item, tuple) else (item,)
        if parts and isinstance(parts[-1], Layout):
            if len(parts) != 3 or _domain.index_domain(parts[0]) is None:
                raise TypeError(
                    "a declared layout is written Arr[domain, dtype, layout]"
                )
            return ArrSpec((parts[0],), parts[1], parts[2])
        order: str | None = None
        if len(parts) >= 2:
            tail = parts[-1]
            if isinstance(tail, str) and tail in ("C", "F", "any"):
                order = tail
                parts = parts[:-1]
            else:
                from typing import Literal, get_args, get_origin

                if get_origin(tail) is Literal:
                    lit_args = get_args(tail)
                    if (
                        len(lit_args) == 1
                        and isinstance(lit_args[0], str)
                        and lit_args[0] in ("C", "F", "any")
                    ):
                        order = lit_args[0]
                        parts = parts[:-1]
        if len(parts) < 1:
            raise TypeError("Arr[...] needs at least an element type")
        from loopty.ir._dim_iter import MultiFin

        flat_axes: list[Any] = []
        for axis in parts[:-1]:
            if isinstance(axis, MultiFin):
                if axis.is_symbolic_dim:
                    flat_axes.append(axis)
                else:
                    flat_axes.extend(_normalize_axis(e) for e in axis.extents)
            else:
                flat_axes.append(_normalize_axis(axis))
        return ArrSpec(axes=tuple(flat_axes), dtype=parts[-1], order=order)


def normalize_annotation(ann: Any) -> Any:
    """Normalize ``Annotated[Arr, ...]``, ``Optional[Arr[...]]``, ``Arr | None``."""
    from types import UnionType
    from typing import Union as TypingUnion
    from typing import get_args, get_origin

    origin_u = get_origin(ann)
    if origin_u is TypingUnion or origin_u is UnionType:
        args = get_args(ann)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1 and len(non_none) < len(args):
            inner = normalize_annotation(non_none[0])
            if isinstance(inner, ArrSpec):
                return ArrSpec(
                    inner.axes,
                    inner.dtype,
                    inner.layout,
                    inner.scratch,
                    inner.order,
                    optional=True,
                )
    metadata = getattr(ann, "__metadata__", None)
    if metadata is None:
        return ann
    origin = getattr(ann, "__origin__", None)
    if origin is Arr:
        if len(metadata) == 1 and isinstance(metadata[0], ArrSpec):
            return metadata[0]
        return Arr[metadata]
    if len(metadata) == 1:
        meta = metadata[0]
        from lanky.prelude import LankyType

        from loopty.ir.specialize import DType

        if isinstance(meta, LankyType | DType):
            return meta
    return ann


class Dom:
    """The iteration domain of one axis of an array."""

    __slots__ = ("array", "prefix")

    def __init__(self, array: Arr, prefix: tuple[int, ...] = ()) -> None:
        self.array = array
        self.prefix = prefix

    @property
    def axis(self) -> int:
        """Which axis of the array this domain runs over."""
        return len(self.prefix)

    @property
    def size(self) -> int:
        """The extent of this axis, given the fixed prefix."""
        return self.array._extent(self.prefix)

    def __len__(self) -> int:
        return len(self.array._fiber(self.prefix))

    def __iter__(self) -> Iterator[Any]:
        names = _for_names(sys._getframe(1))
        if names is None or len(names) < 2:
            return iter(self.array._fiber(self.prefix))
        left = self.array._point_rank(self.prefix) - self.axis
        if not all(names) or len(names) > left:
            spelled = ", ".join(name or "(...)" for name in names)
            raise TypeError(
                f"'for {spelled} in ...dom' binds {len(names)} names, and the "
                f"domain runs over {left} axis{'' if left == 1 else 'es'}: a loop "
                "nest in one line binds one plain name per axis, outermost first"
            )
        return self._points(len(names))

    def __reversed__(self) -> Iterator[Any]:
        """The points of this axis from the last to the first."""
        return iter(list(self.array._fiber(self.prefix))[::-1])

    def _points(self, depth: int) -> Iterator[tuple[int, ...]]:
        """The points of the next ``depth`` axes, in the order nested loops visit."""
        for index in self.array._fiber(self.prefix):
            if depth == 1:
                yield (index,)
                continue
            for rest in self[index]._points(depth - 1):
                yield (index, *rest)

    def __getitem__(self, index: int | tuple[int, ...]) -> Dom:
        """The fiber over ``index``: the domain of the next axis."""
        if isinstance(index, tuple):
            if not index:
                raise TypeError("a domain index needs at least one entry")
            fiber = self
            for part in index:
                fiber = fiber[part]
            return fiber
        if not isinstance(index, int | np.integer):
            raise TypeError(f"domain index must be an integer, got {index!r}")
        domain = self.array.domain
        if domain is not None:
            # Over a domain a fiber at a point outside it is empty, as it is in
            # a trace (see loopty.ir.domain); a piece of a union has to exist.
            rank = self.array._point_rank(self.prefix)
            if self.axis + 1 >= rank:
                raise IndexError(
                    f"{self.array!r} has {rank} axes; "
                    f"there is no axis {self.axis + 1} to take a fiber of"
                )
            if domain.union and self.axis == 0:
                domain.split((int(index),))
            return Dom(self.array, (*self.prefix, int(index)))
        size = self.size
        if not 0 <= int(index) < size:
            raise IndexError(f"index {index} out of range for axis of size {size}")
        if self.axis + 1 >= self.array.ndim:
            raise IndexError(
                f"{self.array!r} has {self.array.ndim} axes; "
                f"there is no axis {self.axis + 1} to take a fiber of"
            )
        return Dom(self.array, (*self.prefix, int(index)))

    def __repr__(self) -> str:
        return f"Dom(axis={self.axis}, size={self.size})"


class Arr(metaclass=_ArrMeta):
    """A dense or ragged array over numpy."""

    __slots__ = ("_domain", "_layout", "_offsets", "_read_as", "_storage", "_values")

    def __init__(
        self, values: np.ndarray, offsets: np.ndarray | None = None
    ) -> None:
        values = np.asarray(values)
        if offsets is None:
            self._values = values
            self._offsets: np.ndarray | None = None
        else:
            offsets = np.asarray(offsets, dtype=np.int64)
            if values.ndim != 1:
                raise ValueError("a ragged array stores its values flat (1-D)")
            if offsets.ndim != 1 or offsets.size < 1:
                raise ValueError("offsets must be a 1-D array with at least one entry")
            if np.any(np.diff(offsets) < 0):
                raise ValueError(DECREASING_OFFSETS)
            if int(offsets[0]) != 0:
                # Only differences and the last entry were checked once, so a
                # monotone but shifted family such as [-1, 2] was accepted. It
                # cannot be: native indexing computes offsets[r] + column, and a
                # negative flat index wraps round to the end of the buffer under
                # numpy while the generated C reads in front of it. The CSR
                # convention is the fix and the contract, so it is enforced.
                raise ValueError(offsets_start_message(int(offsets[0])))
            if np.any(offsets < 0):  # pragma: no cover - implied by the two above
                raise ValueError("offsets must be non-negative")
            if int(offsets[-1]) != values.size:
                raise ValueError(offsets_end_message(int(offsets[-1]), values.size))
            self._values = values
            self._offsets = offsets
        self._layout: tuple[Any, Any] | None = None
        self._read_as: str | None = None
        self._domain: Fixed | None = None
        self._storage: str | Layout | None = None

    # -- constructors ----------------------------------------------------

    @classmethod
    def zeros(
        cls, shape: Any, dtype: Any = None, *,
        storage: str | Layout = "box", **sizes: int
    ) -> Arr:
        """An array of zeros over ``shape``."""
        if dtype is None:
            dtype = np.float64
        from loopty.ir.contract import native_storage
        from loopty.ir.specialize import DType, resolve_dtype

        if isinstance(dtype, DType):
            dtype = resolve_dtype(dtype)
        resolved = native_storage(dtype)
        if resolved is not None:
            dtype = resolved

        from loopty.ir.compose import current_recorder

        recorder = current_recorder()
        if recorder is not None:
            return recorder.declare(shape, sys._getframe(1), dtype, storage, sizes)
        from loopty.ir.trace import SymDom, TraceError, current_tracer

        tracer = current_tracer()
        if tracer is not None:
            if sizes or storage != "box" or _domain.index_domain(shape) is not None:
                raise TraceError("kernel-local Arr.zeros needs a dense shape")
            if isinstance(shape, SymDom):
                if shape.array.type.domain is not None:
                    raise TraceError("kernel-local Arr.zeros needs a dense shape")
                resolved_axes: tuple[Any, ...] = (shape.size,)
            else:
                axes = shape if isinstance(shape, tuple | list) else (shape,)
                resolved_list: list[Any] = []
                for axis in axes:
                    if isinstance(axis, SymDom):
                        if axis.array.type.domain is not None:
                            raise TraceError(
                                "kernel-local Arr.zeros needs a dense shape"
                            )
                        resolved_list.append(axis.size)
                    else:
                        resolved_list.append(_idx.axis_size(axis))
                resolved_axes = tuple(resolved_list)
            return tracer.temporary(resolved_axes, dtype, sys._getframe(1))
        domain = _domain.index_domain(shape)
        if domain is not None:
            fixed = domain.fixed(sizes)
            values = np.zeros(fixed.storage_shape(_storage(storage)), dtype=dtype)
            return cls._over(fixed, storage, values)
        if sizes:
            raise TypeError(
                f"sizes {', '.join(sorted(sizes))} were given for {shape!r}, which "
                "is not a domain; a shape of index types has its sizes in it"
            )
        return cls(np.zeros(cls._concrete_shape(shape), dtype=dtype))

    @classmethod
    def from_cells(
        cls,
        domain: Any,
        values: Any,
        dtype: Any = None,
        *,
        storage: str | Layout = "box",
        **sizes: int,
    ) -> Arr:
        """An array over a domain holding ``values`` at its points."""
        found = _domain.index_domain(domain)
        if found is None:
            raise TypeError(
                f"{domain!r} is not a domain: from_cells takes Where[...], "
                "Sigma[...] or a sum of pieces"
            )
        fixed = found.fixed(sizes)
        flat = np.asarray(values) if dtype is None else np.asarray(values, dtype=dtype)
        flat = flat.reshape(-1)
        if flat.size != fixed.count:
            raise ValueError(
                f"{flat.size} values for the {fixed.count} points of {fixed!r}"
            )
        storage = _storage(storage)
        return cls._over(fixed, storage, fixed.scatter(flat, storage))

    @classmethod
    def from_buffer(
        cls, domain: Any, buffer: np.ndarray, *, storage: Layout, **sizes: int
    ) -> Arr:
        """View a caller-owned physical buffer through its declared logical layout."""
        from loopty.ir.layout import Layout

        declared = _domain.index_domain(domain)
        if declared is None or not isinstance(storage, Layout):
            raise TypeError("from_buffer takes a logical domain and a declared layout")
        fixed = declared.fixed(sizes)
        shape = fixed.storage_shape(storage)
        values = np.asarray(buffer)
        if values.shape != shape:
            raise ValueError(f"{storage.name} requires a buffer of shape {shape}, "
                             f"got {values.shape}")
        return cls._over(fixed, storage, values)

    @classmethod
    def _over(cls, fixed: Fixed, storage: str | Layout, values: np.ndarray) -> Arr:
        """An array over ``fixed`` whose ``storage`` buffer is ``values``."""
        storage = _storage(storage)
        if not isinstance(storage, str):
            fixed.storage_shape(storage)  # also validates the map for these cells
        if storage == "packed" and not all(
            piece.rows_are_intervals() for piece in fixed.pieces
        ):
            # A sparse symbolic row can still be an interval at these sizes.
            fixed.table()
        array = object.__new__(cls)
        array._values = values
        array._offsets = None
        array._layout = None
        array._read_as = None
        array._domain = fixed
        array._storage = storage
        return array

    @classmethod
    def zeros_like(cls, other: Any, dtype: Any = None) -> Arr:
        """An array of zeros laid out as ``other`` is."""
        hook = getattr(type(other), "_loopty_zeros_like", None)
        if hook is not None:
            return hook(other, sys._getframe(1), dtype)
        if isinstance(other, Arr):
            values = np.zeros_like(other.numpy(), dtype=dtype)
            if other.domain is not None:
                return cls._over(other.domain, other.storage or "box", values)
            return cls(values, other.offsets.copy()) if other.is_ragged else cls(values)
        return cls(np.zeros_like(np.asarray(other), dtype=dtype))

    @classmethod
    def from_numpy(cls, values: Any, dtype: Any = None) -> Arr:
        """A dense array sharing (or converting) an existing numpy array."""
        array = np.asarray(values) if dtype is None else np.asarray(values, dtype=dtype)
        return cls(array)

    @classmethod
    def ragged(
        cls,
        cnt: Sequence[int] | np.ndarray | None = None,
        values: Any = None,
        dtype: Any = None,
        *,
        offsets: Sequence[int] | np.ndarray | None = None,
    ) -> Arr:
        """A ragged array from per-row counts ``cnt`` or CSR row ``offsets``."""
        if cnt is not None and offsets is not None:
            raise TypeError("Arr.ragged takes either cnt or offsets, not both")
        if cnt is None and offsets is None:
            raise TypeError("Arr.ragged requires cnt or offsets")
        if offsets is not None:
            row_offsets = np.asarray(offsets, dtype=np.int64)
            if row_offsets.ndim != 1 or row_offsets.size < 1:
                raise ValueError("offsets must be a 1-D array with at least one entry")
            if np.any(np.diff(row_offsets) < 0):
                raise ValueError(DECREASING_OFFSETS)
            if int(row_offsets[0]) != 0:
                raise ValueError(offsets_start_message(int(row_offsets[0])))
            total = int(row_offsets[-1])
        else:
            counts = np.asarray(cnt, dtype=np.int64)
            if counts.ndim != 1:
                raise ValueError("cnt must be a 1-D sequence of counts")
            if np.any(counts < 0):
                raise ValueError("counts must be non-negative")
            row_offsets = np.zeros(counts.size + 1, dtype=np.int64)
            np.cumsum(counts, out=row_offsets[1:])
            total = int(row_offsets[-1])
        if values is None:
            flat = np.zeros(total, dtype=np.float64 if dtype is None else dtype)
        else:
            flat = (
                np.asarray(values)
                if dtype is None
                else np.asarray(values, dtype=dtype)
            )
            flat = flat.reshape(-1)
            if flat.size != total:
                raise ValueError(f"{flat.size} values for {total} ragged slots")
        return cls(flat, row_offsets)

    @staticmethod
    def _concrete_shape(shape: Any, *, caller: str = "Arr.zeros()") -> tuple[int, ...]:
        axes = shape if isinstance(shape, tuple | list) else (shape,)
        return tuple(_resolve_native_axis(axis, caller=caller) for axis in axes)

    # -- the declared layout ------------------------------------------------

    def through(
        self, counts: Any = None, offsets: Any = None, name: str | None = None
    ) -> Arr:
        """This ragged array, read through the layout a kernel declares."""
        view = self._shared(type(self))
        if self._offsets is None:
            if offsets is None or self._values.ndim != 1:
                raise TypeError(
                    "this array has no layout to read through: a flat buffer "
                    "needs declared offsets for its rows"
                )
            # Hand-written terms also accept a flat buffer and an explicit
            # offsets argument. Its first row can start after padding. Every
            # row still goes through the bounds checks of the declared layout.
            rows = _flat(offsets)
            if rows.ndim != 1 or not len(rows):
                raise ValueError("offsets must be a nonempty one-dimensional array")
            view._offsets = rows
        view._layout = (counts, offsets)
        view._read_as = name
        return view

    def _shared(self, kind: type[Arr]) -> Arr:
        """An array of class ``kind`` sharing every buffer and field of this one."""
        view = object.__new__(kind)
        for slot in Arr.__slots__:
            setattr(view, slot, getattr(self, slot))
        return view

    def _replaced(self, values: np.ndarray) -> Arr:
        """This array with another buffer of the same shape, as its own layout."""
        if self._domain is not None:
            return Arr._over(self._domain, self._storage or "box", values)
        if self._offsets is not None:
            return Arr(values, self._offsets)
        return Arr(values)

    def copy(self) -> Arr:
        """A copy with buffers of its own, following its own layout."""
        if self._offsets is not None:
            return Arr(self._values.copy(), self._offsets.copy())
        return self._replaced(self._values.copy())

    @property
    def layout(self) -> tuple[Any, Any] | None:
        """The ``(counts, offsets)`` this array is read through, if any."""
        return self._layout

    def _row_start(self, row: int) -> int:
        """Where row ``row`` starts in the flat buffer, by the layout followed."""
        declared = None if self._layout is None else self._layout[1]
        if declared is not None:
            return int(_flat(declared)[row])
        assert self._offsets is not None
        return int(self._offsets[row])

    def _row_length(self, row: int) -> int:
        """How many entries row ``row`` has, by the layout followed."""
        if self._layout is not None:
            counts, offsets = self._layout
            if counts is not None:
                return max(int(_flat(counts)[row]), 0)
            if offsets is not None:
                flat = _flat(offsets)
                return max(int(flat[row + 1]) - int(flat[row]), 0)
        assert self._offsets is not None
        return int(self._offsets[row + 1] - self._offsets[row])

    def _row_slice(self, row: int) -> slice:
        """The flat range of row ``row``, checked against the buffer."""
        start = self._row_start(row)
        stop = start + self._row_length(row)
        if start < 0 or stop > self._values.size:
            raise LayoutError(
                f"row {row} occupies cells {start} to {stop} of the flat buffer "
                f"by {self._described_layout()}, and the buffer has "
                f"{self._values.size}",
                self._read_as,
            )
        return slice(start, stop)

    def _described_layout(self) -> str:
        """How the layout followed reads in a message."""
        if self._layout is None:
            return "its own offsets"
        return "the counts and offsets the kernel declares"

    # -- shape ------------------------------------------------------------

    @property
    def is_ragged(self) -> bool:
        """Is this a dependent-sum (ragged) array?"""
        return self._offsets is not None

    @property
    def domain(self) -> Fixed | None:
        """The polyhedral domain this array is over, at its sizes, or ``None``."""
        return self._domain

    @property
    def storage(self) -> str | Layout | None:
        """The storage of a domain array, including a layout named in its type."""
        return self._storage

    @property
    def sizes(self) -> dict[str, int]:
        """The sizes of an array's domain, by name: ``{"n": 4}``."""
        return {} if self._domain is None else dict(self._domain.sizes)

    @property
    def ndim(self) -> int:
        """Number of index axes (2 for a ragged array)."""
        if self._domain is not None:
            return self._domain.ndim
        return 2 if self.is_ragged else self._values.ndim

    def cells(self) -> np.ndarray:
        """The values at the domain's points, in lexicographic order."""
        if self._domain is None:
            raise TypeError("only an array over a domain has cells in its order")
        return self._domain.gather(self._values, self._storage or "box")

    def stored(self, storage: str | Layout, layout: Fixed | None = None) -> np.ndarray:
        """This array's values in the buffer of ``storage``: its own, or a copy."""
        if self._domain is None:
            raise TypeError("only an array over a domain has a layout to choose")
        layout = self._domain if layout is None else layout
        if storage == self._storage and layout.same_layout(self._domain, storage):
            return self._values
        return layout.scatter(self.cells(), _storage(storage))

    def load(
        self, storage: str | Layout, buffer: Any, layout: Fixed | None = None
    ) -> None:
        """Write into this array what a buffer of ``storage`` holds at the points."""
        if self._domain is None:
            raise TypeError("only an array over a domain has a layout to load")
        layout = self._domain if layout is None else layout
        buffer = np.asarray(buffer)
        if storage == self._storage and layout.same_layout(self._domain, storage):
            if buffer is not self._values:
                self._values[...] = buffer.reshape(self._values.shape)
            return
        values = layout.gather(buffer.reshape(layout.storage_shape(storage)), storage)
        self._domain.scatter(values, self._storage or "box", into=self._values)

    def table(self) -> np.ndarray:
        """The table of row starts of the packed layout of this array's domain."""
        if self._domain is None:
            raise TypeError("only an array over a domain has a table of rows")
        return self._domain.table()

    @property
    def offsets(self) -> np.ndarray:
        """Row start offsets of a ragged array."""
        if self._offsets is None:
            raise AttributeError("a dense array has no offsets")
        return self._offsets

    @property
    def counts(self) -> np.ndarray:
        """Per-row counts of a ragged array."""
        return np.diff(self.offsets)

    @property
    def shape(self) -> tuple[int, ...]:
        """Dense shape; for a ragged array, ``(nrows, max_count)``."""
        if self._domain is not None:
            return tuple(int(s) for s in self._values.shape)
        if self._offsets is None:
            return tuple(int(s) for s in self._values.shape)
        counts = self.counts
        return (int(counts.size), int(counts.max()) if counts.size else 0)

    @property
    def dtype(self) -> np.dtype:
        """Element dtype."""
        return self._values.dtype

    @property
    def type(self) -> ArrType:
        """The array's type, with concrete sizes."""
        if self._domain is not None:
            return _term.ArrType(
                axes=(), dtype=self.dtype, ragged=(), domain=self._domain.domain
            )
        if self._offsets is None:
            return _term.ArrType(
                axes=self.shape,
                dtype=self.dtype,
                ragged=(False,) * self._values.ndim,
            )
        counts = tuple(int(c) for c in self.counts)
        return _term.ArrType(
            axes=(len(counts), counts), dtype=self.dtype, ragged=(False, True)
        )

    def _extent(self, prefix: tuple[int, ...]) -> int:
        """Extent of the axis after fixing ``prefix``."""
        if self._domain is not None:
            return self._domain.bound(prefix)
        if self._offsets is not None:
            if len(prefix) == 0:
                return int(self._offsets.size - 1)
            if len(prefix) == 1:
                return self._row_length(prefix[0])
            raise IndexError(f"a ragged array has 2 axes, not {len(prefix) + 1}")
        if len(prefix) >= self._values.ndim:
            raise IndexError(
                f"this array has {self._values.ndim} axes, not {len(prefix) + 1}"
            )
        return int(self._values.shape[len(prefix)])

    def _fiber(self, prefix: tuple[int, ...]) -> Any:
        """The indices the axis after ``prefix`` runs over."""
        if self._domain is not None:
            return self._domain.fiber(prefix)
        return range(self._extent(prefix))

    @property
    def dom(self) -> Dom:
        """The iteration domain of the outer axis."""
        return Dom(self, ())

    # -- element access ----------------------------------------------------

    def _flat_index(self, key: tuple[Any, ...]) -> Any:
        row, column = key
        row = int(row)
        offsets = self._offsets
        assert offsets is not None
        if not 0 <= row < offsets.size - 1:
            raise IndexError(f"row {row} out of range for {offsets.size - 1} rows")
        count = self._row_length(row)
        column = int(column)
        if not 0 <= column < count:
            raise IndexError(
                f"column {column} out of range for row {row} of length {count}"
            )
        flat = self._row_start(row) + column
        if not 0 <= flat < self._values.size:
            raise LayoutError(
                f"[{row}, {column}] is cell {flat} of the flat buffer by "
                f"{self._described_layout()}, and the buffer has "
                f"{self._values.size}",
                self._read_as,
            )
        return flat

    def _dense_key(self, key: Any) -> Any:
        """``key``, once it is known to hold no negative integer index."""
        parts = key if isinstance(key, tuple) else (key,)
        for part in parts:
            if isinstance(part, bool | np.bool_):
                continue
            if isinstance(part, int | np.integer):
                negative = part < 0
            elif isinstance(part, np.ndarray) and part.dtype.kind in "iu":
                negative = bool(np.any(part < 0))
            else:
                continue
            if negative:
                where = f" in {key!r}" if isinstance(key, tuple) else ""
                raise IndexError(
                    f"index {part}{where} is negative: an index of a loopty "
                    "array is a point of its index type, which starts at 0, and "
                    "is never counted from the end"
                )
        return key

    def _point_rank(self, prefix: Sequence[Any]) -> int:
        """The coordinate arity at a piece selected by the first index."""
        if self._domain is not None and isinstance(self._domain.domain, _domain.Union):
            return self._domain.domain.axes_at(prefix)
        return self.ndim

    def _domain_address(self, key: Any) -> Any:
        """Where the point ``key`` is stored, once it is known to be a point."""
        domain = self._domain
        assert domain is not None
        parts = key if isinstance(key, tuple) else (key,)
        rank = self._point_rank(parts)
        if len(parts) != rank or not all(
            isinstance(part, int | np.integer) and not isinstance(part, bool | np.bool_)
            for part in parts
        ):
            raise IndexError(
                f"an array over {domain!r} is indexed at a point, one integer for "
                f"each of its {rank} axes, and not at {key!r}"
            )
        point = tuple(int(part) for part in parts)
        if not domain.contains(point):
            raise IndexError(
                f"{list(point)} is not a point of {domain!r}, the domain of this "
                "array; a cell outside the domain is not one of its cells, "
                "whatever its storage keeps there"
            )
        return domain.address(point, self._storage or "box")

    def _domain_row(self, prefix: tuple[int, ...]) -> Arr:
        """A view of a domain's fiber, including its holes and nonzero columns."""
        domain = self._domain
        assert domain is not None
        for axis, index in enumerate(prefix):
            if index not in domain.fiber(prefix[:axis]):
                raise IndexError(f"{list(prefix)} is not a row of {domain!r}")
        position, rest = domain.split(prefix)
        fixed = domain.pieces[position].fiber_domain(rest).fixed(domain.sizes)
        if self._storage == "packed":
            points = fixed.points()
            start = domain.address((*prefix, *points[0]), "packed") if points else 0
            values = self._values[start:start + fixed.count]
        else:
            box = self._values
            if domain.union:
                shape = domain.boxes[position]
                start = domain.box_bases[position]
                volume = int(np.prod(shape, dtype=np.int64))
                box = box[start:start + volume].reshape(shape)
            values = box[(*rest, *(slice(0, size) for size in fixed.boxes[0]))]
        return Arr._over(fixed, self._storage or "box", values)

    def __getitem__(self, key: Any) -> Any:
        if self._domain is not None:
            parts = key if isinstance(key, tuple) else (key,)
            if 0 < len(parts) < self._point_rank(parts) and all(
                isinstance(part, int | np.integer)
                and not isinstance(part, bool | np.bool_)
                for part in parts
            ):
                return self._domain_row(tuple(int(part) for part in parts))
            return self._values[self._domain_address(key)]
        if self._offsets is None:
            return self._values[self._dense_key(key)]
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("a ragged array is indexed [row, column]")
            return self._values[self._flat_index(key)]
        row = int(key)
        offsets = self._offsets
        if not 0 <= row < offsets.size - 1:
            raise IndexError(f"row {row} out of range for {offsets.size - 1} rows")
        return self._values[self._row_slice(row)]

    def __setitem__(self, key: Any, value: Any) -> None:
        if self._domain is not None:
            self._values[self._domain_address(key)] = value
            return
        if self._offsets is None:
            self._values[self._dense_key(key)] = value
            return
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("a ragged array is indexed [row, column]")
            self._values[self._flat_index(key)] = value
            return
        row = int(key)
        offsets = self._offsets
        if not 0 <= row < offsets.size - 1:
            raise IndexError(f"row {row} out of range for {offsets.size - 1} rows")
        self._values[self._row_slice(row)] = value

    def numpy(self) -> np.ndarray:
        """The backing numpy array: the dense array, or the flat ragged values."""
        return self._values

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        array = self._values
        if dtype is not None:
            array = array.astype(dtype, copy=False)
        return np.array(array, copy=True) if copy else array

    def __len__(self) -> int:
        return self._extent(())

    def __repr__(self) -> str:
        if self._domain is not None:
            return (
                f"Arr({self._domain!r}, storage={self._storage!r}, dtype={self.dtype})"
            )
        if self._offsets is None:
            return f"Arr(shape={self.shape}, dtype={self.dtype})"
        counts = tuple(int(c) for c in self.counts)
        return f"Arr.ragged(counts={counts}, dtype={self.dtype})"


def _storage(storage: str | Layout) -> str | Layout:
    """``storage``, once it is known to be a layout; see :mod:`loopty.ir.domain`."""
    from loopty.ir.layout import Layout

    if not isinstance(storage, Layout) and storage not in _domain.STORAGES:
        allowed = " or ".join(map(repr, _domain.STORAGES))
        raise ValueError(
            f"an array over a domain is stored {allowed}, not {storage!r}"
        )
    return storage


def _flat(value: Any) -> np.ndarray:
    """The elements of a counts or offsets argument, as one flat array."""
    if isinstance(value, Arr):
        value = value.numpy()
    return np.asarray(value).reshape(-1)


def _resolve_native_axis(axis: Any, *, caller: str = "local()") -> int:
    """Resolve one dense axis to a non-negative concrete integer at native run time."""
    if isinstance(axis, Dom):
        if axis.array.domain is not None:
            raise TypeError(f"{caller} needs a dense shape")
        return int(axis.size)
    size = _idx.axis_size(axis)
    if isinstance(size, bool | np.bool_):
        raise TypeError(f"{caller} dimension must be an integer, got {axis!r}")
    if isinstance(size, int | np.integer):
        ival = int(size)
        if ival < 0:
            raise ValueError(
                f"{caller}: negative dimensions are not allowed "
                f"(must be non-negative, got {ival})"
            )
        return ival
    from loopty.ir.expr import EXPR_NODE_TYPES

    if isinstance(size, EXPR_NODE_TYPES):
        from lanky.terms import evaluate, free_variables

        from loopty.ir.size_conditions import _CALL_SIZES

        find = _CALL_SIZES.get()
        if find is None:
            raise TypeError(
                f"cannot allocate an array with symbolic axis {axis!r}; "
                "sizes come from data at run time"
            )
        call_sizes = find()
        missing = sorted(free_variables(size) - set(call_sizes))
        if missing:
            missing_str = ", ".join(missing)
            hint = ", ".join(f"{sym}=..." for sym in missing)
            raise TypeError(
                f"{caller} uses unresolved size symbol"
                f"{'s' if len(missing) > 1 else ''} {missing_str}; "
                f"pass {hint} when calling the kernel"
            )
        ival = int(evaluate(size, dict(call_sizes)))
        if ival < 0:
            raise ValueError(
                f"{caller}: negative dimensions are not allowed "
                f"({axis!r} evaluated to {ival})"
            )
        return ival
    raise TypeError(
        f"cannot allocate an array with symbolic axis {axis!r}; "
        "sizes come from data at run time"
    )


def _is_dtype_spec(value: Any) -> bool:
    """Whether ``value`` is an element-type specifier rather than a dimension."""
    if isinstance(value, np.dtype):
        return True
    if isinstance(value, type) and issubclass(
        value, np.generic | int | float | complex | bool
    ):
        return True
    from lanky.prelude import FinType, LankyType

    if isinstance(value, LankyType) and not isinstance(value, FinType):
        return True
    from loopty.ir.specialize import DType

    return isinstance(value, DType)


def _resolve_local_dtype(dtype: Any) -> Any:
    """Resolve ``DType`` / lanky sort / numpy dtype into a concrete storage dtype."""
    if dtype is None:
        return None
    from loopty.ir.contract import native_storage
    from loopty.ir.specialize import DType, resolve_dtype

    if isinstance(dtype, DType):
        dtype = resolve_dtype(dtype)
    resolved = native_storage(dtype)
    if resolved is not None:
        return resolved
    return dtype


def local(
    *dims_and_dtype: Any,
    dtype: Any = None,
    init: Any = 0.0,
    like: Any = None,
    memory: str = "auto",
) -> Arr:
    """Declare a kernel-local (or loop-scoped) dense array.

    Examples::

        work = local(Fin[m], Fin[n + D + 2], Real)
        tmp = local(Fin[n + 1], np.float32)
        acc = local(Fin[n], Real, init=0.0)
        buf = local(like=x)

    Top-level ``local(...)`` declarations are kernel-scoped and automatically
    heap-backed on C targets. Declarations inside a loop are loop-scoped and
    auto-promoted to heap when they exceed ``LOOPTY_MAX_STACK_BYTES``.
    """
    if memory not in ("auto", "private", "local"):
        raise ValueError(
            f"local memory must be 'auto', 'private' or 'local', got {memory!r}"
        )
    raw_axes: tuple[Any, ...] = ()
    if len(dims_and_dtype) == 1 and isinstance(dims_and_dtype[0], ArrSpec):
        spec = dims_and_dtype[0]
        if dtype is not None:
            raise TypeError("local() got multiple values for dtype")
        if spec.layout is not None or any(
            isinstance(ax, RaggedSpec) or ax is Ragged for ax in spec.axes
        ):
            raise TypeError("local() needs a dense shape")
        raw_axes = spec.axes
        dtype = spec.dtype
    else:
        axis_args = dims_and_dtype
        if axis_args and _is_dtype_spec(axis_args[-1]):
            if dtype is not None:
                raise TypeError("local() got multiple values for dtype")
            dtype = axis_args[-1]
            axis_args = axis_args[:-1]
        if len(axis_args) == 1 and isinstance(axis_args[0], tuple | list):
            raw_axes = tuple(axis_args[0])
        else:
            raw_axes = tuple(axis_args)

    if not raw_axes and like is None:
        raise TypeError("local() requires at least one dimension or like=...")

    dtype = _resolve_local_dtype(dtype)

    from loopty.ir.compose import current_recorder

    recorder = current_recorder()
    if recorder is not None:
        if like is not None and not raw_axes:
            return Arr.zeros_like(like, dtype=dtype)
        return recorder.declare(
            raw_axes,
            sys._getframe(1),
            np.float64 if dtype is None else dtype,
            "box",
            {},
        )

    from loopty.ir.trace import SymArr, SymDom, TraceError, current_tracer

    tracer = current_tracer()
    if tracer is not None:
        if not raw_axes:
            if not isinstance(like, SymArr):
                raise TraceError("local(like=...) expects a kernel array")
            if like.type.domain is not None or any(like.type.ragged):
                raise TraceError("local(like=...) needs a dense array")
            axes = like.type.axes
        else:
            resolved_axes: list[Any] = []
            for axis in raw_axes:
                if _domain.index_domain(axis) is not None:
                    raise TraceError("local() needs a dense shape")
                if isinstance(axis, SymDom):
                    if axis.array.type.domain is not None:
                        raise TraceError("local() needs a dense shape")
                    resolved_axes.append(axis.size)
                else:
                    resolved_axes.append(_idx.axis_size(axis))
            axes = tuple(resolved_axes)
        sym_like: SymArr | None = None
        if like is not None:
            if isinstance(like, SymArr):
                sym_like = like
            elif dtype is None:
                dtype = (
                    like.numpy().dtype
                    if isinstance(like, Arr)
                    else np.asarray(like).dtype
                )
        if dtype is None and sym_like is None:
            dtype = np.float64
        if tracer.loops or memory != "auto":
            return tracer.scoped_temporary(
                axes,
                dtype,
                sys._getframe(1),
                like=sym_like,
                memory=memory,
                init=init,
                caller="local()",
            )
        return tracer.temporary(
            axes,
            dtype,
            sys._getframe(1),
            like=sym_like,
            init=init,
            caller="local()",
        )

    if not raw_axes:
        if isinstance(like, Arr):
            if like.is_ragged or like.domain is not None:
                raise TypeError("local(like=...) needs a dense array")
            concrete_shape = like.numpy().shape
        else:
            concrete_shape = np.asarray(like).shape
    else:
        for axis in raw_axes:
            if _domain.index_domain(axis) is not None:
                raise TypeError("local() needs a dense shape")
        concrete_shape = tuple(
            _resolve_native_axis(axis, caller="local()") for axis in raw_axes
        )

    if dtype is None:
        if like is not None:
            dtype = (
                like.numpy().dtype
                if isinstance(like, Arr)
                else np.asarray(like).dtype
            )
        else:
            dtype = np.float64

    if init is None or (
        isinstance(init, int | float | complex | np.number)
        and not isinstance(init, bool | np.bool_)
        and init == 0
    ):
        return Arr(np.zeros(concrete_shape, dtype=dtype))
    return Arr(np.full(concrete_shape, init, dtype=dtype))


def scratch(
    shape: Any = None,
    dtype: Any = None,
    *,
    like: Any = None,
    memory: str = "auto",
) -> Arr:
    """Declare a loop-scoped (or top-level) zero-initialized scratch array."""
    if memory not in ("auto", "private", "local"):
        raise ValueError(
            f"scratch memory must be 'auto', 'private' or 'local', got {memory!r}"
        )
    if shape is None and like is None:
        raise TypeError("scratch() requires shape or like")

    dtype = _resolve_local_dtype(dtype)

    from loopty.ir.trace import SymArr, SymDom, TraceError, current_tracer

    tracer = current_tracer()
    if tracer is not None:
        if shape is None:
            if not isinstance(like, SymArr):
                raise TraceError("scratch(like=...) expects a kernel array")
            if like.type.domain is not None or any(like.type.ragged):
                raise TraceError("scratch(like=...) needs a dense array")
            axes = like.type.axes
        else:
            if _domain.index_domain(shape) is not None:
                raise TraceError("scratch() needs a dense shape")
            if isinstance(shape, SymDom):
                if shape.array.type.domain is not None:
                    raise TraceError("scratch() needs a dense shape")
                axes = (shape.size,)
            else:
                raw = shape if isinstance(shape, tuple | list) else (shape,)
                resolved_axes: list[Any] = []
                for axis in raw:
                    if isinstance(axis, SymDom):
                        if axis.array.type.domain is not None:
                            raise TraceError("scratch() needs a dense shape")
                        resolved_axes.append(axis.size)
                    else:
                        resolved_axes.append(_idx.axis_size(axis))
                axes = tuple(resolved_axes)
        sym_like: SymArr | None = None
        if like is not None:
            if isinstance(like, SymArr):
                sym_like = like
            elif dtype is None:
                dtype = (
                    like.numpy().dtype
                    if isinstance(like, Arr)
                    else np.asarray(like).dtype
                )
        if dtype is None and sym_like is None:
            dtype = np.float64
        return tracer.scoped_temporary(
            axes, dtype, sys._getframe(1), like=sym_like, memory=memory
        )

    if shape is None:
        if isinstance(like, Arr):
            if like.is_ragged or like.domain is not None:
                raise TypeError("scratch(like=...) needs a dense array")
            concrete_shape = like.numpy().shape
        else:
            concrete_shape = np.asarray(like).shape
    else:
        if _domain.index_domain(shape) is not None:
            raise TypeError("scratch() needs a dense shape")
        if isinstance(shape, Dom):
            if shape.array.domain is not None:
                raise TypeError("scratch() needs a dense shape")
            concrete_shape = (int(shape.size),)
        else:
            raw = shape if isinstance(shape, tuple | list) else (shape,)
            dims: list[int] = []
            for axis in raw:
                if isinstance(axis, Dom):
                    if axis.array.domain is not None:
                        raise TypeError("scratch() needs a dense shape")
                    dims.append(int(axis.size))
                else:
                    dims.extend(Arr._concrete_shape(axis, caller="scratch()"))
            concrete_shape = tuple(dims)

    if dtype is None:
        if like is not None:
            dtype = (
                like.numpy().dtype
                if isinstance(like, Arr)
                else np.asarray(like).dtype
            )
        else:
            dtype = np.float64
    return Arr(np.zeros(concrete_shape, dtype=dtype))


def local_scratch(
    shape: Any,
    dtype: Any = float,
    *,
    init: Any = 0.0,
) -> Arr:
    """Declare a thread-private stack/private scratch buffer inside a ``@kernel``.

    When to use / Gotchas:
        - Use inside ``@kernel(non_polyhedral=True)`` (or loop-scoped bodies)
          for small per-thread workspaces (e.g. small pivots, local stencils):
          lowers to ``LIRAlloc(address_space=AddressSpace.PRIVATE)`` (stack
          array inside ``#pragma omp parallel for``, zero ``malloc``).
        - For large or dynamically sized buffers, ``emit_c`` automatically
          falls back to heap allocation to prevent stack overflow — prefer a
          compile-time constant shape for zero-``malloc`` stack residency.
        - Outside tracing, returns an ``init``-filled :class:`Arr` on NumPy.

    Example::

        buf = local_scratch((8,), Real, init=0.0)
        for k in Fin.loop(8):
            buf[k] = x[i, k]

    Evidence:
        ``ISL-decided`` in polyhedral kernels; ``verify_lir`` scope- and
        bounds-checked (``readback-checked`` in C99) in non-polyhedral LIR.
    """
    resolved = _resolve_local_dtype(dtype)
    if resolved is None:
        resolved = np.float64
    raw = shape if isinstance(shape, tuple | list) else (shape,)
    return local(raw, dtype=resolved, init=init, memory="private")


_ATOMIC_MIN_MAX_DTYPES = ("int32", "int64", "float32", "float64")
_ATOMIC_OR_DTYPES = ("int32", "int64")


def _native_atomic_update(arr: Any, idx: Any, op: str, val: Any) -> None:
    """Apply an in-place ``atomic_min`` / ``atomic_max`` / ``atomic_or`` natively."""
    name = f"atomic_{op}"
    if not isinstance(arr, Arr | np.ndarray):
        raise TypeError(
            f"{name}(arr, idx, val) expects an Arr or numpy array, got "
            f"{type(arr).__name__}"
        )
    dtype = arr.numpy().dtype if isinstance(arr, Arr) else arr.dtype
    allowed = _ATOMIC_OR_DTYPES if op == "or" else _ATOMIC_MIN_MAX_DTYPES
    if dtype.name not in allowed:
        raise TypeError(
            f"{name} supports {', '.join(allowed)} arrays, got {dtype}"
        )
    if isinstance(val, bool | np.bool_ | complex | np.complexfloating):
        raise TypeError(
            f"{name} does not support {type(val).__name__} values"
        )
    if op == "or" and isinstance(val, float | np.floating):
        raise TypeError(
            f"{name} requires an integer value, got {type(val).__name__}"
        )
    old = arr[idx]
    cast_val = dtype.type(val)
    if op == "min":
        arr[idx] = cast_val if cast_val < old else old
    elif op == "max":
        arr[idx] = cast_val if cast_val > old else old
    elif op == "or":
        arr[idx] = old | cast_val
    else:  # pragma: no cover - internal invariant
        raise ValueError(f"unknown atomic operation {op!r}")


def atomic_min(arr: Any, idx: Any, val: Any) -> None:
    """Commutative minimum update: ``arr[idx] = min(arr[idx], val)``."""
    hook = getattr(arr, "_atomic_update", None)
    if hook is not None:
        hook(idx, "min", val, sys._getframe(1))
        return
    _native_atomic_update(arr, idx, "min", val)


def atomic_max(arr: Any, idx: Any, val: Any) -> None:
    """Commutative maximum update: ``arr[idx] = max(arr[idx], val)``."""
    hook = getattr(arr, "_atomic_update", None)
    if hook is not None:
        hook(idx, "max", val, sys._getframe(1))
        return
    _native_atomic_update(arr, idx, "max", val)


def atomic_or(arr: Any, idx: Any, val: Any) -> None:
    """Commutative bitwise OR update: ``arr[idx] |= val``."""
    hook = getattr(arr, "_atomic_update", None)
    if hook is not None:
        hook(idx, "or", val, sys._getframe(1))
        return
    _native_atomic_update(arr, idx, "or", val)
