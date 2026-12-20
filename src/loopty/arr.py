"""``Arr``: the runtime array, dense or ragged, backed by numpy.

The same object serves two masters. Under plain ``python`` a kernel body runs
against real data and ``Arr`` is an ordinary array with bounds checking. Under
tracing (``loopty.trace``, wave 2) the body runs once against a symbolic proxy
with the same surface, so the body needs no variant: it iterates ``arr.dom``
rather than a ``range`` of a size name, and a ragged inner loop iterates
``arr.dom[r]``. That is the point of ``.dom``: the sizes come from the data, so
the body is closed and can be executed, while the type says where those sizes
come from. ``for box, a, b in arr.dom:`` is the loop nest ``for box in
arr.dom``, ``for a in arr.dom[box]``, ``for b in arr.dom[box, a]`` in one
line, here and in a trace alike (:class:`Dom`).

Ragged storage is a dependent sum stored flat: row ``r`` occupies
``offsets[r]:offsets[r+1]`` of a one-dimensional buffer, and the per-row count
is the difference of consecutive offsets. Indexing is ``arr[r, j]``, in the
index-type axes, never in flat addresses; the layout (``loopty.idx``) owns the
translation.

Inside a kernel a ragged array is read through the layout the kernel declares
rather than its own (:meth:`Arr.through`): the counts array its type names
bounds a row, and a declared offsets array says where a row starts, as they do
in the lowered kernel, which is handed those arrays and reads them as the
kernel has left them.

An array over a polyhedral domain (``Arr[Where[i: Fin[n], j: Fin[n], j < i],
Real]``, a ``Sigma[...]`` or a union of pieces; see :mod:`loopty.domain`) holds
the domain at its sizes, and is indexed at the domain's points and nowhere
else: a cell of the bounding box outside the triangle is not a cell of the
array, whatever the storage keeps there. It is stored in one of two layouts,
the box or the packed rows, and :meth:`Arr.cells` reads it in one order that
does not depend on which.
"""

from __future__ import annotations

import contextlib
import contextvars
import keyword
import sys
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty.domain import STORAGES, Fixed, Union, index_domain
from loopty.idx import axis_size
from loopty.term import ArrType

if TYPE_CHECKING:
    from loopty.layout import Layout

__all__ = [
    "Arr",
    "ArrSpec",
    "Dom",
    "LayoutError",
    "Ragged",
    "RaggedSpec",
    "Scratch",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "scratch",
]


#: The refusal of offsets that go down somewhere, in the words a ragged array
#: built here and a :class:`loopty.compiled.Rows` checked on a device share.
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
    from loopty.bytecode import for_targets

    try:
        return for_targets(frame.f_code, frame.f_lasti)
    except Exception:  # pragma: no cover - bytecode reading is best effort
        return None


class LayoutError(IndexError):
    """A row of a ragged array read through a layout that puts it off its buffer.

    Raised where a read follows the counts and the offsets a kernel declares,
    as the run has left them, and they put the row before the buffer or past
    its end. The contract checks them when the call starts, so only a kernel
    that writes its layout can move a row there, and its ``layout`` fact is
    refuted by the run (:func:`loopty.faithful.layout_fact`). ``array`` is the
    parameter the row was read as, when the read knows it.
    """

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

    Declares a count-free ragged (CSR) fiber axis without requiring a separate
    per-row counts array parameter. ``family`` names a shared offset family
    (or an explicit offsets parameter when ``explicit=True`` and it matches a
    parameter of the kernel); ``None`` marks an anonymous family unique to the
    array parameter.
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
    """A count-free CSR ragged fiber axis: ``Arr[Fin[n], Ragged, Real]``.

    * ``Ragged``: an anonymous ragged axis whose row starts are carried by
      :class:`~loopty.compiled.Rows` or :meth:`Arr.ragged`.
    * ``Ragged("family")``: a typed count-free ragged family token usable
      directly as an axis (``Arr[Fin[n], pairs, Real]``) or inside
      ``Ragged[pairs]``, always with ``explicit=False``.
    * ``Ragged["family"]``: a named ragged family shared across multiple
      ragged arguments (e.g. ``col`` and ``val`` sharing one CSR ``offsets``).
    * ``Ragged[starts]``: a ragged axis tied to an explicit offsets parameter
      ``starts: Arr[Fin[n + 1], Nat]`` (or preserving ``explicit=False`` when
      ``starts`` is a :class:`RaggedSpec`).
    """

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
    import pymbolic.primitives as prim

    if isinstance(axis, bool | np.bool_):
        return False
    if isinstance(axis, int | np.integer):
        return True
    if isinstance(axis, prim.Variable):
        return True
    if isinstance(axis, prim.Sum | prim.Product):
        return all(_is_bare_dim_expr(child) for child in axis.children)
    if isinstance(axis, prim.FloorDiv | prim.Remainder):
        return _is_bare_dim_expr(axis.numerator) and _is_bare_dim_expr(axis.denominator)
    return False


def _normalize_axis(axis: Any) -> Any:
    """Normalize bare dimension shorthand in ``Arr[...]`` to ``Fin[...]``.

    Explicit index types (``Fin[...]``, ``Distinct[...]``), ragged specs
    (``Ragged``, ``Ragged("fam")``, ``Ragged[starts]``), and polyhedral/union
    domains (``Where[...]``, ``Sigma[...]``, ``Union``, ``SumType``) are kept
    unchanged. Non-dimension values (``bool``, builtins, undefined constructor
    subscripts, etc.) are left untouched so downstream validation reports its
    exact diagnostic.
    """
    from lanky.prelude import Fin as LankyFin
    from lanky.prelude import FinType, SumType

    from loopty.domain import Polyhedron

    if (
        axis is Ragged
        or isinstance(axis, FinType | RaggedSpec | Polyhedron | Union | SumType)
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
    """The written form ``Arr[Fin[n], Fin[cnt], Real]`` of an array type.

    Annotations are evaluated, not parsed, so ``Arr[...]`` has to produce an
    object. This is that object: the axes as written (index types, ragged specs,
    or terms) and the element sort. Turning it into an
    :class:`~loopty.term.ArrType`, which needs to know which axes are ragged,
    is the tracer's job, because raggedness is visible only once the axis names
    are matched against the other parameters.
    """

    axes: tuple[Any, ...]
    dtype: Any
    layout: Layout | None = None
    #: Written ``Scratch[...]``: the kernel's own array, which no caller passes.
    scratch: bool = False

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArrSpec):
            return NotImplemented
        from lanky.terms import structurally_equal

        return (
            self.scratch == other.scratch
            and self.layout == other.layout
            and structurally_equal(self.dtype, other.dtype)
            and structurally_equal(self.axes, other.axes)
        )

    def __hash__(self) -> int:
        return hash((self.axes, self.dtype, self.layout, self.scratch))

    def __repr__(self) -> str:
        inner = ", ".join(repr(a) for a in (*self.axes, self.dtype))
        if self.layout is not None:
            inner += f", {self.layout.name}"
        return f"{'Scratch' if self.scratch else 'Arr'}[{inner}]"


#: Deprecation message emitted whenever parameter-level ``Scratch[...]`` is used.
SCRATCH_DEPRECATION_MESSAGE = (
    "Scratch[...] in kernel parameters is deprecated; declare kernel-local "
    "arrays in the body instead as `name: Arr[...]`."
)

_SUPPRESS_SCRATCH_DEPRECATION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "loopty_suppress_scratch_deprecation", default=False
)


@contextlib.contextmanager
def _suppress_scratch_deprecation() -> Iterator[None]:
    """Suppress duplicate ``Scratch[...]`` warnings during postponed annotation eval."""
    token = _SUPPRESS_SCRATCH_DEPRECATION.set(True)
    try:
        yield
    finally:
        _SUPPRESS_SCRATCH_DEPRECATION.reset(token)


def _user_warning_stacklevel() -> int:
    """Stacklevel pointing at the first user frame outside loopty/lanky internals."""
    frame = sys._getframe(1)
    level = 1
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        filename = frame.f_code.co_filename
        if (
            not isinstance(module, str)
            or (
                not module.startswith("loopty.")
                and module != "loopty"
                and not module.startswith("lanky.")
                and module != "lanky"
                and filename != "<string>"
            )
        ):
            return level
        frame = frame.f_back
        level += 1
    return 2


class Scratch:
    """Deprecated parameter-level scratch annotation: ``s: Scratch[Where[...], Real]``.

    .. deprecated::
        ``Scratch[...]`` in kernel parameters is deprecated; declare
        kernel-local arrays directly in the kernel body instead as
        ``s: Arr[Where[...], Real]`` (keeping the function signature I/O-only).

    Read: "s is the kernel's scratch". It is written as an array parameter is,
    and the body stores and reads it as any array; no caller passes it. A
    native call makes it, over its declared domain, and the term keeps it
    among the arrays the kernel makes (:attr:`loopty.term.Term.temporaries`),
    so a compiled schedule declares it, ``contract`` may keep it in the
    cells live at once, and the run compares the kernel's outputs only.
    """

    def __class_getitem__(cls, item: Any) -> ArrSpec:
        """``Scratch[Fin[n], ..., Real]``, as ``Arr[...]`` is written."""
        from dataclasses import replace

        if not _SUPPRESS_SCRATCH_DEPRECATION.get():
            warnings.warn(
                SCRATCH_DEPRECATION_MESSAGE,
                DeprecationWarning,
                stacklevel=_user_warning_stacklevel(),
            )
        return replace(Arr[item], scratch=True)


class Dom:
    """The iteration domain of one axis of an array.

    ``arr.dom`` is the outer axis; ``arr.dom[i]`` is the fiber over ``i``, which
    for a ragged array has a different extent for each ``i``, and
    ``arr.dom[i, j]`` is ``arr.dom[i][j]``. Iterating yields
    the concrete indices; under tracing the symbolic counterpart yields a single
    generic point and pushes the bound onto the enclosing isl domain.

    A ``for`` that unpacks each point into several names, ``for box, a, b in
    R.dom:``, is the loops over the axes from this one on, one per name, each
    over the fiber of the ones before it: it yields ``(box, a, b)`` in the
    order the nested loops visit them. The names are read off the ``for``
    (:func:`loopty.bytecode.for_targets`), so ``for box in R.dom`` still
    yields one index.
    """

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
        """The extent of this axis, given the fixed prefix.

        Over a domain, the bound of the axis's binder at the prefix, which is
        what the traced ``.size`` is too; the points it runs over may be
        fewer, and ``len`` counts those.
        """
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

    def _points(self, depth: int) -> Iterator[tuple[int, ...]]:
        """The points of the next ``depth`` axes, in the order nested loops visit."""
        for index in self.array._fiber(self.prefix):
            if depth == 1:
                yield (index,)
                continue
            for rest in self[index]._points(depth - 1):
                yield (index, *rest)

    def __getitem__(self, index: int | tuple[int, ...]) -> Dom:
        """The fiber over ``index``: the domain of the next axis.

        A tuple fixes one axis per entry, the way ``arr[r, j]`` indexes a cell,
        so ``a.dom[r, i]`` is ``a.dom[r][i]``.
        """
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
            # a trace (see loopty.domain); a piece of a union has to exist.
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


class Arr:
    """A dense or ragged array over numpy.

    Build one with :meth:`zeros`, :meth:`from_numpy`, or :meth:`ragged`. A dense
    array wraps an ``ndarray`` of the same shape; a ragged array wraps a flat
    values buffer plus an offsets array of length ``nrows + 1``, so that row
    ``r`` is ``values[offsets[r]:offsets[r+1]]``. An array over a polyhedral
    domain is built with :meth:`zeros` or :meth:`from_cells` from the domain
    and its sizes, and wraps the buffer of its layout (see
    :mod:`loopty.domain`).
    """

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
        cls, shape: Any, dtype: Any = np.float64, *,
        storage: str | Layout = "box", **sizes: int
    ) -> Arr:
        """An array of zeros over ``shape``.

        ``shape`` is an index type or a tuple of them: ``Arr.zeros(Fin[4])`` and
        ``Arr.zeros((Fin[3], 4))`` both work, as does a plain int. It may also
        be a polyhedral domain, ``Where[...]``, ``Sigma[...]`` or a union such
        as ``Fin[2] + Fin[3]``, with a value for every size it names and the
        layout to store it in: ``Arr.zeros(triangle, n=4, storage="packed")``.
        A kernel's declared domain is ``kernel.arg_types[name].domain``.

        At kernel entry a dense shape of fixed dimensions or argument extents
        declares a per-call temporary. Its zero writes belong to the term.

        In a program's body it makes an array of the program's own, a
        temporary of its term with the given shape and storage. A size is a
        number or a size of an array the program is passed,
        ``Arr.zeros(TRIANGLE, n=x.dom.size)``, which is ``x``'s length
        natively too (see :mod:`loopty.compose`).
        """
        from loopty.specialize import DType, resolve_dtype

        if isinstance(dtype, DType):
            from loopty.contract import native_storage

            resolved = resolve_dtype(dtype)
            dtype = native_storage(resolved) or resolved

        from loopty.compose import current_recorder

        recorder = current_recorder()
        if recorder is not None:
            return recorder.declare(shape, sys._getframe(1), dtype, storage, sizes)
        from loopty.trace import current_tracer

        tracer = current_tracer()
        if tracer is not None:
            if sizes or storage != "box" or index_domain(shape) is not None:
                from loopty.trace import TraceError

                raise TraceError("kernel-local Arr.zeros needs a dense shape")
            axes = shape if isinstance(shape, tuple | list) else (shape,)
            return tracer.temporary(
                tuple(axis_size(axis) for axis in axes), dtype, sys._getframe(1)
            )
        domain = index_domain(shape)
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
        """An array over a domain holding ``values`` at its points.

        ``values`` are in the order of :meth:`cells`, the domain's points in
        lexicographic order (a union's pieces one after another), whatever the
        layout: the same values give the same array boxed or packed.
        """
        found = index_domain(domain)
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
        from loopty.layout import Layout

        declared = index_domain(domain)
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
        """An array of zeros laid out as ``other`` is.

        Dense or ragged as ``other`` is, with its own copy of the offsets, or
        over ``other``'s domain in its storage, and of ``other``'s dtype unless
        ``dtype`` says otherwise.

        At kernel entry a dense argument can supply a temporary's shape and
        dtype. Pass an explicit dtype to choose the storage independently.

        This is how a program makes an array of its own, an intermediate that
        one kernel writes and the next reads. Inside a
        :class:`~loopty.kernel.Program` whose term is being built, ``other``
        is a placeholder (:class:`loopty.compose.ProgramValue`), and what comes
        back is the placeholder of a new array, which the program's term keeps
        as a temporary, zeroed where it is made. Its element sort there is the
        one the kernels it is passed to declare, stored as the lowering stores
        it. The native array has to hold what that one holds, or one run
        truncates, rounds or drops what the other keeps
        (:func:`loopty.contract.native_storage`): a ``dtype`` given is checked
        when the term is built, and one left to ``other`` when the compiled
        program is run (:func:`loopty.contract.inherited_storage`).
        """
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
        """A ragged array from per-row counts ``cnt`` or CSR row ``offsets``.

        With ``cnt``: ``offsets`` are the exclusive prefix sums of ``cnt``
        (``offsets[0] == 0`` and ``offsets[r+1] == offsets[r] + cnt[r]``).
        With ``offsets=...``: the CSR offsets are used directly without needing
        a counts array. ``values`` is the flat buffer; omit it for zeros.
        """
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
    def _concrete_shape(shape: Any) -> tuple[int, ...]:
        axes = shape if isinstance(shape, tuple | list) else (shape,)
        sizes = []
        for axis in axes:
            size = axis_size(axis)
            if not isinstance(size, int | np.integer):
                raise TypeError(
                    f"cannot allocate an array with symbolic axis {axis!r}; "
                    "sizes come from data at run time"
                )
            sizes.append(int(size))
        return tuple(sizes)

    # -- the written type ------------------------------------------------

    def __class_getitem__(cls, item: Any) -> ArrSpec:
        """``Arr[Fin[n], ..., Real]`` or ``Arr[n, m, Real]``: axes, then sort."""
        from loopty.layout import Layout

        parts = item if isinstance(item, tuple) else (item,)
        if parts and isinstance(parts[-1], Layout):
            if len(parts) != 3 or index_domain(parts[0]) is None:
                raise TypeError(
                    "a declared layout is written Arr[domain, dtype, layout]"
                )
            return ArrSpec((parts[0],), parts[1], parts[2])
        if len(parts) < 1:
            raise TypeError("Arr[...] needs at least an element type")
        axes = tuple(_normalize_axis(axis) for axis in parts[:-1])
        return ArrSpec(axes=axes, dtype=parts[-1])

    # -- the declared layout ------------------------------------------------

    def through(
        self, counts: Any = None, offsets: Any = None, name: str | None = None
    ) -> Arr:
        """This ragged array, read through the layout a kernel declares.

        ``counts`` and ``offsets`` are the arguments a kernel declares beside
        it, ``cnt`` and ``off`` for ``val: Arr[Fin[n], Fin[cnt], Real]`` (see
        :func:`loopty.term.declared_layout`), either one ``None`` when the
        kernel declares no such parameter. The result shares this array's
        buffers and reads those arrays at every use: row ``r`` is
        ``counts[r]`` long, or ``offsets[r + 1] - offsets[r]`` without counts,
        and ``[r, j]`` is the cell ``offsets[r] + j`` of the flat buffer. Where
        one is ``None`` this array's own offsets stand in.

        That is what the lowered kernel does: it is handed those arrays as
        arguments, runs a loop over ``val.dom[r]`` to the count it reads from
        them once per row, and indexes ``val[off[r] + j]`` with ``off`` as the
        kernel has left it. So a native run that reads the same arrays gives a
        kernel that writes its counts or its offsets the meaning the compiled
        run gives it, where the array's own layout gave it another. The
        contract checks that the two layouts agree on entry
        (:func:`loopty.contract.ragged_arguments`); after that the declared one
        is the one both runs follow.

        The number of rows stays this array's own, and every read is still
        checked: a column against the length of its row, and the cell it lands
        on against the flat buffer, since offsets a kernel has rewritten can
        point anywhere: a row there is a :class:`LayoutError`, which names
        the parameter the array is read as, ``name``, when it is given.
        """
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
        """This array with another buffer of the same shape, as its own layout.

        A ragged view keeps its offsets and drops a declared layout it was
        read through; an array over a domain keeps its domain and its storage.
        """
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
        """The ``(counts, offsets)`` this array is read through, if any.

        ``None`` for an array that follows its own offsets; see
        :meth:`through`.
        """
        return self._layout

    def _row_start(self, row: int) -> int:
        """Where row ``row`` starts in the flat buffer, by the layout followed."""
        declared = None if self._layout is None else self._layout[1]
        if declared is not None:
            return int(_flat(declared)[row])
        assert self._offsets is not None
        return int(self._offsets[row])

    def _row_length(self, row: int) -> int:
        """How many entries row ``row`` has, by the layout followed.

        Never negative: a count a kernel has made negative, or offsets it has
        made decrease, give a loop over the row no iterations, as they give the
        compiled ``for (j = 0; j < len; ++j)``.
        """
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
        """The values at the domain's points, in lexicographic order.

        The order of :meth:`loopty.domain.Fixed.points`, the same whichever
        layout the array is stored in, so two arrays over one domain are
        compared by comparing these. A dense or ragged array has no domain.
        """
        if self._domain is None:
            raise TypeError("only an array over a domain has cells in its order")
        return self._domain.gather(self._values, self._storage or "box")

    def stored(self, storage: str | Layout, layout: Fixed | None = None) -> np.ndarray:
        """This array's values in the buffer of ``storage``: its own, or a copy.

        ``layout`` is the domain at sizes whose box or table of rows the buffer
        follows, this array's own by default. A compiled run passes the
        declared domain at the call's sizes, which has the same points (the
        contract saw to that) and may still have another box: the same
        triangle written ``Sigma[a: Fin[n], Fin[a]]`` spans ``n x (n - 1)``.
        The buffer is the array's own only when both its layout and its
        storage are the ones asked for.
        """
        if self._domain is None:
            raise TypeError("only an array over a domain has a layout to choose")
        layout = self._domain if layout is None else layout
        if storage == self._storage and layout.same_layout(self._domain, storage):
            return self._values
        return layout.scatter(self.cells(), _storage(storage))

    def load(
        self, storage: str | Layout, buffer: Any, layout: Fixed | None = None
    ) -> None:
        """Write into this array what a buffer of ``storage`` holds at the points.

        ``layout`` is the domain at sizes the buffer follows, as in
        :meth:`stored`; the values are read from it at the points and written
        into this array's own layout.
        """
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
        """Dense shape; for a ragged array, ``(nrows, max_count)``.

        The second entry of a ragged shape is only an envelope. The exact bound
        of row ``r`` is ``counts[r]``, which is what ``dom[r]`` iterates and what
        the type records. An array over a domain has the shape of the buffer
        its layout keeps: the box, or the number of its points.
        """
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
        """The array's type, with concrete sizes.

        A runtime array knows its sizes, so the axes are ints and a ragged
        second axis carries the tuple of counts. A traced array instead names
        the counts array as the axis, which is the form ``lower`` needs. An
        array over a domain has the domain as it was written.
        """
        if self._domain is not None:
            return ArrType(
                axes=(), dtype=self.dtype, ragged=(), domain=self._domain.domain
            )
        if self._offsets is None:
            return ArrType(
                axes=self.shape,
                dtype=self.dtype,
                ragged=(False,) * self._values.ndim,
            )
        counts = tuple(int(c) for c in self.counts)
        return ArrType(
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
        """``key``, once it is known to hold no negative integer index.

        numpy reads ``x[-1]`` as the last cell, and a dense array would inherit
        that for free if it handed the key straight on. It must not: ``Fin[n]``
        has no negative points, the typing rules state every access over the
        index type and not over numpy's wraparound, and the generated C reads
        ``x[-1]`` as the cell in front of the buffer. A native run that wrapped
        would therefore agree with nothing the ledger says, so the index is
        refused with an ``IndexError``, the same exception numpy raises at the
        other end.
        """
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
        if self._domain is not None and isinstance(self._domain.domain, Union):
            return self._domain.domain.axes_at(prefix)
        return self.ndim

    def _domain_address(self, key: Any) -> Any:
        """Where the point ``key`` is stored, once it is known to be a point.

        An index tuple of every axis, each an integer, and a point of the
        domain: a cell of the box outside the domain is refused with an
        ``IndexError``, the exception an index out of range raises, since the
        type says the array has no such cell.
        """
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
    """``storage``, once it is known to be a layout; see :mod:`loopty.domain`."""
    from loopty.layout import Layout

    if not isinstance(storage, Layout) and storage not in STORAGES:
        raise ValueError(
            f"an array over a domain is stored {' or '.join(map(repr, STORAGES))}, "
            f"not {storage!r}"
        )
    return storage


def _flat(value: Any) -> np.ndarray:
    """The elements of a counts or offsets argument, as one flat array.

    The buffer itself, not a copy and not through the argument's own
    ``__getitem__``: the layout is read as the kernel has left it, and a
    masking view's answer of zero under a false guard is for the body's reads,
    not for the row a read lands in.
    """
    if isinstance(value, Arr):
        value = value.numpy()
    return np.asarray(value).reshape(-1)


def scratch(
    shape: Any = None,
    dtype: Any = None,
    *,
    like: Any = None,
    memory: str = "auto",
) -> Arr:
    """Declare a loop-scoped (or top-level) zero-initialized scratch array.

    Inside a ``@kernel`` loop, ``scratch(...)`` allocates a fresh per-iteration
    dense array without adding dummy global arguments to the kernel signature.
    Distinct iterations of enclosing loops carry zero dependence through the
    scratch array, so outer loops can be parallelized immediately.

    For top-level kernel-local arrays whose lifetime spans the whole kernel
    (including polyhedral ``Where[...]`` domains, ragged axes, ``Layout``, and
    schedules like ``Schedule.contract``), prefer a body-level declaration
    ``name: Arr[...]`` at the top of the kernel body instead; use
    ``scratch(...)`` inside loops for per-iteration scoped temporaries.

    Args:
        shape: Dense shape as an ``int``, symbolic extent (e.g.
            ``out.dom[ti].size``), :class:`Dom` (e.g. ``out.dom[ti]``),
            ``Fin[n]``, or a tuple/list of them. May be omitted when ``like``
            is given.
        dtype: Element type (numpy dtype/scalar type, lanky sort such as
            ``Real``/``Complex``, or :class:`~loopty.specialize.DType`).
            Inferred from ``like`` when omitted, or ``np.float64`` otherwise.
        like: Optional array to inherit ``dtype`` (and ``shape`` if omitted)
            from.
        memory: Target memory preference: ``"auto"``, ``"private"``, or
            ``"local"`` (OpenCL work-group local memory).

    Returns:
        Natively, a dense zero-initialized :class:`Arr`. During tracing, a
        scoped symbolic array proxy bound to the enclosing loop nest.
    """
    if memory not in ("auto", "private", "local"):
        raise ValueError(
            f"scratch memory must be 'auto', 'private' or 'local', got {memory!r}"
        )
    if shape is None and like is None:
        raise TypeError("scratch() requires shape or like")

    from loopty.contract import native_storage
    from loopty.specialize import DType, resolve_dtype

    if isinstance(dtype, DType):
        dtype = resolve_dtype(dtype)
    if dtype is not None:
        resolved = native_storage(dtype)
        if resolved is not None:
            dtype = resolved

    from loopty.trace import SymArr, SymDom, TraceError, current_tracer

    tracer = current_tracer()
    if tracer is not None:
        if shape is None:
            if not isinstance(like, SymArr):
                raise TraceError("scratch(like=...) expects a kernel array")
            if like.type.domain is not None or any(like.type.ragged):
                raise TraceError("scratch(like=...) needs a dense array")
            axes = like.type.axes
        else:
            if index_domain(shape) is not None:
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
                        resolved_axes.append(axis_size(axis))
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
        if index_domain(shape) is not None:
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
                    dims.extend(Arr._concrete_shape(axis))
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
    """Commutative minimum update: ``arr[idx] = min(arr[idx], val)``.

    Supports ``int32``, ``int64``, ``float32``, and ``float64`` arrays across
    native execution, C/OpenMP (``Schedule.atomic`` + ``Schedule.parallel``),
    and OpenCL (``Schedule.atomic`` + ``Schedule.parallel_for``).
    """
    hook = getattr(arr, "_atomic_update", None)
    if hook is not None:
        hook(idx, "min", val, sys._getframe(1))
        return
    _native_atomic_update(arr, idx, "min", val)


def atomic_max(arr: Any, idx: Any, val: Any) -> None:
    """Commutative maximum update: ``arr[idx] = max(arr[idx], val)``.

    Supports ``int32``, ``int64``, ``float32``, and ``float64`` arrays across
    native execution, C/OpenMP (``Schedule.atomic`` + ``Schedule.parallel``),
    and OpenCL (``Schedule.atomic`` + ``Schedule.parallel_for``).
    """
    hook = getattr(arr, "_atomic_update", None)
    if hook is not None:
        hook(idx, "max", val, sys._getframe(1))
        return
    _native_atomic_update(arr, idx, "max", val)


def atomic_or(arr: Any, idx: Any, val: Any) -> None:
    """Commutative bitwise OR update: ``arr[idx] |= val``.

    Supports ``int32`` and ``int64`` arrays across native execution, C/OpenMP
    (``Schedule.atomic`` + ``Schedule.parallel``), and OpenCL
    (``Schedule.atomic`` + ``Schedule.parallel_for``).
    """
    hook = getattr(arr, "_atomic_update", None)
    if hook is not None:
        hook(idx, "or", val, sys._getframe(1))
        return
    _native_atomic_update(arr, idx, "or", val)
