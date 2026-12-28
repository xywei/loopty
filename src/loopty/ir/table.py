"""Constant tables: values a kernel reads that are known when it is compiled."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral
from typing import Any

import numpy as np
from lanky.prelude import FinType
from lanky.terms import Var

from loopty.ir.expr import EXPR_NODE_TYPES

__all__ = ["Table", "table", "table_type"]


class Table:
    """A constant table a kernel reads; see :func:`table` and the module."""

    __slots__ = ("_array", "_index_sort", "_values", "_words")

    def __init__(self, values: Any, dtype: Any = None, *, sort: Any = None) -> None:
        from loopty.ir.arr import Arr

        array = np.array(values, dtype=dtype, copy=True)
        if array.ndim == 0:
            raise ValueError(
                f"a table has at least one axis, and {values!r} has none; a "
                "single number is written in the kernel as it is"
            )
        if array.size == 0:
            raise ValueError(f"a table has at least one value, and {values!r} has none")
        if array.dtype.kind not in "biufc":
            raise TypeError(
                f"a table holds numbers, and {values!r} holds {array.dtype}"
            )
        if array.dtype.kind in "fc" and array.dtype not in _COMPILED_FLOATS:
            raise TypeError(
                f"a table is held in a type the compiled kernel has, and "
                f"{array.dtype} is none: C and OpenCL C have float32 and "
                "float64, and complex64 and complex128. Pass dtype=np.float32 "
                "or dtype=np.float64"
            )
        if sort is not None:
            if (
                not isinstance(sort, FinType) or not isinstance(sort.bound, Integral)
                or array.dtype.kind not in "iu"
            ):
                raise TypeError("a table's index sort must be a fixed Fin of integers")
            low, high = int(array.min()), int(array.max())
            if low < 0 or high >= int(sort.bound):
                raise ValueError(
                    f"table values range from {low} to {high}, outside {sort}"
                )
        self._index_sort = sort
        self._values = _frozen(array)
        self._array = Arr(self._values)
        self._words: np.ndarray | None = None
        if array.dtype.kind in "fc" and not np.isfinite(array).all():
            word = np.dtype(f"u{array.real.dtype.itemsize}")
            shape = (*array.shape, 2) if array.dtype.kind == "c" else array.shape
            self._words = self._values.view(word).reshape(shape)


    @property
    def values(self) -> np.ndarray:
        """The values, a numpy array that cannot be made writeable."""
        return self._values

    @property
    def words(self) -> np.ndarray | None:
        """The immutable IEEE words of a table with non-finite values."""
        return self._words

    def numpy(self) -> np.ndarray:
        """The values, read-only, as :meth:`loopty.Arr.numpy` gives an array's."""
        return self._values

    @property
    def dtype(self) -> np.dtype:
        """The dtype of the values, which the kernel reads them in."""
        return self._values.dtype

    @property
    def index_sort(self) -> Any:
        """The finite index sort verified when the table was declared."""
        return self._index_sort

    @property
    def shape(self) -> tuple[int, ...]:
        """The extent of each axis."""
        return self._values.shape

    @property
    def ndim(self) -> int:
        """The number of axes."""
        return self._values.ndim

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        sort = f", sort={self.index_sort}" if self.index_sort is not None else ""
        return f"table({self._values.tolist()!r}, dtype=np.{self.dtype.name}{sort})"


    @property
    def dom(self) -> Any:
        """The points of the table's first axis, as an array's ``.dom`` is."""
        proxy = _traced(self)
        return self._array.dom if proxy is None else proxy.dom

    def __getitem__(self, key: Any) -> Any:
        """The value at ``key``, natively; an access of the table, when traced."""
        proxy = _traced(self)
        if proxy is not None:
            return proxy[key]
        parts = key if isinstance(key, tuple) else (key,)
        if any(isinstance(part, EXPR_NODE_TYPES) for part in parts):
            from loopty.ir.trace import _table_name

            if len(parts) != self.ndim:
                raise IndexError(
                    f"a symbolic cell of this table needs {self.ndim} indices"
                )
            stem = _table_name(self, sys._getframe(1)) or "table"
            tables = _ANNOTATION_TABLES.get()
            if tables is not None:
                for name, table in tables.items():
                    if table is self:
                        return Var(name)[key]
                name = stem
                count = 0
                while name in tables:
                    count += 1
                    name = f"{stem}_table_{count}"
                tables[name] = self
                stem = name
            return Var(stem)[key]
        if 0 < len(parts) < self.ndim and all(
            isinstance(part, int | np.integer) and not isinstance(part, bool | np.bool_)
            for part in parts
        ):
            # A row, PHI[q], which a kernel the body calls takes as an array
            # (loopty.ir.calls): a view of the values, which nothing can write.
            from loopty.ir.arr import Arr

            if any(part < 0 for part in parts):
                raise IndexError(
                    f"index {key!r} of a table is negative: an index is a "
                    "point of the table's axis, and is never counted from "
                    "the end"
                )
            return Arr(self._values[key])
        if not (
            isinstance(key, tuple)
            and len(key) == self.ndim
            or (not isinstance(key, tuple) and self.ndim == 1)
        ):
            raise IndexError(
                f"a table of {self.ndim} axes is read one value at a time, with "
                f"{self.ndim} indices, such as W[q] or PHI[q, j], or a row at a "
                "time, PHI[q], which a kernel it calls takes as an array: a "
                "kernel computes cell by cell"
            )
        return self._array[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        raise TypeError(
            f"{self!r} is a constant table: its values are part of the "
            "kernel's code, and nothing writes them. Pass an array the kernel "
            "may write instead"
        )


def table(values: Any, dtype: Any = None, *, sort: Any = None) -> Table:
    """A constant table of ``values``, a kernel reads; see :mod:`loopty.ir.table`."""
    return Table(values, dtype, sort=sort)


_ANNOTATION_TABLES: ContextVar[dict[str, Table] | None] = ContextVar(
    "loopty_annotation_tables", default=None
)


@contextmanager
def annotation_tables():
    """Collect the constant tables read by one symbolic annotation evaluation."""
    tables: dict[str, Table] = {}
    token = _ANNOTATION_TABLES.set(tables)
    try:
        yield tables
    finally:
        _ANNOTATION_TABLES.reset(token)


#: The floating and complex dtypes a table may be held in: those C and OpenCL
_COMPILED_FLOATS = frozenset(
    np.dtype(t) for t in (np.float32, np.float64, np.complex64, np.complex128)
)


def _frozen(array: np.ndarray) -> np.ndarray:
    """``array``'s values in an array no one can make writeable again."""
    contiguous = np.ascontiguousarray(array)
    return np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype).reshape(
        contiguous.shape
    )


def passed_message(param: str, value: Table) -> str:
    """Why a table is refused as an argument, with the fix: pass its values."""
    return (
        f"the argument {param} is a constant table of shape {value.shape}: a "
        "table is part of the kernel's code, read in the body by the name it "
        "is declared by (W[q]), and is not passed to a kernel. To pass the same "
        "values, pass an array of them, Arr.from_numpy(W.values.copy()) for a "
        "table W"
    )


def table_type(values: Table, *, for_indices: bool = False) -> Any:
    """The :class:`loopty.ir.term.ArrType` a table is read by: its shape, its dtype."""
    from loopty.ir.term import ArrType

    return ArrType(
        axes=tuple(int(extent) for extent in values.shape),
        dtype=(
            values.index_sort if for_indices and values.index_sort is not None
            else values.dtype.type
        ),
        ragged=(False,) * values.ndim,
    )


def _traced(table: Table) -> Any:
    """The tracer's proxy for ``table`` while a body is traced, else ``None``."""
    import sys

    from loopty.ir.trace import current_tracer

    tracer = current_tracer()
    if tracer is None:
        return None
    return tracer.table(table, sys._getframe(2))
