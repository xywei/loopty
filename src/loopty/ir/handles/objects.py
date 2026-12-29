"""Array, expression, statement, and multi-target handle types."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

from loopty.ir.handles.expressions import Loop
from loopty.ir.handles.index import Handle, SumsKey, _Index, _joined

if TYPE_CHECKING:
    from loopty.ir.term import Binder, Term


class _Several:
    """One name that names several things of a kind, until it is indexed."""

    def __init__(self, index: _Index, path: str, kind: str, items: Sequence[Any]):
        self._index = index
        self._path = path
        self._kind = kind
        self._items = tuple(items)

    def __getitem__(self, position: int) -> Any:
        if isinstance(position, bool) or not isinstance(position, int):
            raise TypeError(f"{self._path}[...] takes a whole number, not {position!r}")
        if not -len(self._items) <= position < len(self._items):
            raise IndexError(
                f"{self._path}[{position}]: {self._path} names "
                f"{len(self._items)} {self._kind}s, {self._path}[0] to "
                f"{self._path}[{len(self._items) - 1}]"
            )
        return self._items[position]

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._items)

    @property
    def lanes(self) -> bool:
        """Whether these are the loops over the axis of a ``batch``.

        Each nest has one, and they are one loop to a user: a step that may take
        them one after the other takes them all.
        """
        return self._kind == "loop" and all(
            item.binder is not None and getattr(item.binder, "lanes", False)
            for item in self._items
        )

    def _part_of_each(self, part: str) -> _Several:
        if not self.lanes:
            raise AttributeError(f"{self.message}, such as {self._path}[0].{part}")
        path = f"{self._path}.{part}"
        items = [getattr(item, part) for item in self._items]
        return _Several(self._index, path, self._kind, items)

    @property
    def outer(self) -> _Several:
        """The outer loops that a split of each of these makes."""
        return self._part_of_each("outer")

    @property
    def inner(self) -> _Several:
        """The inner loops that a split of each of these makes."""
        return self._part_of_each("inner")

    @property
    def message(self) -> str:
        """Why the name alone is refused, naming each of the things."""
        listed = [
            f"{self._path}[{position}] at {item.where}"
            if item.where
            else f"{self._path}[{position}]"
            for position, item in enumerate(self._items)
        ]
        return (
            f"{self._path} names {len(self._items)} {self._kind}s, "
            f"{_joined(listed)}; name one"
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(self.message)

    def __repr__(self) -> str:
        return self._path

    def __dir__(self) -> list[str]:
        return []


class Array(Handle):
    """An array: a parameter, an array a program makes, or a call's argument."""

    def __init__(
        self, index: _Index, labels: tuple[str, ...], param: str, name: str
    ) -> None:
        super().__init__(index)
        self._labels = labels
        self._param = param
        self._name = name

    def _key(self) -> tuple:
        return (self._labels, self._param)

    @property
    def name(self) -> str:
        """The term's array this is."""
        return self._name

    @property
    def path(self) -> str:
        return self._index.array_path(self._labels, self._param)

    @property
    def where(self) -> str:
        if self._labels:
            site = self._index.sites.get(self._labels)
            return "" if site is None else site.where
        return getattr(self._index.root, "where", "") or self._index.term.where

    def call(self, function: Any, *, reading: Array | None = None) -> Expression:
        """Select one call of a loopty.math function in this array's writer."""
        from loopty import math

        name = getattr(function, "__name__", None)
        if name not in math.FUNCTIONS or getattr(math, name, None) is not function:
            raise TypeError(f"{self}.call expects a function from loopty.math")
        return Expression(self, name, reading)

    def read(self, source: Array) -> Expression:
        """Select one subscript of source in this array's writer."""
        return Expression(self, None, source)

    @property
    def writes(self) -> tuple[Statement, ...]:
        """The statements writing this array, in source order within its scope."""
        term = self._index.term
        scoped = _call_statements(term, self._labels) if self._labels else None
        stmts = [
            stmt for stmt in term.stmts
            if stmt.assignee.array == self.name
            and (scoped is None or stmt.id in scoped)
        ]
        return tuple(Statement(self, stmt, pos) for pos, stmt in enumerate(stmts))

    @property
    def loops(self) -> _ArrayNames:
        """The loops of the statements that store this array: ``f.o.loops.h``."""
        return _ArrayNames(self, "loop")

    @property
    def sums(self) -> _ArrayNames:
        """The sums in what this array's statements store: ``f.o.sums.j``."""
        return _ArrayNames(self, "sum")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        loops, sums = array_binders(self, name)
        if loops and sums:
            raise AttributeError(
                f"{self.path}.{name} names a loop and a sum of the statements that "
                f"store {self.path}; write {self.path}.loops.{name} or "
                f"{self.path}.sums.{name}"
            )
        if loops:
            return _loop_or_several(self, name, loops)
        if sums:
            return Loop(self._index, SumsKey(self._labels, self._param, name))
        if name == "zeros":
            # what Schedule.nest prints a loop the program zeroes it in by,
            # where a read sees the zeros, which a schedule keeps only then
            # (Schedule._drop_unseen_zeros, #290)
            raise AttributeError(
                f"{self.path}.zeros, the loops the program zeroes {self.path} in, "
                "are no line's, and no step names them: a schedule runs without "
                "them where no read sees the zeros, and otherwise they take the "
                f"tag of the loop that stores {self.path}"
            )
        names = array_binder_names(self)
        listed = (
            f"; the loops and sums of the statements that store it are "
            f"{_joined(names)}"
            if names
            else ""
        )
        raise AttributeError(
            f"{self.path} is an array, which has no loop or sum named {name}; a "
            f"step that takes an array takes {self.path} itself{listed}"
        )


def _array_statements(array: Array) -> list[Any]:
    """The statements that store ``array``, in the order of the term."""
    term = array._index.term
    scoped = _call_statements(term, array._labels) if array._labels else None
    return [
        stmt
        for stmt in term.stmts
        if stmt.assignee.array == array.name
        and (scoped is None or stmt.id in scoped)
        and not stmt.id.endswith(".zeros")
    ]


def _sum_binders_by_statement(index: _Index) -> dict[str, list[Binder]]:
    """Each statement's sum binders, outermost first, as the source wrote them."""
    from loopty.backends.lower import reductions_of

    pending: dict[tuple[tuple[str, ...], str], list[Binder]] = {}
    for binder in index.binders:
        if binder.sum:
            pending.setdefault((binder.scope, binder.name), []).append(binder)
    taken: dict[tuple[tuple[str, ...], str], int] = {}
    scopes: dict[str, tuple[str, ...]] = {}
    for site in index.term.scopes:
        for stmt_id in site.statements:
            scopes[stmt_id] = (site.call,)
    out: dict[str, list[Binder]] = {}
    for stmt in index.term.stmts:
        scope_ = scopes.get(stmt.id, ())
        for reduction in reductions_of(stmt.expr):
            for iname in reduction.inames:
                key = (scope_, iname)
                same = pending.get(key, [])
                position = taken.get(key, 0)
                if position < len(same):
                    out.setdefault(stmt.id, []).append(same[position])
                    taken[key] = position + 1
    return out


def array_binders(array: Array, name: str) -> tuple[list[Binder], list[Binder]]:
    """The loops and the sums named ``name`` of the statements that store ``array``."""
    index = array._index
    stmts = _array_statements(array)
    loops: list[Binder] = []
    for binder in index.binders:
        if binder.sum or binder.binder != name or binder.scope != array._labels:
            continue
        if any(binder.name in stmt.inames for stmt in stmts):
            loops.append(binder)
    by_stmt = _sum_binders_by_statement(index)
    sums = [
        binder
        for stmt in stmts
        for binder in by_stmt.get(stmt.id, [])
        if binder.binder == name
    ]
    return loops, sums


def array_binder_names(array: Array) -> list[str]:
    """Every loop and sum name of the statements that store ``array``."""
    index = array._index
    stmts = _array_statements(array)
    names = [
        binder.binder
        for binder in index.binders
        if not binder.sum
        and binder.scope == array._labels
        and any(binder.name in stmt.inames for stmt in stmts)
    ]
    by_stmt = _sum_binders_by_statement(index)
    names += [binder.binder for stmt in stmts for binder in by_stmt.get(stmt.id, [])]
    return list(dict.fromkeys(names))


def _loop_or_several(array: Array, name: str, loops: Sequence[Binder]) -> Any:
    if len(loops) == 1:
        return Loop(array._index, loops[0], via=array.path)
    return _Several(
        array._index,
        f"{array.path}.{name}",
        "loop",
        [Loop(array._index, binder) for binder in loops],
    )


class _ArrayNames:
    """The long forms of an array's loops and sums: ``f.o.loops.h``, ``f.o.sums.j``."""

    def __init__(self, array: Array, kind: str) -> None:
        self._array = array
        self._kind = kind

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_array", "_kind"):
            raise AttributeError(name)
        array = self._array
        loops, sums = array_binders(array, name)
        if self._kind == "loop" and loops:
            return _loop_or_several(array, name, loops)
        if self._kind == "sum" and sums:
            return Loop(array._index, SumsKey(array._labels, array._param, name))
        raise AttributeError(
            f"the statements that store {array.path} have no {self._kind} named "
            f"{name}"
        )

    def __repr__(self) -> str:
        return f"{self._array.path}.{self._kind}s"


def _call_statements(term: Term, labels: tuple[str, ...]) -> set[str]:
    ids = {
        stmt for call in term.calls if (*call.within, call.label) == labels
        for stmt in call.statements
    }
    if len(labels) == 1:
        ids.update(stmt for scope in term.scopes if scope.call == labels[0]
                   for stmt in scope.statements)
    return ids


class Expression(Handle):
    """A selector resolved on the current term by part or precompute."""

    def __init__(self, array: Array, function: str | None, reading: Array | None):
        super().__init__(array._index)
        if reading is not None or function is None:
            if not isinstance(reading, Array):
                raise TypeError(f"{array}: expected an array handle, got {reading!r}")
            if reading.root is not array.root:
                raise ValueError(f"{reading} and {array} belong to different roots")
        self._array = array
        self._function = function
        self._reading = reading

    @property
    def array(self) -> Array:
        return self._array

    @property
    def function(self) -> str | None:
        return self._function

    @property
    def reading(self) -> Array | None:
        return self._reading

    @property
    def path(self) -> str:
        if self.function is None:
            return f"{self.array}.read({self.reading})"
        arg = "" if self.reading is None else f", reading={self.reading}"
        return f"{self.array}.call({self.function}{arg})"

    @property
    def where(self) -> str:
        writes = self.array.writes
        return writes[0].where if len(writes) == 1 else self.array.where

    def _key(self) -> tuple:
        return self.array, self.function, self.reading

    def __add__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "+", self, other)

    def __radd__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "+", other, self)

    def __sub__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "-", self, other)

    def __rsub__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "-", other, self)

    def __mul__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "*", self, other)

    def __rmul__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "*", other, self)

    def __truediv__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "/", self, other)

    def __rtruediv__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "/", other, self)

    def __pow__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "**", self, other)

    def __rpow__(self, other: Any) -> Expression:
        return _Arithmetic(self.array, "**", other, self)


class _Arithmetic(Expression):
    def __init__(self, array: Array, op: str, left: Any, right: Any):
        super().__init__(array, op, None)
        for arg in (left, right):
            if isinstance(arg, Expression):
                if arg.array != array:
                    raise ValueError(f"{arg} and {array} need the same writer")
            elif type(arg) not in (int, float):
                raise TypeError("expected an expression handle or int or float literal")
        self.operands = (left, right)

    @property
    def path(self) -> str:
        left, right = self.operands
        return f"({left!r} {self.function} {right!r})"

    def _key(self) -> tuple:
        # Python considers 2 and 2.0 equal. Their traced types differ.
        return self.function, tuple(
            value if isinstance(value, Expression) else repr(value)
            for value in self.operands
        )


class Statement(Handle):
    """One traced write identified through its array and source location."""

    def __init__(self, array: Array, stmt: Any, position: int):
        super().__init__(array._index)
        self._array = array
        self._stmt = stmt
        self._position = position

    @property
    def id(self) -> str:
        return self._stmt.id

    @property
    def path(self) -> str:
        return f"{self._array.path}.writes[{self._position}]"

    @property
    def where(self) -> str:
        return self._stmt.where

    def _key(self) -> tuple:
        return (self.id,)
