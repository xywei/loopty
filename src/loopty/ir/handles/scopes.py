"""Scoped handles, name resolution, and entry points for handle traversal."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from loopty.ir.handles.expressions import Loop, Size
from loopty.ir.handles.index import (
    _NO_SHORT_FORM,
    _PLURAL,
    Handle,
    _Index,
    _index,
    _joined,
    _term,
)
from loopty.ir.handles.objects import Array, _Several


class _Scoped(Handle):
    """A scope a path goes through: a kernel's, a program's, or a call's."""

    def __init__(self, index: _Index, labels: tuple[str, ...]) -> None:
        super().__init__(index)
        self._labels = labels

    def _key(self) -> tuple:
        return (self._labels,)

    @property
    def path(self) -> str:
        return self._index.scope_path(self._labels)

    @property
    def loops(self) -> Names:
        """The loops of this scope by name: ``scope.loops.i``."""
        return Names(self._index, self._labels, "loop")

    @property
    def arrays(self) -> Names:
        """The arrays of this scope by name: ``scope.arrays.R``."""
        return Names(self._index, self._labels, "array")

    @property
    def calls(self) -> Names:
        """The calls made in this scope, by the callee's name: ``scope.calls.dot``."""
        return Names(self._index, self._labels, "call")

    @property
    def sizes(self) -> Names:
        """The sizes of this scope by name: ``scope.sizes.n``."""
        return Names(self._index, self._labels, "size")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            known = "_index" in self.__dict__ and "_labels" in self.__dict__
            raise AttributeError(
                _underscored(self._index, self._labels, name) if known else name
            )
        return _short(self._index, self._labels, name)

    def __dir__(self) -> list[str]:
        return sorted({*object.__dir__(self), *self._index.names(self._labels)})


class Root(_Scoped):
    """The scope of a term written by hand, or of a kernel seen as a scope."""

    @property
    def where(self) -> str:
        return getattr(self._index.root, "where", "") or self._index.term.where


class Call(_Scoped):
    """A call: a program's call of a kernel, or a kernel's inlined call."""

    @property
    def where(self) -> str:
        site = self._index.sites.get(self._labels)
        return "" if site is None else site.where

    @property
    def kernel(self) -> str:
        """The name of the kernel called."""
        return self._index.sites[self._labels].kernel

    @property
    def checks(self) -> Names:
        """The loops of the program's checks before this call, by parameter."""
        return Names(self._index, self._labels, "check")


class Kept(Call):
    """An array a math step keeps, and the nest that stores it (``keep=``)."""

    def __init__(
        self, index: _Index, labels: tuple[str, ...], name: str, shown: str = ""
    ) -> None:
        super().__init__(index, labels)
        self._name = name
        self._shown = shown

    @property
    def name(self) -> str:
        """The term's array this is."""
        return self._name

    def __repr__(self) -> str:
        """``streamed.m``: by the name the file gives the schedule that keeps it."""
        if self._shown:
            return f"{self._shown}.{self._name}"
        return super().__repr__()


def underscored(root: Any, name: str) -> str:
    """Why ``k._x`` is refused where the source of a kernel says ``_x``.

    It reads the source's names and traces nothing, because Python itself and loopty
    ask a kernel for private attributes at any time.
    """
    fn = root.__dict__["fn"]
    code = getattr(fn, "__code__", None)
    said = " ".join(map(str, getattr(fn, "__annotations__", {}).values()))
    if code is None or name not in (
        *code.co_varnames, *code.co_names, *re.findall(r"\w+", said)
    ):
        return name
    path = getattr(root, "__name__", root)
    forms = [f"{path}.{kind}.{name}" for kind in ("arrays", "loops", "sizes")]
    return f"{path}.{name}: {_NO_SHORT_FORM} {_joined(forms, 'or')}"


def _underscored(index: _Index, labels: tuple[str, ...], name: str) -> str:
    """Why ``k._x`` is refused where the source has an ``_x``, or ``name`` alone."""
    kinds = () if name.startswith("__") else index.kinds(labels, name)
    if not kinds:
        return name
    path = index.scope_path(labels)
    forms = [f"{path}.{_PLURAL[kind]}.{name}" for kind in kinds]
    return f"{path}.{name}: {_NO_SHORT_FORM} {_joined(forms, 'or')}"


class Names:
    """The names of one kind in a scope: the long forms, ``k.loops.i``."""

    def __init__(self, index: _Index, labels: tuple[str, ...], kind: str) -> None:
        self._index = index
        self._labels = labels
        self._kind = kind

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") and (
            name.startswith("__") or name in ("_index", "_labels", "_kind")
            or name not in self._names()
        ):
            raise AttributeError(name)
        return _named(self._index, self._labels, name, self._kind)

    def __dir__(self) -> list[str]:
        return list(self._names())

    def __iter__(self) -> Iterator[str]:
        return iter(self._names())

    def _names(self) -> list[str]:
        index, labels = self._index, self._labels
        if self._kind == "loop":
            return list(index.loops.get(labels, {}))
        if self._kind == "array":
            return list(index.arrays(labels))
        if self._kind == "call":
            return list(index.calls.get(labels, {}))
        if self._kind == "check":
            return list(index.checks.get(labels, {}))
        return list(index.sizes(labels))

    def __repr__(self) -> str:
        return f"{self._index.scope_path(self._labels)}.{_PLURAL[self._kind]}"


def _named(index: _Index, labels: tuple[str, ...], name: str, kind: str) -> Any:
    """The ``kind`` named ``name`` in a scope, or an ``AttributeError`` saying why."""
    path = f"{index.scope_path(labels)}.{name}"
    if kind == "loop":
        found = index.loops.get(labels, {}).get(name)
        if found:
            handles = [Loop(index, binder) for binder in found]
            if len(handles) == 1:
                return handles[0]
            return _Several(index, path, "loop", handles)
        if not labels and name.isidentifier():
            # no loop of the source: a loop a map of affine names, which a
            # schedule resolves where one of its steps made it
            return Loop(index, None, (), made=name)
    elif kind == "array":
        arrays = index.arrays(labels)
        if name in arrays:
            return Array(index, labels, name, arrays[name])
    elif kind == "call":
        found = index.calls.get(labels, {}).get(name)
        if found:
            calls = [Call(index, site) for site in found]
            if len(calls) == 1:
                return calls[0]
            return _Several(index, path, "call", calls)
    elif kind == "check":
        found = index.checks.get(labels, {}).get(name)
        if found:
            handles = [Loop(index, binder) for binder in found]
            if len(handles) == 1:
                return handles[0]
            path = f"{index.scope_path(labels)}.checks.{name}"
            return _Several(index, path, "loop", handles)
    elif name in index.sizes(labels):
        return Size(index, name)
    raise AttributeError(_missing(index, labels, name, kind))


def _short(index: _Index, labels: tuple[str, ...], name: str) -> Any:
    """What the short form ``name`` names in a scope, refusing two kinds of it."""
    kinds = index.kinds(labels, name)
    if not kinds:
        raise AttributeError(_missing(index, labels, name, None))
    if len(kinds) > 1:
        path = index.scope_path(labels)
        forms = [f"{path}.{_PLURAL[kind]}.{name}" for kind in kinds]
        what = " and ".join(
            f"{'an' if kind[0] in 'aeiou' else 'a'} {kind}" for kind in kinds
        )
        raise AttributeError(
            f"{path}.{name} names {what}; write {_joined(forms, 'or')}"
        )
    return _named(index, labels, name, kinds[0])


def _missing(
    index: _Index, labels: tuple[str, ...], name: str, kind: str | None
) -> str:
    """``reconstruct has no loop named t; its loops are i, a, b and ...``."""
    what = kind or "loop, array, call or size"
    path = index.scope_path(labels)
    message = f"{path} has no {what} named {name}; {index.contents(labels)}"
    if not labels and kind in (None, "loop") and not index.loops.get((), {}):
        # a program's loops are its calls'
        scoped = [
            index.binder_path(binder)
            for binder in index.binders
            if binder.binder == name
        ]
        if scoped:
            message += f". Its calls' loops of that name are {_joined(scoped)}"
    return message


def scope(obj: Any) -> Root:
    """The names of a kernel, a program or a term, as a scope of handles."""
    from loopty.schedule import Schedule

    if isinstance(obj, Schedule):
        obj = obj.source
    if not isinstance(obj, _term.Term) and not hasattr(obj, "term"):
        raise TypeError(f"{obj!r} is not a kernel, a program or a term")
    return Root(_index(obj), ())


def short_name(root: Any, name: str) -> Any:
    """``root.name`` for a kernel or a program: what :meth:`Kernel.__getattr__` gives.
    """
    try:
        index = _index(root)
    except Exception as exc:  # noqa: BLE001 - a body that cannot be traced
        raise AttributeError(
            f"{getattr(root, '__name__', root)}.{name}: its body cannot be traced, "
            f"so what it names is not known: {type(exc).__name__}: {exc}"
        ) from exc
    return _short(index, (), name)
