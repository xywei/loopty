"""Builds kept across processes: what a schedule starts from, by its term's content.

``Schedule(k)`` traces ``k``, lowers the term to a loopy kernel, finds its
dependences and cross-checks them with :mod:`loopty.flow`. All but the trace
is a function of the term, the target and the layouts alone, and it is most
of a build: seconds for a kernel of a few hundred operations, paid again in
every process. The build cache keeps it on disk, under a digest of

* the term's content, every field of every part of it (:func:`digest`);
* the target and the layouts the schedule is built with, and the loopy
  target the name makes in this process, by its class and the fields loopy
  compares it by (``"opencl"`` is checked, not run, where pyopencl is not
  installed);
* the ``@library`` functions registered, with their symbols, includes and
  source text;
* the versions of Python, numpy, islpy, pymbolic, loopy and lanky, and a
  digest of loopty's own source files,

so that a schedule of the same term, in any process, reads its lowering,
dependences and cross-check back instead of computing them. The trace, the
steps after it, code generation and the compiler are not kept here: the
steps are checked again at every build, and loopy keeps the code it
generates in its own cache. :attr:`loopty.schedule.Schedule.cached` says
whether a schedule's start was read back.

A term holding something the digest does not understand (an object with no
fields it can read, a function with a closure) is built as before and not
kept. So is one whose parts do not pickle. An entry that cannot be read back
is built again and written over.

Where: the directory ``LOOPTY_BUILD_CACHE`` names; unset, ``loopty/builds``
under ``$XDG_CACHE_HOME`` (``~/.cache`` by default). ``LOOPTY_BUILD_CACHE=off``
turns the cache off. Entries are written to a temporary file and renamed into
place, so processes may share the directory: a reader sees a whole entry or
none. An entry is a pickle and is read with ``pickle``: keep the directory
one only you can write (loopty makes it so). Nothing is removed from it but
by :func:`clear`, which empties it.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import os
import pickle
import sys
import tempfile
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["clear", "digest", "location"]

#: The environment variable that names the directory, or ``off``.
ENVIRONMENT = "LOOPTY_BUILD_CACHE"

#: Bumped when what an entry holds changes, so that no old entry is read.
_FORMAT = 1

#: What the off switch may say.
_OFF = frozenset({"off", "0", "no", "false", "none"})


def location() -> Path | None:
    """The directory builds are kept in, or ``None`` with the cache off."""
    named = os.environ.get(ENVIRONMENT)
    if named is not None:
        if named.strip().lower() in _OFF or not named.strip():
            return None
        return Path(named).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    return Path(base).expanduser() / "loopty" / "builds"


def clear() -> int:
    """Remove every kept build; return how many there were."""
    where = location()
    if where is None or not where.is_dir():
        return 0
    removed = 0
    for entry in where.glob("*.pickle"):
        try:
            entry.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    return removed


# {{{ the digest of a term


class _Unknown(Exception):
    """An object the digest cannot read for its content."""


def digest(*parts: Any) -> str | None:
    """A digest of ``parts``' content, the same in every process; or ``None``.

    Every field of a dataclass, every item of a tuple, list or dict (in its
    order), every member of a set (in no order), an isl object's text, an
    array's dtype, shape and bytes, a function's module, name and code; and
    which of these are one object, reached twice. ``None`` where a part
    holds anything else.
    """
    try:
        return _stream(parts).hex()
    except _Unknown:
        return None


_ATOMS = (bool, int, float, complex, str, bytes)


def _stream(root: Any) -> bytes:
    """The digest of ``root``, read depth first, an object met again by its number.

    Each object is written as its type and what it holds, or, met again, as
    the number it was first met at, so that two graphs of one digest are
    alike to the object: :func:`_parts` lists them alike.
    """
    h = hashlib.blake2b(digest_size=24)
    seen: dict[int, int] = {}
    kept: list[Any] = []
    pending: list[Any] = [root]
    while pending:
        obj = pending.pop()
        if obj is None or isinstance(obj, _ATOMS):
            text = repr(obj)
            h.update(f"a{type(obj).__name__}:{len(text)}:{text}".encode())
            continue
        number = seen.get(id(obj))
        if number is not None:
            h.update(f"r{number}\0".encode())
            continue
        seen[id(obj)] = len(kept)
        kept.append(obj)
        words, children = _read(obj)
        h.update(b"o")
        for word in words:
            data = word if isinstance(word, bytes) else str(word).encode()
            h.update(f"w{len(data)}:".encode())
            h.update(data)
        h.update(f"n{len(children)}\0".encode())
        pending.extend(reversed(children))
    return h.digest()


def _read(obj: Any) -> tuple[tuple[Any, ...], list[Any]]:
    """What ``obj`` is, in words, and the objects it holds, in their order."""
    import islpy as isl
    import numpy as np

    kind = type(obj)
    name = f"{kind.__module__}.{kind.__qualname__}"
    if isinstance(obj, tuple | list):
        return (name,), list(obj)
    if isinstance(obj, dict):
        return (name,), [item for pair in obj.items() for item in pair]
    if isinstance(obj, set | frozenset):
        return (name, *sorted(_stream(item) for item in obj)), []
    if isinstance(obj, np.ndarray):
        data = np.ascontiguousarray(obj)
        return (name, obj.dtype.str, obj.shape, data.tobytes()), []
    if isinstance(obj, np.generic):
        return (name, obj.dtype.str, obj.tobytes()), []
    if isinstance(obj, np.dtype):
        return (name, obj.str, repr(obj)), []
    if isinstance(obj, enum.Enum):
        return (name, obj.name), []
    if isinstance(obj, type):
        return ("type", obj.__module__, obj.__qualname__), []
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            raise _Unknown(name)
        return (
            "function", obj.__module__, obj.__qualname__, _code(obj.__code__),
        ), [obj.__defaults__]
    if isinstance(obj, types.BuiltinFunctionType | np.ufunc):
        return ("builtin", getattr(obj, "__module__", None), obj.__name__), []
    if kind.__module__.startswith("islpy"):
        if isinstance(obj, isl.Context):
            return (name,), []
        return (name, str(obj)), []
    if dataclasses.is_dataclass(obj):
        fields = dataclasses.fields(obj)
        return (name, *(f.name for f in fields)), [
            getattr(obj, f.name, None) for f in fields
        ]
    initargs = getattr(obj, "__getinitargs__", None)
    if initargs is not None:
        return (name,), list(initargs())
    raise _Unknown(name)


def _code(code: types.CodeType) -> bytes:
    """A digest of a function's code: its bytecode, constants and names."""
    h = hashlib.blake2b(digest_size=24)
    h.update(code.co_code)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            h.update(_code(const))
        else:
            h.update(f"{type(const).__name__}:{const!r}\0".encode())
    h.update(repr(code.co_names).encode())
    return h.digest()


# }}}


# {{{ what a key is made of


def _versions() -> tuple[Any, ...]:
    """Python and the versions of what a build reads, and loopty's own source."""
    cached = _VERSIONS.get("all")
    if cached is not None:
        return cached
    from importlib import metadata

    import loopty

    found: list[Any] = [sys.version, sys.platform, _FORMAT]
    for package in ("numpy", "islpy", "pymbolic", "loopy", "lanky", "pytools"):
        try:
            found.append((package, metadata.version(package)))
        except metadata.PackageNotFoundError:
            found.append((package, None))
    source = hashlib.blake2b(digest_size=20)
    root = Path(loopty.__file__).parent
    for path in sorted(root.rglob("*.py")):
        source.update(str(path.relative_to(root)).encode())
        source.update(path.read_bytes())
    found.append(("loopty", loopty.__version__, source.hexdigest()))
    _VERSIONS["all"] = tuple(found)
    return _VERSIONS["all"]


_VERSIONS: dict[str, tuple[Any, ...]] = {}


def _library() -> tuple[Any, ...]:
    """What every ``@library`` function registered is, as a lowering reads it."""
    from loopty.library import _REGISTRY

    return tuple(
        (
            name,
            repr(entry.origin),
            repr(sorted(entry._symbols.items())),
            repr(sorted(entry._includes.items())),
            entry._source_text,
            entry.within,
            entry.parameters,
            repr(entry.kinds),
            repr(entry.result),
        )
        for name, entry in sorted(_REGISTRY.items())
    )


def key(term: Any, target: str, layouts: Mapping[str, Any]) -> str | None:
    """The key a schedule's start from ``term`` is kept under, or ``None``.

    ``None`` with the cache off, or where :func:`digest` cannot read the
    term or the layouts.
    """
    if location() is None:
        return None
    try:
        library = _library()
        loopy_target = _target(target)
    except Exception:  # noqa: BLE001 - an entry read otherwise is not kept
        return None
    return digest(term, target, loopy_target, dict(layouts), library, _versions())


def _target(target: str) -> tuple[Any, ...]:
    """The loopy target a lowering for ``target`` is made with, as loopy compares it.

    Its class and the fields loopy hashes it by. The name alone does not
    say it: ``"opencl"`` is checked and not run where pyopencl is not
    installed (:func:`loopty.lower.target_for`), and a lowering read back
    keeps the target it was made with.
    """
    from loopty import lower

    made = lower.target_for(target)
    kind = type(made)
    return (
        kind,
        tuple((name, repr(getattr(made, name, None))) for name in kind.hash_fields),
    )


# }}}


# {{{ reading and writing an entry


def _parts(term: Any) -> list[Any]:
    """The term's parts, in an order its content fixes, that an entry refers to.

    Every object reached through a dataclass's fields, a tuple's, a list's
    or a dict's items, from the term down, but none inside a set, whose
    order no content fixes. Two terms of one digest list their parts alike,
    so an entry written beside one is read beside the other with each
    reference to a part of the term made to the reading process's own.
    """
    found: list[Any] = []
    seen: set[int] = set()
    pending = [term]
    while pending:
        obj = pending.pop()
        if obj is None or isinstance(obj, _ATOMS):
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        found.append(obj)
        if isinstance(obj, tuple | list):
            children = list(obj)
        elif isinstance(obj, dict):
            children = [item for pair in obj.items() for item in pair]
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            children = [getattr(obj, f.name, None) for f in dataclasses.fields(obj)]
        else:
            children = []
        pending.extend(reversed(children))
    return found


class _Writer(pickle.Pickler):
    def __init__(self, file: Any, parts: list[Any]) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self._tokens = {id(part): position for position, part in enumerate(parts)}

    def persistent_id(self, obj: Any) -> Any:
        if obj is None or isinstance(obj, bool | int | float | str | bytes):
            return None
        return self._tokens.get(id(obj))


class _Reader(pickle.Unpickler):
    def __init__(self, file: Any, parts: list[Any]) -> None:
        super().__init__(file)
        self._parts = parts

    def persistent_load(self, token: Any) -> Any:
        return self._parts[token]


def read(entry: str, term: Any) -> dict[str, Any] | None:
    """The values kept under ``entry``, with the term's parts its own; or ``None``."""
    where = location()
    if where is None:
        return None
    path = where / f"{entry}.pickle"
    try:
        with path.open("rb") as file:
            header = pickle.load(file)
            if header != ("loopty build", _FORMAT, entry):
                return None
            values = _Reader(file, _parts(term)).load()
    except FileNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - an entry not read back is built again
        return None
    return values if isinstance(values, dict) else None


def write(entry: str, term: Any, values: dict[str, Any]) -> bool:
    """Keep ``values`` under ``entry``; whether they were kept.

    Written to a temporary file in the directory and renamed into place.
    Values that do not pickle are not kept.
    """
    where = location()
    if where is None:
        return False
    try:
        # Made for its owner alone: an entry is read back with pickle.
        where.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle, temporary = tempfile.mkstemp(
            dir=where, prefix=f".{entry[:12]}-", suffix=".part"
        )
    except OSError:
        return False
    try:
        with os.fdopen(handle, "wb") as file:
            pickle.dump(("loopty build", _FORMAT, entry), file)
            _Writer(file, _parts(term)).dump(values)
        os.replace(temporary, where / f"{entry}.pickle")
    except Exception:  # noqa: BLE001 - a build that does not pickle is not kept
        try:
            os.unlink(temporary)
        except OSError:
            pass
        return False
    return True


# }}}
