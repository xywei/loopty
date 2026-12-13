"""Builds kept across processes: what a schedule starts from, by its term's content.

``Schedule(k)`` traces ``k``, lowers the term to a loopy kernel, finds its
dependences and cross-checks them with :mod:`loopty.flow`. All but the trace
is a function of the term, the target, the layouts and the code that
computes them, and it is most of a build: seconds for a kernel of a few
hundred operations, paid again in every process. The build cache keeps it on
disk, under a digest of

* the term's content, every field of every part of it (:func:`digest`);
* the target and the layouts the schedule is built with, and the loopy
  target the name makes in this process, by its class and the fields loopy
  compares it by (``"opencl"`` is checked, not run, where pyopencl is not
  installed);
* the ``@library`` functions registered, with their symbols, includes and
  source text;
* the code a build runs: the source files of loopty, lanky, loopy, pymbolic
  and pytools, read where they were imported from, since a checkout installs
  loopty and lanky from their sources and a project may pin loopy's main
  branch, whose version names no commit; numpy and islpy by version where
  they were installed from a package index, and by their files otherwise;
  and Python's version, the platform and the machine,

so that a schedule of the same term, in any process, reads its lowering,
dependences and cross-check back instead of computing them. The trace, the
steps after it, code generation and the compiler are not kept here: the
steps are checked again at every build, and loopy keeps the code it
generates in its own cache. :attr:`loopty.schedule.Schedule.cached` says
whether a schedule's start was read back.

A term holding something the digest does not understand (an object with no
fields it can read, a function with a closure) is built as before and not
kept. So is one whose parts do not pickle. An entry that cannot be read back
is built again and written over. A process in which one of those source
files changes on disk after loopty was imported (an edit, a pull, an
autoreload) builds without the cache from then on: the code it runs may no
longer be the code the digest read.

Where: the directory ``LOOPTY_BUILD_CACHE`` names; unset or empty,
``loopty/builds`` under ``$XDG_CACHE_HOME`` (``~/.cache`` by default).
``LOOPTY_BUILD_CACHE=off`` turns the cache off. Entries are written to a
temporary file and renamed into place, so a user's processes may share the
directory: a reader sees a whole entry or none.

An entry is a pickle, and reading a pickle runs the code it names, so the
cache must be its user's alone. loopty makes the directory, where it creates
it, readable and writable by its owner alone. It reads and writes only a
directory that its user owns and no other user may write, and says so once
where it leaves one alone (:class:`UnsafeBuildCache`); an entry that is not
the user's alone is built again and written over. Nothing is removed from
the directory but by :func:`clear`, which empties it.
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
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["UnsafeBuildCache", "clear", "digest", "location"]

#: The environment variable that names the directory, or ``off``.
ENVIRONMENT = "LOOPTY_BUILD_CACHE"

#: Bumped when what an entry holds changes, so that no old entry is read.
_FORMAT = 1


class UnsafeBuildCache(UserWarning):
    """The build cache's directory is not its user's alone, so loopty leaves it.

    An entry is a pickle, and reading one runs the code it names. loopty
    reads and writes only a directory that its user owns and no other user
    may write; otherwise it builds without the cache, and says so once per
    directory.
    """


def location() -> Path | None:
    """The directory builds are kept in, or ``None`` with the cache off."""
    named = os.environ.get(ENVIRONMENT, "").strip()
    if named.lower() == "off":
        return None
    if named:
        return Path(named).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    return Path(base).expanduser() / "loopty" / "builds"


def clear() -> int:
    """Remove every kept build; return how many there were.

    What a writer stopped midway left (a ``.part`` file) goes too.
    """
    where = location()
    if where is None or not where.is_dir():
        return 0
    removed = 0
    for entry in where.glob("*.pickle"):
        removed += _removed(entry)
    for left in where.glob(".*.part"):
        _removed(left)
    return removed


def _removed(path: Path) -> bool:
    """Remove ``path``; whether it was there to remove."""
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


# {{{ the digest of a term


class _Unknown(Exception):
    """An object the digest cannot read for its content."""


def digest(*parts: Any) -> str | None:
    """A digest of ``parts``' content, the same in every process; or ``None``.

    Every field of a dataclass, every item of a tuple, list or dict (in its
    order), every member of a set (in no order), an isl object's text, an
    array's dtype, shape and bytes, a function's module, name, code and
    defaults; and which of these are one object, reached twice. ``None``
    where a part holds anything else.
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
        ), [obj.__defaults__, obj.__kwdefaults__]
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
    """A digest of a function's code: its signature, bytecode, constants and names.

    The signature is the count of each kind of argument, the flags (``*args``,
    ``**kwargs``, a generator) and the names of the arguments and locals. The
    globals the code reads are not read: a function that reads a global the
    term does not hold is not told apart from one that reads another value.
    """
    h = hashlib.blake2b(digest_size=24)
    signature = (
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        code.co_varnames,
    )
    h.update(repr(signature).encode())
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


#: The packages a build runs, by import name, kept by the digest of their
#: source files.
_BY_SOURCE = ("loopty", "lanky", "loopy", "pymbolic", "pytools")

#: The compiled packages a build runs, kept by version where they were
#: installed from a package index, and by their files otherwise.
_BY_VERSION = ("numpy", "islpy")

#: The code read once per process (:func:`_read_code`): ``versions``, the
#: key's part; ``files``, each file read with its size and time; and
#: ``current``, whether none had changed since loopty was imported.
_CODE: dict[str, Any] = {}


def _versions() -> tuple[Any, ...] | None:
    """The code a build runs, as a key holds it; ``None`` where it is not the code read.

    Read once per process (:func:`_read_code`) and asked again at every key:
    ``None`` where a file read had changed since loopty was imported, or has
    changed since it was read, for then the code this process runs is not
    the code the digest read.
    """
    if not _CODE:
        _CODE.update(_read_code())
    if not _CODE["current"]:
        return None
    if any(_signature(path) != kept for path, kept in _CODE["files"]):
        return None
    return _CODE["versions"]


def _read_code() -> dict[str, Any]:
    """Python, the platform, the machine, and each package's code.

    The packages of :data:`_BY_SOURCE` by the digest of their ``.py`` files,
    and those of :data:`_BY_VERSION` by version, or by the digest of their
    files where they did not come from a package index (:func:`_released`).
    Each file is read where its package was imported from.
    """
    import importlib
    import platform
    from importlib.machinery import EXTENSION_SUFFIXES

    import loopty

    found: list[Any] = [sys.version, sys.platform, platform.machine(), _FORMAT]
    files: list[tuple[Path, tuple[int, int] | None]] = []
    for name in (*_BY_SOURCE, *_BY_VERSION):
        try:
            module = importlib.import_module(name)
        except ImportError:
            found.append((name, None))
            continue
        root = Path(module.__file__).parent
        if name in _BY_VERSION:
            version = _released(name, root)
            if version is not None:
                found.append((name, version))
                continue
        suffixes = (".py",) if name in _BY_SOURCE else (".py", *EXTENSION_SUFFIXES)
        source = hashlib.blake2b(digest_size=20)
        for path in _files(root, suffixes):
            if not path.is_file():
                continue
            # The size and time first: a file changed while it is read
            # differs from them at the next key.
            files.append((path, _signature(path)))
            data = path.read_bytes()
            source.update(f"{path.relative_to(root)}:{len(data)}:".encode())
            source.update(data)
        found.append((name, source.hexdigest()))
    imported = getattr(loopty, "_IMPORTED_NS", None)
    current = imported is None or all(
        kept is not None and kept[1] <= imported for _path, kept in files
    )
    return {"versions": tuple(found), "files": tuple(files), "current": current}


def _files(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    """The files under ``root`` whose names end in ``suffixes``, in a fixed order.

    Hidden directories (a ``.lake``, a ``.git``) and ``__pycache__`` are not
    walked.
    """
    found: list[Path] = []
    for directory, inner, names in os.walk(root):
        inner[:] = [d for d in inner if not d.startswith(".") and d != "__pycache__"]
        found.extend(Path(directory, name) for name in names if name.endswith(suffixes))
    return sorted(found)


def _signature(path: Path) -> tuple[int, int] | None:
    """A file's size and modification time, or ``None`` where it is gone."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_size, status.st_mtime_ns


def _released(name: str, root: Path) -> str | None:
    """The version of ``name`` where it came from a package index; else ``None``.

    That is: its distribution has no ``direct_url.json`` (which an install
    from a directory, a checkout or a repository has) and the module was
    imported from where the distribution put it.
    """
    from importlib import metadata

    try:
        found = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    if found.read_text("direct_url.json") is not None:
        return None
    try:
        if Path(str(found.locate_file(name))).resolve() != root.resolve():
            return None
    except OSError:
        return None
    return found.version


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

    ``None`` with the cache off, where :func:`digest` cannot read the term
    or the layouts, and where this process's code is not the code read
    (:func:`_versions`).
    """
    if location() is None:
        return None
    try:
        versions = _versions()
        if versions is None:
            return None
        library = _library()
        loopy_target = _target(target)
        return digest(term, target, loopy_target, dict(layouts), library, versions)
    except Exception:  # noqa: BLE001 - a build the key cannot name is not kept
        return None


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
    """The values kept under ``entry``, with the term's parts its own; or ``None``.

    Read only from a directory that is the user's alone (:func:`_alone`),
    and only an entry alike: one that is not is built again and written
    over.
    """
    where = _alone(location())
    if where is None:
        return None
    path = where / f"{entry}.pickle"
    try:
        with path.open("rb") as file:
            if _not_alone(os.fstat(file.fileno())) is not None:
                return None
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

    Written to a temporary file in the directory and renamed into place,
    and only in a directory that is the user's alone (:func:`_alone`).
    Values that do not pickle are not kept.
    """
    where = location()
    if where is None:
        return False
    try:
        # Made for its owner alone: an entry is read back with pickle.
        where.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        return False
    if _alone(where) is None:
        return False
    try:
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


def _alone(where: Path | None) -> Path | None:
    """``where`` where it is a directory that is the user's alone; else ``None``.

    The user's alone: the user owns it and no other user may write to it.
    A directory that is not is said once (:func:`_unsafe`).
    """
    if where is None:
        return None
    try:
        status = os.stat(where)
    except OSError:
        return None
    why = _not_alone(status)
    if why is not None:
        _unsafe(where, f"the directory {why}")
        return None
    return where


def _not_alone(status: os.stat_result) -> str | None:
    """Why a file or a directory is not its user's alone, or ``None`` where it is.

    Where the system has no POSIX owner (Windows), its own access rules hold.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return None
    if status.st_uid != getuid():
        return "belongs to another user"
    if status.st_mode & 0o022:
        return "may be written by other users"
    return None


#: The directories :func:`_unsafe` has spoken of in this process.
_SAID: set[str] = set()


def _unsafe(where: Path, what: str) -> None:
    """Say once per directory that loopty builds without the cache in ``where``."""
    if str(where) in _SAID:
        return
    _SAID.add(str(where))
    warnings.warn(
        f"loopty builds without the build cache in {where}: {what}. An entry "
        "is a pickle, and reading one runs the code it names, so loopty uses "
        "only a directory that is yours alone. Make it so (chmod 700 "
        f"{where}), or name another directory in {ENVIRONMENT}, or set "
        f"{ENVIRONMENT}=off",
        UnsafeBuildCache,
        stacklevel=2,
    )


# }}}
