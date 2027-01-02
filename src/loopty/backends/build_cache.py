"""Builds kept across processes: what a schedule starts from, by its term's content."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import os
import pickle
import sys
import tempfile
import time
import types
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "UnsafeBuildCache",
    "clear",
    "clear_disk_cache",
    "digest",
    "disk_cache_stats",
    "location",
]

#: The environment variable that names the directory, or ``off``.
ENVIRONMENT = "LOOPTY_BUILD_CACHE"

#: Bumped when what an entry holds changes, so that no old entry is read.
_FORMAT = 1


class UnsafeBuildCache(UserWarning):
    """The build cache's directory is not its user's alone, so loopty leaves it."""


def location() -> Path | None:
    """The directory builds are kept in, or ``None`` with the cache off."""
    from loopty.backends.disk_cache import is_disabled

    if is_disabled():
        return None
    named = os.environ.get(ENVIRONMENT, "").strip()
    if named.lower() == "off":
        return None
    if named:
        return Path(named).expanduser()
    cache_dir = os.environ.get("LOOPTY_CACHE_DIR", "").strip()
    if cache_dir:
        return Path(cache_dir).expanduser() / "builds"
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    return Path(base).expanduser() / "loopty" / "builds"


def disk_cache_stats() -> dict[str, Any]:
    """Return sizes, entry counts, and session hit/miss stats for the disk cache."""
    from loopty.backends.disk_cache import disk_cache_stats as _stats

    return _stats()


def clear_disk_cache(*, tiers: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Clear Loopty's persistent on-disk cache across ``tiers`` (default: all)."""
    from loopty.backends.disk_cache import clear_disk_cache as _clear

    return _clear(tiers=tiers)


def clear() -> int:
    """Remove every kept build; return how many there were."""
    where = location()
    if where is None or not where.is_dir():
        return 0
    removed = 0
    for entry in where.glob("*.pickle"):
        removed += _removed(entry)
    for left in where.glob(".*.part"):
        _removed(left)
    _MEMORY_CACHE.clear()
    return removed


def _removed(path: Path) -> bool:
    """Remove ``path``; whether it was there to remove."""
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


class _Unknown(Exception):
    """An object the digest cannot read for its content."""


def digest(*parts: Any) -> str | None:
    """A digest of ``parts``' content, the same in every process; or ``None``."""
    try:
        return _stream(parts).hex()
    except _Unknown:
        return None


_ATOMS = (bool, int, float, complex, str, bytes)


def _stream(root: Any) -> bytes:
    """The digest of ``root``, read depth first, an object met again by its number."""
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


_ISL_MOD: Any = None
_NP_MOD: Any = None


def _read(obj: Any) -> tuple[tuple[Any, ...], list[Any]]:
    """What ``obj`` is, in words, and the objects it holds, in their order."""
    global _ISL_MOD, _NP_MOD
    if _ISL_MOD is None:
        import islpy as isl
        import numpy as np

        _ISL_MOD = isl
        _NP_MOD = np
    isl = _ISL_MOD
    np = _NP_MOD

    kind = type(obj)
    name = f"{kind.__module__}.{kind.__qualname__}"
    if isinstance(obj, tuple | list):
        return (name,), list(obj)
    if isinstance(obj, dict):
        return (name,), [item for pair in obj.items() for item in pair]
    if isinstance(obj, set | frozenset):
        return (name, *sorted(_stream(item) for item in obj)), []
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:  # its bytes are addresses
            raise _Unknown(name)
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
    """A digest of a function's code: its signature, bytecode, constants and names."""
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


#: The packages a build runs, by import name, kept by the digest of their
_BY_SOURCE = ("loopty", "lanky", "loopy", "pymbolic", "pytools")

#: The compiled packages a build runs, kept by version where they were
_BY_VERSION = ("numpy", "islpy", "namedisl", "cgen", "genpy")

#: The code read once per process (:func:`_read_code`): ``versions``, the
_CODE: dict[str, Any] = {}
_STAT_TTL = 5.0
_MEMORY_CACHE: dict[tuple[Path, str], tuple[tuple[int, int], Any, dict[str, Any]]] = {}
_TERM_DIGEST_CACHE: dict[int, tuple[Any, bytes | None]] = {}


def _versions() -> tuple[Any, ...] | None:
    """Return the process code digest tuple, or ``None`` if sources changed."""
    now = time.monotonic()
    if not _CODE:
        _CODE.update(_read_code())
        _CODE["checked_files"] = _CODE["files"]
        _CODE["checked_at"] = now
    if not _CODE["current"]:
        return None
    files = _CODE["files"]
    if (
        _CODE.get("checked_files") is files
        and (now - _CODE.get("checked_at", 0.0)) < _STAT_TTL
    ):
        return _CODE["versions"]
    if any(_signature(path) != kept for path, kept in files):
        return None
    _CODE["checked_files"] = files
    _CODE["checked_at"] = now
    return _CODE["versions"]


def _read_code() -> dict[str, Any]:
    """Python, the platform, the machine, and each package's code."""
    import platform
    from importlib.machinery import EXTENSION_SUFFIXES
    from importlib.util import find_spec

    import loopty

    found: list[Any] = [sys.version, sys.platform, platform.machine(), _FORMAT]
    files: list[tuple[Path, tuple[int, int] | None]] = []
    for name in (*_BY_SOURCE, *_BY_VERSION):
        # Found, not imported: a process that only loads a kept kernel has no
        # other use for loopy.
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            found.append((name, None))
            continue
        root = Path(spec.origin).parent
        if name not in ("loopty", "lanky"):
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
    """The files under ``root`` whose names end in ``suffixes``, in a fixed order."""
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
    """The version of ``name`` where it came from a package index; else ``None``."""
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
    from loopty.ir.library import _REGISTRY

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


def _term_digest_bytes(term: Any) -> bytes | None:
    """Cached ``_stream(term)`` keyed by object identity for frozen dataclasses."""
    frozen = getattr(getattr(type(term), "__dataclass_params__", None), "frozen", False)
    if not frozen:
        try:
            return _stream(term)
        except _Unknown:
            return None
    tid = id(term)
    hit = _TERM_DIGEST_CACHE.get(tid)
    if hit is not None and hit[0] is term:
        return hit[1]
    try:
        raw = _stream(term)
    except _Unknown:
        raw = None
    if len(_TERM_DIGEST_CACHE) >= 256:
        _TERM_DIGEST_CACHE.clear()
    _TERM_DIGEST_CACHE[tid] = (term, raw)
    return raw


def key(term: Any, target: str, layouts: Mapping[str, Any]) -> str | None:
    """The key a schedule's start from ``term`` is kept under, or ``None``."""
    if location() is None:
        return None
    try:
        versions = _versions()
        if versions is None:
            return None
        v_digest = _CODE.get("versions_digest")
        if v_digest is None or _CODE.get("versions_digest_src") is not versions:
            v_digest = _stream(versions)
            _CODE["versions_digest"] = v_digest
            _CODE["versions_digest_src"] = versions
        t_digest = _term_digest_bytes(term)
        if t_digest is None:
            return None
        library = _library()
        loopy_target = _target(target)
        return digest(t_digest, target, loopy_target, dict(layouts), library, v_digest)
    except Exception:  # noqa: BLE001 - a build the key cannot name is not kept
        return None


def _target(target: str) -> tuple[Any, ...]:
    """The target fingerprint a lowering for ``target`` is made with."""
    # Preserve zero-loopy startup when loopy/lower have not been imported yet.
    if isinstance(target, str) and "loopty.backends.lower" not in sys.modules:
        return ("target_str", target)
    from loopty.backends import lower

    made = lower.target_for(target)
    kind = type(made)
    return (
        kind,
        tuple((name, repr(getattr(made, name, None))) for name in kind.hash_fields),
    )


def _parts(term: Any) -> list[Any]:
    """The term's parts, in an order its content fixes, that an entry refers to."""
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
        token = self._tokens.get(id(obj))
        if token is not None:
            return token
        # islpy's built-in Map/BasicMap pickler fails with
        # ``RuntimeError: non-unique var name`` when domain and range share dim
        # names (e.g. multi-statement @program dependences with dim 's').
        # Canonical ISL string round-trips preserving exact space, dim names,
        # constraints, and DEFAULT_CONTEXT.
        kind = type(obj)
        if kind.__module__.startswith("islpy") and kind.__name__ in (
            "Map",
            "BasicMap",
        ):
            return ("isl_map", kind.__name__, obj.to_str())
        return None


class _Reader(pickle.Unpickler):
    def __init__(self, file: Any, parts: list[Any]) -> None:
        super().__init__(file)
        self._parts = parts

    def persistent_load(self, token: Any) -> Any:
        if (
            isinstance(token, tuple)
            and len(token) == 3
            and token[0] == "isl_map"
            and token[1] in ("Map", "BasicMap")
        ):
            import islpy as isl

            return getattr(isl, token[1])(token[2])
        return self._parts[token]


def read(entry: str, term: Any) -> dict[str, Any] | None:
    """The values kept under ``entry``, with the term's parts its own; or ``None``."""
    where = _alone(location())
    if where is None:
        return None
    path = where / f"{entry}.pickle"
    mem = _MEMORY_CACHE.get((where, entry))
    if mem is not None and mem[1] is term:
        try:
            st = os.stat(path)
        except OSError:
            _MEMORY_CACHE.pop((where, entry), None)
        else:
            if _not_alone(st) is not None:
                return None
            if (st.st_size, st.st_mtime_ns) == mem[0]:
                return mem[2]
            _MEMORY_CACHE.pop((where, entry), None)
    try:
        with path.open("rb") as file:
            st = os.fstat(file.fileno())
            if _not_alone(st) is not None:
                return None
            header = pickle.load(file)
            if header != ("loopty build", _FORMAT, entry):
                return None
            values = _Reader(file, _parts(term)).load()
    except FileNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - an entry not read back is built again
        return None
    if not isinstance(values, dict):
        return None
    if len(_MEMORY_CACHE) >= 256:
        _MEMORY_CACHE.clear()
    _MEMORY_CACHE[(where, entry)] = ((st.st_size, st.st_mtime_ns), term, values)
    return values


def write(entry: str, term: Any, values: dict[str, Any]) -> bool:
    """Keep ``values`` under ``entry``; whether they were kept."""
    where = location()
    if where is None:
        return False
    try:
        # Made for its owner alone: an entry is read back with pickle. So is
        # the directory above it, which the other tiers share: ``mkdir`` gives
        # a parent it makes the umask's permissions, not the mode.
        where.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        where.mkdir(exist_ok=True, mode=0o700)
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
        dest = where / f"{entry}.pickle"
        os.replace(temporary, dest)
        try:
            st = os.stat(dest)
            if len(_MEMORY_CACHE) >= 256:
                _MEMORY_CACHE.clear()
            _MEMORY_CACHE[(where, entry)] = ((st.st_size, st.st_mtime_ns), term, values)
            from loopty.backends.disk_cache import _maybe_evict_after_write, cache_root

            root = cache_root()
            if root is not None and where == root / "builds":
                _maybe_evict_after_write(st.st_size)
        except OSError:
            pass
    except Exception:  # noqa: BLE001 - a build that does not pickle is not kept
        try:
            os.unlink(temporary)
        except OSError:
            pass
        return False
    return True


def _alone(where: Path | None) -> Path | None:
    """``where`` where it is a directory that is the user's alone; else ``None``."""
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
    """Why a file or a directory is not its user's alone, or ``None`` where it is."""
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
