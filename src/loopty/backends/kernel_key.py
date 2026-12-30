"""A key for a kernel and its schedule, read before anything is traced.

:meth:`loopty.Kernel.compile_c` keeps what a check and a build made, so that a
later process starts from it. The key has to change whenever the check could
come out differently, so it holds everything a trace of the kernel can reach:

- the kernel's bytecode and source text, its defaults, its closure and the
  names its annotations use;
- every global those read, by value, and every function among them the same way,
  helpers of helpers included;
- the function that makes the schedule, with its lambdas, read the same way;
- the options of the build, the ``LOOPTY_*`` settings, loopty and lanky by the
  digest of their source, loopy, islpy and their company by version, Python,
  the compiler and the processor.

What cannot be read for its content raises :class:`NoKey` with the reason in
words, and the kernel is then checked as if nothing were kept. The rule is a
list of what is understood, never of what is excluded: an object of a kind this
module does not know has no key.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import dis
import enum
import hashlib
import inspect
import os
import sys
import textwrap
import types
import weakref
from collections.abc import Iterator, Mapping
from fractions import Fraction
from typing import Annotated, Any, get_args, get_origin

__all__ = ["NoKey", "kernel_key", "seen_as"]


class NoKey(Exception):
    """Why a kernel's check cannot be kept for the next process."""


#: Values that are their own text.
_ATOMS = (bool, int, float, complex, str, bytes, type(None), type(Ellipsis), Fraction)

#: Builtins whose result depends on their arguments alone.
_BUILTINS = frozenset(
    """abs all any bool bytes complex dict divmod enumerate filter float
    frozenset getattr hasattr int isinstance issubclass iter len list map max
    min next object pow print range repr reversed round set slice sorted str
    sum super tuple type zip""".split()
)

#: numpy functions a kernel or a constant is commonly written with, whose
#: result depends on their arguments alone. Its ufuncs are all read by name.
_NUMPY = frozenset(
    """all any arange array asarray clip concatenate cumsum diag dot empty eye
    full identity linspace max mean min ones outer prod reshape shape stack
    sum transpose where zeros""".split()
)

#: Attributes that lead out of an object to things this module cannot see, and
#: the schedule's methods that measure the machine.
_UNREADABLE = frozenset(
    """__globals__ __builtins__ __dict__ __subclasses__ __code__ __closure__
    __loader__ __spec__ auto_tile check_contracts enforce_contracts profile
    roofline suggest_optimizations tile_waterfall""".split()
)

#: Attributes that only remember what the others already say.
_MEMOS = frozenset(
    {
        "_hash_value",
        "_hash",
        "_cached_hash",
        "_cached_key",
        "__weakref__",
        "_pytools_persistent_hash_digest",
    }
)

#: The packages whose own code the key already holds.
_KNOWN = ("loopty", "lanky", "pymbolic")

#: The modules whose functions give the same result in every run: what a body
#: and a schedule are written with. Another function of loopty's is read like
#: one of the user's, which refuses those that measure the machine.
_FUNCTIONS = frozenset(
    """loopty.ir.arr loopty.ir.domain loopty.backends.fast_math loopty.ir.layout
    loopty.ir.library loopty.math loopty.ir.reduction loopty.ir.size_conditions
    loopty.ir.table loopty.ir.trace loopty.ir.xp lanky.prelude lanky.terms""".split()
)

#: Settings that move or bound the cache and change nothing that is checked.
_NOT_SETTINGS = frozenset(
    """LOOPTY_BUILD_CACHE LOOPTY_CACHE_DIR LOOPTY_CACHE_MAX_MB LOOPTY_CC
    LOOPTY_NO_DISK_CACHE LOOPTY_NO_PERF_WARNINGS""".split()
)

_MISSING = object()


def _package(module: str | None) -> str:
    return (module or "").partition(".")[0]


def _is_where_it_says(obj: Any) -> bool:
    """Whether ``obj`` is what its module holds under its name."""
    found: Any = sys.modules.get(getattr(obj, "__module__", None) or "")
    for part in str(getattr(obj, "__qualname__", "")).split("."):
        found = getattr(found, part, _MISSING)
    return found is obj


class _Reader:
    """One digest over everything reached from the objects it is given."""

    def __init__(self, inside: tuple[int, ...] = ()) -> None:
        self._hash = hashlib.blake2b(digest_size=24)
        self._seen: dict[int, int] = {}
        self._kept: list[Any] = []
        #: The kernels being read around this one.
        self._inside = inside

    def hexdigest(self) -> str:
        return self._hash.hexdigest()

    def _word(self, *words: Any) -> None:
        for word in words:
            data = word if isinstance(word, bytes) else str(word).encode(
                "utf-8", "surrogatepass"
            )
            self._hash.update(b"%d:" % len(data))
            self._hash.update(data)

    # {{{ values

    def value(self, obj: Any, name: str) -> None:
        """Read ``obj``; ``name`` is what a message calls it."""
        kind = type(obj)
        if kind in _ATOMS:
            self._word("atom", kind.__name__, repr(obj))
            return
        number = self._seen.get(id(obj))
        if number is not None:
            self._word("again", number)
            return
        self._seen[id(obj)] = len(self._seen)
        self._kept.append(obj)

        if kind is tuple or kind is list:
            self._word(kind.__name__, len(obj))
            for item in obj:
                self.value(item, name)
        elif kind is dict or kind is types.MappingProxyType:
            self._word("dict", len(obj))
            for key, item in obj.items():
                self.value(key, name)
                self.value(item, name)
        elif kind is set or kind is frozenset:
            self._word("set", len(obj), *sorted(self._apart(i, name) for i in obj))
        elif kind is slice:
            self._word("slice")
            for item in (obj.start, obj.stop, obj.step):
                self.value(item, name)
        elif kind is range:
            self._word("range", repr(obj))
        elif obj is Annotated:
            self._word("Annotated")
        elif get_origin(obj) is Annotated:
            self._word("annotated")
            self.value(get_args(obj), name)
        elif isinstance(obj, types.ModuleType):
            raise NoKey(
                f"{name} is the module {obj.__name__}, used as a whole; name what "
                f"is needed from it instead, as in {name}.something"
            )
        elif isinstance(obj, type):
            self._type(obj, name)
        elif kind is types.FunctionType:
            self.function(obj, name)
        elif kind is types.BuiltinFunctionType:
            self._builtin(obj, name)
        elif kind is types.MethodType:
            self._word("method")
            self.value(obj.__self__, name)
            self.value(obj.__func__, name)
        elif _package(kind.__module__) == "numpy":
            self._numpy(obj, name)
        elif _package(kind.__module__) == "islpy":
            self._word("isl", kind.__name__, str(obj))
        elif _package(kind.__module__) in _KNOWN and _is_where_it_says(kind):
            self._known(obj, name)
        else:
            raise NoKey(
                f"{name} is a {kind.__module__}.{kind.__qualname__}, whose content "
                "loopty cannot read; keep the numbers, arrays and functions the "
                "kernel uses in plain variables"
            )

    def _apart(self, obj: Any, name: str) -> str:
        reader = _Reader(self._inside)
        reader.value(obj, name)
        return reader.hexdigest()

    def _type(self, obj: type, name: str) -> None:
        module = obj.__module__
        if module == "builtins" and (
            obj.__name__ in _BUILTINS or issubclass(obj, BaseException)
        ):
            self._word("type", obj.__name__)
            return
        if _package(module) in (*_KNOWN, "numpy", "typing", "collections") or (
            obj is Fraction
        ):
            if _is_where_it_says(obj):
                self._word("type", module, obj.__qualname__)
                return
        raise NoKey(
            f"{name} is the class {module}.{obj.__qualname__}, whose content "
            "loopty cannot read; use functions and plain values in a kernel"
        )

    def _builtin(self, obj: Any, name: str) -> None:
        module, word = obj.__module__, obj.__name__
        if (module == "builtins" and word in _BUILTINS) or (
            module == "math" and getattr(sys.modules["math"], word, None) is obj
        ):
            self._word("builtin", module, word)
            return
        if _package(module) == "numpy" and word in _NUMPY:
            self._word("builtin", module, word)
            return
        raise NoKey(f"what {name}() gives may differ from one run to the next")

    def _numpy(self, obj: Any, name: str) -> None:
        import numpy as np

        if type(obj) is np.ndarray and obj.dtype.kind in "biufcSU":
            self._word("array", obj.dtype.str, obj.shape)
            self._word(np.ascontiguousarray(obj).tobytes())
        elif isinstance(obj, np.generic) and obj.dtype.kind in "biufc":
            self._word("scalar", obj.dtype.str, obj.tobytes())
        elif isinstance(obj, np.dtype):
            self._word("dtype", obj.str, repr(obj))
        elif isinstance(obj, np.ufunc) and getattr(np, obj.__name__, None) is obj:
            self._word("ufunc", obj.__name__)
        elif getattr(obj, "__name__", None) in _NUMPY and (
            getattr(np, obj.__name__, None) is obj
        ):
            self._word("numpy", obj.__name__)
        else:
            raise NoKey(
                f"{name} is numpy's, and loopty does not know that it gives the "
                "same result in every run"
            )

    def _known(self, obj: Any, name: str) -> None:
        """An object of loopty's, lanky's or pymbolic's: its type and its state."""
        from loopty.ir.kernel import Kernel
        from loopty.ir.library import LibraryFunction

        kind = type(obj)
        self._word("object", kind.__module__, kind.__qualname__)
        if kind is Kernel:
            self._word(_kernel_digest(obj, self._inside))
            return
        if kind is LibraryFunction:
            # What the compiled code calls, and what stands for it on numbers.
            self._word(obj.identity, *obj.origin, obj.parameters, obj.within)
            if not _is_where_it_says(obj) or obj.origin[0] not in _FUNCTIONS:
                self.value(obj.reference, name)
            return
        if isinstance(obj, enum.Enum):
            self._word(obj.name)
            return
        state: dict[str, Any] = {}
        for base in kind.__mro__:
            slots = base.__dict__.get("__slots__", ())
            for slot in (slots,) if isinstance(slots, str) else slots:
                state[slot] = getattr(obj, slot, None)
        state.update(getattr(obj, "__dict__", {}))
        if dataclasses.is_dataclass(obj):
            for field in dataclasses.fields(obj):
                state[field.name] = getattr(obj, field.name, None)
        for key in sorted(state):
            if key not in _MEMOS:
                self._word(key)
                self.value(state[key], f"{name}.{key}")

    # }}}

    # {{{ code

    def function(self, fn: types.FunctionType, shown: str) -> None:
        """A function: its code and text, and everything it reads."""
        module, name = fn.__module__, fn.__qualname__
        if module in _FUNCTIONS and _is_where_it_says(fn):
            self._word("function", module, name)
            return
        if _package(module) == "numpy":
            self._numpy(fn, shown)
            return
        self._word("function", module, name, _text(fn))
        if fn.__type_params__:
            raise NoKey(f"{name} has type parameters, which loopty does not read here")
        self.value(fn.__defaults__, f"a default of {name}")
        self.value(fn.__kwdefaults__, f"a default of {name}")
        self.value(dict(fn.__dict__), f"an attribute of {name}")
        cells = fn.__closure__ or ()
        for free, cell in zip(fn.__code__.co_freevars, cells, strict=True):
            try:
                inside = cell.cell_contents
            except ValueError:
                raise NoKey(f"{free}, which {name} reads, has no value yet") from None
            self._word("closure", free)
            self.value(inside, free)
        self._code(fn.__code__, fn, name)

    def _code(self, code: types.CodeType, fn: types.FunctionType, name: str) -> None:
        self._word(
            "code", code.co_name, code.co_argcount, code.co_posonlyargcount,
            code.co_kwonlyargcount, code.co_flags, code.co_varnames, code.co_names,
            code.co_freevars, code.co_cellvars, code.co_code, code.co_exceptiontable,
        )
        steps = list(dis.get_instructions(code))
        for at, step in enumerate(steps):
            if step.opname in ("IMPORT_NAME", "STORE_GLOBAL", "DELETE_GLOBAL"):
                what = "assigns the global"
                if step.opname == "IMPORT_NAME":
                    what = "imports"
                raise NoKey(f"{name} {what} {step.argval} while it runs")
            if "ATTR" in step.opname and step.argval in _UNREADABLE:
                raise NoKey(
                    f"{name} uses .{step.argval}, whose result depends on more than "
                    "the source"
                )
            if "GLOBAL" in step.opname or step.opname == "LOAD_NAME":
                chain = []
                for after in steps[at + 1:]:
                    if after.opname != "LOAD_ATTR":
                        break
                    chain.append(after.argval)
                self.name(step.argval, chain, _scope(fn))
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                self._code(const, fn, name)
            elif isinstance(const, str) and const in _UNREADABLE:
                raise NoKey(f"{name} names {const!r}, which leads outside the source")
            else:
                self.value(const, f"a constant of {name}")

    def name(self, name: str, chain: list[str], scope: Mapping[str, Any]) -> None:
        """What ``name.a.b`` stands for: through modules, to the first value."""
        obj = scope.get(name, _MISSING)
        shown = name
        for part in chain:
            if not isinstance(obj, types.ModuleType):
                break
            obj = getattr(obj, part, _MISSING)
            shown = f"{shown}.{part}"
        self._word("name", shown)
        if obj is _MISSING:
            self._word("unbound")
        else:
            self.value(obj, shown)

    def annotations(self, tree: ast.AST, scope: Mapping[str, Any]) -> None:
        """The names an annotation uses."""
        if isinstance(tree, ast.Attribute | ast.Name):
            chain: list[str] = []
            node: ast.AST = tree
            while isinstance(node, ast.Attribute):
                chain.append(node.attr)
                node = node.value
            if isinstance(node, ast.Name):
                self.name(node.id, chain[::-1], scope)
                return
        if isinstance(tree, ast.Constant) and isinstance(tree.value, str):
            inner = _parsed(tree.value)
            if inner is not None:
                self.annotations(inner, scope)
            return
        for child in ast.iter_child_nodes(tree):
            self.annotations(child, scope)

    # }}}


def _scope(fn: types.FunctionType) -> dict[str, Any]:
    own = fn.__globals__.get("__builtins__", builtins)
    own = own if isinstance(own, dict) else vars(own)
    return _Scope(fn.__globals__, own)


class _Scope(dict):
    """A function's globals over its builtins, read without copying them."""

    def __init__(self, names: dict[str, Any], under: Mapping[str, Any]) -> None:
        super().__init__()
        self._names, self._under = names, under

    def get(self, name: str, default: Any = None) -> Any:
        if name in self._names:
            return self._names[name]
        return self._under.get(name, default)


_FUNC_TEXT_CACHE: weakref.WeakKeyDictionary[types.FunctionType, str] = (
    weakref.WeakKeyDictionary()
)


def _text(fn: types.FunctionType) -> str:
    """The function's source text, which a trace reads for local arrays and names."""
    cached = _FUNC_TEXT_CACHE.get(fn)
    if cached is not None:
        return cached
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError, SyntaxError, IndexError):
        src = ""
    _FUNC_TEXT_CACHE[fn] = src
    return src


def _parsed(text: str) -> ast.AST | None:
    try:
        return ast.parse(text.lstrip(" \t"), mode="eval")
    except SyntaxError:
        return None


def _written_annotations(fn: types.FunctionType) -> Iterator[Any]:
    """A kernel's annotations: its signature's, and its body's ``x: Arr[...]``."""
    yield from inspect.get_annotations(fn, eval_str=False).values()
    try:
        tree = ast.parse(_text(fn))
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            yield node.annotation


def _kernel_digest(kernel: Any, inside: tuple[int, ...] = ()) -> str:
    """The digest of one kernel, which holds those of the kernels it calls.

    A kernel is traced once and its term kept, so a kernel whose digest is no
    longer the one of its first use would be keyed by what it was not made from.
    """
    digest = _own_digest(kernel, inside)
    first = kernel.__dict__.get("_seen_as")
    if first is None and kernel.__dict__.get("_term") is not None:
        raise NoKey(f"{kernel.qualname} was made by a program, not written")
    if first is not None and first != digest:
        raise NoKey(
            first.partition("!")[2]
            or f"something {kernel.qualname} uses was changed after its first use"
        )
    return digest


def _own_digest(kernel: Any, inside: tuple[int, ...]) -> str:
    name = kernel.qualname
    if id(kernel) in inside:
        raise NoKey(f"{name} calls itself")
    if kernel.uses:
        raise NoKey(f"{name} cites theorems, which loopty does not read here")
    fn = kernel.fn
    if type(fn) is not types.FunctionType:
        raise NoKey(f"{name} is not a plain function")
    reader = _Reader((*inside, id(kernel)))
    reader._word("kernel", kernel.__name__, name, kernel.module)
    for part in (
        kernel._type_bindings, kernel._const_values, kernel._precision_overrides,
        kernel._accum_dtype,
    ):
        reader.value(part, f"a parameter of {name}")
    reader.function(fn, name)
    scope = _Scope(kernel._annotation_locals, _scope(fn))
    for annotation in _written_annotations(fn):
        if isinstance(annotation, ast.AST):
            reader.annotations(annotation, scope)
        elif isinstance(annotation, str):
            tree = _parsed(annotation)
            if tree is not None:
                reader.annotations(tree, scope)
        else:
            reader.value(annotation, f"an annotation of {name}")
    return reader.hexdigest()


def seen_as(kernel: Any) -> str:
    """The kernel's digest as it is first used, or ``!`` and why it has none."""
    from loopty.backends.disk_cache import cache_root

    if cache_root() is None:
        return "!the disk cache was off when the kernel was first used"
    try:
        return _own_digest(kernel, ())
    except NoKey as why:
        return f"!{why}"
    except Exception as exc:  # noqa: BLE001 - a kernel without a key is only slower
        return f"!{kernel.qualname} could not be read: {type(exc).__name__}: {exc}"


def _settings() -> list[tuple[str, str]]:
    return sorted(
        (name, value)
        for name, value in os.environ.items()
        if name.startswith(("LOOPTY_", "LANKY_")) and name not in _NOT_SETTINGS
    )


def kernel_key(kernel: Any, schedule: Any, options: Mapping[str, Any], cc: str) -> str:
    """The key of a kernel, the function that schedules it, and its build.

    Raises :class:`NoKey` where something cannot be read for its content.
    """
    from loopty.backends import build_cache
    from loopty.backends.disk_cache import compiler_identity, python_abi_fingerprint
    from loopty.backends.native_c import host_cpu_fingerprint

    versions = build_cache._versions()
    if versions is None:
        raise NoKey("loopty's own source changed after this process imported it")
    for flag in options.get("extra_flags") or ():
        if "/" in str(flag) or str(flag).startswith(("-I", "-i", "-l", "-L", "@")):
            raise NoKey(f"the compiler flag {flag} names files loopty does not read")
    reader = _Reader()
    try:
        reader.value(
            [
                versions, python_abi_fingerprint(), compiler_identity(cc),
                host_cpu_fingerprint(), _settings(), dict(sorted(options.items())),
            ],
            "an option of the build",
        )
        reader._word(_kernel_digest(kernel))
        reader.value(schedule, "the schedule's function")
    except NoKey:
        raise
    except Exception as exc:
        raise NoKey(f"it could not be read: {type(exc).__name__}: {exc}") from exc
    return reader.hexdigest()
