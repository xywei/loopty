"""Loop-carried state snapshots and outside-effect monitoring."""

from __future__ import annotations

import builtins
import dis
import functools
import importlib.util
import inspect
import os
import random
import sys
import sysconfig
import threading
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import (
    BuiltinFunctionType,
    CodeType,
    FunctionType,
    MemberDescriptorType,
    MethodType,
    ModuleType,
    SimpleNamespace,
)
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.trace import Tracer

import islpy as isl
import numpy as np
from lanky.terms import (
    Exists,
    Forall,
    Sum,
    structurally_equal,
)

from loopty.ir.expr import (
    CALL_TYPES,
    EXPR_NODE_TYPES,
    VAR_TYPES,
)

try:
    from lanky.terms import Dim as _DIM_TYPE
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.ir.arr import Arr
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.idx import Reflections
from loopty.ir.term import (
    Access,
    Reduction,
)
from loopty.ir.trace.messages import (
    _UNBOUND,
    _shown,
    current_tracer,
)


@dataclass
class _Held:
    """A list, dict or set a loop could carry state in, copied at the loop's open."""

    label: str
    root: str
    scope: str
    container: Any
    copy: Any


@dataclass
class _Snapshot:
    """What the frame running a ``for`` held when the loop level opened."""

    names: dict[str, Any]
    local: frozenset[str]
    namespace: Mapping[str, Any]
    globals: dict[str, Any]
    held: list[_Held]


# {{{ loop-carried state


def _loop_variables(
    node: Any,
    names: Collection[str],
    bound: Collection[str] = (),
    reflections: Reflections | None = None,
) -> set[str]:
    """The loop variables among ``names`` that ``node`` mentions free."""
    out: set[str] = set()

    def walk(node: Any, bound: frozenset[str]) -> None:
        if isinstance(node, VAR_TYPES):
            if reflections is not None and node.name in reflections:
                walk(reflections.get(node.name), bound)
            if node.name in names and node.name not in bound:
                out.add(node.name)
        elif isinstance(node, CALL_TYPES) and isinstance(node.function, VAR_TYPES):
            # ``exp(x)`` names a function, and no loop variable called ``exp``.
            walk(node.parameters, bound)
        elif isinstance(node, Reduction):
            inner = bound | frozenset(node.inames)
            walk(node.body, inner)
            for param in node.domain.get_var_names(isl.dim_type.param):
                if param in names and param not in inner:
                    out.add(param)
                if reflections is not None:
                    walk(reflections.get(param), inner)
        elif isinstance(node, Sum | Forall | Exists):
            from loopty.ir.trace.proxies import SymDom

            inner = bound
            for var, domain in node.binders:
                walk(getattr(domain, "bound", None), inner)
                if isinstance(domain, SymDom):
                    walk(domain.prefix, inner)
                inner = inner | {var.name}
            walk(node.body, inner)
            walk(node.guard, inner)
        elif isinstance(node, Access):
            walk(node.indices, bound)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                walk(arg, bound)
        elif isinstance(node, tuple | list):
            for item in node:
                walk(item, bound)

    walk(node, frozenset(bound))
    return out


def _same_value(before: Any, after: Any) -> bool:
    """Whether rebinding a name from ``before`` to ``after`` changed nothing."""
    if before is after:
        return True
    if isinstance(before, EXPR_NODE_TYPES) or isinstance(
        after, EXPR_NODE_TYPES
    ):
        return structurally_equal(before, after)
    if isinstance(before, tuple) and isinstance(after, tuple):
        return len(before) == len(after) and all(map(_same_value, before, after))
    from loopty.ir.trace.proxies import SymDom

    if isinstance(before, SymDom) and isinstance(after, SymDom):
        return before.array is after.array and _same_value(
            before.prefix, after.prefix
        )
    if type(before) is type(after) and isinstance(
        before, int | float | complex | str | np.generic
    ):
        return bool(before == after)
    return False


def _snapshot(frame: Any, owned: Collection[int]) -> _Snapshot:
    """What ``frame``, which is running a ``for``, holds as the loop opens."""
    names = dict(frame.f_locals)
    namespace = frame.f_globals
    rebound, read = _global_names(frame.f_code)
    held: list[_Held] = []
    seen = set(owned)

    def visit(label: str, root: str, scope: str, value: Any) -> None:
        if id(value) in seen:
            return
        if isinstance(value, tuple):
            for position, item in enumerate(value):
                visit(f"{label}[{position}]", root, scope, item)
            return
        for kind in (list, dict, set):
            if isinstance(value, kind):
                seen.add(id(value))
                held.append(_Held(label, root, scope, value, kind(value)))
                return

    for name, value in names.items():
        visit(name, name, "local", value)
    for name in sorted(rebound | read):
        if name in namespace:
            visit(name, name, "global", namespace[name])
    code = frame.f_code
    return _Snapshot(
        names=names,
        local=frozenset((*code.co_varnames, *code.co_cellvars, *code.co_freevars)),
        namespace=namespace,
        globals={name: namespace[name] for name in rebound if name in namespace},
        held=held,
    )


@functools.lru_cache(maxsize=512)
def _global_names(code: CodeType) -> tuple[frozenset[str], frozenset[str]]:
    """The globals ``code`` rebinds and reads (including nested functions)."""
    rebound: set[str] = set()
    read: set[str] = set()
    for current in _codes(code):
        for instruction in dis.get_instructions(current):
            if instruction.opname in ("STORE_GLOBAL", "DELETE_GLOBAL"):
                rebound.add(instruction.argval)
            elif instruction.opname == "LOAD_GLOBAL":
                read.add(instruction.argval)
    return frozenset(rebound), frozenset(read)


def _codes(code: CodeType) -> Iterator[CodeType]:
    """``code`` and every code object defined inside it, at any depth."""
    pending = [code]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(c for c in current.co_consts if isinstance(c, CodeType))


#: The builtins a body can ask whether a name is bound with: the namespaces
#: themselves, and the exceptions that reading an unbound name raises.
_BINDING_PROBES = ("locals", "globals", "vars", "NameError", "UnboundLocalError")


@functools.lru_cache(maxsize=512)
def _code_binding_probes(code: CodeType) -> tuple[str, ...]:
    """Probe builtin names referenced non-as-attributes anywhere inside ``code``."""
    uses: dict[str, set[str]] = {}
    for current in _codes(code):
        named = [name for name in _BINDING_PROBES if name in current.co_names]
        if not named:
            continue
        for name in named:
            uses.setdefault(name, set())
        for instruction in dis.get_instructions(current):
            if isinstance(instruction.argval, str) and instruction.argval in named:
                uses[instruction.argval].add(instruction.opname)
    return tuple(
        name
        for name, opnames in uses.items()
        if not (opnames and all(_reads_an_attribute(op) for op in opnames))
    )


def _binding_probes(frame: Any) -> list[str]:
    """The builtins in ``frame``'s code that can ask whether a name is bound."""
    candidates = _code_binding_probes(frame.f_code)
    if not candidates:
        return []
    shadows = (frame.f_locals, frame.f_globals)
    return [
        name
        for name in candidates
        if not any(name in scope for scope in shadows)
        and frame.f_builtins.get(name) is getattr(builtins, name)
    ]


def _reads_an_attribute(opname: str) -> bool:
    """Whether an instruction named ``opname`` looks its name up on an object."""
    return "ATTR" in opname or "METHOD" in opname


def _changed(held: _Held, closed: Collection[str]) -> tuple[str, Any, Any] | None:
    """The first change to a container since it was copied, or ``None``."""
    old, new, label = held.copy, held.container, held.label
    if isinstance(old, list):
        if len(old) != len(new):
            return label, old, list(new)
        cells = zip(range(len(old)), old, new)
    elif isinstance(old, dict):
        if len(old) != len(new) or not all(map(_same_value, old, new)):
            return label, old, dict(new)
        cells = zip(old, old.values(), new.values())
    else:
        # A set has no cells to name, and no order to compare in.
        ids = {id(item) for item in new}
        if len(old) == len(new) and all(
            id(item) in ids or any(_same_value(item, other) for other in new)
            for item in old
        ):
            return None
        return label, old, set(new)
    for key, before, after in cells:
        if not _same_value(before, after) and not _loop_variables(before, closed):
            return f"{label}[{_shown(key)}]", before, after
    return None



# {{{ state and effects outside the trace


#: The top-level packages that are the machinery rather than the kernel. Their
#: objects are not snapshotted, their functions are not followed, and a call
#: made from their code is not the body's effect.
_LIBRARIES = ("loopty", "lanky", "numpy", "pymbolic", "islpy", "loopy", "pytools")

#: How many levels of helper call the snapshot follows, as guard detection does
#: (:data:`loopty.ir.kernel._GUARD_SEARCH_DEPTH`).
_HELPER_DEPTH = 8


@functools.cache
def _library_roots() -> tuple[str, ...]:
    """The directories whose code belongs to a library and not to a kernel."""
    roots: list[str] = []
    for name in _LIBRARIES:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):  # pragma: no cover - a broken install
            spec = None
        for location in getattr(spec, "submodule_search_locations", None) or ():
            roots.append(os.path.realpath(location))
    paths = sysconfig.get_paths()
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        if key in paths:
            roots.append(os.path.realpath(paths[key]))
    return tuple(dict.fromkeys(roots))


@functools.lru_cache(maxsize=4096)
def _library_file(filename: str) -> bool:
    """Whether code from ``filename`` is in a library's directory."""
    if filename.startswith("<frozen"):
        return True
    if filename.startswith("<"):
        return False
    path = os.path.realpath(filename)
    roots_fn = getattr(
        sys.modules.get("loopty.ir.trace"), "_library_roots", _library_roots
    )
    return any(
        path == root or path.startswith(root + os.sep) for root in roots_fn()
    )


def _machinery_module(module: str | None, filename: str | None = None) -> bool:
    """Whether ``module``, with its code in ``filename``, is loopty's machinery."""
    if not module:
        return False
    top = module.partition(".")[0]
    if top in _LIBRARIES:
        return True
    if top not in sys.stdlib_module_names:
        return False
    return filename is None or _library_file(filename)


@dataclass(frozen=True)
class _Own:
    """The kernel's own code, which is never a library's, wherever it is installed."""

    module: str
    package: str | None

    def holds(self, module: str | None) -> bool:
        """Whether code of ``module`` is the kernel's own."""
        if not module:
            return False
        if module == self.module:
            return True
        package = self.package
        return package is not None and (
            module == package or module.startswith(package + ".")
        )


def _own_of(function: Any) -> _Own | None:
    """The kernel code of ``function``: its module, and the package holding it."""
    if isinstance(function, MethodType):
        function = function.__func__
    module = _module_of_function(function)
    if not module:
        return None
    code = getattr(function, "__code__", None)
    filename = getattr(code, "co_filename", None)
    if _machinery_module(module, filename):
        return _Own(module, None)
    dotted = module
    parent = function.__globals__.get("__package__")
    if (
        isinstance(parent, str)
        and parent
        and module != parent
        and not module.startswith(parent + ".")
    ):
        dotted = f"{parent}.{module.rpartition('.')[2]}"
    parts = dotted.split(".")
    if _machinery_module(parts[0], filename):
        # A file checked from inside one of loopty's dependencies is its
        # own module there, and the rest of the package stays machinery.
        return _Own(module, None)
    package = parts[0]
    for depth in range(1, len(parts) + 1):
        package = ".".join(parts[:depth])
        found = sys.modules.get(package)
        namespace = (
            found is not None
            and getattr(found, "__file__", None) is None
            and hasattr(found, "__path__")
        )
        if not namespace:
            break
    return _Own(module, package)


def _library(module: str | None, filename: str | None, own: _Own | None) -> bool:
    """Whether code of ``module``, in ``filename``, is a library's for this trace."""
    if own is not None and own.holds(module):
        return False
    if _machinery_module(module, filename):
        return True
    return filename is not None and _library_file(filename)


def _module_of_function(function: Any) -> str | None:
    """The module a function's code runs in, by its globals."""
    namespace = getattr(function, "__globals__", None)
    module = namespace.get("__name__") if isinstance(namespace, dict) else None
    return module if isinstance(module, str) else None


def _user_object(value: Any, own: _Own | None = None) -> bool:
    """Whether ``value`` is an object of the kernel author's, with attributes."""
    if isinstance(
        value, ModuleType | type | FunctionType | MethodType | BuiltinFunctionType
    ):
        return False
    if type(value) is SimpleNamespace:
        return True
    module = getattr(type(value), "__module__", None) or ""
    if module == "builtins":
        return False
    defined_in = getattr(sys.modules.get(module), "__file__", None)
    if _library(module, defined_in if isinstance(defined_in, str) else None, own):
        return False
    return _attributes(value) is not None


def _attributes(value: Any) -> dict[str, Any] | None:
    """The attributes ``value`` keeps, in its slots and in its ``__dict__``."""
    out: dict[str, Any] = {}
    found = False
    declared: set[str] = set()
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__")
        if slots is None:
            continue
        found = True
        for slot in (slots,) if isinstance(slots, str) else slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            name = _mangled(cls, slot)
            descriptor = cls.__dict__.get(name)
            if not isinstance(descriptor, MemberDescriptorType):
                continue
            key = name if name not in declared else f"{cls.__qualname__}.{name}"
            declared.add(name)
            try:
                out.setdefault(key, descriptor.__get__(value, cls))
            except AttributeError:
                continue
    try:
        entries = vars(value)
    except TypeError:
        pass
    else:
        found = True
        for name, item in entries.items():
            key = name if name not in declared else f"__dict__[{name!r}]"
            out.setdefault(key, item)
    return out if found else None


def _mangled(cls: type, name: str) -> str:
    """``name`` as Python stores it in ``cls``: ``__n`` in ``Box`` is ``_Box__n``."""
    stem = cls.__name__.lstrip("_")
    if name.startswith("__") and not name.endswith("__") and stem:
        return f"_{stem}{name}"
    return name


@dataclass
class _Name:
    """A name the traced code reaches outside itself, and its value then."""

    holder: str
    name: str
    scope: str
    read: Callable[[], Any]
    before: Any


@dataclass
class _Attributes:
    """An object a name holds, with a copy of its attributes then."""

    label: str
    root: str
    scope: str
    obj: Any
    copy: dict[str, Any]


@dataclass
class _Outside:
    """What the body's code reached outside the trace when it started."""

    names: list[_Name]
    held: list[_Held]
    buffers: list[_Held]
    objects: list[_Attributes]


@dataclass(frozen=True)
class _Change:
    """One piece of outside state the trace changed, with both values."""

    holder: str
    cell: str
    before: Any
    after: Any


def _read_global(namespace: Mapping[str, Any], name: str) -> Any:
    """A module global's value now, or :data:`_UNBOUND`."""
    return namespace[name] if name in namespace else _UNBOUND


def _read_cell(cell: Any) -> Any:
    """A closure cell's value now, or :data:`_UNBOUND`."""
    try:
        return cell.cell_contents
    except ValueError:
        return _UNBOUND


def _outside(
    function: Any, owned: Collection[int], own: _Own | None = None
) -> _Outside:
    """Copy the state the body's code reaches by name outside the trace."""
    names: list[_Name] = []
    held: list[_Held] = []
    buffers: list[_Held] = []
    objects: list[_Attributes] = []
    seen: set[int] = set(owned)
    recorded: set[Any] = set()
    walked: set[int] = set()
    if isinstance(function, MethodType):
        function = function.__func__
    pending: list[tuple[Any, int]] = (
        [(function, 0)] if isinstance(function, FunctionType) else []
    )

    def visit(
        value: Any, label: str, root: str, scope: str, level: int, depth: int
    ) -> None:
        if id(value) in seen:
            return
        if isinstance(value, tuple):
            for position, item in enumerate(value):
                visit(item, f"{label}[{position}]", root, scope, level, depth)
            return
        for kind in (list, dict, set):
            if isinstance(value, kind):
                seen.add(id(value))
                held.append(_Held(label, root, scope, value, kind(value)))
                return
        if isinstance(value, Arr):
            # A ragged array keeps two buffers, and a write into its offsets
            # moves where every row starts.
            parts = [(label, value.numpy())]
            if value.is_ragged:
                parts.append((f"{label}.offsets", value.offsets))
        elif isinstance(value, np.ndarray):
            parts = [(label, value)]
        else:
            parts = []
        if parts:
            for part_label, buffer in parts:
                if id(buffer) not in seen:
                    seen.add(id(buffer))
                    buffers.append(
                        _Held(part_label, root, scope, buffer, buffer.copy())
                    )
            return
        if isinstance(value, MethodType):
            value = value.__func__
        if isinstance(value, FunctionType):
            if depth < _HELPER_DEPTH and not _library(
                _module_of_function(value), value.__code__.co_filename, own
            ):
                pending.append((value, depth + 1))
            return
        if level == 0 and _user_object(value, own):
            seen.add(id(value))
            attributes = _attributes(value) or {}
            objects.append(_Attributes(label, root, scope, value, attributes))
            for attribute, item in attributes.items():
                visit(item, f"{label}.{attribute}", root, scope, 1, depth)

    while pending:
        current, depth = pending.pop()
        if id(current) in walked:
            continue
        walked.add(id(current))
        code = current.__code__
        namespace = current.__globals__
        used: set[str] = set()
        for nested in _codes(code):
            used.update(nested.co_names)
        for name in sorted(used):
            # A name the module does not bind yet is recorded as unbound: a
            # body that creates a global with ``global G`` changes it too.
            if (id(namespace), name) in recorded:
                continue
            recorded.add((id(namespace), name))
            value = _read_global(namespace, name)
            names.append(
                _Name(
                    f"the global {name!r}",
                    name,
                    "global",
                    functools.partial(_read_global, namespace, name),
                    value,
                )
            )
            if value is not _UNBOUND:
                visit(value, name, name, "global", 0, depth)
        cells = current.__closure__ or ()
        for name, cell in zip(code.co_freevars, cells, strict=False):
            if id(cell) in recorded:
                continue
            recorded.add(id(cell))
            value = _read_cell(cell)
            names.append(
                _Name(
                    f"the closure variable {name!r}",
                    name,
                    "closure",
                    functools.partial(_read_cell, cell),
                    value,
                )
            )
            if value is not _UNBOUND:
                visit(value, name, name, "closure", 0, depth)
        positional = code.co_varnames[: code.co_argcount]
        defaults = current.__defaults__ or ()
        pairs = [
            *zip(positional[len(positional) - len(defaults) :], defaults, strict=True),
            *(current.__kwdefaults__ or {}).items(),
        ]
        for name, value in pairs:
            visit(value, name, name, "default", 0, depth)
    return _Outside(names, held, buffers, objects)


def _outside_changes(outside: _Outside, tracer: Tracer) -> list[_Change]:
    """What the trace changed of the state :func:`_outside` copied."""
    loops = tracer._inames

    def exempt(after: Any) -> bool:
        return isinstance(after, VAR_TYPES) and after.name in loops

    out: list[_Change] = []
    rebound: set[tuple[str, str]] = set()
    for entry in outside.names:
        after = entry.read()
        if _same_value(entry.before, after) or exempt(after):
            continue
        rebound.add((entry.scope, entry.name))
        out.append(_Change(entry.holder, entry.name, entry.before, after))
    for held in outside.held:
        if (held.scope, held.root) in rebound:
            continue
        change = _changed(held, ())
        if change is None:
            continue
        cell, before, after = change
        kind = type(held.container).__name__
        if held.label == held.root:
            where = "closure " if held.scope == "closure" else f"{held.scope} "
            holder = f"the {where}{kind} {held.label!r}"
        else:
            holder = f"the {kind} {held.label!r}"
        out.append(_Change(holder, cell, before, after))
    for buffer in outside.buffers:
        if (buffer.scope, buffer.root) in rebound:
            continue
        change = _buffer_change(buffer)
        if change is not None:
            where = f"{buffer.scope} " if buffer.label == buffer.root else ""
            out.append(_Change(f"the {where}array {buffer.label!r}", *change))
    for entry in outside.objects:
        if (entry.scope, entry.root) in rebound:
            continue
        now = _attributes(entry.obj) or {}
        for attribute in dict.fromkeys([*entry.copy, *now]):
            before = entry.copy.get(attribute, _UNBOUND)
            after = now.get(attribute, _UNBOUND)
            if _same_value(before, after) or exempt(after):
                continue
            if before is _UNBOUND and _cached_property(entry.obj, attribute):
                continue
            out.append(
                _Change(
                    f"the attribute {attribute!r} of {entry.label!r}",
                    f"{entry.label}.{attribute}",
                    before,
                    after,
                )
            )
            break
    return out


def _buffer_change(buffer: _Held) -> tuple[str, Any, Any] | None:
    """The first cell of a numpy array that changed since it was copied, if any."""
    old, new, label = buffer.copy, buffer.container, buffer.label
    if old.shape != new.shape or old.dtype != new.dtype:
        return label, old.tolist(), new.tolist()
    flat_old = np.ascontiguousarray(old).reshape(-1)
    flat_new = np.ascontiguousarray(new).reshape(-1)
    if old.dtype.hasobject:
        differ = np.array(
            [not _same_value(a, b) for a, b in zip(flat_old, flat_new, strict=True)],
            dtype=bool,
        )
    elif flat_old.tobytes() == flat_new.tobytes():
        return None
    else:
        width = old.dtype.itemsize
        differ = np.any(
            flat_old.view(np.uint8).reshape(-1, width)
            != flat_new.view(np.uint8).reshape(-1, width),
            axis=-1,
        )
    if not differ.any():
        return None
    position = int(np.flatnonzero(differ)[0])
    index = np.unravel_index(position, old.shape)
    cell = f"{label}[{', '.join(str(int(k)) for k in index)}]"
    return cell, _python_cell(flat_old[position]), _python_cell(flat_new[position])


def _python_cell(value: Any) -> Any:
    """One cell of a numpy array as the Python value a message shows."""
    return value.item() if isinstance(value, np.generic) else value


def _cached_property(obj: Any, attribute: str) -> bool:
    """Whether ``attribute`` of ``obj`` holds the value of a ``cached_property``."""
    try:
        descriptor = inspect.getattr_static(type(obj), attribute)
    except AttributeError:
        return False
    return isinstance(descriptor, functools.cached_property)


def _outside_message(name: str, changes: Sequence[_Change]) -> str:
    """What to say about Python state outside the arrays that a trace changed."""
    holders = ", ".join(change.holder for change in changes)
    values = "; ".join(
        f"{change.cell!r} is {_shown(change.before)} before the trace and "
        f"{_shown(change.after)} after it"
        for change in changes
    )
    return (
        f"tracing {name} changed {holders} ({values}), Python state outside the "
        "kernel's array parameters. Tracing runs the body once, at one generic "
        "point, so such a change happens once in the trace and once per call "
        "natively, and the compiled kernel never makes it. Keep the state in an "
        "array parameter and write it at an index, or change it outside the "
        "kernel."
    )


def _effect_of(function: Any, first: Any) -> str | None:
    """The effect outside the arrays that calling ``function`` has, if known."""
    if function is builtins.print or function is builtins.input:
        return f"{function.__name__}()"
    if function is builtins.open:
        return "open()"
    name = getattr(function, "__name__", None)
    if not isinstance(name, str):
        return None
    owner = getattr(function, "__self__", None)
    if (owner is None or isinstance(owner, ModuleType)) and not isinstance(
        function, FunctionType
    ):
        # ``rng.normal()`` calls the unbound method with the generator first.
        prefix = type(first).__qualname__ + "."
        if getattr(function, "__qualname__", "").startswith(prefix):
            owner = first
    if isinstance(owner, random.Random):
        return f"random.{name}()"
    generators = sys.modules.get("numpy.random")
    kinds = tuple(
        getattr(generators, kind, None)
        for kind in ("RandomState", "Generator", "BitGenerator")
    )
    kinds = tuple(kind for kind in kinds if isinstance(kind, type))
    if kinds and isinstance(owner, kinds):
        return f"numpy.random.{type(owner).__name__}.{name}()"
    return None


def _call_location(code: CodeType, offset: int) -> str:
    """``file:line`` of the instruction at ``offset``, from ``co_positions``."""
    line = None
    for index, position in enumerate(code.co_positions()):
        if index == offset // 2:
            line = position[0]
            break
    return f"{os.path.basename(code.co_filename)}:{line or code.co_firstlineno}"


class _CallWatch:
    """The body's calls, seen through ``sys.monitoring`` while it is traced."""

    NAME = "loopty-trace"
    IDS = (4, 3)
    tool: int | None = None
    tried = False
    depth = 0
    #: Guards the three above. The events are the process's, and are on while any
    #: thread traces.
    lock = threading.Lock()

    @classmethod
    def start(cls) -> bool:
        """Turn the events on; whether they are on."""
        monitoring = getattr(sys, "monitoring", None)
        if monitoring is None:  # pragma: no cover - Python 3.11 and older
            return False
        with cls.lock:
            if not cls.tried:
                cls.tried = True
                for tool in cls.IDS:
                    if monitoring.get_tool(tool) is None:
                        monitoring.use_tool_id(tool, cls.NAME)
                        monitoring.register_callback(
                            tool, monitoring.events.CALL, cls.on_call
                        )
                        cls.tool = tool
                        break
            if cls.tool is None:
                return False
            if cls.depth == 0:
                monitoring.set_events(cls.tool, monitoring.events.CALL)
            cls.depth += 1
            return True

    @classmethod
    def stop(cls) -> None:
        """Turn the events off again when the outermost trace ends."""
        with cls.lock:
            cls.depth -= 1
            if cls.depth == 0 and cls.tool is not None:
                sys.monitoring.set_events(cls.tool, sys.monitoring.events.NO_EVENTS)

    @staticmethod
    def on_call(code: CodeType, offset: int, function: Any, first: Any) -> Any:
        """The ``CALL`` callback: record an effect of the body's own code."""
        try:
            tracer = current_tracer()
            if tracer is None or tracer.thread != threading.get_ident():
                return None
            # The frame one below this callback is the one making the call.
            frame = sys._getframe(1)
            module = (
                frame.f_globals.get("__name__") if frame.f_code is code else None
            )
            if not isinstance(module, str):
                module = None
            if _library(module, code.co_filename, tracer.own):
                if _machinery_module(
                    module, code.co_filename
                ) or code.co_filename.startswith("<frozen"):
                    return sys.monitoring.DISABLE
                return None
            effect = _effect_of(function, first)
            if effect is not None:
                tracer.effects.append((effect, _call_location(code, offset)))
        except Exception:  # noqa: BLE001 - a watcher never breaks the body
            return None
        return None


def _effects_message(name: str, effects: Sequence[tuple[str, str]]) -> str:
    """What to say about calls with an effect outside the arrays."""
    listed = ", ".join(f"{call} at {where}" for call, where in dict.fromkeys(effects))
    return (
        f"tracing {name} calls {listed}, an effect outside the kernel's array "
        "parameters. Tracing runs the body once, at one generic point, so the "
        "call happens once in the trace and once per iteration natively, and "
        "the compiled kernel never makes it: a print shows one symbolic value, "
        "and a random draw becomes a constant of the term. Print from the code "
        "that calls the kernel, read and write files there, and draw random "
        "numbers there and pass them in an array parameter."
    )


# }}}

