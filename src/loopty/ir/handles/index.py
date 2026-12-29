"""Term name indexing, source-name inspection, and base handle primitives."""

from __future__ import annotations

import ast
import inspect
import textwrap
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module

if TYPE_CHECKING:
    from loopty.ir.source import Named
    from loopty.ir.term import Binder, Callsite, Term

_term: Any = _lazy_module("loopty.ir.term", globals(), "_term")
_kernel: Any = _lazy_module("loopty.ir.kernel", globals(), "_kernel")


class ShadowedName(UserWarning):
    """A loop, an array or a size named like an attribute of the API."""


#: What a call's short form yields to: its own attributes.
_CALL_ATTRIBUTES = frozenset(
    {"loops", "arrays", "calls", "sizes", "checks", "path", "where", "kernel", "root"}
)

_NO_SHORT_FORM = (
    "a name that starts with an underscore has no short form, because Python keeps "
    "such attributes for itself; write"
)

#: The long form of each kind of name: ``k.loops.i``.
_PLURAL = {
    "loop": "loops",
    "array": "arrays",
    "call": "calls",
    "size": "sizes",
    "check": "checks",
}


def _joined(items: Sequence[str], word: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {word} {items[-1]}"


# {{{ what a term holds


def binders_of(term: Term) -> tuple[Binder, ...]:
    """The loops of ``term``'s source: its records, or its statements' loops."""
    if term.binders:
        return term.binders
    from loopty.ir.trace import reductions_in

    out: dict[str, Binder] = {}
    for stmt in term.stmts:
        for name in stmt.inames:
            out.setdefault(name, _term.Binder(name, name, stmt.where))
        for reduction in reductions_in(stmt.expr):
            for name in reduction.inames:
                out.setdefault(name, _term.Binder(name, name, stmt.where, sum=True))
    return tuple(out.values())


def callsites_of(term: Term) -> tuple[Callsite, ...]:
    """The calls ``term`` holds: its records, or its program scopes and calls."""
    if term.callsites:
        return term.callsites
    return (
        *(
            _term.Callsite((scope.call,), scope.kernel, scope.where)
            for scope in term.scopes
        ),
        *(
            _term.Callsite((*call.within, call.label), call.callee, call.where)
            for call in term.calls
        ),
    )


def checks_of(term: Term) -> tuple[Binder, ...]:
    """The loops of a program's checked points, each as a binder of its call."""
    out: list[Binder] = []
    for stmt_id, (labels, param) in checked_points(term).items():
        stmt = term.stmt(stmt_id)
        for iname in stmt.inames:
            binder = _term.Binder(iname, param, stmt.where, scope=labels)
            if binder not in out:
                out.append(binder)
    return tuple(out)


def checked_points(term: Term) -> dict[str, tuple[tuple[str, ...], str]]:
    """Each statement of a program's checked point, with its call and parameter."""
    flags = {flag for flag, _message in term.checks}
    out: dict[str, tuple[tuple[str, ...], str]] = {}
    for stmt in term.stmts:
        if stmt.assignee.array not in flags or ".check." not in stmt.id:
            continue
        label, _check, rest = stmt.id.partition(".check.")
        out[stmt.id] = ((label,), rest.split(".", 1)[0])
    return out


def _count(label: str) -> int:
    """Which call of its kernel a label is: ``dot`` the first, ``dot@3`` the third."""
    _name, _at, count = label.partition("@")
    return int(count) if count.isdigit() else 1


def _arrays_of(term: Term) -> dict[str, str]:
    """The arrays of a term a schedule names, by name: parameters and its own."""
    flags = {flag for flag, _message in term.checks}
    out = {name: name for name, typ in term.params if isinstance(typ, _term.ArrType)}
    out.update((name, name) for name, _typ in term.temporaries if name not in flags)
    return out


class _Index:
    """What a term holds, scope by scope, and how each thing is printed."""

    def __init__(self, term: Term, root: Any) -> None:
        self.term = term
        self.root = root
        self.name = getattr(root, "__name__", None) or term.name
        self.binders = binders_of(term)
        self.sites = {site.labels: site for site in callsites_of(term)}
        self.loops: dict[tuple[str, ...], dict[str, list[Binder]]] = {}
        for binder in self.binders:
            self.loops.setdefault(binder.scope, {}).setdefault(
                binder.binder, []
            ).append(binder)
        self.calls: dict[tuple[str, ...], dict[str, list[tuple[str, ...]]]] = {}
        for labels, site in self.sites.items():
            self.calls.setdefault(labels[:-1], {}).setdefault(site.kernel, []).append(
                labels
            )
        for kernels in self.calls.values():
            for labels in kernels.values():
                labels.sort(key=lambda path: _count(path[-1]))
        self.root_arrays = _arrays_of(term)
        #: The loops of the program's checked points (:func:`checks_of`), by
        #: the call they check and the callee's parameter: ``p.gather.checks.idx``.
        self.check_binders = checks_of(term)
        self.check_stmts = checked_points(term)
        self.checks: dict[tuple[str, ...], dict[str, list[Binder]]] = {}
        for binder in self.check_binders:
            self.checks.setdefault(binder.scope, {}).setdefault(
                binder.binder, []
            ).append(binder)
        self._checking = frozenset(self.check_binders)

    # {{{ names in a scope

    def arrays(self, labels: tuple[str, ...]) -> dict[str, str]:
        """The arrays of a scope, each with the term's array it is."""
        if not labels:
            return dict(self.root_arrays)
        site = self.sites.get(labels)
        return {} if site is None else dict(site.arrays)

    def sizes(self, labels: tuple[str, ...]) -> tuple[str, ...]:
        """The sizes of a scope: the term's, at its root, and none in a call."""
        return tuple(self.term.sizes) if not labels else ()

    def kinds(self, labels: tuple[str, ...], name: str) -> list[str]:
        """What ``name`` names in a scope: ``loop``, ``array``, ``call``, ``size``."""
        out = []
        if name in self.loops.get(labels, {}):
            out.append("loop")
        if name in self.arrays(labels):
            out.append("array")
        if name in self.calls.get(labels, {}):
            out.append("call")
        if name in self.sizes(labels):
            out.append("size")
        return out

    def names(self, labels: tuple[str, ...]) -> list[str]:
        """Every name of a scope, for ``dir``."""
        return list(
            dict.fromkeys(
                [
                    *self.loops.get(labels, {}),
                    *self.arrays(labels),
                    *self.calls.get(labels, {}),
                    *self.sizes(labels),
                ]
            )
        )

    def contents(self, labels: tuple[str, ...]) -> str:
        """What a scope has: ``its loops are i, a and b; its arrays C and R``."""
        parts = []
        for word, names in (
            ("loops", list(self.loops.get(labels, {}))),
            ("arrays", list(self.arrays(labels))),
            ("calls", list(self.calls.get(labels, {}))),
            ("sizes", list(self.sizes(labels))),
            ("checks", list(self.checks.get(labels, {}))),
        ):
            if names:
                verb = "" if parts else " are"
                parts.append(f"its {word}{verb} {_joined(names)}")
        return "; ".join(parts) or "it has no loops, arrays or calls"

    # }}}

    # {{{ paths

    def segments(self, labels: Sequence[str]) -> list[str]:
        """The printed segments of a scope: ``unpack``, or ``unpack[1]``."""
        out = []
        for depth in range(1, len(labels) + 1):
            path = tuple(labels[:depth])
            site = self.sites.get(path)
            if site is None:
                out.append(path[-1])
                continue
            siblings = self.calls.get(path[:-1], {}).get(site.kernel, [path])
            if len(siblings) > 1:
                out.append(f"{site.kernel}[{siblings.index(path)}]")
            else:
                out.append(site.kernel)
        return out

    def scope_path(self, labels: Sequence[str]) -> str:
        """``l2p.unpack``: the path of a scope."""
        return ".".join([self.name, *self.segments(labels)])

    def binder_path(self, binder: Binder) -> str:
        """``l2p.reconstruct.box``, or ``k.i[1]`` for a second loop of one name."""
        if binder in self._checking:
            same = self.checks[binder.scope][binder.binder]
            name = binder.binder
            if len(same) > 1:
                name = f"{name}[{same.index(binder)}]"
            return f"{self.scope_path(binder.scope)}.checks.{name}"
        same = self.loops.get(binder.scope, {}).get(binder.binder, [binder])
        name = binder.binder
        if len(same) > 1:
            name = f"{name}[{same.index(binder)}]"
        if self.kinds(binder.scope, binder.binder) != ["loop"] or _shadowed(
            self, binder.scope, binder.binder
        ):
            name = f"loops.{name}"
        return f"{self.scope_path(binder.scope)}.{name}"

    def array_path(self, labels: tuple[str, ...], name: str) -> str:
        """``l2p.R``, or ``l2p.arrays.R`` where the short form is not the array."""
        if self.kinds(labels, name) != ["array"] or _shadowed(self, labels, name):
            name = f"arrays.{name}"
        return f"{self.scope_path(labels)}.{name}"

    def size_path(self, name: str) -> str:
        """``mass_action.nc``, or ``mass_action.sizes.nc``."""
        if self.kinds((), name) != ["size"] or _shadowed(self, (), name):
            name = f"sizes.{name}"
        return f"{self.name}.{name}"

    # }}}


def _shadowed(index: _Index, labels: tuple[str, ...], name: str) -> bool:
    """Whether the short form of ``name`` in a scope is an attribute instead."""
    if name.startswith("_"):
        return True
    if labels:
        return name in _CALL_ATTRIBUTES
    return name in _api_names(index.root)


_CLASS_API_NAMES: dict[type, frozenset[str]] = {}
_TERM_INDEX: dict[int, tuple[Term, _Index]] = {}


def _api_names(root: Any) -> frozenset[str]:
    """The attributes of a kernel's or a program's API, which short forms yield to."""
    if isinstance(root, _kernel.Kernel):
        d = root.__dict__
        cached = d.get("_api_names_cache")
        if cached is not None and cached[0] == len(d):
            return cached[1]
        cls = type(root)
        cls_names = _CLASS_API_NAMES.get(cls)
        if cls_names is None:
            cls_names = frozenset(n for n in dir(cls) if not n.startswith("_"))
            _CLASS_API_NAMES[cls] = cls_names
        extra = [n for n in d if not n.startswith("_") and n not in cls_names]
        result = cls_names | frozenset(extra) if extra else cls_names
        d["_api_names_cache"] = (len(d) + ("_api_names_cache" not in d), result)
        return result
    return frozenset()


def _index(root: Any) -> _Index:
    """The index of a kernel's, a program's or a term's names, kept with it."""
    if isinstance(root, _term.Term):
        cached = _TERM_INDEX.get(id(root))
        if cached is not None and cached[0] is root:
            return cached[1]
        index = _Index(root, root)
        if len(_TERM_INDEX) >= 64:
            _TERM_INDEX.clear()
        _TERM_INDEX[id(root)] = (root, index)
        return index
    term = root.term
    cached = root.__dict__.get("_handles_index")
    if cached is not None and cached.term is term:
        return cached
    index = _Index(term, root)
    root.__dict__["_handles_index"] = index
    return index


#: The last terms :func:`statement_names` named, by identity, with their names.
_NAMED: dict[int, tuple[Term, Named]] = {}


def statement_names(term: Term, index: _Index | None = None) -> Named:
    """``term``'s statements as a message names them (:class:`~loopty.ir.source.Named`).
    """
    from loopty.ir.source import Named

    if index is None:
        cached = _NAMED.get(id(term))
        if cached is not None and cached[0] is term:
            return cached[1]
        try:
            named = statement_names(term, _Index(term, term))
        except Exception:  # noqa: BLE001 - named by labels and names, then
            named = Named(term.stmts, binders=term.binders)
        if len(_NAMED) >= 16:
            _NAMED.clear()
        _NAMED[id(term)] = (term, named)
        return named
    calls: dict[str, tuple[str, ...]] = {}
    inlined_at: dict[str, str] = {}
    for found in term.scopes:
        for stmt_id in found.statements:
            calls[stmt_id] = (found.call,)
    sites = {(*call.within, call.label): call.where for call in term.calls}
    for call in term.calls:
        scope = (*call.within, call.label)
        chain = ", ".join(
            f"{index.scope_path(scope[:depth])} called at {sites[scope[:depth]]}"
            for depth in range(len(scope), 0, -1)
            if scope[:depth] in sites
        )
        for stmt_id in call.statements:
            calls.setdefault(stmt_id, scope)
            inlined_at.setdefault(stmt_id, chain)

    def called(stmt_id: str) -> str:
        labels = calls.get(stmt_id)
        if labels is None:
            labels = (stmt_id.rsplit(".", 1)[0],)
        return index.scope_path(labels)

    def arrays(name: str) -> str:
        if name in index.root_arrays:
            return index.array_path((), name)
        return name

    return Named(
        term.stmts,
        called=called,
        calls=lambda label: index.scope_path((label,)),
        arrays=arrays,
        binders=term.binders,
        inlined_at=inlined_at,
    )


# }}}


# {{{ base handle types


class Handle:
    """A path from a kernel, a program or a term to something in it."""

    def __init__(self, index: _Index) -> None:
        self._index = index

    @property
    def root(self) -> Any:
        """The kernel, the program or the term the path starts from."""
        return self._index.root

    @property
    def path(self) -> str:
        raise NotImplementedError

    @property
    def where(self) -> str:
        raise NotImplementedError

    def _key(self) -> tuple:
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._index.root is other._index.root and self._key() == other._key()

    def __hash__(self) -> int:
        return hash((type(self).__name__, id(self._index.root), self._key()))

    def __repr__(self) -> str:
        return self.path

    __str__ = __repr__


class _IndexArithmetic:
    """Arithmetic shared by size conditions and scoped affine coordinates."""

    def _binary(self, other: Any, build: Any) -> Any:
        raise NotImplementedError

    def __add__(self, other: Any) -> Any:
        from lanky.ir import Add

        return self._binary(other, lambda a, b: Add((a, b)))

    def __radd__(self, other: Any) -> Any:
        from lanky.ir import Add

        return self._binary(other, lambda a, b: Add((b, a)))

    def __sub__(self, other: Any) -> Any:
        from lanky.ir import Add, Product

        return self._binary(other, lambda a, b: Add((a, Product((-1, b)))))

    def __rsub__(self, other: Any) -> Any:
        from lanky.ir import Add, Product

        return self._binary(other, lambda a, b: Add((b, Product((-1, a)))))

    def __mul__(self, other: Any) -> Any:
        from lanky.ir import Product

        return self._binary(other, lambda a, b: Product((a, b)))

    def __rmul__(self, other: Any) -> Any:
        from lanky.ir import Product

        return self._binary(other, lambda a, b: Product((b, a)))

    def __floordiv__(self, other: Any) -> Any:
        from lanky.ir import FloorDiv

        return self._binary(other, FloorDiv)

    def __mod__(self, other: Any) -> Any:
        from lanky.ir import Remainder

        return self._binary(other, Remainder)

    def __neg__(self) -> Any:
        from lanky.ir import Product

        return self._binary(-1, lambda a, b: Product((b, a)))


@dataclass(frozen=True)
class SumsKey:
    """The sums over one binder in what an array's statements store: ``f.o.j``."""

    labels: tuple[str, ...]
    array: str
    binder: str

    @property
    def name(self) -> str:
        """No loop of the term has this name, so no printed loop takes it."""
        return f"{self.array}.{self.binder}"

    @property
    def sum(self) -> bool:
        return True

    @property
    def scope(self) -> tuple[str, ...]:
        return self.labels

    where = ""


# }}}


# {{{ the names a definition gives, read without tracing it


def definition_names(root: Any) -> list[tuple[str, str]]:
    """The binders and parameters of a definition, each with its kind."""
    fn = root.fn
    code = fn.__code__
    count = code.co_argcount + code.co_kwonlyargcount
    annotations = getattr(fn, "__annotations__", {}) or {}
    out = []
    for name in code.co_varnames[:count]:
        # a kernel's array parameter is annotated Arr[...]; a scalar is no
        # handle, and a composite kernel's unannotated parameters are mostly arrays
        text = str(annotations.get(name, ""))
        if getattr(root, "_is_composition", False) or "Arr[" in text:
            out.append((name, "array"))
    tree = _function_tree(fn)
    if tree is not None:
        out += [(name, "loop") for name in _targets(tree)]
    return out


def warn_shadowed(root: Any) -> None:
    """Warn of a binder or a parameter named like an attribute of the API."""
    api = _api_names(root)
    owner = getattr(root, "__name__", "kernel")
    kind = type(root).__name__
    seen = set()
    for name, what in definition_names(root):
        if name not in api or name in seen or name.startswith("_"):
            continue
        seen.add(name)
        long_form = "loops" if what == "loop" else "arrays"
        warnings.warn(
            ShadowedName(
                f"the {what} {name} of {owner} ({root.where}) has the name of "
                f"{kind}.{name}, so {owner}.{name} is not the {what}; a schedule "
                f"names it {owner}.{long_form}.{name}"
            ),
            stacklevel=4,
        )


def _function_tree(fn: Any) -> ast.AST | None:
    """The function's definition, parsed, or ``None`` where it cannot be read."""
    try:
        source = textwrap.dedent(inspect.getsource(fn))
        return ast.parse(source)
    except (OSError, TypeError, SyntaxError, IndentationError):
        return None


def _targets(tree: ast.AST) -> list[str]:
    """The names the ``for`` loops and generators of a body bind, in order."""
    out: list[str] = []

    def names(target: ast.AST) -> Iterable[str]:
        if isinstance(target, ast.Name):
            yield target.id
        elif isinstance(target, ast.Tuple | ast.List):
            for element in target.elts:
                yield from names(element)

    for node in ast.walk(tree):
        if isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            out.extend(names(node.target))
    return list(dict.fromkeys(out))


# }}}
