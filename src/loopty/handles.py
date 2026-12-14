"""Handles: what a schedule names a loop, an array or a call by.

A schedule step acts on loops and arrays, and a loop's name is a poor way to
say which. The binders of two kernels collide once a program composes them
(``unpack``'s ``box`` and ``reconstruct``'s ``box`` are ``box`` and ``box_0``
in the program's term), a fusion makes two loops one, a split makes one loop
two, and the loops a program zeroes its arrays in are named by loopty and not
by the source. So a schedule names what it acts on by where it is in the source,
a path from the kernel or the program it schedules::

    l2p.reconstruct.box     # the loop box of the call of reconstruct in l2p
    l2p.R                   # the array R that l2p makes
    reconstruct.b           # the loop b of the kernel reconstruct
    mass_action.mass_ffc.j  # the loop j of the kernel mass_action calls

That path is a *handle*. It is made from the traced kernel or program, it
carries the path and the source line of what it names (:attr:`Handle.path`,
:attr:`Handle.where`), and it is resolved against a schedule only when a step
is taken, through what each step before it did to the loops.

What a path can name
--------------------

A kernel's names are its loops, the binders of its ``for`` loops and of its
sums (:class:`loopty.term.Binder`), its array parameters, its sizes, and the
kernels its body calls, each inlined where it is called
(:mod:`loopty.calls`). A program's are its calls, its arrays, the parameters
and the arrays it makes with ``Arr.zeros_like`` or ``Arr.zeros``, and its
sizes; it has no loops of its own. A call is a scope too: it has the callee's
loops and arrays, each scoped to that call, and the calls the callee makes.
``l2p.reconstruct.R`` is the array the program passed to ``reconstruct`` for
its parameter ``R``, which is ``l2p.R``, and ``l2p.reconstruct.box`` is the
loop ``box`` of that call, which no other call has. Where a program checks
what a call requires of an array before the call, since nothing decided it
(:mod:`loopty.compose`), the check runs in a loop no line of the file
writes, which is the call's, by the callee's parameter:
``p.gather.checks.idx`` is the loop over the cells of what ``gather`` takes
as ``idx`` (``p.gather.checks.idx[1]`` its second, for an array of two
axes).

Every name is reached two ways. The short form is an attribute of the
kernel, the program or the call, ``reconstruct.i``. The long form says what
kind of name it is, and never meets an attribute of the API:
``reconstruct.loops.i``, ``reconstruct.arrays.R``, ``l2p.calls.unpack``,
``l2p.arrays.R`` and ``l2p.sizes.nb``. A name that is also an attribute of
:class:`~loopty.kernel.Kernel` or :class:`~loopty.kernel.Program` (a loop
called ``term``, say) keeps the attribute: its short form is refused when the
kernel is defined, with a :class:`ShadowedName` warning that names the long
form, and a short form that names two kinds of thing, a loop and an array
of one name, is refused where it is asked for, naming both long forms.

One name can name several things of one kind. A kernel called twice in a
program is two calls, ``l2p.unpack[0]`` and ``l2p.unpack[1]`` in call
order, and ``l2p.unpack`` alone is refused with a message that lists both;
a second ``for i`` in one body is ``k.i[1]``. Indexing a name that names one
thing with ``[0]`` is the thing itself. Handles complete in an interactive
session (``dir`` lists the names), and a name that is not there is refused
with the scope and what it has: ``reconstruct has no loop, array, call or
size named t; its loops are i, a and b; its arrays C and R; its sizes nb``.

Resolution
----------

A schedule keeps, for every loop of the source, the loops of its kernel
that loop is now (:meth:`loopty.schedule.Schedule._loop_names`): at first
the loop the lowering made of it, and after each step what the step made of
that. A fusion makes the consumer's loops the producer's, so after
``fuse(l2p.unpack.box, l2p.reconstruct.box, l2p.evaluate.box)`` the three handles
are one loop. A split replaces a loop by two, which are the handle's
children, ``h.outer`` and ``h.inner`` (``tile`` makes the same children of
both its loops), and a split of a child makes grandchildren,
``h.inner.outer``. A map of :meth:`~loopty.schedule.Schedule.affine` keeps
the loops it does not rename and replaces the others by the loops it names,
which the long form reaches, ``acoustic.loops.a`` (or the schedule's own,
``diamond.loops.a``). A handle
to a loop no step left, one a split replaced or one only statements a
substitution took out ran in, is refused with the step that did it.

Arrays are not moved by steps, so an array handle resolves to the array of
the term it names; a call's array resolves to the array the call was passed.

What is printed
---------------

Everything a schedule prints names loops and arrays by these paths: its
steps (:attr:`~loopty.schedule.Schedule.history` and its repr), the
statements of its facts, its refusals and the fixes they name, and ``loopty
run``. A loop is printed by the first handle that reaches it, the producer's
after a fusion, and a loop the program made to zero an array it makes,
which the source never wrote, by the array: ``l2p.R.zeros``. No name loopy
made (``i_2``) is printed. The steps' arguments are printed as the handles
were written, so ``contract(l2p.R)`` and ``contract(l2p.reconstruct.R)``
read as they were written, and keep the facts of the two apart, as two
spellings of a step always have.

A size is a handle too, with arithmetic: ``mass_action.nc % 4 == 0`` is a
:class:`Condition` of the sizes, which is what
:meth:`~loopty.schedule.Schedule.assume` takes. ``==`` on a size builds a
condition rather than comparing, as lanky's terms do, so a size is hashed by
identity, and a condition refuses to be a ``bool``: Python reads ``1 <= n <=
4`` as ``(1 <= n) and (n <= 4)``, which would drop half of it; write ``(1 <=
n) & (n <= 4)``.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty.term import ArrType, Binder, Callsite, Term

if TYPE_CHECKING:
    from loopty.source import Named

__all__ = [
    "Array",
    "Call",
    "Kept",
    "Condition",
    "Expression",
    "Handle",
    "Loop",
    "LoopExpression",
    "Names",
    "ShadowedName",
    "Size",
    "SizeExpression",
    "Statement",
    "SumsKey",
    "binders_of",
    "callsites_of",
    "scope",
    "statement_names",
]


class ShadowedName(UserWarning):
    """A loop, an array or a size named like an attribute of the API.

    Issued when the kernel or the program is defined: its short form,
    ``k.term``, is the attribute, and the message names the long form that
    reaches the loop, ``k.loops.term``.
    """


# {{{ what a term holds


def binders_of(term: Term) -> tuple[Binder, ...]:
    """The loops of ``term``'s source: its records, or its statements' loops.

    A traced term records its binders (:attr:`loopty.term.Term.binders`).
    A term written by hand records none, and its loops are then the loops
    of its statements and of their sums, each named as the term names it,
    at the line of the first statement that runs in it.
    """
    if term.binders:
        return term.binders
    from loopty.trace import reductions_in

    out: dict[str, Binder] = {}
    for stmt in term.stmts:
        for name in stmt.inames:
            out.setdefault(name, Binder(name, name, stmt.where))
        for reduction in reductions_in(stmt.expr):
            for name in reduction.inames:
                out.setdefault(name, Binder(name, name, stmt.where, sum=True))
    return tuple(out.values())


def callsites_of(term: Term) -> tuple[Callsite, ...]:
    """The calls ``term`` holds: its records, or its program scopes and calls.

    A term written by hand that has a program's scopes or a kernel's calls
    has its calls read off them, with no arrays.
    """
    if term.callsites:
        return term.callsites
    return (
        *(Callsite((scope.call,), scope.kernel, scope.where) for scope in term.scopes),
        *(
            Callsite((*call.within, call.label), call.callee, call.where)
            for call in term.calls
        ),
    )


def checks_of(term: Term) -> tuple[Binder, ...]:
    """The loops of a program's checked points, each as a binder of its call.

    Where nothing decided a call's requirement on an array an earlier call
    wrote, the program checks it in statements of its own before the call
    (:mod:`loopty.compose`): ``gather.check.idx`` checks every cell of what
    ``gather`` takes as ``idx``. No line of the file binds their loops, so
    each is recorded here in the call's scope under the callee's parameter,
    ``binder == "idx"``, which the handle ``p.gather.checks.idx`` names.
    """
    out: list[Binder] = []
    for stmt_id, (labels, param) in checked_points(term).items():
        stmt = term.stmt(stmt_id)
        for iname in stmt.inames:
            binder = Binder(iname, param, stmt.where, scope=labels)
            if binder not in out:
                out.append(binder)
    return tuple(out)


def checked_points(term: Term) -> dict[str, tuple[tuple[str, ...], str]]:
    """Each statement of a program's checked point, with its call and parameter.

    ``{"gather.check.idx": (("gather",), "idx")}``: the statement checks
    what the call ``gather`` requires of its parameter ``idx``. A layout's
    check is two statements, ``....check.off.start`` and ``.rows``, of one
    parameter.
    """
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
    """The arrays of a term a schedule names, by name: parameters and its own.

    The flags of a program's checked points are no array of the source, and
    a table is read and never stored, so neither is among them.
    """
    flags = {flag for flag, _message in term.checks}
    out = {name: name for name, typ in term.params if isinstance(typ, ArrType)}
    out.update((name, name) for name, _typ in term.temporaries if name not in flags)
    return out


class _Index:
    """What a term holds, scope by scope, and how each thing is printed.

    ``root`` is the kernel, the program or the term the paths start from,
    and ``name`` the first segment of every path.
    """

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
        """``l2p.reconstruct.box``, or ``k.i[1]`` for a second loop of one name.

        A loop of a checked point is ``p.gather.checks.idx``, and
        ``p.gather.checks.idx[1]`` its second axis.
        """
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
    if labels:
        return name in _CALL_ATTRIBUTES
    return name in _api_names(index.root)


def _api_names(root: Any) -> frozenset[str]:
    """The attributes of a kernel's or a program's API, which short forms yield to."""
    from loopty.kernel import Kernel, Program

    if isinstance(root, Kernel | Program):
        return frozenset(
            name for name in {*dir(type(root)), *vars(root)} if not name.startswith("_")
        )
    return frozenset()


def _index(root: Any) -> _Index:
    """The index of a kernel's, a program's or a term's names, kept with it."""
    term = root if isinstance(root, Term) else root.term
    if isinstance(root, Term):
        return _Index(term, root)
    cached = root.__dict__.get("_handles_index")
    if cached is not None and cached.term is term:
        return cached
    index = _Index(term, root)
    root.__dict__["_handles_index"] = index
    return index


#: The last terms :func:`statement_names` named, by identity, with their names.
_NAMED: dict[int, tuple[Term, Named]] = {}


def statement_names(term: Term, index: _Index | None = None) -> Named:
    """``term``'s statements as a message names them (:class:`~loopty.source.Named`).

    A call and an array by their paths, ``l2p.reconstruct`` and ``l2p.R``,
    from ``index`` (a schedule's), or from the term's own: its name is the
    first segment, which is the kernel's or the program's. A term's own are
    kept for the next message about it, since every fact names a statement.
    """
    from loopty.source import Named

    if index is None:
        cached = _NAMED.get(id(term))
        if cached is not None and cached[0] is term:
            return cached[1]
        try:
            named = statement_names(term, _Index(term, term))
        except Exception:  # noqa: BLE001 - named by labels and names, then
            named = Named(term.stmts, binders=term.binders)
        if len(_NAMED) >= 16:
            _NAMED.pop(next(iter(_NAMED)))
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


# {{{ handles


class Handle:
    """A path from a kernel, a program or a term to something in it.

    ``path`` is the path as it is printed, ``l2p.reconstruct.box``, and
    ``where`` the line of the source that wrote what it names: the ``for``
    of a loop, the call of a call, the definition of an array or a size.
    A handle is resolved against a schedule of its root when a step is
    taken (see the module docstring).
    """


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
        return self._binary(other, lambda a, b: prim.Sum((a, b)))

    def __radd__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: prim.Sum((b, a)))

    def __sub__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: prim.Sum((a, prim.Product((-1, b)))))

    def __rsub__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: prim.Sum((b, prim.Product((-1, a)))))

    def __mul__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: prim.Product((a, b)))

    def __rmul__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: prim.Product((b, a)))

    def __floordiv__(self, other: Any) -> Any:
        return self._binary(other, prim.FloorDiv)

    def __mod__(self, other: Any) -> Any:
        return self._binary(other, prim.Remainder)

    def __neg__(self) -> Any:
        return self._binary(-1, lambda a, b: prim.Product((b, a)))


@dataclass(frozen=True)
class SumsKey:
    """The sums over one binder in what an array's statements store: ``f.o.j``.

    It stands where a loop handle has its :class:`~loopty.term.Binder`, so
    that a schedule keeps the loops a step made of those sums by it, as it
    keeps a loop's: ``f.o.j.outer`` after ``split(f.o.j, 4)``. ``labels`` is
    the scope of the array, ``array`` the array's name there and ``binder``
    the sums' binder as the source spells it.
    """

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


class Loop(Handle, _IndexArithmetic):
    """A loop of the source, or a loop a step made of one.

    ``binder`` is the loop's record in the term (:class:`loopty.term.Binder`),
    and ``part`` the steps' children from there, outermost first:
    ``("outer",)`` for ``h.outer`` after a split of ``h``. A loop a map of
    :meth:`~loopty.schedule.Schedule.affine` named has no binder, and is
    ``made`` there instead.
    """


    def __init__(
        self,
        index: _Index,
        binder: Binder | None,
        part: tuple[str, ...] = (),
        made: str | None = None,
        via: str | None = None,
    ) -> None:
        super().__init__(index)
        self._binder = binder
        self._part = part
        self._made = made
        #: The path of the array the loop was reached through, ``f.s`` for
        #: ``f.s.h``, which it is printed by; it names the same loop.
        self._via = via

    def _key(self) -> tuple:
        return (self._binder, self._made, self._part)

    def _binary(self, other: Any, build: Any) -> Any:
        return LoopExpression.from_loop(self)._binary(other, build)

    @property
    def binder(self) -> Binder | None:
        """The loop of the source the handle starts from, or ``None``."""
        return self._binder

    @property
    def part(self) -> tuple[str, ...]:
        """The children of splits from :attr:`binder`, outermost first."""
        return self._part

    @property
    def made(self) -> str | None:
        """The name an affine map gave a loop it made, or ``None``."""
        return self._made

    @property
    def outer(self) -> Loop:
        """The outer of the two loops a split of this one makes."""
        return Loop(
            self._index, self._binder, (*self._part, "outer"), self._made, self._via
        )

    @property
    def inner(self) -> Loop:
        """The inner of the two loops a split of this one makes."""
        return Loop(
            self._index, self._binder, (*self._part, "inner"), self._made, self._via
        )

    @property
    def path(self) -> str:
        if isinstance(self._binder, SumsKey):
            key = self._binder
            head = f"{self._index.array_path(key.labels, key.array)}.{key.binder}"
        elif self._via is not None and self._binder is not None:
            head = f"{self._via}.{self._binder.binder}"
        elif self._binder is not None:
            head = self._index.binder_path(self._binder)
        else:
            head = f"{self._index.name}.loops.{self._made}"
        return ".".join([head, *self._part])

    @property
    def where(self) -> str:
        return "" if self._binder is None else self._binder.where

    @property
    def sums(self) -> bool:
        """Whether the handle names an array's sums, ``f.o.j``, and not one loop."""
        return isinstance(self._binder, SumsKey)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(
            f"{self.path} has no {name}: the loops a loop's handle reaches are "
            f"the two a split of it makes, {self.path}.outer and {self.path}.inner"
        )


class Array(Handle):
    """An array: a parameter, an array a program makes, or a call's argument.

    ``name`` is the term's array the handle is, which a call's array is
    through what the call was passed: ``l2p.reconstruct.R`` is ``R``.
    """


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
    """Each statement's sum binders, outermost first, as the source wrote them.

    Two sums of one binder name are told apart in the order of the source,
    as :func:`loopty.schedule._first_loops` tells them apart: the term's
    reductions over a name, statement by statement, are its sum binders of
    that name, in order.
    """
    from loopty.lower import reductions_of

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
        if name.startswith("_"):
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
    """A selector resolved on the current term by part or precompute.

    Compose selectors from the same writer with arithmetic. Operand order
    and grouping follow the traced expression.
    """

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


class _Scoped(Handle):
    """A scope a path goes through: a kernel's, a program's, or a call's.

    Its short names are attributes, ``scope.i``; its long forms are
    :attr:`loops`, :attr:`arrays`, :attr:`calls` and :attr:`sizes`.
    """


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
            raise AttributeError(name)
        return _short(self._index, self._labels, name)

    def __dir__(self) -> list[str]:
        return sorted({*object.__dir__(self), *self._index.names(self._labels)})


class Root(_Scoped):
    """The scope of a term written by hand, or of a kernel seen as a scope.

    What :func:`scope` gives: a kernel and a program have their names as
    attributes of their own, and a term, whose attributes are its fields,
    has them here.
    """


    @property
    def where(self) -> str:
        return getattr(self._index.root, "where", "") or self._index.term.where


class Call(_Scoped):
    """A call: a program's call of a kernel, or a kernel's inlined call.

    Its loops and arrays are the callee's, scoped to the call:
    ``l2p.reconstruct.box`` is the loop ``box`` of this call of ``reconstruct``.
    """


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
        """The loops of the program's checks before this call, by parameter.

        Where nothing decided what the call requires of an array an earlier
        call wrote (``idx``, whose cells ``gather`` reads as points of
        ``Fin[n]``), the program checks it before the call, in a loop over
        the array's cells that no line of the file writes:
        ``p.gather.checks.idx``, which a fusion can run in the loop that
        writes the array, ``fuse(p.reverse_quiet.i, p.gather.checks.idx)``.
        """
        return Names(self._index, self._labels, "check")


class Kept(Call):
    """An array a math step keeps, and the nest that stores it (``keep=``).

    ``factored.r_pass`` is both: a step that takes an array takes it,
    ``contract(factored.r_pass)``, and its loops are the nest's, by the names
    the source gives them, ``factored.r_pass.c``
    (:meth:`loopty.schedule.Schedule.rewrite`).
    """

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
        """``streamed.m``: by the name the file gives the schedule that keeps it.

        The kernel's name would read as an array of the kernel's, which this
        is not; with no name for the schedule, the array's own.
        """
        if self._shown:
            return f"{self._shown}.{self._name}"
        return super().__repr__()


#: What a call's short form yields to: its own attributes.
_CALL_ATTRIBUTES = frozenset(
    {"loops", "arrays", "calls", "sizes", "checks", "path", "where", "kernel", "root"}
)


class _Several:
    """One name that names several things of a kind, until it is indexed.

    ``l2p.unpack`` where the program calls ``unpack`` twice, or ``k.i``
    where the body has two loops ``i``: ``[0]`` and ``[1]`` are each one,
    in the order of the source, and anything else is refused with both.
    """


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


class Names:
    """The names of one kind in a scope: the long forms, ``k.loops.i``."""


    def __init__(self, index: _Index, labels: tuple[str, ...], kind: str) -> None:
        self._index = index
        self._labels = labels
        self._kind = kind

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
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


#: The long form of each kind of name: ``k.loops.i``.
_PLURAL = {
    "loop": "loops",
    "array": "arrays",
    "call": "calls",
    "size": "sizes",
    "check": "checks",
}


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
    """The names of a kernel, a program or a term, as a scope of handles.

    A kernel and a program have them as attributes of their own,
    ``reconstruct.i`` and ``l2p.R``; a term, whose attributes are its
    fields, has them here: ``scope(term).i``.
    """
    from loopty.schedule import Schedule

    if isinstance(obj, Schedule):
        obj = obj.source
    if not isinstance(obj, Term) and not hasattr(obj, "term"):
        raise TypeError(f"{obj!r} is not a kernel, a program or a term")
    return Root(_index(obj), ())


def short_name(root: Any, name: str) -> Any:
    """``root.name`` for a kernel or a program: what :meth:`Kernel.__getattr__` gives.

    Only a name that is no attribute comes here. The kernel is traced, once,
    to know what it names; a body that cannot be traced has no names, and
    the ``AttributeError`` says why.
    """
    try:
        index = _index(root)
    except Exception as exc:  # noqa: BLE001 - a body that cannot be traced
        raise AttributeError(
            f"{getattr(root, '__name__', root)}.{name}: its body cannot be traced, "
            f"so what it names is not known: {type(exc).__name__}: {exc}"
        ) from exc
    return _short(index, (), name)


# }}}


# {{{ sizes and conditions


class SizeExpression(_IndexArithmetic):
    """An expression of sizes: ``2 * n + 1``, written with size handles.

    Arithmetic builds a larger one, a comparison a :class:`Condition`.
    ``expression`` is it in the term's names, which loopty reads as it reads
    an assumption written out (:meth:`loopty.schedule.Schedule.assume`).
    """


    def __init__(self, index: _Index, expression: Any) -> None:
        self._index = index
        self._expression = expression

    @property
    def expression(self) -> Any:
        """The expression, a pymbolic one over the term's sizes."""
        return self._expression

    def _other(self, other: Any) -> Any:
        if isinstance(other, SizeExpression):
            if other._index.root is not self._index.root:
                raise ValueError(
                    f"{self!r} and {other!r} are sizes of {self._index.name} and "
                    f"{other._index.name}; a condition is of one kernel's sizes"
                )
            return other._expression
        if isinstance(other, int) and not isinstance(other, bool):
            return other
        return NotImplemented

    def _binary(self, other: Any, build: Any) -> Any:
        if isinstance(other, Loop | LoopExpression):
            return other._binary(self, lambda lhs, rhs: build(rhs, lhs))
        value = self._other(other)
        if value is NotImplemented:
            return NotImplemented
        return SizeExpression(self._index, build(self._expression, value))

    def _compare(self, other: Any, operator: str) -> Any:
        value = self._other(other)
        if value is NotImplemented:
            return NotImplemented
        return Condition(
            self._index, (prim.Comparison(self._expression, operator, value),)
        )

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        return self._compare(other, "==")

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        return self._compare(other, "!=")

    def __lt__(self, other: Any) -> Any:
        return self._compare(other, "<")

    def __le__(self, other: Any) -> Any:
        return self._compare(other, "<=")

    def __gt__(self, other: Any) -> Any:
        return self._compare(other, ">")

    def __ge__(self, other: Any) -> Any:
        return self._compare(other, ">=")

    __hash__ = object.__hash__

    def __bool__(self) -> bool:
        raise TypeError(
            f"{self!r} is an expression of sizes, which has no truth value until "
            "a run gives the sizes; compare it, as in assume(n % 4 == 0)"
        )

    def __repr__(self) -> str:
        return _shown(self._expression, self._index)

    __str__ = __repr__


class LoopExpression(_IndexArithmetic):
    """A coordinate expression retaining each loop's handle until scheduling."""

    def __init__(self, index: _Index, expression: Any, loops: Mapping[str, Loop]):
        self._index = index
        self._expression = expression
        self._loops = MappingProxyType(dict(loops))

    @property
    def expression(self) -> Any:
        return self._expression

    @property
    def loops(self) -> Mapping[str, Loop]:
        return self._loops

    @classmethod
    def from_loop(cls, loop: Loop) -> LoopExpression:
        return cls(loop._index, prim.Variable(loop.path), {loop.path: loop})

    def _binary(self, other: Any, build: Any) -> Any:
        if isinstance(other, Loop):
            other = self.from_loop(other)
        if isinstance(other, LoopExpression | SizeExpression):
            if self._index.root is not other._index.root:
                raise ValueError(f"{self!r} and {other!r} belong to different kernels")
            more = other._loops if isinstance(other, LoopExpression) else {}
            return LoopExpression(
                self._index,
                build(self.expression, other.expression),
                self._loops | more,
            )
        if isinstance(other, int) and not isinstance(other, bool):
            return LoopExpression(
                self._index, build(self.expression, other), self.loops
            )
        return NotImplemented

    def __bool__(self) -> bool:
        raise TypeError("a loop coordinate depends on the current iteration")

    def __repr__(self) -> str:
        from pymbolic.mapper.substitutor import substitute

        sizes = {
            name: prim.Variable(self._index.size_path(name))
            for name in self._index.term.sizes
        }
        return _python(substitute(self.expression, sizes))


class Size(SizeExpression, Handle):
    """A size of a kernel or a program: ``mass_action.nc``."""


    def __init__(self, index: _Index, name: str) -> None:
        SizeExpression.__init__(self, index, prim.Variable(name))
        self._name = name

    def _key(self) -> tuple:
        return (self._name,)

    @property
    def name(self) -> str:
        """The term's name for the size."""
        return self._name

    @property
    def path(self) -> str:
        return self._index.size_path(self._name)

    @property
    def where(self) -> str:
        return getattr(self._index.root, "where", "") or self._index.term.where

    __hash__ = object.__hash__

    def __repr__(self) -> str:
        return self.path

    __str__ = __repr__


class Condition:
    """A condition of sizes: comparisons joined by ``&``, ``nc % 4 == 0``.

    What :meth:`loopty.schedule.Schedule.assume` takes. ``text`` is it in
    the term's names, as Python, and its repr in the handles' paths.
    """


    def __init__(self, index: _Index, parts: tuple[Any, ...]) -> None:
        self._index = index
        self._parts = parts

    @property
    def root(self) -> Any:
        """The kernel or the program whose sizes these are."""
        return self._index.root

    @property
    def text(self) -> str:
        """The condition in the term's names, ``nc % 4 == 0 and nc >= 1``."""
        return " and ".join(_python(part) for part in self._parts)

    def __and__(self, other: Any) -> Condition:
        if not isinstance(other, Condition):
            return NotImplemented
        if other._index.root is not self._index.root:
            raise ValueError(
                f"{self!r} and {other!r} are conditions of {self._index.name} and "
                f"{other._index.name}; a condition is of one kernel's sizes"
            )
        return Condition(self._index, (*self._parts, *other._parts))

    def __bool__(self) -> bool:
        raise TypeError(
            f"{self!r} is a condition of sizes, which has no truth value until a "
            "run gives the sizes. Join two with &, not and: (1 <= n) & (n <= 4), "
            "since Python reads 1 <= n <= 4 as (1 <= n) and (n <= 4)"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Condition):
            return NotImplemented
        return self._index.root is other._index.root and self.text == other.text

    def __hash__(self) -> int:
        return hash((id(self._index.root), self.text))

    def __repr__(self) -> str:
        return " & ".join(
            _shown(part, self._index, len(self._parts) > 1) for part in self._parts
        )

    __str__ = __repr__


def _python(expression: Any, bracketed: bool = False) -> str:
    """An expression of sizes as Python, in the term's names."""
    from pymbolic.mapper.stringifier import StringifyMapper

    text = StringifyMapper()(expression)
    return f"({text})" if bracketed else text


def _shown(expression: Any, index: _Index, bracketed: bool = False) -> str:
    """An expression of sizes as Python, each size by its path."""
    from pymbolic.mapper.substitutor import substitute

    paths = {
        name: prim.Variable(index.size_path(name))
        for name in {var.name for var in _variables(expression)}
    }
    return _python(substitute(expression, paths), bracketed)


def _variables(expression: Any) -> list[Any]:
    """The variables of a pymbolic expression."""
    from pymbolic.mapper.dependency import DependencyMapper

    return list(DependencyMapper()(expression))


# }}}


# {{{ the names a definition gives, read without tracing it


def definition_names(root: Any) -> list[tuple[str, str]]:
    """The binders and parameters of a definition, each with its kind.

    What :func:`warn_shadowed` checks when a kernel or a program is
    defined: the names that are certainly the source's, not the sizes its
    annotations might name.
    """
    from loopty.kernel import Program

    fn = root.fn
    code = fn.__code__
    count = code.co_argcount + code.co_kwonlyargcount
    annotations = getattr(fn, "__annotations__", {}) or {}
    out = []
    for name in code.co_varnames[:count]:
        # a kernel's array parameter is annotated Arr[...]; a scalar is no
        # handle, and a program's parameters are mostly arrays
        text = str(annotations.get(name, ""))
        if isinstance(root, Program) or "Arr[" in text:
            out.append((name, "array"))
    tree = _function_tree(fn)
    if tree is not None:
        out += [(name, "loop") for name in _targets(tree)]
    return out


def warn_shadowed(root: Any) -> None:
    """Warn of a binder or a parameter named like an attribute of the API.

    Its short form is the attribute (see :class:`ShadowedName`), and the
    warning, issued where the kernel or the program is defined, names the
    long form that reaches it.
    """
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


def _joined(items: Sequence[str], word: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {word} {items[-1]}"

