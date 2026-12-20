"""Polyhedral domains: array arguments over a set of index tuples that is not a box.

loopty's index types are isl sets, and inside a kernel much of that universe is
already used: an ``if`` restricts a statement's domain, a ragged loop iterates a
dependent sum, and dependences are exact per instance. This module brings the
same sets to the *interface*, as the domain of an array argument:

.. code-block:: python

    L: Arr[Where[i: Fin[n], j: Fin[n], j < i], Real]  # a box cut by constraints
    T: Arr[Sigma[i: Fin[n], Fin[i + 1]], Real]  # a sum with affine fibers
    B: Arr[Where[i: Fin[n], j: Fin[n], (i - j <= 1) & (j - i <= 1)], Real]
    U: Arr[Fin[n] + Fin[m], Real]  # a union of pieces

(``B`` is a band.)
Python's grammar reads ``i: Fin[n]`` inside a subscript as a slice, and lanky's
annotation scope turns the unknown names ``i`` and ``j`` into symbols, so a
binder is written where it is used and nothing is parsed. ``Where[...]`` takes
binders and then constraints, ``Sigma[...]`` binders and an unnamed last fiber,
and ``Fin[n] + Fin[m]`` is lanky's :class:`~lanky.prelude.SumType`, whose pieces
are read here. All three become one of two objects: a :class:`Polyhedron`, the
set of tuples whose ``k``-th entry lies below the ``k``-th binder's bound (which
may name the binders before it) and which satisfies every constraint, or a
:class:`Union`, whose points are ``(p, x)`` with ``x`` a point of piece ``p``.

*The type is the exact set.* :meth:`Polyhedron.isl_set` is what an in-bounds
obligation compares an access with, so ``L[i, i]`` is refused although it is a
cell of the ``n x n`` box around the triangle. A constraint is therefore
restricted to what isl states exactly: comparisons of quasi-affine terms,
joined by ``&``. ``!=`` and ``|`` are refused rather than widened, since a
domain wider than it was written would let a read outside it be decided in
bounds; a union of pieces is how a non-convex domain is written.

*Iteration is binder by binder.* ``L.dom`` runs over the points of the first
binder's domain that the constraints on it alone allow, and ``L.dom[i]`` over
the points of the second at ``i`` that every constraint on the first two
allows, and so on: a loop over ``L.dom[i]`` inside a loop over ``L.dom`` is
the domain, and a statement inside only the first runs over every ``i`` below
``n``. :meth:`Polyhedron.prefix_constraints` is that reading for the tracer and
:meth:`Fixed.fiber` for a native run, and the two agree by construction. A
fiber taken over a point outside the domain is empty, in both. The pieces of a
union are iterated by number, ``for p in U.dom``, which is a Python loop over
``range`` in a trace as well: a piece is chosen by a Python integer, and each
piece traces as a statement of its own.

*Storage is a layout, not a type.* Two layouts store the same array
(:class:`Fixed` computes both, and :mod:`loopty.lower` generates both):

* ``"box"``, the bounding-box embedding: the box of the binders' own bounds,
  row-major, with the cells outside the domain wasted. Its map is affine.
* ``"packed"``, row by row through a table: the cells of the domain in
  lexicographic order, and a table giving, for every row (every value of the
  axes but the last), where the row starts less its first column, so that the
  cell ``(r, j)`` lives at ``table[r] + j``. A packed triangle's address,
  ``i(i - 1)/2 + j``, is not quasi-affine, and the table is what makes it one
  read. It needs every row to be an interval, which a domain whose constraints
  involve no remainder always has, and which is checked.

A union stores its pieces one after another, each in the array's layout.
"""

from __future__ import annotations

import inspect
import itertools
import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from types import FunctionType
from typing import TYPE_CHECKING, Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.prelude import FinType, SumType
from lanky.terms import Comparison, Var, init_args, render, structurally_equal
from lanky.terms import Scope as AnnotationScope

from loopty._isl_quota import isl_quota
from loopty.description import Description, Disjunct, describe
from loopty.names import check_names

if TYPE_CHECKING:
    from loopty.layout import Layout

__all__ = [
    "STORAGES",
    "DomainProduct",
    "Fixed",
    "Polyhedron",
    "Sigma",
    "Union",
    "Where",
    "declare_domain",
    "dimension_names",
    "domain_product",
    "fixed_set",
    "index_domain",
    "is_domain",
    "linear",
    "same_points",
    "substitute",
]

#: The layouts an array over a domain can be stored in; see the module docstring.
STORAGES = ("box", "packed")

#: The comparisons a constraint may make, and how isl spells each.
_OPERATORS = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "==": "="}


# {{{ terms


def _names(expr: Any) -> set[str]:
    """Every variable name a term mentions."""
    if isinstance(expr, prim.Variable):
        return {expr.name}
    if isinstance(expr, prim.ExpressionNode):
        out: set[str] = set()
        for arg in init_args(expr):
            out |= _names(arg)
        return out
    if isinstance(expr, tuple | list):
        out = set()
        for item in expr:
            out |= _names(item)
        return out
    return set()


def substitute(expr: Any, mapping: Mapping[str, Any]) -> Any:
    """``expr`` with every variable ``mapping`` names replaced, node types kept.

    lanky's nodes are rebuilt as lanky's nodes, so a constraint with a binder
    replaced by a loop variable is still a proposition the tracer can render.
    """
    if isinstance(expr, prim.Variable):
        return mapping.get(expr.name, expr)
    if isinstance(expr, prim.ExpressionNode):
        return type(expr)(*(substitute(arg, mapping) for arg in init_args(expr)))
    if isinstance(expr, tuple):
        return tuple(substitute(item, mapping) for item in expr)
    return expr


def linear(expr: Any) -> bool:
    """Whether ``expr`` is an integer combination of names plus a constant."""
    if isinstance(expr, bool):
        return False
    if isinstance(expr, int | np.integer | prim.Variable):
        return True
    if isinstance(expr, prim.Sum):
        return all(linear(child) for child in expr.children)
    if isinstance(expr, prim.Product):
        unknown = [c for c in expr.children if not isinstance(c, int | np.integer)]
        return len(unknown) <= 1 and all(linear(child) for child in expr.children)
    return False


def _isl_text(expr: Any, rename: Mapping[str, str]) -> str:
    """``expr`` in isl's syntax, or :class:`ValueError` when isl cannot state it."""
    from loopty.flow import NonAffine, expr_text

    try:
        return expr_text(expr, rename, None)
    except NonAffine as exc:
        raise ValueError(str(exc)) from exc


def conjuncts(prop: Any) -> list[Any]:
    """The comparisons a constraint is the conjunction of, or :class:`TypeError`."""
    if isinstance(prop, prim.LogicalAnd):
        return [piece for child in prop.children for piece in conjuncts(child)]
    if isinstance(prop, prim.Comparison):
        if prop.operator not in _OPERATORS:
            raise TypeError(
                f"the constraint {_shown(prop)} compares with {prop.operator!r}, and "
                "the points it leaves are not one convex set, so isl could not "
                "state the domain exactly. Write the domain as a sum of pieces, "
                "one on each side: Where[..., a < b] + Where[..., a > b]"
            )
        return [prop]
    if isinstance(prop, prim.LogicalOr):
        raise TypeError(
            f"the constraint {_shown(prop)} is a disjunction, and a domain is one "
            "conjunction of comparisons, which is what isl states exactly. Write "
            "the domain as a sum of pieces, one for each side of the '|'"
        )
    raise TypeError(
        f"{_shown(prop)} is not a constraint: a domain is cut by comparisons of "
        "its binders and sizes (<, <=, >, >=, ==), joined by '&'"
    )


def _shown(value: Any) -> str:
    """A term the way a message prints it."""
    if isinstance(value, prim.ExpressionNode):
        try:
            return render(value)
        except Exception:  # pragma: no cover - a node lanky cannot print
            return str(value)
    return repr(value)


# }}}


# {{{ the written forms


def _binder(part: slice, family: str) -> tuple[str, Any]:
    """``i: Fin[n]`` read as ``(name, bound)``; see :class:`Polyhedron`."""
    name, domain = part.start, part.stop
    if part.step is not None:
        raise TypeError(
            f"a binder of {family}[...] is written 'name: Fin[bound]', and "
            f"{_shown(name)}: {_shown(domain)}: {_shown(part.step)} has a third part"
        )
    if not isinstance(name, prim.Variable):
        raise TypeError(
            f"a binder of {family}[...] is written 'name: Fin[bound]' with a "
            f"fresh name, and {name!r} is not a name. A name the module defines "
            "shadows the binder of the same spelling; rename one of them"
        )
    if not isinstance(domain, FinType):
        raise TypeError(
            f"the binder {name.name} of {family}[...] ranges over {_shown(domain)}, "
            f"and a binder ranges over Fin[bound]: write {name.name}: Fin[...]"
        )
    return name.name, domain.bound


class _WhereFamily:
    """The ``Where`` name itself: ``Where[i: Fin[n], ..., constraint, ...]``."""

    def __getitem__(self, item: Any) -> Polyhedron:
        """Build the domain; binders first, then the constraints."""
        parts = item if isinstance(item, tuple) else (item,)
        binders: list[tuple[str, Any]] = []
        constraints: list[Any] = []
        for part in parts:
            if isinstance(part, slice):
                if constraints:
                    raise TypeError(
                        "Where[...] takes its binders first and its constraints "
                        f"after them, and the binder {_shown(part.start)} comes "
                        "after a constraint"
                    )
                binders.append(_binder(part, "Where"))
            else:
                constraints.append(part)
        return Polyhedron.build(binders, constraints, "Where")

    def __repr__(self) -> str:
        return "Where"


class _SigmaFamily:
    """The ``Sigma`` name itself: ``Sigma[i: Fin[n], ..., Fin[bound]]``."""

    def __getitem__(self, item: Any) -> Polyhedron:
        """Build the dependent sum; every part but the last is a named binder."""
        parts = item if isinstance(item, tuple) else (item,)
        binders: list[tuple[str, Any]] = []
        shown: list[bool] = []
        for position, part in enumerate(parts):
            last = position == len(parts) - 1
            if isinstance(part, slice):
                binders.append(_binder(part, "Sigma"))
                shown.append(True)
            elif last and isinstance(part, FinType):
                binders.append(("", part.bound))
                shown.append(False)
            elif isinstance(part, FinType):
                raise TypeError(
                    "only the last part of Sigma[...] may be an unnamed fiber, "
                    f"and {part} comes before another part: name it, as in "
                    f"i: {part}"
                )
            else:
                raise TypeError(
                    f"Sigma[...] takes binders and a last fiber, and {_shown(part)} "
                    "is neither; a domain cut by constraints is written "
                    "Where[i: Fin[n], ..., constraint]"
                )
        return Polyhedron.build(binders, (), "Sigma", tuple(shown))

    def __repr__(self) -> str:
        return "Sigma"


#: ``Where[i: Fin[n], j: Fin[n], j < i]``: binders, then the constraints that cut
#: their box. The lower triangle, a band, a restricted box.
Where = _WhereFamily()

#: ``Sigma[i: Fin[n], Fin[i + 1]]``: a dependent sum whose fibers are affine in
#: the binders before them, the lower triangle with its diagonal.
Sigma = _SigmaFamily()


def _native_product_factor(dom: Any) -> Iterable[int]:
    """The concrete 1-D index sequence of one factor in :func:`domain_product`."""
    from loopty.arr import Dom

    if isinstance(dom, Dom):
        return dom.array._fiber(dom.prefix)
    if isinstance(dom, FinType):
        bound = dom.bound
        if isinstance(bound, int | np.integer) and not isinstance(bound, bool):
            if int(bound) < 0:
                raise ValueError(f"Fin[{int(bound)}] has a negative bound")
            return range(int(bound))
        raise TypeError(
            f"cannot iterate symbolic domain {dom!r} natively; sizes come from "
            "data at run time"
        )
    raise TypeError(
        "domain_product expects iteration domains (e.g. arr.dom or Fin[n]), "
        f"got {dom!r}"
    )


class _ProductIterator:
    """Traced iterator for :class:`DomainProduct`: opens one loop per factor."""

    __slots__ = ("domains", "done", "levels", "loop")

    def __init__(self, domains: tuple[Any, ...]) -> None:
        self.domains = domains
        self.done = False
        self.loop = False
        self.levels = 0

    def __iter__(self) -> _ProductIterator:
        return self

    def __next__(self) -> tuple[Var, ...]:
        from lanky.terms import current_trace

        from loopty.trace import (
            SymDom,
            TraceError,
            _location,
            _loop_targets,
            _normalize_dim,
            current_tracer,
        )

        if self.done:
            tracer = current_tracer()
            if self.loop and tracer is not None:
                frame = sys._getframe(1)
                for _level in range(self.levels):
                    tracer.leave_loop(self, frame)
            raise StopIteration
        self.done = True
        frame = sys._getframe(1)
        if current_trace() is not None:
            raise TraceError(
                f"a reduction at {_location(frame)} iterates domain_product(...) "
                "in one for clause; write one 'for' clause per axis instead"
            )
        tracer = current_tracer()
        if tracer is None:
            raise TraceError(
                "cannot iterate symbolic domain_product(...) outside a trace; "
                "under plain python iterate real array domains or concrete Fin[n]"
            )
        caller = frame.f_code.co_name
        if caller in ("<genexpr>", "<listcomp>", "<setcomp>", "<dictcomp>"):
            raise TraceError(
                "a comprehension over domain_product(...) is driven by Python "
                "itself and cannot be traced; use explicit 'for' loops or "
                "reduce_sum(... for i in ... for j in ...)"
            )
        names = _loop_targets(frame)
        if names is not None:
            if not all(names) or len(names) != len(self.domains):
                spelled = ", ".join(name or "(...)" for name in names)
                raise TraceError(
                    f"'for {spelled} in domain_product(...)' at {_location(frame)} "
                    f"binds {len(names)} name(s), and domain_product(...) has "
                    f"{len(self.domains)} domains: bind one plain name per domain, "
                    "outermost first"
                )
            hints: tuple[str | None, ...] = names
            together: tuple[str, ...] = names
        else:
            hints = (None,) * len(self.domains)
            together = ()
        self.loop = True
        variables: list[Var] = []
        guard = tracer.guard()
        for dom, hint in zip(self.domains, hints, strict=True):
            if isinstance(dom, SymDom):
                dom.array.tracer._check_scoped_live(dom.array.name, _location(frame))
                if dom.pieces is not None:
                    raise TraceError(
                        f"domain_product(...) at {_location(frame)} cannot include "
                        f"union domain {dom.array.name}.dom; iterate union pieces "
                        "in an outer loop"
                    )
                var = tracer.enter_loop(
                    dom.bound,
                    hint,
                    self,
                    frame,
                    constraints=dom.constraints_for,
                    together=together,
                )
                self.levels += 1
                variables.append(var)
            elif isinstance(dom, FinType):
                bound = _normalize_dim(dom.bound)
                if isinstance(bound, int | np.integer) and not isinstance(bound, bool):
                    bound = int(bound)
                    if bound < 0:
                        raise ValueError(f"Fin[{bound}] has a negative bound")
                elif guard is not None and isinstance(bound, prim.ExpressionNode):
                    bound = prim.If(guard, bound, 0)
                var = tracer.enter_loop(
                    bound,
                    hint,
                    self,
                    frame,
                    together=together,
                )
                self.levels += 1
                variables.append(var)
            else:
                raise TraceError(
                    f"domain_product(...) at {_location(frame)} expects array "
                    f"domains (.dom) or Fin[...], got {dom!r}"
                )
        return tuple(variables)


class DomainProduct:
    """Independent Cartesian product of two or more iteration domains.

    Built by :func:`domain_product`: ``for i, j in domain_product(a.dom, b.dom):``
    or ``for b, i, j in domain_product(Fin[nb], Fin[m], Fin[n]):``.

    Natively it yields index tuples in lexicographic (outermost-first) order.
    Inside a ``@kernel`` trace it opens one enclosing loop per factor in order,
    supporting ``Schedule`` transforms (``split``, ``tile``, ``reorder``,
    ``parallel``, ``parallel_for``) on C and OpenCL identically to nested loops.
    """

    __slots__ = ("domains",)

    def __init__(self, domains: tuple[Any, ...]) -> None:
        self.domains = domains

    def __len__(self) -> int:
        from loopty.trace import SymDom, TraceError, current_tracer

        if current_tracer() is not None or any(
            isinstance(d, SymDom) for d in self.domains
        ):
            raise TraceError(
                "the size of domain_product(...) is symbolic while tracing; "
                "iterate it instead of asking for its length"
            )
        total = 1
        for dom in self.domains:
            total *= len(_native_product_factor(dom))  # type: ignore[arg-type]
        return total

    def __iter__(self) -> Iterator[Any]:
        from loopty.trace import SymDom, current_tracer

        if current_tracer() is not None or any(
            isinstance(d, SymDom) for d in self.domains
        ):
            return _ProductIterator(self.domains)
        factors = tuple(_native_product_factor(dom) for dom in self.domains)
        return itertools.product(*factors)

    def __repr__(self) -> str:
        inner = ", ".join(repr(dom) for dom in self.domains)
        return f"domain_product({inner})"


def domain_product(*domains: Any) -> DomainProduct:
    """Cartesian product of two or more independent iteration domains.

    Allows writing ``for i, j in domain_product(a.dom, b.dom):`` or
    ``for b, i, j in domain_product(Fin[nb], Fin[m], Fin[n]):`` without nested
    loops or ``Sigma`` lambdas.
    """
    from loopty.arr import Arr, Dom

    if len(domains) < 2:
        raise ValueError(
            f"domain_product requires at least 2 domains, got {len(domains)}"
        )
    for dom in domains:
        if isinstance(dom, Arr) or type(dom).__name__ == "SymArr":
            raise TypeError(
                "domain_product expects iteration domains (e.g. arr.dom or "
                f"Fin[n]), got {type(dom).__name__}; pass arr.dom instead"
            )
        if not (
            isinstance(dom, Dom | FinType) or type(dom).__name__ == "SymDom"
        ):
            raise TypeError(
                "domain_product expects iteration domains (arr.dom or Fin[n]), "
                f"got {dom!r}"
            )
    return DomainProduct(tuple(domains))


# }}}


# {{{ the domains


@dataclass(frozen=True, eq=False)
class Polyhedron:
    """A set of index tuples: binders with affine bounds, cut by constraints.

    ``binders`` holds one ``(name, bound)`` per axis: the ``k``-th entry of a
    point lies in ``0 <= x_k < bound_k``, and ``bound_k`` may name the binders
    before it (``Fin[i + 1]``) and the sizes. ``constraints`` are the
    comparisons that cut the box, over the binders and the sizes. ``spelling``
    is how it was written, ``"Where"``, ``"Sigma"`` or ``"Fin"`` (a piece of a
    union written ``Fin[n]``), and ``shown`` says which binder names were
    written, since a ``Sigma``'s last fiber is not named and gets a name of
    its own here.

    A bound has to be linear: an integer combination of names plus a constant,
    so that its largest value over the binders before it, which is the box
    the ``"box"`` layout stores, is a term again. A constraint may be
    quasi-affine (``i % 2 == 0``), which only the ``"packed"`` layout refuses.
    """

    binders: tuple[tuple[str, Any], ...]
    constraints: tuple[Any, ...]
    spelling: str = "Where"
    shown: tuple[bool, ...] = ()

    @classmethod
    def build(
        cls,
        binders: Sequence[tuple[str, Any]],
        constraints: Iterable[Any],
        spelling: str,
        shown: tuple[bool, ...] | None = None,
    ) -> Polyhedron:
        """Check a written domain and build it; see :class:`Polyhedron`."""
        written = f"{spelling}[...]"
        if not binders:
            raise TypeError(f"{written} needs at least one binder")
        shown = shown if shown is not None else (True,) * len(binders)
        props: list[Any] = []
        for constraint in constraints:
            props.extend(conjuncts(constraint))
        # An unnamed fiber gets a name nothing else in the domain uses.
        taken = {name for name, _bound in binders if name}
        taken |= _names([bound for _name, bound in binders]) | _names(props)
        named: list[tuple[str, Any]] = []
        for position, (name, bound) in enumerate(binders):
            if not name:
                name = f"_{position}"
                while name in taken:
                    name = f"_{name}"
                taken.add(name)
            named.append((name, bound))
        names = [name for name, _bound in named]
        for position, (name, bound) in enumerate(named):
            if names.count(name) > 1:
                raise TypeError(f"{written} binds {name} twice")
            later = _names(bound) & set(names[position:])
            if later:
                raise TypeError(
                    f"the bound {_shown(bound)} of the binder {name} names "
                    f"{', '.join(sorted(later))}, which is bound at or after it; a "
                    "bound may name the binders before it"
                )
            if not linear(bound):
                raise TypeError(
                    f"the bound {_shown(bound)} of the binder {name} is not linear: "
                    "a bound is an integer combination of sizes and earlier "
                    "binders plus a constant, so that the box it spans is a size "
                    "again. Cut the box with a constraint instead"
                )
        rename = {name: name for name in names}
        for prop in props:
            for side in (prop.left, prop.right):
                try:
                    _isl_text(side, rename)
                except ValueError:
                    raise TypeError(
                        f"the constraint {_shown(prop)} of {written} is not "
                        "quasi-affine, so isl could not state the domain "
                        "exactly: a constraint compares sums of sizes and "
                        "binders times integers, with // and % by an integer"
                    ) from None
        return cls(tuple(named), tuple(props), spelling, shown)

    # {{{ shape

    @property
    def ndim(self) -> int:
        """How many axes the domain has: one per binder."""
        return len(self.binders)

    @property
    def names(self) -> tuple[str, ...]:
        """The binder names, one per axis."""
        return tuple(name for name, _bound in self.binders)

    def size_names(self) -> frozenset[str]:
        """The names the domain mentions that it does not bind: its sizes."""
        mentioned = _names([bound for _name, bound in self.binders])
        mentioned |= _names(self.constraints)
        return frozenset(mentioned - set(self.names))

    def extent_names(self) -> frozenset[str]:
        """The sizes a binder's bound mentions: extents, never negative.

        The isl set assumes them non-negative, as a loop nest's does (see
        :func:`_assembled`), and :class:`Fixed` and the contract refuse a
        negative one, so the assumption is a checked one. It is also what lets
        :meth:`extents_never_negative` tell the box extents a lowering can use
        as they are from the ones it cannot.
        """
        return frozenset(
            _names([bound for _name, bound in self.binders]) - set(self.names)
        )

    def _axis_of(self, prop: Any) -> int:
        """The last axis a constraint names, or ``-1`` when it names none."""
        mentioned = _names(prop)
        axes = [k for k, name in enumerate(self.names) if name in mentioned]
        return max(axes, default=-1)

    def box(self) -> tuple[Any, ...]:
        """The extents of the box the binders span, outermost first, as terms.

        The ``k``-th extent is the largest value of the ``k``-th bound over
        the box of the axes before it, a corner of that box since the bound is
        linear: an earlier binder with a positive coefficient is taken at the
        top of its range and one with a negative coefficient at ``0``. So
        ``Sigma[i: Fin[n], Fin[i + 1]]`` spans ``n x n``. The constraints are
        not consulted: the box is the binders', which is what the ``"box"``
        layout stores and what makes its map affine.
        """
        from lanky.terms import evaluate

        extents: list[Any] = []
        for position, (_name, bound) in enumerate(self.binders):
            corner: dict[str, Any] = {}
            for earlier in range(position):
                name = self.names[earlier]
                if name not in _names(bound):
                    continue
                zero = {n: 0 for n in _names(bound)}
                one = {**zero, name: 1}
                slope = evaluate(bound, one) - evaluate(bound, zero)
                corner[name] = extents[earlier] - 1 if slope > 0 else 0
            extents.append(substitute(bound, corner) if corner else bound)
        return tuple(extents)

    def extents_never_negative(self) -> tuple[bool, ...]:
        """Whether each extent of :meth:`box` is non-negative at every size.

        Asked of isl, with the sizes a bound mentions non-negative
        (:meth:`extent_names`). ``Sigma[i: Fin[n], Fin[i]]`` spans ``n x (n -
        1)``, and at ``n = 0`` its second extent is ``-1``: the domain is
        empty there, and :class:`Fixed` keeps a box of no cells, but a term
        read as it is would make a shape of ``-1`` and put the piece after it
        one cell early. :mod:`loopty.lower` uses an extent as a term only
        where this says it may.
        """
        extents = self.extent_names()
        out: list[bool] = []
        for extent in self.box():
            if isinstance(extent, int | np.integer):
                out.append(int(extent) >= 0)
                continue
            names = sorted(_names(extent))
            text = _isl_text(extent, {})
            assumed = [f"{name} >= 0" for name in names if name in extents]
            negative = " and ".join([f"{text} < 0", *assumed])
            head = f"[{', '.join(names)}] -> " if names else ""
            with isl_quota(label="domain.extents_never_negative"):
                below = isl.Set(f"{head}{{ : {negative} }}")
                out.append(bool(below.is_empty()))
        return tuple(out)

    # }}}

    # {{{ isl

    def constraint_texts(
        self, names: Sequence[str], upto: int | None = None
    ) -> tuple[list[str], set[str], set[str]]:
        """The isl text of the domain over dimensions ``names``.

        ``(constraints, params, sizes)``: the constraints of axes ``0`` to
        ``upto`` (every axis by default), the binder bounds and every
        constraint whose last axis is among them, with the binders renamed to
        ``names``; the parameters they mention; and those of the parameters
        that a bound mentions, which are extents and may be assumed
        non-negative (see :func:`loopty.flow.domain_set`).
        """
        last = self.ndim - 1 if upto is None else upto
        rename = dict(zip(self.names, names, strict=False))
        pieces: list[str] = []
        sizes: set[str] = set()
        for k in range(last + 1):
            name, bound = self.binders[k]
            text = _isl_text(bound, rename)
            pieces.append(f"0 <= {names[k]} < {text}")
            sizes |= _names(bound) - set(self.names)
        for prop in self.constraints:
            if self._axis_of(prop) > last:
                continue
            left = _isl_text(prop.left, rename)
            right = _isl_text(prop.right, rename)
            pieces.append(f"{left} {_OPERATORS[prop.operator]} {right}")
        params = set()
        from loopty.flow import free_names

        for piece in pieces:
            params |= free_names(piece)
        params -= set(names)
        return pieces, params, sizes

    def isl_set(
        self, names: Sequence[str] | None = None, upto: int | None = None
    ) -> isl.Set:
        """The exact set of points, over dimensions ``names`` (``a0``, ...).

        ``upto`` keeps the first ``upto + 1`` axes and the constraints on them
        alone, which is the set a loop over ``L.dom[...]`` at that depth runs
        over (see the module docstring).
        """
        count = self.ndim if upto is None else upto + 1
        if names is None:
            names = dimension_names(count, self.size_names())
        names = tuple(names)
        pieces, params, sizes = self.constraint_texts(names, upto)
        with isl_quota(label="domain.polyhedron_isl_set"):
            built = isl.Set(_assembled(names[:count], [(pieces, sizes)], params))
        return describe(
            check_names(
                built,
                f"the points of {self}",
                meant=sizes,
            ),
            Description(
                dims=names[:count],
                disjuncts=(Disjunct(tuple(pieces), tuple(sorted(sizes))),),
            ),
        )

    def prefix_constraints(self, prefix: Sequence[Any], var: Any) -> tuple[Any, ...]:
        """What a loop over the fiber at ``prefix`` is constrained by, as terms.

        The fiber of axis ``len(prefix)``, with ``var`` its loop variable: the
        bounds of the axes before it at ``prefix`` and every constraint on the
        axes up to it, with the binders replaced by the prefix's entries and
        by ``var``. The loop's own bound, :meth:`axis_bound`, is the tracer's.
        A fiber at a prefix outside the domain is therefore empty.
        """
        axis = len(prefix)
        mapping: dict[str, Any] = dict(zip(self.names, prefix, strict=False))
        mapping[self.names[axis]] = var
        out: list[Any] = []
        for k in range(axis):
            bound = substitute(self.binders[k][1], mapping)
            out.append(Comparison(prefix[k], ">=", 0))
            out.append(Comparison(prefix[k], "<", bound))
        for prop in self.constraints:
            if self._axis_of(prop) <= axis:
                out.append(substitute(prop, mapping))
        return tuple(out)

    def axis_bound(self, prefix: Sequence[Any]) -> Any:
        """The bound of axis ``len(prefix)`` at ``prefix``, as a term."""
        axis = len(prefix)
        mapping = dict(zip(self.names, prefix, strict=False))
        return substitute(self.binders[axis][1], mapping)

    def fiber_domain(self, prefix: Sequence[Any]) -> Polyhedron:
        """The remaining axes at a valid prefix, in their original coordinates."""
        fixed = len(prefix)
        if not fixed:
            return self
        mapping = dict(zip(self.names, prefix, strict=False))
        occupied = _names(prefix) | self.size_names()
        names = []
        for name in self.names[fixed:]:
            fresh = name
            while fresh in occupied or (fresh != name and fresh in self.names):
                fresh += "_fiber"
            if fresh != name:
                mapping[name] = Var(fresh)
            occupied.add(fresh)
            names.append(fresh)
        return Polyhedron(
            tuple(
                (name, substitute(bound, mapping))
                for name, (_, bound) in zip(names, self.binders[fixed:], strict=True)
            ),
            tuple(
                substitute(prop, mapping)
                for prop in self.constraints if self._axis_of(prop) >= fixed
            ),
            self.spelling,
            self.shown[fixed:],
        )

    def leading(self, count: int) -> Polyhedron:
        """The valid prefixes of this many axes, including those with empty fibers."""
        return Polyhedron(
            self.binders[:count],
            tuple(prop for prop in self.constraints if self._axis_of(prop) < count),
            self.spelling,
            self.shown[:count],
        )

    def rows_are_intervals(self) -> bool:
        """Whether every row, for every value of the sizes, is an interval.

        A row is the points with given values of every axis but the last; the
        ``"packed"`` layout stores it as a run from its first column, so a
        column the domain skips inside a row (``j % 2 == 0``) cannot be
        stored that way. Asked of isl for every size at once: the points
        between two points of a row have to be points too.
        """
        # One more name than the axes, for the other point of the row, and
        # none of them a size's.
        *names, other = dimension_names(self.ndim + 1, self.size_names())
        domain = self.isl_set(names)
        prefix = ", ".join(names[:-1])
        head = f"{prefix}, " if prefix else ""
        last = names[-1]
        params = domain.get_var_names(isl.dim_type.param)
        space = f"[{', '.join(params)}] -> " if params else ""
        up = isl.Map(
            f"{space}{{ [{head}{last}] -> [{head}{other}] : {other} >= {last} }}"
        )
        down = isl.Map(
            f"{space}{{ [{head}{last}] -> [{head}{other}] : {other} <= {last} }}"
        )
        with isl_quota(
            domain.get_ctx(), label="domain.rows_are_intervals", objects=(domain,)
        ):
            up = up.align_params(domain.get_space())
            down = down.align_params(domain.get_space())
            below = up.intersect_range(domain).domain()
            above = down.intersect_range(domain).domain()
            between = below.intersect(above)
            return bool(between.is_subset(domain))

    # }}}

    def fixed(self, sizes: Mapping[str, int]) -> Fixed:
        """This domain at concrete sizes; see :class:`Fixed`."""
        return Fixed(self, sizes)

    def __add__(self, other: Any) -> SumType:
        """``Where[...] + Fin[m]``: a sum of pieces; see :class:`Union`."""
        if not is_domain(other):
            return NotImplemented
        return SumType.of(self, other)

    def __radd__(self, other: Any) -> SumType:
        """``Fin[m] + Where[...]``: a sum of pieces; see :class:`Union`."""
        if not is_domain(other):
            return NotImplemented
        return SumType.of(other, self)

    def __str__(self) -> str:
        """Print as it was written: ``Where[i: Fin(n), j: Fin(n), j < i]``."""
        if self.spelling == "Fin":
            return f"Fin({render(self.binders[0][1])})"
        parts = []
        for (name, bound), shown in zip(
            self.binders, self.shown or (True,) * self.ndim, strict=True
        ):
            fin = f"Fin({render(bound)})"
            parts.append(f"{name}: {fin}" if shown else fin)
        parts.extend(render(prop) for prop in self.constraints)
        return f"{self.spelling}[{', '.join(parts)}]"

    def __repr__(self) -> str:
        return str(self)

    def __eq__(self, other: Any) -> bool:
        """Compare binders and constraints structurally."""
        return (
            isinstance(other, Polyhedron)
            and self.names == other.names
            and structurally_equal(
                tuple(bound for _name, bound in self.binders),
                tuple(bound for _name, bound in other.binders),
            )
            and structurally_equal(self.constraints, other.constraints)
        )

    def __hash__(self) -> int:
        return hash(("Polyhedron", self.names, len(self.constraints)))


@dataclass(frozen=True, eq=False)
class Union:
    """A disjoint union of pieces, ``Fin[n] + Fin[m]``: points ``(p, x)``.

    The first axis is the piece, a number below ``len(pieces)``, and the
    others are a point of the selected piece. Pieces can have different ranks.
    A body chooses a piece with a Python integer, ``U[0, i]``, and iterates
    the pieces with ``for p in U.dom``, which a trace runs as the
    Python loop it is (see the module docstring).
    """

    pieces: tuple[Polyhedron, ...]

    @property
    def ndim(self) -> int:
        """The tag plus the widest piece, the fixed rank used for isl maps."""
        return 1 + max(self.piece_ranks)

    @property
    def piece_ranks(self) -> tuple[int, ...]:
        """The source index arity of each piece, excluding its tag."""
        return tuple(piece.ndim for piece in self.pieces)

    def axes_at(self, prefix: Sequence[Any]) -> int:
        """The point arity of a known piece, or the axes shared by all pieces."""
        if prefix and isinstance(prefix[0], int | np.integer):
            tag = int(prefix[0])
            if 0 <= tag < len(self.pieces):
                return 1 + self.pieces[tag].ndim
        return 1 + min(self.piece_ranks)

    def padded(self, logical: Sequence[Any]) -> tuple[Any, ...]:
        """Embed a logical point into the union's fixed-rank coordinate space."""
        return tuple(logical) + (0,) * (self.ndim - len(logical))

    def size_names(self) -> frozenset[str]:
        """The sizes every piece mentions."""
        out: frozenset[str] = frozenset()
        for piece in self.pieces:
            out |= piece.size_names()
        return out

    def extent_names(self) -> frozenset[str]:
        """The sizes a bound of a piece mentions (:meth:`Polyhedron.extent_names`)."""
        out: frozenset[str] = frozenset()
        for piece in self.pieces:
            out |= piece.extent_names()
        return out

    def isl_set(self, names: Sequence[str] | None = None) -> isl.Set:
        """The exact set of points ``(p, x)``, over dimensions ``names``."""
        if names is None:
            names = dimension_names(self.ndim, self.size_names())
        names = tuple(names)
        disjuncts: list[tuple[list[str], set[str]]] = []
        params: set[str] = set()
        sizes: set[str] = set()
        for position, piece in enumerate(self.pieces):
            end = piece.ndim + 1
            pieces, mentioned, extents = piece.constraint_texts(names[1:end])
            padding = [f"{name} = 0" for name in names[end:]]
            disjuncts.append(([f"{names[0]} = {position}", *pieces, *padding], extents))
            params |= mentioned
            sizes |= extents
        with isl_quota(label="domain.union_isl_set"):
            built = isl.Set(_assembled(names, disjuncts, params))
        return describe(
            check_names(
                built,
                f"the points of {self}",
                meant=sizes,
            ),
            Description(
                dims=names,
                disjuncts=tuple(
                    Disjunct(tuple(pieces), tuple(sorted(extents)))
                    for pieces, extents in disjuncts
                ),
            ),
        )

    def leading(self, count: int) -> Polyhedron | Union:
        """The pieces at depth one, or the leading axes of each piece."""
        if count == 1:
            return Polyhedron((("piece", len(self.pieces)),), (), "Fin")
        return Union(tuple(piece.leading(count - 1) for piece in self.pieces))

    def fixed(self, sizes: Mapping[str, int]) -> Fixed:
        """This union at concrete sizes; see :class:`Fixed`."""
        return Fixed(self, sizes)

    def __str__(self) -> str:
        """Print as it was written: ``Fin(n) + Fin(m)``."""
        return " + ".join(str(piece) for piece in self.pieces)

    def __repr__(self) -> str:
        return str(self)

    def __eq__(self, other: Any) -> bool:
        """Compare the pieces in order."""
        return isinstance(other, Union) and len(self.pieces) == len(
            other.pieces
        ) and all(a == b for a, b in zip(self.pieces, other.pieces, strict=True))

    def __hash__(self) -> int:
        return hash(("Union", self.pieces))


def compatible_ranks(left: Polyhedron | Union, right: Polyhedron | Union) -> bool:
    """Whether an isl point has the same logical arity on both sides.

    A shorter union piece is embedded with zeros in isl. A real zero index in
    a longer piece may give the same embedding but a different source point.
    Homogeneous domains remain comparable solely by their ordinary point sets.
    """
    variable = any(
        isinstance(domain, Union) and len(set(domain.piece_ranks)) > 1
        for domain in (left, right)
    )
    if not variable:
        return left.ndim == right.ndim
    return (
        isinstance(left, Union) and isinstance(right, Union)
        and left.piece_ranks == right.piece_ranks
    )


def dimension_names(count: int, avoid: Collection[str] = ()) -> tuple[str, ...]:
    """``a0``, ``a1``, ...: the dimension names a cell set uses, none in ``avoid``.

    A size may be called ``a1`` too, and isl takes a dimension and a size of
    one name for one variable: ``Where[i: Fin[a1], j: Fin[a1], j < i]`` over
    dimensions ``a0, a1`` would be cut by ``a1 < a1`` and have no points. So
    the names move to ``a_0``, ``a__0``, ... until none is a size's.
    """
    prefix = "a"
    while any(f"{prefix}{k}" in avoid for k in range(count)):
        prefix = f"{prefix}_"
    return tuple(f"{prefix}{k}" for k in range(count))


def _assembled(
    names: Sequence[str],
    disjuncts: Sequence[tuple[Sequence[str], set[str]]],
    params: set[str],
) -> str:
    """The isl text of a union of conjunctions over ``names``.

    Each disjunct comes with the sizes its bounds mention, which are extents
    and are assumed non-negative in it, as :func:`loopty.flow.domain_set`
    assumes them for a loop nest; nothing else is assumed about a parameter.
    """
    head = f"[{', '.join(sorted(params))}] -> " if params else ""
    dims = ", ".join(names)
    parts = []
    for pieces, sizes in disjuncts:
        nonneg = [f"{name} >= 0" for name in sorted(sizes)]
        constraints = " and ".join([*pieces, *nonneg])
        parts.append(f"[{dims}] : {constraints}")
    return f"{head}{{ {'; '.join(parts)} }}"


def declare_domain(expression: Callable[[], Any]) -> Polyhedron | Union:
    """Read a zero-argument Python function in Lanky's symbolic name scope.

    For example, ``declare_domain(lambda: Where[i: Fin[n], j: Fin[n], j < i])``
    defines the strict lower triangle. Free names such as ``i`` and ``n``
    become symbols. Module globals and enclosing local values are available
    as in the original function, and the symbolic names stay in this call.
    """
    if (
        not isinstance(expression, FunctionType)
        or inspect.signature(expression).parameters
    ):
        raise TypeError("declare_domain takes a zero-argument Python function")
    symbolic = FunctionType(
        expression.__code__,
        AnnotationScope(expression.__globals__),
        name=expression.__name__,
        closure=expression.__closure__,
    )
    value = symbolic()
    defined = index_domain(value)
    if defined is None:
        raise TypeError(
            f"declare_domain expected Where[...], Sigma[...] or a union, got {value}"
        )
    return defined


def is_domain(obj: Any) -> bool:
    """Whether ``obj`` can be read as a domain: see :func:`index_domain`."""
    return isinstance(obj, Polyhedron | Union | FinType | SumType)


def index_domain(obj: Any) -> Polyhedron | Union | None:
    """``obj`` as a domain, or ``None`` when it is not one of the written forms.

    ``Where[...]`` and ``Sigma[...]`` are already :class:`Polyhedron`s; a
    lanky :class:`~lanky.prelude.SumType` becomes a :class:`Union` of its
    pieces, each a ``Where``, a ``Sigma`` or a ``Fin[n]`` (a one-axis piece).
    A bare ``Fin[n]`` is an ordinary axis, not a domain, and gives ``None``.
    """
    if isinstance(obj, tuple) and any(
        isinstance(axis, Polyhedron | Union | SumType) for axis in obj
    ):
        if len(obj) == 1:
            return index_domain(obj[0])
        if not all(isinstance(axis, FinType | Polyhedron) for axis in obj):
            raise TypeError("a Cartesian product takes Fin, Where or Sigma factors")
        # Each factor has its own binder scope. A free size in one factor
        # must remain free even when another factor binds that spelling.
        taken = set().union(*(
            axis.size_names() if isinstance(axis, Polyhedron) else _names(axis.bound)
            for axis in obj
        ))
        binders = []
        constraints = []
        for axis in obj:
            if isinstance(axis, FinType):
                binders.append(("", axis.bound))
                continue
            renames = {}
            for name, bound in axis.binders:
                fresh = name
                while fresh in taken:
                    fresh += "_"
                taken.add(fresh)
                binders.append((fresh, substitute(bound, renames)))
                renames[name] = prim.Variable(fresh)
            constraints.extend(substitute(prop, renames) for prop in axis.constraints)
        return Polyhedron.build(binders, constraints, "Where")
    if isinstance(obj, Polyhedron):
        return obj
    if isinstance(obj, Union):
        return obj
    if not isinstance(obj, SumType):
        return None
    pieces: list[Polyhedron] = []
    for piece in obj.pieces:
        if isinstance(piece, FinType):
            pieces.append(Polyhedron.build([("", piece.bound)], (), "Fin", (False,)))
        elif isinstance(piece, Polyhedron):
            pieces.append(piece)
        else:
            raise TypeError(
                f"the piece {piece} of {obj} is not a domain: a piece is Fin[n], "
                "Where[...] or Sigma[...]"
            )
    return Union(tuple(pieces))


# }}}


# {{{ at concrete sizes


class Fixed:
    """A domain at concrete sizes: its points, its fibers, and both layouts.

    What a runtime :class:`~loopty.arr.Arr` over a domain holds. The points of
    a piece are checked against its bounds and constraints. An iteration
    computes just its chosen fiber; a full list of points is produced when a
    caller asks to visit them in lexicographic order. The two layouts are:

    * ``box``: per piece, the binders' box at these sizes
      (:meth:`Polyhedron.box`), and where the piece starts in a flat buffer of
      the pieces one after another.
    * ``packed``: the cells in lexicographic order, piece after piece, and the
      table of row starts, indexed by the piece's position in a table of all
      the pieces' rows, then by the row in the box of the axes but the last.
      An entry is where its row starts less the row's first column, so the
      cell ``(r, j)`` is at ``table[r] + j``; an empty row's entry is where it
      would start.
    """

    def __init__(self, domain: Polyhedron | Union, sizes: Mapping[str, int]) -> None:
        missing = sorted(domain.size_names() - set(sizes))
        if missing:
            raise ValueError(
                f"the domain {domain} names {', '.join(missing)}, and no size "
                "was given for it: pass it by name, as in "
                f"Arr.zeros(domain, {missing[0]}=...)"
            )
        for name in sorted(domain.size_names()):
            value = sizes[name]
            if isinstance(value, bool | np.bool_) or not isinstance(
                value, int | np.integer
            ):
                raise ValueError(
                    f"the size {name} of {domain} is {value!r}, and a size is an "
                    "integer"
                )
        negative = sorted(
            name for name in domain.extent_names() if int(sizes[name]) < 0
        )
        if negative:
            raise ValueError(
                f"{negative[0]} = {int(sizes[negative[0]])} is a size a bound of "
                f"{domain} runs up to, and such a size is an extent, never "
                "negative: the set is stated with it non-negative, as a loop "
                "nest's is, and the box of a negative extent has no shape"
            )
        self.domain = domain
        self.sizes = {name: int(sizes[name]) for name in sorted(domain.size_names())}
        self.union = isinstance(domain, Union)
        self.pieces: tuple[Polyhedron, ...] = (
            domain.pieces if isinstance(domain, Union) else (domain,)
        )
        self.boxes = [
            tuple(max(_integer(extent, self.sizes), 0) for extent in piece.box())
            for piece in self.pieces
        ]
        self._prefix_sets: dict[tuple[int, int], isl.Set] = {}
        # Where each piece starts in the flat buffer of either layout.
        volumes = [int(np.prod(box, dtype=np.int64)) for box in self.boxes]
        self.box_bases = _starts(volumes)
        self.row_boxes = [box[:-1] for box in self.boxes]
        self.table_bases = _starts(
            [int(np.prod(box, dtype=np.int64)) for box in self.row_boxes]
        )
        self._table: np.ndarray | None = None
        self._declared_addresses: dict[
            Layout, dict[tuple[int, ...], tuple[int, ...]]
        ] = {}

    # {{{ points

    @property
    def ndim(self) -> int:
        """The number of axes, the piece's included for a union."""
        return self.domain.ndim

    @cached_property
    def counts(self) -> list[int]:
        """The cardinality of each piece without materializing its points."""
        out: list[int] = []
        for piece in self.pieces:
            pts = fixed_set(piece, self.sizes)
            with isl_quota(pts.get_ctx(), label="domain.fixed_counts", objects=(pts,)):
                out.append(pts.count_val().to_python())
        return out

    @cached_property
    def packed_bases(self) -> list[int]:
        return _starts(self.counts)

    @cached_property
    def _points(self) -> list[list[tuple[int, ...]]]:
        """Lexicographic points, only when the caller asks to visit every cell."""
        return [_points(piece.isl_set(), self.sizes) for piece in self.pieces]

    @property
    def count(self) -> int:
        """How many points the domain has."""
        return sum(self.counts)

    def points(self) -> list[tuple[int, ...]]:
        """Every point in lexicographic order; ``(p, ...)`` for a union."""
        if not self.union:
            return list(self._points[0])
        return [
            (position, *point)
            for position, points in enumerate(self._points)
            for point in points
        ]

    def split(self, key: Sequence[int]) -> tuple[int, tuple[int, ...]]:
        """``(piece, point)`` of a full index tuple, or :class:`IndexError`."""
        if not self.union:
            return 0, tuple(key)
        position = key[0]
        if (
            not isinstance(position, int | np.integer)
            or isinstance(position, bool | np.bool_)
            or not 0 <= position < len(self.pieces)
        ):
            raise IndexError(
                f"piece {position} out of range for the {len(self.pieces)} pieces "
                f"of {self.domain}"
            )
        return int(position), tuple(key[1:])

    def contains(self, key: Sequence[int]) -> bool:
        """Whether a full index tuple is a point of the domain."""
        try:
            position, point = self.split(key)
        except IndexError:
            return False
        piece = self.pieces[position]
        if len(point) != piece.ndim:
            return False
        from lanky.terms import evaluate

        env = dict(self.sizes)
        for (name, bound), value in zip(piece.binders, point, strict=True):
            if (
                not isinstance(value, int | np.integer)
                or isinstance(value, bool | np.bool_)
                or not 0 <= value < _integer(bound, env)
            ):
                return False
            env[name] = int(value)
        return all(evaluate(test, env) for test in piece.constraints)

    def fiber(self, prefix: Sequence[int]) -> Sequence[int]:
        """The values axis ``len(prefix)`` runs over at ``prefix``.

        The pieces' numbers for the first axis of a union; otherwise the
        binder-by-binder fiber (see the module docstring), which is empty at a
        prefix outside the domain.
        """
        if self.union:
            if not prefix:
                return range(len(self.pieces))
            position, rest = self.split(prefix)
        else:
            position, rest = 0, tuple(prefix)
        depth = len(rest)
        piece = self.pieces[position]
        if depth >= piece.ndim:
            raise IndexError(
                f"{self.domain} has {self.ndim} axes; there is no axis "
                f"{len(prefix)} to take a fiber of"
            )
        cache_key = (position, depth)
        if cache_key not in self._prefix_sets:
            prefix_set = piece.isl_set(upto=depth)
            self._prefix_sets[cache_key] = _at_sizes(prefix_set, self.sizes)
        cells = self._prefix_sets[cache_key]
        with isl_quota(cells.get_ctx(), label="domain.fixed_fiber", objects=(cells,)):
            for axis, index in enumerate(rest):
                if (
                    not isinstance(index, int | np.integer)
                    or isinstance(index, bool | np.bool_)
                    or not 0 <= index < self.boxes[position][axis]
                ):
                    return range(0)
                cells = cells.fix_val(isl.dim_type.set, axis, int(index))
            cells = cells.project_out(isl.dim_type.set, 0, depth)
            if cells.is_empty():
                return range(0)
            first = cells.dim_min_val(0).to_python()
            last = cells.dim_max_val(0).to_python()
            span = isl.Set.universe(cells.get_space())
            span = span.lower_bound_val(isl.dim_type.set, 0, first)
            span = span.upper_bound_val(isl.dim_type.set, 0, last)
            if cells.is_equal(span):
                return range(first, last + 1)
            return [point[0] for point in _points(cells, {})]

    def bound(self, prefix: Sequence[int]) -> int:
        """The bound of axis ``len(prefix)`` at ``prefix``: what ``.size`` is."""
        if self.union:
            if not prefix:
                return len(self.pieces)
            position, rest = self.split(prefix)
        else:
            position, rest = 0, tuple(prefix)
        piece = self.pieces[position]
        if len(rest) >= piece.ndim:
            raise IndexError(
                f"{self.domain} has {self.ndim} axes, not {len(prefix) + 1}"
            )
        return _integer(piece.axis_bound(rest), self.sizes)

    # }}}

    # {{{ layouts

    def declared_addresses(
        self, layout: Layout
    ) -> dict[tuple[int, ...], tuple[int, ...]]:
        """Native addresses from the declared functions at this domain's sizes."""
        from loopty.layout import LayoutError, components

        found = self._declared_addresses.get(layout)
        if found is not None:
            return found
        layout.check_domain(self.domain)
        found = {}
        for piece in layout.pieces:
            sizes = {name: self.sizes[name] for name in piece.sizes}
            for point in _points(piece.cells, self.sizes):
                args = (point,) if piece.packed else point
                address = piece.run(args, sizes)
                differs = piece.stated(args, address, sizes)
                if differs is not None:
                    raise LayoutError(f"{piece.label} returned {differs}")
                found[point] = tuple(int(coord) for coord in components(address))
        self._declared_addresses[layout] = found
        return found

    def address(
        self, key: Sequence[int], storage: str | Layout
    ) -> int | tuple[int, ...]:
        """Where a point is stored: an index of the box, or a flat position.

        A point of a single ``box`` domain is its own index into the array of
        the box's shape; every other address is a position in a flat buffer.
        The point has to be one: :meth:`contains` first.
        """
        if not isinstance(storage, str):
            return self.declared_addresses(storage)[tuple(key)]
        position, point = self.split(key)
        if storage == "box":
            if not self.union:
                return point
            box = self.boxes[position]
            return self.box_bases[position] + int(np.ravel_multi_index(point, box))
        table = self.table()
        return int(table[self.table_index(position, point[:-1])]) + point[-1]

    def table_index(self, position: int, row: Sequence[int]) -> int:
        """The entry of the table of row starts for ``row`` of piece ``position``."""
        box = self.row_boxes[position]
        offset = int(np.ravel_multi_index(tuple(row), box)) if box else 0
        return self.table_bases[position] + offset

    def table(self) -> np.ndarray:
        """The table of row starts of the ``packed`` layout; see :class:`Fixed`.

        Raises :class:`ValueError` when a row is not an interval, which only a
        constraint with a remainder or a floor division can make it.
        """
        if self._table is not None:
            return self._table
        total = self.table_bases[-1] + (
            int(np.prod(self.row_boxes[-1], dtype=np.int64)) if self.pieces else 0
        )
        table = np.zeros(max(total, 0), dtype=np.int64)
        for position, box in enumerate(self.row_boxes):
            cursor = self.packed_bases[position]
            for row in (np.ndindex(*box) if box else [()]):
                row = tuple(int(k) for k in row)
                prefix = (position, *row) if self.union else row
                columns = self.fiber(prefix)
                entry = self.table_index(position, row)
                if not columns:
                    table[entry] = cursor
                    continue
                first, last = columns[0], columns[-1]
                if last - first + 1 != len(columns):
                    raise ValueError(
                        f"row {row} of {self.pieces[position]} at "
                        f"{_sizes_text(self.sizes)} is {list(columns)}, which is not "
                        "an interval, and the packed layout stores a row as the run "
                        "from its first column to its last; store it boxed"
                    )
                table[entry] = cursor - first
                cursor += len(columns)
        self._table = table
        return table

    def storage_shape(self, storage: str | Layout) -> tuple[int, ...]:
        """The shape of the physical buffer chosen for these logical points."""
        if not isinstance(storage, str):
            from loopty.layout import components

            self.declared_addresses(storage)
            shape = tuple(
                _integer(extent, self.sizes) for extent in components(storage.buffer)
            )
            if any(n < 0 for n in shape):
                raise ValueError(
                    f"{storage.name} has negative buffer extent in {shape}"
                )
            return shape
        if storage == "box":
            if not self.union:
                return self.boxes[0]
            return (self.box_bases[-1] + int(np.prod(self.boxes[-1], dtype=np.int64)),)
        return (self.count,)

    def gather(self, buffer: np.ndarray, storage: str | Layout) -> np.ndarray:
        """The values at the points, in :meth:`points` order, from a buffer."""
        buffer = np.asarray(buffer)
        if storage == "packed":
            return buffer.reshape(-1)[: self.count]
        out = []
        for key in self.points():
            out.append(buffer[self.address(key, storage)])
        return np.array(out, dtype=buffer.dtype).reshape(-1)

    def scatter(
        self, values: np.ndarray, storage: str | Layout, into: np.ndarray | None = None
    ) -> np.ndarray:
        """A buffer of a layout holding ``values`` at the points, in order.

        ``into`` is written in place when it is given, and a new buffer of
        zeros is made when it is not; the cells a layout keeps outside the
        domain are left as they were.
        """
        values = np.asarray(values).reshape(-1)
        if into is None:
            into = np.zeros(self.storage_shape(storage), dtype=values.dtype)
        if storage == "packed":
            into.reshape(-1)[: self.count] = values
            return into
        for key, value in zip(self.points(), values, strict=True):
            into[self.address(key, storage)] = value
        return into

    # }}}

    def isl_points(self) -> isl.Set:
        """The points as an isl set with no parameters: the sizes are fixed."""
        return fixed_set(self.domain, self.sizes)

    def same_layout(self, other: Fixed, storage: str | Layout | None = None) -> bool:
        """Whether both physical layouts, or the requested layout, match.

        Equal tagged point sets have the same lexicographic packed order.
        Matching boxes also give every piece the same base and strides.
        """
        if self.domain == other.domain and self.sizes == other.sizes:
            return True
        if storage is not None and not isinstance(storage, str):
            # A declared address map can depend on sizes even when the set
            # of logical points and its bounding box stay the same.
            if self.sizes != other.sizes:
                return False
        if not (
            self.union == other.union
            and (storage == "packed" or self.boxes == other.boxes)
            and compatible_ranks(self.domain, other.domain)
        ):
            return False
        left = self.isl_points()
        right = other.isl_points()
        with isl_quota(
            left.get_ctx(), label="domain.same_layout", objects=(left, right)
        ):
            return bool(left.is_equal(right))

    def __repr__(self) -> str:
        return f"{self.domain} at {_sizes_text(self.sizes)}"


def fixed_set(domain: Polyhedron | Union, sizes: Mapping[str, int]) -> isl.Set:
    """The points of ``domain`` at ``sizes``, as an isl set with no parameters.

    Two domains written with different names for their sizes or their binders
    are compared this way, point for point.
    """
    return _at_sizes(domain.isl_set(), sizes)


def _at_sizes(points: isl.Set, sizes: Mapping[str, int]) -> isl.Set:
    """Fix the size parameters of a set and remove them from its space."""
    with isl_quota(points.get_ctx(), label="domain.at_sizes", objects=(points,)):
        count = points.dim(isl.dim_type.param)
        for position, name in enumerate(points.get_var_names(isl.dim_type.param)):
            points = points.fix_val(isl.dim_type.param, position, int(sizes[name]))
        return points.project_out(isl.dim_type.param, 0, count)


def same_points(
    left: isl.Set, right: isl.Set
) -> tuple[bool, tuple[int, ...] | None]:
    """Whether two sets of :func:`fixed_set` are equal, and a point of one only."""
    if left.dim(isl.dim_type.set) != right.dim(isl.dim_type.set):
        return False, None
    with isl_quota(
        left.get_ctx(), label="domain.same_points", objects=(left, right)
    ):
        if left.is_equal(right):
            return True, None
        point = left.subtract(right).union(right.subtract(left)).sample_point()
        count = left.dim(isl.dim_type.set)
        return False, tuple(
            point.get_coordinate_val(isl.dim_type.set, k).to_python()
            for k in range(count)
        )


def _sizes_text(sizes: Mapping[str, int]) -> str:
    """``n=4, m=3``, or ``no sizes``."""
    return ", ".join(f"{name}={value}" for name, value in sizes.items()) or "no sizes"


def _integer(expr: Any, sizes: Mapping[str, int]) -> int:
    """A term's value at concrete sizes, as an ``int``."""
    from lanky.terms import evaluate

    value = evaluate(expr, dict(sizes))
    return int(value)


def _starts(lengths: Sequence[int]) -> list[int]:
    """Where each of consecutive runs of these lengths starts."""
    out, cursor = [], 0
    for length in lengths:
        out.append(cursor)
        cursor += int(length)
    return out


def _points(domain: isl.Set, sizes: Mapping[str, int]) -> list[tuple[int, ...]]:
    """The points of a set with its parameters fixed, in lexicographic order."""
    with isl_quota(
        domain.get_ctx(), label="domain.enumerate_points", objects=(domain,)
    ):
        for position, name in enumerate(domain.get_var_names(isl.dim_type.param)):
            domain = domain.fix_val(isl.dim_type.param, position, int(sizes[name]))
        if domain.is_empty():
            return []
        count = domain.dim(isl.dim_type.set)
        found: list[tuple[int, ...]] = []

        def visit(point: Any) -> None:
            found.append(
                tuple(
                    point.get_coordinate_val(isl.dim_type.set, k).to_python()
                    for k in range(count)
                )
            )

        domain.foreach_point(visit)
        return sorted(found)



# }}}
