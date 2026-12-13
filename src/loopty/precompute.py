"""Precompute and recompute: a part of a statement's value stored in a table, or not.

The design idea. Whether a value is computed where it is used, or computed
once into a table and read, is a schedule decision. The kernel's body says
the math; the schedule says where each part of it is computed::

    fast = Schedule(pairs).precompute(pairs.y, over=(pairs.cls, pairs.q, pairs.s))

reads "precompute, for ``y``, the part that depends only on ``cls``, ``q``
and ``s``". The part is found in what ``y`` stores, stored by a statement of
its own in an array of the schedule's own over those axes, before anything
else runs, and ``y`` reads the array where it computed the part. The
converse is :meth:`loopty.schedule.Schedule.substitute` of that array: the
part is computed where it is read again, and the term is the one before.

*Axes.* ``over=`` names loops of the statement, binders of the sums in it,
and index arrays whose elements are ``Fin[m]``: ``pairs.cls``, read as
``cls[e, k]``, is an axis of ``m`` cells, which is how a table per
element-pair class is reached. The part reads such an array at one
subscript; two different subscripts of it are refused.

*Which part.* The statement's value is walked through the operations that
are always evaluated where they stand: a sum's body, sums, products,
quotients, powers and a call's arguments; never into a conditional, ``and``,
``or`` or a subscript. A subterm is a part when it computes something in a
floating or complex type, reads at least one axis, reads no loop outside
``over=`` but through an axis's own subscript, holds no sum, and reads only
arrays nothing writes, tables, scalar parameters and sizes. It is taken
whole, or as the leading operands of a real sum or product, which C computes
first: ``exp(a) * W[s] * u[...]`` offers ``exp(a) * W[s]``, and nothing is
regrouped. The parts are the largest such subterms; identical ones share a
table.

*The same values.* The table holds the part computed in its own type, the
type it is computed in where it stands, so a statement with an ``exact``
output, whose kernel is compiled without contraction, reads the bits it
computed before. Where contraction is allowed, a multiply-add the compiler
fused across the table's edge may round differently, within the ``approx``
class the output already has.

*What is checked.* One row says that the statement, reading the tables,
stores what it stored before, over the reals. It is decided by a structural
check (:func:`structural_check`): each read of a table replaced by the
table's fill at the read's indices gives back the statement as it was, node
for node. Lean with Mathlib proves the same row by unfolding the tables
(:func:`loopy.unfolding.unfolded`), as it proves ``rewrite(..., keep=...)``.
The tables' own facts say they are filled once, in bounds, before they are
read. A ``precompute-bits`` row says what the compiled code computes, decided
on the compiled-artifact check where contraction is off
(:mod:`loopty.artifact`), and tested on the example inputs where it is not.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status
from lanky.terms import Subscript, Var, init_args, render

from loopty.handles import Expression
from loopty.oracle import settle
from loopty.rewriting import IllegalRewrite
from loopty.term import Access, ArrType, Reduction, Stmt, Term

__all__ = [
    "BITS",
    "KIND",
    "Axis",
    "IllegalPrecompute",
    "Part",
    "Precomputed",
    "PrecomputeRows",
    "RecomputeRows",
    "Table",
    "inline_term",
    "precompute_term",
    "same",
    "structural_check",
]

#: The kind of the equality row: lanky's rewrite shape, as a math step's.
KIND = "rewrite"

#: The kind of the row about the compiled bits.
BITS = "precompute-bits"

#: The longest source text a statement or a fact quotes of a part.
_SHOWN = 72


class IllegalPrecompute(IllegalRewrite):
    """A precompute or a recompute refused before anything is rewritten."""


# {{{ records


@dataclass(frozen=True, eq=False)
class Axis:
    """One axis of a table: a loop, a sum's binder, or an index array.

    ``kind`` is ``"loop"``, ``"sum"`` or ``"index"``; ``name`` is the term's
    name of the loop or of the array, ``spelled`` the source's, and
    ``extent`` the exclusive upper bound of its cells, a term in the sizes.
    """

    kind: str
    name: str
    spelled: str
    extent: Any


@dataclass(frozen=True, eq=False)
class Table:
    """One array a precompute stores a part in, and the statement that fills it.

    ``stmt`` is the fill statement's id and ``loops`` its loops, one per
    axis; ``fill`` what it stores, in its loops; ``part`` the part as the
    statement had it (the first place, where it is read in several);
    ``reader`` the statement that reads it, in ``reads`` places.
    """

    name: str
    stmt: str
    reader: str
    axes: tuple[Axis, ...]
    loops: tuple[str, ...]
    spelled: tuple[str, ...]
    shape: tuple[Any, ...]
    fill: Any
    part: Any
    reads: int
    dtype: Any
    #: Whether the part is the leading operands of a sum or a product, which
    #: the statement reads as the first operand of what is left of it.
    leading: bool = False


@dataclass(frozen=True, eq=False)
class Precomputed:
    """A precompute of one array's statement: the terms before and after it."""

    array: str
    shown: str
    text: str
    before: Term
    after: Term
    tables: tuple[Table, ...]


class Part:
    """A part of a statement's value, stored nowhere yet: :meth:`Schedule.part`.

    A value that lives nowhere is computed where it is used. Given to
    :meth:`~loopty.schedule.Schedule.storage`, a stage gives it a residence:
    ``plan.stage(name="G")`` and ``schedule.materialize(plan)`` are
    :meth:`~loopty.schedule.Schedule.precompute` with ``name="G"``. With an
    explicit fill context ``at=``, the stage also fuses and contracts the table.
    """

    def __init__(self, schedule: Any, where: Any, over: tuple[Any, ...]) -> None:
        self.schedule = schedule
        self.where = where
        self.over = over

    def __repr__(self) -> str:
        axes = ", ".join(repr(item) for item in self.over)
        return f"part({self.where!r}, over=({axes}))"


# }}}


# {{{ helpers


def _short(text: str, most: int = _SHOWN) -> str:
    return text if len(text) <= most else text[: most - 3] + "..."


def _shown(expr: Any) -> str:
    try:
        return _short(render(expr))
    except Exception:  # noqa: BLE001 - a part is shown as well as it can be
        return _short(str(expr))


def _computes(node: Any) -> bool:
    """Whether ``node`` computes something: not a load, a scalar, or a negation of one.

    The same rule as :func:`loopty.hoist._computes`, on the term.
    """
    from loopty.promotion import _subtrahend

    negated = _subtrahend(node) if isinstance(node, prim.Product) else None
    if negated is not None:
        return _computes(negated)
    return isinstance(
        node,
        prim.Sum | prim.Product | prim.Quotient | prim.Power | prim.Call | prim.If,
    )


def _holds_a_sum(expr: Any) -> bool:
    if isinstance(expr, Reduction):
        return True
    if isinstance(expr, prim.ExpressionNode):
        return any(_holds_a_sum(arg) for arg in init_args(expr))
    if isinstance(expr, tuple | list):
        return any(_holds_a_sum(item) for item in expr)
    return False


def _index_tuple(cell: Any) -> tuple[Any, ...]:
    index = cell.index
    return index if isinstance(index, tuple) else (index,)


def _cell(name: str, indices: Sequence[Any]) -> Any:
    return Subscript(Var(name), tuple(indices) if len(indices) > 1 else indices[0])


def _key(expr: Any) -> Any:
    from loopty.hypotheses import structural_key

    return structural_key(expr)


def _sum_class(node: Any) -> type:
    """The class a leading part of a sum or a product is built as.

    A :class:`~loopty.term.Difference` subtracts its last operand, which a
    leading part never holds, so its leading part is a plain sum.
    """
    from loopty.term import Difference

    if isinstance(node, Difference):
        for base in type(node).__mro__[1:]:
            if issubclass(base, prim.Sum) and not issubclass(base, Difference):
                return base
    return type(node)


def _over_words(dtypes: Sequence[Any]) -> str:
    complex_ = False
    for dtype in dtypes:
        name = getattr(dtype, "name", None)
        if name == "Complex":
            complex_ = True
        try:
            if np.dtype(dtype).kind == "c":
                complex_ = True
        except TypeError:
            pass
    return "the complex numbers" if complex_ else "the reals"


# }}}


# {{{ the axes


def axes_of(
    term: Term,
    stmt: Stmt,
    items: Sequence[tuple[str, str, str, str]],
    text: str,
) -> tuple[Axis, ...]:
    """Each ``over=`` item as an axis of ``stmt``, with its extent.

    ``items`` are ``(kind, name, spelled, shown)``: ``kind`` is ``"loop"``
    for a loop handle (a statement loop or a sum's binder) and ``"array"``
    for an array handle.

    Raises:
        IllegalPrecompute: If a loop runs no part of the statement, an array
            is no index array of a ``Fin`` element sort nothing writes, an
            item is named twice, or an extent names a loop (the table would
            not be a box).
    """
    from loopty.rewriting import _base, _bound_of, _extent
    from loopty.trace import reductions_in

    if not items:
        raise IllegalPrecompute(f"{text}: over= names no axis")
    sums = reductions_in(stmt.expr)
    binders = {iname: found for found in sums for iname in found.inames}
    loops = set(stmt.inames) | set(binders)
    written = {other.assignee.array for other in term.stmts}
    written |= {name for name, _ in term.temporaries}
    params = dict(term.params)
    out: list[Axis] = []
    seen: set[str] = set()
    for kind, name, spelled, shown in items:
        if name in seen:
            raise IllegalPrecompute(f"{text}: over= names {shown} twice")
        seen.add(name)
        if kind == "loop":
            if name in stmt.inames:
                extent = _extent(name, stmt, term, {})
                if extent is None:
                    raise IllegalPrecompute(
                        f"{text}: the loop {shown} has no extent loopty can read "
                        f"off {stmt.text or stmt.id}; precompute over a loop that "
                        "indexes the array it stores on its own"
                    )
                out.append(Axis("loop", name, spelled, extent))
            elif name in binders:
                extent = _bound_of(binders[name], name)
                if extent is None:
                    raise IllegalPrecompute(
                        f"{text}: the sum over {shown} has no bound loopty wrote, "
                        "so a table over it has no extent"
                    )
                out.append(Axis("sum", name, spelled, extent))
            else:
                raise IllegalPrecompute(
                    f"{text}: {shown} is no loop of {stmt.text or stmt.id} and "
                    "binds no sum in it"
                )
            continue
        typ = params.get(name)
        sort = _base(typ.dtype) if isinstance(typ, ArrType) else None
        from lanky.prelude import FinType

        if (
            not isinstance(typ, ArrType)
            or name in written
            or not isinstance(sort, FinType)
        ):
            raise IllegalPrecompute(
                f"{text}: over= takes loops and index arrays, an array of "
                f"Fin[m] elements nothing writes, and {shown} is not one"
            )
        out.append(Axis("index", name, spelled, sort.bound))
    from loopty.hypotheses import _names

    for axis in out:
        inside = _names(axis.extent) & loops
        if inside:
            raise IllegalPrecompute(
                f"{text}: the extent of {axis.spelled}, {render(axis.extent)}, "
                f"names the loop {sorted(inside)[0]}, so the table would not be a "
                "box; a triangle's table is not supported yet"
            )
    return tuple(out)


# }}}


# {{{ the parts


@dataclass
class _Reads:
    """What one subterm reads, as the eligibility rules ask it."""

    hit: set[str] = dataclasses.field(default_factory=set)
    outside: set[str] = dataclasses.field(default_factory=set)
    bad: list[str] = dataclasses.field(default_factory=list)
    occurrences: dict[str, Any] = dataclasses.field(default_factory=dict)
    conflicts: list[tuple[Any, Any]] = dataclasses.field(default_factory=list)
    loop_nodes: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclass(eq=False)
class _Group:
    """The parts that share one table: the same fill at the same subscripts."""

    index: int
    part: Any
    fill_key: Any
    reads: _Reads
    dtype: Any
    count: int = 0
    leading: bool = False


class _Selection:
    """The walk of one statement's value that finds its parts and reads tables.

    :meth:`run` returns the statement's value with each part replaced by a
    read of its table; the tables are in :attr:`groups`, in the order the
    statement first reads them, and the subterms that read a loop outside
    ``over=`` in :attr:`notes`, for a refusal that finds no part.
    """

    def __init__(
        self,
        term: Term,
        stmt: Stmt,
        axes: Sequence[Axis],
        names: Sequence[str],
        target: tuple[Any, ...] | None = None,
    ) -> None:
        from loopty.promotion import Promotion

        self.term = term
        self.stmt = stmt
        self.target = None if target is None else {id(item) for item in target}
        self.axes = tuple(axes)
        self.names = tuple(names)
        self.promotion = Promotion(term)
        self.loop_axes = {axis.name for axis in axes if axis.kind != "index"}
        self.index_axes = {axis.name for axis in axes if axis.kind == "index"}
        written = {other.assignee.array for other in term.stmts}
        written |= {name for name, _ in term.temporaries}
        self.written = written
        self.arrays = {
            name for name, typ in term.params if isinstance(typ, ArrType)
        } | {name for name, _ in term.tables}
        self.scalars = {
            name for name, typ in term.params if not isinstance(typ, ArrType)
        }
        self.sizes = set(term.sizes)
        self.groups: list[_Group] = []
        self.notes: list[str] = []
        self.conflicts: list[tuple[Any, Any]] = []

    # {{{ types

    def dtype(self, node: Any) -> Any:
        try:
            return self.promotion.types(node)[1]
        except Exception:  # noqa: BLE001 - a node of no known type is no part
            return None

    def floating(self, node: Any) -> bool:
        dtype = self.dtype(node)
        return dtype is not None and np.dtype(dtype).kind in "fc"

    def real(self, node: Any) -> bool:
        dtype = self.dtype(node)
        return dtype is not None and np.dtype(dtype).kind == "f"

    # }}}

    # {{{ reads

    def reads(self, node: Any, sums: Sequence[Reduction]) -> _Reads:
        loops = set(self.stmt.inames) | {
            name for found in sums for name in found.inames
        }
        out = _Reads()

        def visit(item: Any) -> None:
            if isinstance(item, prim.Subscript) and isinstance(
                item.aggregate, prim.Variable
            ):
                name = item.aggregate.name
                if name in self.index_axes:
                    known = out.occurrences.get(name)
                    if known is not None and _key(known) != _key(item):
                        out.conflicts.append((known, item))
                    out.occurrences.setdefault(name, item)
                    out.hit.add(name)
                    return
                if name in self.written or name not in self.arrays:
                    out.bad.append(name)
                    return
                visit(item.index)
                return
            if isinstance(item, prim.Call):
                for parameter in item.parameters:
                    visit(parameter)
                return
            if isinstance(item, prim.Variable):
                name = item.name
                if name in loops:
                    if name in self.loop_axes:
                        out.hit.add(name)
                        out.loop_nodes.setdefault(name, item)
                    else:
                        out.outside.add(name)
                elif name not in self.scalars and name not in self.sizes:
                    out.bad.append(name)
                return
            if isinstance(item, Reduction):
                out.bad.append("a sum")
                return
            if isinstance(item, prim.ExpressionNode):
                for arg in init_args(item):
                    visit(arg)
            elif isinstance(item, tuple | list):
                for entry in item:
                    visit(entry)

        visit(node)
        return out

    def eligible(self, node: Any, sums: Sequence[Reduction]) -> _Reads | None:
        """What ``node`` reads, where it is a part; ``None`` where it is not."""
        # A load is a candidate only by explicit request. Ordinary searches
        # still stop at computations, even when a load alone fits the axes.
        load = self.target is not None and isinstance(node, prim.Subscript)
        if not load and not _computes(node):
            return None
        if _holds_a_sum(node) or not self.floating(node):
            return None
        found = self.reads(node, sums)
        if found.bad or not found.hit:
            return None
        if found.conflicts:
            self.conflicts.extend(found.conflicts)
            return None
        if found.outside:
            if len(self.notes) < 4:
                self.notes.append(
                    f"{_shown(node)} reads {', '.join(sorted(found.outside))}"
                )
            return None
        return found

    # }}}

    # {{{ the walk

    def run(self) -> Any:
        return self.visit(self.stmt.expr, (), True)

    def visit(self, node: Any, sums: tuple[Reduction, ...], whole: bool) -> Any:
        if isinstance(node, Reduction):
            body = self.visit(node.body, (*sums, node), True)
            return node if body is node.body else dataclasses.replace(node, body=body)
        if self.target is not None and id(node) not in self.target:
            return self.children(node, sums)
        if whole:
            found = self.eligible(node, sums)
            if found is not None:
                return self.take(node, found, False)
        if isinstance(node, prim.Sum | prim.Product) and self.real(node):
            led = self.leading(node, sums)
            if led is not None:
                return led
        return self.children(node, sums)

    def leading(self, node: Any, sums: tuple[Reduction, ...]) -> Any:
        """The longest leading operands of ``node`` that are a part, replaced.

        At least two, and not all of them (the whole was asked first), of
        the node's own type: C computes ``a * b * c`` as ``(a * b) * c``.
        """
        children = node.children
        kind = _sum_class(node)
        dtype = self.dtype(node)
        for count in range(len(children) - 1, 1, -1):
            lead = kind(tuple(children[:count]))
            if self.dtype(lead) != dtype:
                continue
            found = self.eligible(lead, sums)
            if found is None:
                continue
            read = self.take(lead, found, True)
            rest = [
                self.operand(node, child, position, sums)
                for position, child in enumerate(children[count:], start=count)
            ]
            return type(node)((read, *rest))
        return None

    def operand(
        self, node: Any, child: Any, position: int, sums: tuple[Reduction, ...]
    ) -> Any:
        """One operand of a sum or a product, walked in the node's type context."""
        if self.dtype(child) != self.dtype(node):
            return child
        whole = not (_is_difference(node) and position == len(node.children) - 1)
        return self.visit(child, sums, whole)

    def children(self, node: Any, sums: tuple[Reduction, ...]) -> Any:
        """``node`` with its operands walked, those evaluated where they stand."""
        if isinstance(node, prim.Sum | prim.Product):
            children = tuple(
                self.operand(node, child, position, sums)
                for position, child in enumerate(node.children)
            )
            if all(a is b for a, b in zip(children, node.children, strict=True)):
                return node
            return type(node)(children)
        dtype = self.dtype(node)
        if isinstance(node, prim.Quotient):
            numerator, denominator = node.numerator, node.denominator
            if self.dtype(numerator) == dtype:
                numerator = self.visit(numerator, sums, True)
            if self.dtype(denominator) == dtype:
                denominator = self.visit(denominator, sums, True)
            if numerator is node.numerator and denominator is node.denominator:
                return node
            return type(node)(numerator, denominator)
        if isinstance(node, prim.Power):
            base = node.base
            if self.dtype(base) == dtype:
                base = self.visit(base, sums, True)
            return node if base is node.base else type(node)(base, node.exponent)
        if isinstance(node, prim.Call):
            parameters = tuple(
                self.visit(parameter, sums, True)
                if self.dtype(parameter) == dtype
                else parameter
                for parameter in node.parameters
            )
            if all(a is b for a, b in zip(parameters, node.parameters, strict=True)):
                return node
            return type(node)(node.function, parameters)
        return node

    # }}}

    # {{{ a part taken

    def take(self, part: Any, found: _Reads, leading: bool) -> Any:
        """The read of the table ``part`` is stored in, its group made or joined.

        Parts with the same fill, read at the same subscripts of the index
        arrays, share a table, a whole subterm and leading operands apart.
        """
        canonical = {axis.name: f"_axis{k}" for k, axis in enumerate(self.axes)}
        fill_key = (leading, _key(_filled(part, self.axes, found, canonical)))
        occurrences = tuple(
            (name, _key(found.occurrences[name])) for name in sorted(found.occurrences)
        )
        for group in self.groups:
            same_occurrences = tuple(
                (name, _key(group.reads.occurrences[name]))
                for name in sorted(group.reads.occurrences)
            )
            if group.fill_key == fill_key and same_occurrences == occurrences:
                group.count += 1
                return self.read(group.index, found)
        group = _Group(
            len(self.groups), part, fill_key, found, self.dtype(part), 1, leading
        )
        self.groups.append(group)
        return self.read(group.index, found)

    def read(self, index: int, found: _Reads) -> Any:
        name = self.names[index] if index < len(self.names) else f"_part{index}"
        indices = []
        for axis in self.axes:
            if axis.kind == "index":
                indices.append(found.occurrences.get(axis.name, Var(axis.name)))
            else:
                indices.append(found.loop_nodes.get(axis.name, Var(axis.name)))
        return _cell(name, indices)

    # }}}


def _is_difference(node: Any) -> bool:
    from loopty.term import Difference

    return isinstance(node, Difference)


def _filled(
    part: Any, axes: Sequence[Axis], found: _Reads, loops: Mapping[str, str]
) -> Any:
    """``part`` in the loops of its table: each axis read replaced by its loop."""
    occurrence = {name: _key(found.occurrences[name]) for name in found.occurrences}
    names = {axis.name: loops[axis.name] for axis in axes if axis.kind != "index"}
    indexed = {axis.name: loops[axis.name] for axis in axes if axis.kind == "index"}

    def visit(node: Any) -> Any:
        if isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            name = node.aggregate.name
            if name in indexed and occurrence.get(name) == _key(node):
                return Var(indexed[name])
            index = visit(node.index)
            return node if index is node.index else type(node)(node.aggregate, index)
        if isinstance(node, prim.Call):
            parameters = tuple(visit(parameter) for parameter in node.parameters)
            if all(a is b for a, b in zip(parameters, node.parameters, strict=True)):
                return node
            return type(node)(node.function, parameters)
        if isinstance(node, prim.Variable):
            return Var(names[node.name]) if node.name in names else node
        if isinstance(node, prim.ExpressionNode):
            args = init_args(node)
            new = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(new, args, strict=True)):
                return node
            return type(node)(*new)
        if isinstance(node, tuple):
            return tuple(visit(item) for item in node)
        return node

    return visit(part)


def _part_dtype(part: Any, term: Term, promotion: Any) -> Any:
    """The type a table of ``part`` stores: the one ``part`` is computed in.

    As :func:`loopty.rewriting._kept_dtype` reads a kept sum's: the lowering's
    type, written as the term's ``Real`` or ``Complex`` where those store it.
    """
    from lanky.prelude import Complex, Real

    from loopty.contract import compiled_storage

    dtype = promotion.types(part)[1]
    if dtype is None:
        raise IllegalPrecompute(
            f"the type {_shown(part)} is computed in is unknown, so a table of it "
            "has no element type"
        )
    for typ in term.array_types.values():
        if typ.dtype in (Real, Complex) and compiled_storage(typ.dtype) == dtype:
            return typ.dtype
    return dtype


# }}}


# {{{ the step


def statement_of(term: Term, array: str, text: str, shown: str) -> Stmt:
    """The one statement that stores ``array``, its zeros aside."""
    writers = [
        stmt
        for stmt in term.stmts
        if stmt.assignee.array == array and stmt.id != f"{array}.zeros"
    ]
    if not writers:
        raise IllegalPrecompute(f"{text}: {term.name} stores nothing in {shown}")
    if len(writers) > 1:
        listed = ", ".join(stmt.text or stmt.id for stmt in writers)
        raise IllegalPrecompute(
            f"{text}: {len(writers)} statements store {shown} ({listed}), and a "
            "precompute takes the part of one"
        )
    return writers[0]


def _resolve(selector: Expression, stmt: Stmt, text: str) -> tuple[Any, ...]:
    """Resolve one call or distinct load before checking whether it can move."""
    from loopty.lower import walk

    if selector.array.name != stmt.assignee.array or len(selector.array.writes) != 1:
        raise IllegalPrecompute(
            f"{text}: expected one writer in {selector.array}'s scope"
        )

    def reads_source(node: Any) -> bool:
        return (
            isinstance(node, prim.Subscript)
            and isinstance(node.aggregate, prim.Variable)
            and selector.reading is not None
            and node.aggregate.name == selector.reading.name
        )

    def matches(node: Any) -> bool:
        if selector.function is None:
            return reads_source(node)
        return (
            isinstance(node, prim.Call)
            and isinstance(node.function, prim.Variable)
            and node.function.name == selector.function
            and (selector.reading is None or any(map(reads_source, walk(node))))
        )

    found = tuple(node for node in walk(stmt.expr) if matches(node))
    if selector.function is None and found:
        # A shared load supplies all occurrences of exactly the same cell.
        first = _key(found[0])
        if all(_key(item) == first for item in found):
            return found
    if len(found) != 1:
        hint = ""
        if len(found) > 1 and selector.reading is None:
            hint = ", narrow the call with reading="
        raise IllegalPrecompute(
            f"{text}: expected one occurrence in {stmt.text or stmt.id}, "
            f"found {len(found)}{hint}"
        )
    return found


def precompute_term(
    term: Term,
    array: str,
    items: Sequence[tuple[str, str, str, str]],
    names: Sequence[str] | None,
    text: str,
    shown: str,
    at: str = "",
    *,
    selector: Expression | None = None,
) -> Precomputed:
    """``term`` with the parts of ``array``'s statement over ``items`` in tables.

    ``items`` are the ``over=`` axes as :func:`axes_of` reads them, and
    ``names`` the tables' names, one per part in the order the statement
    reads them, or ``None`` for one part, named after the array.

    Raises:
        IllegalPrecompute: See :meth:`loopty.schedule.Schedule.precompute`.
    """
    from loopty.flow import domain_set
    from loopty.rewriting import _binders, _fresh_name, _renumbered, _taken
    from loopty.term import Binder, Callsite

    stmt = statement_of(term, array, text, shown)
    target = None if selector is None else _resolve(selector, stmt, text)
    axes = axes_of(term, stmt, items, text)
    taken = _taken(term)
    given = tuple(names) if names is not None else ()
    for name in given:
        if not isinstance(name, str) or not name.isidentifier():
            raise IllegalPrecompute(
                f"{text}: name= names the tables the parts are stored in, and "
                f"{name!r} is no name"
            )
        if name in taken or given.count(name) > 1:
            raise IllegalPrecompute(
                f"{text}: name= names a new array, and {term.name} has a {name} already"
            )
    selection = _Selection(term, stmt, axes, given, target)
    expr = selection.run()
    groups = selection.groups
    if selection.conflicts and not groups:
        first, second = selection.conflicts[0]
        raise IllegalPrecompute(
            f"{text}: the part reads {render(first)} and {render(second)}, two "
            f"cells of {first.aggregate.name}, and a table has one axis for it"
        )
    if not groups:
        where = stmt.text or stmt.id
        if selection.notes:
            listed = "; ".join(selection.notes)
            loops = ", ".join(axis.spelled for axis in axes)
            raise IllegalPrecompute(
                f"{text}: no part of {where} reads only {loops}: {listed}; over= "
                "would need those loops too"
            )
        raise IllegalPrecompute(
            f"{text}: no part of {where} computes a floating value from "
            f"{', '.join(a.spelled for a in axes)} "
            "and arrays nothing writes"
        )
    if target is not None and (len(groups) != 1 or groups[0].count != len(target)):
        raise IllegalPrecompute(f"{text}: cannot store all selected reads together")
    if names is None:
        if len(groups) > 1:
            listed = "; ".join(_shown(group.part) for group in groups)
            raise IllegalPrecompute(
                f"{text}: {len(groups)} parts of {stmt.text or stmt.id} read only "
                f"these axes ({listed}); name= names one table per part, in this "
                "order"
            )
        given = (_fresh_name(f"{array}_table", taken),)
        selection = _Selection(term, stmt, axes, given, target)
        expr = selection.run()
        groups = selection.groups
    elif len(given) != len(groups):
        listed = "; ".join(_shown(group.part) for group in groups)
        raise IllegalPrecompute(
            f"{text}: name= names {len(given)} tables and {stmt.text or stmt.id} "
            f"has {len(groups)} parts over these axes ({listed})"
        )
    taken |= set(given)
    for group in groups:
        missing = [axis.spelled for axis in axes if axis.name not in group.reads.hit]
        if missing:
            raise IllegalPrecompute(
                f"{text}: {_shown(group.part)} reads no {', '.join(missing)}, so "
                f"a table over {', '.join(missing)} would repeat it; drop "
                f"{', '.join(missing)} from over="
            )
    where = at or stmt.where
    promotion = selection.promotion
    fills: list[Stmt] = []
    tables: list[Table] = []
    temporaries: list[tuple[str, ArrType]] = []
    binders: list[Any] = []
    callsites: list[Any] = []
    for depth, group in enumerate(groups):
        name = given[group.index]
        stems = []
        for axis in axes:
            stem = axis.spelled if axis.kind != "index" else axis.name[0]
            stems.append(stem)
        loops = tuple(_fresh_name(stem, taken) for stem in stems)
        mapping = {axis.name: loop for axis, loop in zip(axes, loops, strict=True)}
        fill = _filled(group.part, axes, group.reads, mapping)
        shape = tuple(axis.extent for axis in axes)
        stored = _part_dtype(group.part, term, promotion)
        fill_id = _fresh_name(f"{stmt.id}_{name}", taken)
        fills.append(
            Stmt(
                id=fill_id,
                inames=loops,
                domain=domain_set(loops, shape, reflections=term.reflections),
                assignee=Access(name, tuple(Var(loop) for loop in loops)),
                expr=fill,
                kind="assign",
                guard=None,
                where=where,
                # a block of its own, before every other statement: it reads
                # only arrays no statement writes, so it may run first
                order=(-1 - len(groups) + depth, *([0] * len(loops))),
                text=_short(f"{name}[{', '.join(stems)}] = {render(group.part)}"),
                spelled=tuple(stems),
            )
        )
        temporaries.append(
            (name, ArrType(axes=shape, dtype=stored, ragged=(False,) * len(shape)))
        )
        for loop, stem in zip(loops, stems, strict=True):
            binders.append(Binder(loop, stem, where, scope=(name,)))
        callsites.append(Callsite((name,), name, where))
        tables.append(
            Table(
                name=name,
                stmt=fill_id,
                reader=stmt.id,
                axes=axes,
                loops=loops,
                spelled=tuple(stems),
                shape=shape,
                fill=fill,
                part=group.part,
                reads=group.count,
                dtype=stored,
                leading=group.leading,
            )
        )
    ordered = [*fills]
    for other in term.stmts:
        ordered.append(
            dataclasses.replace(other, expr=expr) if other.id == stmt.id else other
        )
    after = dataclasses.replace(
        term,
        stmts=_renumbered(ordered),
        temporaries=(*term.temporaries, *temporaries),
        binders=(*_binders(term), *binders),
        callsites=(*term.callsites, *callsites),
    )
    if selector is not None:
        # The unguarded fill can run where the original reader never ran.
        # Check the whole footprint before storing an explicit selection.
        from loopty.typing import in_bounds_facts

        bounds = [
            fact
            for fact in in_bounds_facts(after, text, include_temporaries=True)
            if fact.provenance.get("statement") == tables[0].stmt
        ]
        established = (Status.DECIDED, Status.PROVED, Status.CERTIFIED)
        if not bounds or any(settle(f).status not in established for f in bounds):
            raise IllegalPrecompute(f"{text}: cannot establish bounds for the fill")
    return Precomputed(
        array=array,
        shown=shown,
        text=text,
        before=term,
        after=after,
        tables=tuple(tables),
    )


def count_parts(
    term: Term, array: str, items: Sequence[tuple[str, str, str, str]]
) -> int:
    """How many tables a precompute of ``array``'s statement over ``items`` makes.

    ``0`` where no part reads only those axes, or one reads two cells of an
    index array; a refusal of the axes themselves is raised, as
    :func:`precompute_term` raises it.
    """
    text = "precompute(...)"
    stmt = statement_of(term, array, text, array)
    axes = axes_of(term, stmt, items, text)
    selection = _Selection(term, stmt, axes, ())
    selection.run()
    if selection.conflicts:
        return 0
    for group in selection.groups:
        if any(axis.name not in group.reads.hit for axis in axes):
            return 0
    return len(selection.groups)


def fresh_names(term: Term, stem: str, count: int) -> tuple[str, ...]:
    """``count`` names of new arrays, ``stem``, ``stem_0``, ..., ``term`` has not."""
    from loopty.rewriting import _fresh_name, _taken

    taken = _taken(term)
    return tuple(_fresh_name(stem, taken) for _ in range(count))


# }}}


# {{{ the converse, and the structural check


def _table_read(expr: Any, tables: Mapping[str, Table]) -> Table | None:
    if (
        isinstance(expr, prim.Subscript)
        and isinstance(expr.aggregate, prim.Variable)
        and expr.aggregate.name in tables
    ):
        return tables[expr.aggregate.name]
    return None


def _inlined(expr: Any, tables: Mapping[str, Table]) -> Any:
    """``expr`` with each read of a table replaced by its fill at the read's indices.

    A table of leading operands is read as the first operand of what is left
    of its sum or product, and its operands take that place again, so that
    ``G[...] * u[...]`` is ``exp(a) * W[s] * u[...]`` and not a product of a
    product.
    """
    from loopty.hypotheses import substitute

    if isinstance(expr, Reduction):
        body = _inlined(expr.body, tables)
        return expr if body is expr.body else dataclasses.replace(expr, body=body)
    if isinstance(expr, prim.Sum | prim.Product) and expr.children:
        table = _table_read(expr.children[0], tables)
        if table is not None and table.leading:
            lead = _inlined(expr.children[0], tables)
            if isinstance(lead, prim.Sum | prim.Product):
                rest = tuple(_inlined(child, tables) for child in expr.children[1:])
                return type(expr)((*lead.children, *rest))
    if _table_read(expr, tables) is not None:
        table = tables[expr.aggregate.name]
        indices = _index_tuple(expr)
        if len(indices) != len(table.loops):
            return expr
        values = [_inlined(index, tables) for index in indices]
        return substitute(table.fill, dict(zip(table.loops, values, strict=True)))
    if isinstance(expr, prim.ExpressionNode):
        args = init_args(expr)
        new = tuple(_inlined(arg, tables) for arg in args)
        if all(a is b for a, b in zip(new, args, strict=True)):
            return expr
        return type(expr)(*new)
    if isinstance(expr, tuple):
        new = tuple(_inlined(item, tables) for item in expr)
        return expr if all(a is b for a, b in zip(new, expr, strict=True)) else new
    return expr


def inline_term(term: Term, tables: Sequence[Table]) -> Term:
    """``term`` with ``tables`` computed where they are read, and stored nowhere.

    Every read of each table is replaced by what its fill statement stores,
    at the read's indices; the fill statements, the arrays, their loops and
    their call sites are taken out. The converse of :func:`precompute_term`.
    """
    from loopty.rewriting import _renumbered

    by_name = {table.name: table for table in tables}
    fills = {table.stmt for table in tables}
    stmts = []
    for stmt in term.stmts:
        if stmt.id in fills:
            continue
        expr = _inlined(stmt.expr, by_name)
        guard = None if stmt.guard is None else _inlined(stmt.guard, by_name)
        if expr is stmt.expr and guard is stmt.guard:
            stmts.append(stmt)
        else:
            stmts.append(dataclasses.replace(stmt, expr=expr, guard=guard))
    names = set(by_name)
    return dataclasses.replace(
        term,
        stmts=_renumbered(stmts),
        temporaries=tuple(
            (name, typ) for name, typ in term.temporaries if name not in names
        ),
        binders=tuple(
            binder
            for binder in term.binders
            if binder.scope[:1] not in {(n,) for n in names}
        ),
        callsites=tuple(
            site for site in term.callsites if site.labels not in {(n,) for n in names}
        ),
    )


def same(a: Any, b: Any) -> str | None:
    """``None`` where ``a`` and ``b`` are one term node for node, else a difference.

    Node classes are compared as they are (a :class:`~loopty.term.Difference`
    is no plain sum), numbers by type and value, and a sum by its kind, its
    binders, its class and its domain.
    """
    if isinstance(a, Reduction) or isinstance(b, Reduction):
        if type(a) is not type(b):
            return f"{_shown(a)} where it had {_shown(b)}"
        if (a.op, a.inames, a.exactness) != (b.op, b.inames, b.exactness):
            return (
                f"a sum over {', '.join(a.inames)} where it had one over "
                f"{', '.join(b.inames)}"
            )
        if a.domain is not b.domain:
            try:
                equal = a.domain.is_equal(b.domain)
            except Exception:  # noqa: BLE001 - two domains isl cannot compare differ
                equal = False
            if not equal:
                return f"the sum over {', '.join(a.inames)} runs over another domain"
        return same(a.body, b.body)
    if isinstance(a, prim.ExpressionNode) or isinstance(b, prim.ExpressionNode):
        if type(a) is not type(b):
            return f"{_shown(a)} where it had {_shown(b)}"
        left, right = init_args(a), init_args(b)
        if len(left) != len(right):
            return f"{_shown(a)} where it had {_shown(b)}"
        for x, y in zip(left, right, strict=True):
            found = same(x, y)
            if found is not None:
                return found
        return None
    if isinstance(a, tuple | list) or isinstance(b, tuple | list):
        if type(a) is not type(b) or len(a) != len(b):
            return f"{a!r} where it had {b!r}"
        for x, y in zip(a, b, strict=True):
            found = same(x, y)
            if found is not None:
                return found
        return None
    if type(a) is not type(b) or _key(a) != _key(b):
        return f"{a!r} where it had {b!r}"
    return None


def same_statements(after: Term, before: Term) -> str | None:
    """``None`` where the two terms' statements are one, node for node."""
    if len(after.stmts) != len(before.stmts):
        return f"{len(after.stmts)} statements where there were {len(before.stmts)}"
    for mine, theirs in zip(after.stmts, before.stmts, strict=True):
        where = theirs.text or theirs.id
        if mine.id != theirs.id or mine.inames != theirs.inames:
            return f"{mine.text or mine.id} where there was {where}"
        if mine.assignee.array != theirs.assignee.array:
            return f"{where} stores another array"
        for found in (
            same(mine.assignee.indices, theirs.assignee.indices),
            same(mine.guard, theirs.guard),
            same(mine.expr, theirs.expr),
        ):
            if found is not None:
                return f"in {where}: {found}"
    return None


def structural_check(done: Precomputed) -> str | None:
    """Whether reading the tables leaves the statement as it was, node for node.

    Each read of a table is replaced by the table's fill at the read's
    indices, the fills are taken out, and what is left has to be the term
    before the step, statement for statement. ``None`` where it is, else
    the first difference. Syntactic identity after that substitution is
    complete for the claim, given that each table is stored once, before it
    is read, at every cell read (the tables' own facts), which is why it is
    a decision and not a test.
    """
    return same_statements(inline_term(done.after, done.tables), done.before)


# }}}


# {{{ the rows


def _identifier_of(schedule: Any, steps: Sequence[Any]) -> Any:
    def identifier(detail: str) -> str:
        return schedule._fact_id("precompute", steps, detail, target=False)

    return identifier


def table_facts(
    after: Term,
    tables: Sequence[Table],
    owner: str,
    identifier: Any,
    where: str,
) -> list[Fact]:
    """The tables' facts: in bounds, filled once, filled before read, nothing written.

    The accesses of the fill statements and the reads of the tables are in
    bounds, by type and by isl (:func:`loopty.typing.in_bounds_facts`). The
    other three are decided by loopty by reading the term after the step
    again (:func:`_fill_problems`): one statement stores each table, an
    assignment without a guard whose loops are the table's, each once, and
    whose subscript is those loops in order; its domain holds the table's
    box (isl); every statement that reads the table is in a block after the
    fill's; and the fill reads no array any statement writes.
    """
    from loopty.typing import in_bounds_facts

    names = {table.name for table in tables}
    fills = {table.stmt for table in tables}
    readers = {table.reader for table in tables}
    out: list[Fact] = []
    bounds: dict[str, list[str]] = {name: [] for name in names}
    try:
        found = in_bounds_facts(after, owner, include_temporaries=True)
    except Exception as exc:  # noqa: BLE001 - said as the reason
        found = []
        for table in tables:
            out.append(
                Fact(
                    id=identifier(f"in-bounds:{table.name}"),
                    kind="in-bounds",
                    statement=f"every read of {table.name} is a cell it has",
                    status=Status.ASSUMED,
                    provenance={"reason": f"in-bounds facts not stated: {exc}"},
                    where=where,
                    owner=owner,
                )
            )
            bounds[table.name].append(out[-1].id)
    for position, fact in enumerate(found):
        statement = fact.provenance.get("statement")
        access = str(fact.provenance.get("access", ""))
        array = access.split("[", 1)[0]
        if statement in fills or (statement in readers and array in names):
            fact = settle(
                dataclasses.replace(fact, id=identifier(f"in-bounds:{position}"))
            )
            out.append(fact)
            if array in names:
                bounds[array].append(fact.id)
    written = {stmt.assignee.array for stmt in after.stmts}

    def status_of(problem: str | None, unknown: str | None) -> Status:
        if problem is not None:
            return Status.REFUTED
        return Status.ASSUMED if unknown is not None else Status.DECIDED

    def why(problem: str | None, unknown: str | None) -> dict[str, str]:
        reason = problem if problem is not None else unknown
        return {} if reason is None else {"reason": reason}

    for table in tables:
        loops = ", ".join(table.spelled)
        single, defined, unknown = _fill_problems(after, table)
        status = status_of(single, None)
        out.append(
            Fact(
                id=identifier(f"single-assignment:{table.name}"),
                kind="single-assignment",
                statement=(
                    f"no cell of {table.name} is stored twice: its fill stores "
                    f"{table.name}[{loops}] once at every {loops}"
                ),
                status=status,
                decided_by="loopty",
                provenance={
                    "array": table.name,
                    "check": (
                        "the term read again: one statement stores the table, an "
                        "assignment whose loops are the table's, each once, and "
                        "whose subscript is those loops in order"
                    ),
                    "trust_class": "decision-procedure",
                    **why(single, None),
                },
                where=where,
                owner=owner,
            )
        )
        status = status_of(defined, unknown)
        out.append(
            Fact(
                id=identifier(f"definedness:{table.name}"),
                kind="definedness",
                statement=(
                    f"every cell of {table.name} a statement reads, its fill stored "
                    "before: the fill stores every cell of the table's box, in a "
                    "block before the statements that read it"
                ),
                status=status,
                decided_by=None if status is Status.ASSUMED else "loopty",
                provenance={
                    "array": table.name,
                    "check": (
                        "the term read again: the fill has no guard, its domain "
                        "holds the table's box (isl), and every statement that "
                        "reads the table is in a block after the fill's"
                    ),
                    "trust_class": "decision-procedure",
                    **why(defined, unknown),
                },
                where=where,
                owner=owner,
                rests_on=tuple(bounds[table.name]),
            )
        )
        reads = sorted({node.aggregate.name for node in _subscript_nodes(table.fill)})
        clobbered = sorted(set(reads) & written)
        out.append(
            Fact(
                id=identifier(f"monotone:{table.name}"),
                kind="monotone",
                statement=(
                    f"nothing writes what the fill of {table.name} reads"
                    + (f" ({', '.join(reads)})" if reads else "")
                    + " between the fill and a read of it"
                ),
                status=Status.REFUTED if clobbered else Status.DECIDED,
                decided_by="loopty",
                provenance={
                    "array": table.name,
                    "check": "the fill reads only arrays no statement writes",
                    "trust_class": "decision-procedure",
                    **(
                        {"reason": f"{', '.join(clobbered)} is written"}
                        if clobbered
                        else {}
                    ),
                },
                where=where,
                owner=owner,
            )
        )
    return out


def _fill_problems(
    after: Term, table: Table
) -> tuple[str | None, str | None, str | None]:
    """What the term after a precompute shows against a table's two facts.

    Three reasons, each ``None`` where there is none: why a cell of the
    table may be stored twice; why a cell read may not have been stored
    first; and why the second could not be decided (isl did not answer).
    """
    from loopty.flow import domain_set

    stores = [stmt for stmt in after.stmts if stmt.assignee.array == table.name]
    if len(stores) != 1 or stores[0].id != table.stmt:
        found = (
            f"{len(stores)} statements store {table.name}, where its fill "
            f"{table.stmt} is to be the one"
        )
        return found, found, None
    fill = stores[0]
    loops = tuple(table.loops)
    single = None
    if fill.kind != "assign":
        single = f"the fill of {table.name} accumulates"
    elif len(set(loops)) != len(loops) or tuple(fill.inames) != loops:
        single = (
            f"the fill of {table.name} runs over {', '.join(fill.inames)}, not "
            f"over {', '.join(loops)}, each once"
        )
    elif [_key(index) for index in fill.assignee.indices] != [
        _key(Var(loop)) for loop in loops
    ]:
        single = f"the fill's subscript of {table.name} is not its loops in order"
    defined = None
    unknown = None
    if fill.guard is not None:
        defined = f"the fill of {table.name} has a guard"
    else:
        try:
            box = domain_set(loops, table.shape, reflections=after.reflections)
            if not box.is_subset(fill.domain):
                defined = f"the fill of {table.name} does not run over its whole box"
        except Exception as exc:  # noqa: BLE001 - said as the reason
            unknown = f"isl did not compare the fill's domain with the box: {exc}"
    if defined is None:
        position = after.stmts.index(fill)
        first = fill.order[0] if fill.order else None
        for at, stmt in enumerate(after.stmts):
            if stmt is fill or not any(
                node.aggregate.name == table.name
                for node in _subscript_nodes((stmt.expr, stmt.guard))
            ):
                continue
            ahead = (
                stmt.order[0] > first
                if first is not None and stmt.order
                else at > position
            )
            if not ahead:
                defined = (
                    f"{stmt.text or stmt.id} reads {table.name} in a block not after "
                    "its fill's"
                )
                break
    return single, defined, unknown


def _subscript_nodes(expr: Any) -> list[Any]:
    out: list[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, Reduction):
            visit(node.body)
        elif isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            out.append(node)
            visit(node.index)
        elif isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    visit(expr)
    return out


def _lean_term(before: Term, after: Term, array: str, owner: str, identifier: Any):
    """The equality for Lean, by unfolding the tables, and the facts it rests on.

    As :func:`loopty.rewriting.hoisted_facts` states it: the statement as it
    was is the postcondition of the term after the step, proved from what
    that term's statements store. Returns the term (``None`` with the
    reason when nothing unfolds), the single-assignment facts it rests on,
    and words for the provenance.
    """
    from loopty.dataflow import _stored
    from loopty.rewriting import _conjunction, statement_claims
    from loopty.unfolding import unfolded

    from loopty.math import as_stated

    try:
        stored = _stored(after, owner)
        post = _conjunction(statement_claims(before, (array,)))
        # what the statements store, in the theorems' spelling as the goal is
        # (statement_claims): exp is lanky's exponential, not a call Lean
        # would bind as a function of the integers of its own
        equations = [
            dataclasses.replace(hypothesis, claim=as_stated(hypothesis.claim))
            for hypothesis in stored.equations
        ]
        found = unfolded(dataclasses.replace(after, post=post), equations, [])
    except Exception as exc:  # noqa: BLE001 - said as the reason
        return None, (), f"not stated for Lean: {exc}"
    if isinstance(found, str):
        return None, (), f"not stated for Lean: {found}"
    proof, used, words = found
    needed = {name for hypothesis in used for name in hypothesis.rests_on}
    facts = sorted(
        (fact for fact in stored.facts.values() if fact.id in needed),
        key=lambda fact: fact.id,
    )
    renamed = {
        fact.id: identifier(f"lean:{fact.kind}:{fact.provenance.get('array', k)}")
        for k, fact in enumerate(facts)
    }
    assignment = tuple(
        dataclasses.replace(fact, id=renamed[fact.id], owner=owner) for fact in facts
    )
    proof = dataclasses.replace(
        proof, rests_on=tuple(renamed.get(fact, fact) for fact in proof.rests_on)
    )
    return proof, assignment, words


def _equality_words(done: Precomputed) -> str:
    """``precompute(y, over=(cls, q, s)): G[c, q, s] holds ... : y is unchanged``."""
    parts = []
    reader = done.after.stmt(done.tables[0].reader) if done.tables else None
    for table in done.tables:
        loops = ", ".join(table.spelled)
        found = [
            node
            for node in _subscript_nodes(reader.expr if reader is not None else ())
            if node.aggregate.name == table.name
        ]
        cell = _shown(found[0]) if found else table.name
        parts.append(
            f"{table.name}[{loops}] holds {_shown(table.fill)} at every {loops}, and "
            f"{done.array} reads {cell} where it computed that"
            + (f" ({table.reads} places)" if table.reads > 1 else "")
        )
    over = _over_words([table.dtype for table in done.tables])
    return (
        f"{done.text}: "
        + "; ".join(parts)
        + f": what {done.array} stores is unchanged, over {over}"
    )


class PrecomputeRows:
    """The rows of one precompute, made when they are first asked for.

    ``done`` is the step, ``before`` the schedule it was taken on (whose
    compiled run the bits are compared with where contraction is allowed),
    ``identifier`` names its facts, and ``where`` is the line of the step.
    """

    def __init__(
        self,
        done: Precomputed,
        before: Any,
        identifier: Any,
        where: str,
    ) -> None:
        self.done = done
        self.before = before
        self.identifier = identifier
        self.where = where
        self._rows: tuple[Fact, ...] | None = None
        self._bits: dict[str, Fact] = {}

    @property
    def tables(self) -> tuple[Table, ...]:
        return self.done.tables

    def facts(self, schedule: Any) -> tuple[Fact, ...]:
        if self._rows is None:
            self._rows = self._make()
        return (*self._rows, self.bits(schedule))

    def _make(self) -> tuple[Fact, ...]:
        done = self.done
        owner = done.before.name
        support = table_facts(
            done.after, done.tables, owner, self.identifier, self.where
        )
        proof, assignment, words = _lean_term(
            done.before, done.after, done.array, owner, self.identifier
        )
        difference = structural_check(done)
        provenance: dict[str, Any] = {
            "check": (
                "structural: every read of the tables replaced by what the fill "
                "stores there gives the statement as written, node for node"
            ),
            "trust_class": "decision-procedure",
            "tables": [table.name for table in done.tables],
        }
        if proof is None:
            provenance["lean"] = words
        else:
            provenance["proof"] = words
        if difference is not None:
            provenance["reason"] = (
                f"{done.text}: reading the tables does not give back the statement: "
                f"{difference}"
            )
        rests = (
            *(fact.id for fact in support),
            *(getattr(proof, "rests_on", ()) or ()),
        )
        row = Fact(
            id=self.identifier(f"{KIND}:tables"),
            kind=KIND,
            statement=_equality_words(done),
            term=proof,
            status=Status.REFUTED if difference is not None else Status.DECIDED,
            decided_by="loopty",
            provenance=provenance,
            where=self.where,
            owner=owner,
            rests_on=tuple(dict.fromkeys(rests)),
        )
        return (row, *support, *assignment)

    def bits(self, schedule: Any) -> Fact:
        """What the compiled code computes: the bits, or within roundoff.

        Within roundoff where the kernel allows contraction.

        One per schedule, since it rests on that schedule's compiled
        artifact (:mod:`loopty.artifact`).
        """
        key = schedule.key
        found = self._bits.get(key)
        if found is None:
            found = self._bits[key] = bits_fact(self, schedule)
        return found


def _stored_word(term: Term, array: str) -> str:
    """The IEEE name of the type the compiled code stores ``array`` in."""
    from loopty.contract import compiled_storage

    typ = term.array_types.get(array)
    dtype = compiled_storage(typ.dtype) if typ is not None else None
    if dtype is None:
        return "stored"
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        return f"binary{8 * dtype.itemsize}"
    if dtype.kind == "c":
        return f"complex binary{4 * dtype.itemsize}"
    return dtype.name


def _ulps(got: np.ndarray, want: np.ndarray) -> float:
    """The largest difference of ``got`` from ``want``, in ``want``'s last places."""
    if not got.size or got.dtype.kind not in "fc":
        return 0.0
    difference = np.abs(got - want)
    real = np.abs(want).astype(np.finfo(want.dtype).dtype, copy=False)
    spacing = np.spacing(real)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(difference == 0, 0.0, difference / spacing)
    finite = ratio[np.isfinite(ratio)]
    return float(finite.max()) if finite.size else float("inf")


def bits_fact(rows: PrecomputeRows, schedule: Any) -> Fact:
    """The ``precompute-bits`` row of one schedule."""
    from loopty.lower import allows_contraction

    done = rows.done
    owner = done.before.name
    names = ", ".join(table.name for table in done.tables)
    identifier = schedule._fact_id(BITS, schedule._steps, done.array, target=True)
    artifact = schedule.fact_id("compiled-artifact")
    stored = _stored_word(done.before, done.array)
    if not allows_contraction(schedule.term):
        return Fact(
            id=identifier,
            kind=BITS,
            statement=(
                f"the compiled {done.array} computes the {stored} values it computed "
                f"before {done.text}: each table stores its part in the type it is "
                f"computed in where it stands, a leading operand C computes first, "
                f"and the kernel is compiled without contraction"
            ),
            status=Status.DECIDED,
            decided_by="loopty",
            provenance={
                "tables": names,
                "trust_class": "decision-procedure",
                "check": "leading operands in their own type, contraction off",
            },
            where=rows.where,
            owner=owner,
            rests_on=(artifact,),
        )
    from loopty.tolerance import ROUNDOFF, TOLERANCE_FLOOR

    # What is tested is what is said: the reassoc class's room at every
    # cell, the room another rounding of the same arithmetic needs. Where
    # contraction is allowed, a multiply-add at an edge of a table may round
    # once where it rounded twice, and that is how the two builds may differ;
    # the size of the difference in units in the last place is recorded.
    statement = (
        f"the compiled {done.array} computes what it computed before {done.text} "
        f"to within roundoff on the example inputs: at every cell the two differ "
        f"by at most {ROUNDOFF:g} times the cell's magnitude plus "
        f"{TOLERANCE_FLOOR:g}, the room another rounding of the same arithmetic "
        f"needs (contraction is allowed, so a multiply-add at an edge of {names} "
        f"may round once where it rounded twice)"
    )
    from loopty.rewriting import examples_of

    arguments = examples_of(schedule)
    if arguments is None:
        return Fact(
            id=identifier,
            kind=BITS,
            statement=statement,
            status=Status.ASSUMED,
            provenance={"reason": "no example inputs to compare the compiled runs on"},
            where=rows.where,
            owner=owner,
        )
    try:
        got = _compiled(schedule, arguments)[done.array]
        want = _compiled(rows.before, arguments)[done.array]
    except Exception as exc:  # noqa: BLE001 - said as the reason
        return Fact(
            id=identifier,
            kind=BITS,
            statement=statement,
            status=Status.ASSUMED,
            provenance={
                "reason": f"the compiled runs failed: {type(exc).__name__}: {exc}"
            },
            where=rows.where,
            owner=owner,
        )
    got, want = np.asarray(got), np.asarray(want)
    identical = (
        bool(
            got.shape == want.shape
            and np.array_equal(got.view(np.uint8), want.view(np.uint8))
        )
        if got.dtype == want.dtype
        else False
    )
    shapes = got.shape == want.shape
    difference = (
        float(np.max(np.abs(got - want))) if shapes and got.size else 0.0
    )
    ulps = _ulps(got, want) if shapes else float("inf")
    within = shapes and bool(
        np.all(np.abs(got - want) <= ROUNDOFF * (np.abs(want) + TOLERANCE_FLOOR))
    )
    detail = (
        "bit for bit on the example inputs"
        if identical
        else f"largest difference {difference:.3g}, {ulps:.3g} units in the last "
        "place, on the example inputs"
        if shapes
        else f"shapes {got.shape} and {want.shape} differ"
    )
    return Fact(
        id=identifier,
        kind=BITS,
        statement=statement,
        status=Status.TESTED if within else Status.REFUTED,
        decided_by="loopty-compiled",
        provenance={
            "detail": detail,
            "difference": difference,
            "max_ulps": ulps,
            "tolerance": f"{ROUNDOFF:g} * (|value| + {TOLERANCE_FLOOR:g})",
            "identical": identical,
            "cells": int(want.size),
            **({} if within else {"reason": f"{statement}: {detail}"}),
        },
        where=rows.where,
        owner=owner,
    )


def _compiled(schedule: Any, arguments: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """The arrays the compiled ``schedule`` writes, run on copies of ``arguments``."""
    from loopty.executor import LoopyExecutor, _copy

    copies = {name: _copy(value) for name, value in arguments.items()}
    out = LoopyExecutor().run(schedule, **copies)
    return {name: np.array(value, copy=True) for name, value in out.items()}


class RecomputeRows:
    """The row of a recompute, ``substitute(fast.G)``: what was read is computed.

    The same structural check as a precompute's, in the other direction: the
    term after the step is the term before it with each read of the tables
    replaced by what their fills store. It rests on the tables' facts, which
    the precompute that made them states.
    """

    def __init__(
        self,
        before: Term,
        after: Term,
        tables: Sequence[Table],
        text: str,
        rests_on: Sequence[str],
        identifier: Any,
        where: str,
    ) -> None:
        self.before = before
        self.after = after
        self.tables = tuple(tables)
        self.text = text
        self.rests_on = tuple(rests_on)
        self.identifier = identifier
        self.where = where
        self._rows: tuple[Fact, ...] | None = None

    def facts(self, schedule: Any) -> tuple[Fact, ...]:
        if self._rows is None:
            self._rows = (self._row(),)
        return self._rows

    def _row(self) -> Fact:
        difference = same_statements(inline_term(self.before, self.tables), self.after)
        names = ", ".join(table.name for table in self.tables)
        reader = self.tables[0].reader if self.tables else "?"
        array = next(
            (stmt.assignee.array for stmt in self.after.stmts if stmt.id == reader),
            reader,
        )
        over = _over_words([table.dtype for table in self.tables])
        provenance: dict[str, Any] = {
            "check": (
                "structural: the term after the step is the term before it with "
                "every read of the tables replaced by what the fill stores there"
            ),
            "trust_class": "decision-procedure",
        }
        if difference is not None:
            provenance["reason"] = f"{self.text}: {difference}"
        return Fact(
            id=self.identifier(f"{KIND}:recompute"),
            kind=KIND,
            statement=(
                f"{self.text}: {array} computes {names}'s value where it read "
                f"{names}: what {array} stores is unchanged, over {over}"
            ),
            status=Status.REFUTED if difference is not None else Status.DECIDED,
            decided_by="loopty",
            provenance=provenance,
            where=self.where,
            owner=self.before.name,
            rests_on=self.rests_on,
        )


# }}}


# vim: foldmethod=marker
