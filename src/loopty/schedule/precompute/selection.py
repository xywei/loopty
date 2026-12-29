"""Precompute table data structures, axis resolution, and subexpression selection."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from lanky.terms import Subscript, Var, init_args, render

from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import ArrType, Reduction, Stmt, Term
from loopty.verify.rewriting import IllegalRewrite

#: The longest source text a statement or a fact quotes of a part.
_SHOWN = 72


class IllegalPrecompute(IllegalRewrite):
    """A precompute or a recompute refused before anything is rewritten."""


@dataclass(frozen=True, eq=False)
class Axis:
    """One axis of a table: a loop, a sum's binder, or an index array."""

    kind: str
    name: str
    spelled: str
    extent: Any


@dataclass(frozen=True, eq=False)
class Table:
    """One array a precompute stores a part in, and the statement that fills it."""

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
    """A part of a statement's value, stored nowhere yet: :meth:`Schedule.part`."""

    def __init__(
        self,
        schedule: Any,
        where: Any,
        over: tuple[Any, ...],
        *,
        allow_redundant: bool = False,
    ) -> None:
        self.schedule = schedule
        self.where = where
        self.over = over
        self.allow_redundant = allow_redundant

    def __repr__(self) -> str:
        axes = ", ".join(repr(item) for item in self.over)
        return f"part({self.where!r}, over=({axes}))"


def _short(text: str, most: int = _SHOWN) -> str:
    return text if len(text) <= most else text[: most - 3] + "..."


def _shown(expr: Any) -> str:
    from loopty.ir.expr import render_expr

    try:
        return _short(render_expr(expr))
    except Exception:  # noqa: BLE001 - a part is shown as well as it can be
        return _short(repr(expr))


def _computes(node: Any) -> bool:
    """Whether ``node`` computes something: not a load, a scalar, or a negation of..."""
    from loopty.ir.promotion import _subtrahend

    negated = _subtrahend(node) if isinstance(node, PRODUCT_TYPES) else None
    if negated is not None:
        return _computes(negated)
    return isinstance(
        node,
        ADD_TYPES
        | PRODUCT_TYPES
        | QUOTIENT_TYPES
        | POWER_TYPES
        | CALL_TYPES
        | IF_TYPES,
    )


def _holds_a_sum(expr: Any) -> bool:
    if isinstance(expr, Reduction):
        return True
    if isinstance(expr, EXPR_NODE_TYPES):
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
    from loopty.verify.hypotheses import structural_key

    return structural_key(expr)


def _sum_class(node: Any) -> type:
    """The class a leading part of a sum or a product is built as."""
    from loopty.ir.term import Difference

    if isinstance(node, Difference):
        for base in type(node).__mro__[1:]:
            if issubclass(base, ADD_TYPES) and not issubclass(base, Difference):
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


def axes_of(
    term: Term,
    stmt: Stmt,
    items: Sequence[tuple[str, str, str, str]],
    text: str,
) -> tuple[Axis, ...]:
    """Each ``over=`` item as an axis of ``stmt``, with its extent."""
    from loopty.ir.trace import reductions_in
    from loopty.verify.rewriting import _base, _bound_of, _extent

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
    from loopty.verify.hypotheses import _names

    for axis in out:
        inside = _names(axis.extent) & loops
        if inside:
            raise IllegalPrecompute(
                f"{text}: the extent of {axis.spelled}, {render(axis.extent)}, "
                f"names the loop {sorted(inside)[0]}, so the table would not be a "
                "box; a triangle's table is not supported yet"
            )
    return tuple(out)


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
    """The walk of one statement's value that finds its parts and reads tables."""

    def __init__(
        self,
        term: Term,
        stmt: Stmt,
        axes: Sequence[Axis],
        names: Sequence[str],
        target: tuple[Any, ...] | None = None,
    ) -> None:
        from loopty.ir.promotion import Promotion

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


    def reads(self, node: Any, sums: Sequence[Reduction]) -> _Reads:
        loops = set(self.stmt.inames) | {
            name for found in sums for name in found.inames
        }
        out = _Reads()

        def visit(item: Any) -> None:
            if isinstance(item, SUBSCRIPT_TYPES) and isinstance(
                item.aggregate, VAR_TYPES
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
            if isinstance(item, CALL_TYPES):
                for parameter in item.parameters:
                    visit(parameter)
                return
            if isinstance(item, VAR_TYPES):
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
            if isinstance(item, EXPR_NODE_TYPES):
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
        load = self.target is not None and isinstance(node, SUBSCRIPT_TYPES)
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
        # A leading prefix alone would silently change the explicit selection.
        if self.target is not None:
            return node
        if isinstance(node, ADD_TYPES | PRODUCT_TYPES) and self.real(node):
            led = self.leading(node, sums)
            if led is not None:
                return led
        return self.children(node, sums)

    def leading(self, node: Any, sums: tuple[Reduction, ...]) -> Any:
        """The longest leading operands of ``node`` that are a part, replaced."""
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
        if isinstance(node, ADD_TYPES | PRODUCT_TYPES):
            children = tuple(
                self.operand(node, child, position, sums)
                for position, child in enumerate(node.children)
            )
            if all(a is b for a, b in zip(children, node.children, strict=True)):
                return node
            return type(node)(children)
        dtype = self.dtype(node)
        if isinstance(node, QUOTIENT_TYPES):
            numerator, denominator = node.numerator, node.denominator
            if self.dtype(numerator) == dtype:
                numerator = self.visit(numerator, sums, True)
            if self.dtype(denominator) == dtype:
                denominator = self.visit(denominator, sums, True)
            if numerator is node.numerator and denominator is node.denominator:
                return node
            return type(node)(numerator, denominator)
        if isinstance(node, POWER_TYPES):
            base = node.base
            if self.dtype(base) == dtype:
                base = self.visit(base, sums, True)
            return node if base is node.base else type(node)(base, node.exponent)
        if isinstance(node, CALL_TYPES):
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


    def take(self, part: Any, found: _Reads, leading: bool) -> Any:
        """The read of the table ``part`` is stored in, its group made or joined."""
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


def _is_difference(node: Any) -> bool:
    from loopty.ir.term import Difference

    return isinstance(node, Difference)


def _filled(
    part: Any, axes: Sequence[Axis], found: _Reads, loops: Mapping[str, str]
) -> Any:
    """``part`` in the loops of its table: each axis read replaced by its loop."""
    occurrence = {name: _key(found.occurrences[name]) for name in found.occurrences}
    names = {axis.name: loops[axis.name] for axis in axes if axis.kind != "index"}
    indexed = {axis.name: loops[axis.name] for axis in axes if axis.kind == "index"}

    def visit(node: Any) -> Any:
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            name = node.aggregate.name
            if name in indexed and occurrence.get(name) == _key(node):
                return Var(indexed[name])
            index = visit(node.index)
            return node if index is node.index else type(node)(node.aggregate, index)
        if isinstance(node, CALL_TYPES):
            parameters = tuple(visit(parameter) for parameter in node.parameters)
            if all(a is b for a, b in zip(parameters, node.parameters, strict=True)):
                return node
            return type(node)(node.function, parameters)
        if isinstance(node, VAR_TYPES):
            return Var(names[node.name]) if node.name in names else node
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            new = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(new, args, strict=True)):
                return node
            return type(node)(*new)
        if isinstance(node, tuple):
            return tuple(visit(item) for item in node)
        return node

    return visit(part)
