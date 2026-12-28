"""Whether a term is well formed: rules every transform has to keep.

:func:`validate` asks nothing of isl but the names of a domain's dimensions, and
decides nothing about what a kernel computes. It finds the mistakes that make a
later stage read a term differently from the stage that wrote it: a statement
whose place in the source order is not one place, a name nobody bound, an array
nobody declared. Whether a subscript is in bounds, and whether each cell read
was written, are facts (:func:`loopty.decided_facts`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim

from loopty.ir.description import fast_init_args
from loopty.ir.expr import (
    CALL_TYPES,
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term, count_param_names
from loopty.ir.visitor import ExprVisitor

__all__ = ["RULES", "IllFormed", "validate"]

#: The rules, by the name :attr:`IllFormed.rule` has.
RULES: dict[str, str] = {
    "names": "every name is an identifier and stands for one thing",
    "ids": "every statement has an id of its own",
    "order": "every statement has one place in the source order",
    "loops": "a loop variable is bound once and used only inside its loop",
    "domain": "a domain has the loops of its statement and only declared sizes",
    "arrays": "every array used is declared, and used where it is in scope",
    "written": "an array the kernel makes is written before it is read",
    "subscripts": "a subscript has one integer per axis of its array",
}


class IllFormed(Exception):
    """A term that breaks a rule of :data:`RULES`.

    Not a ``ValueError``: a transform that refuses a step raises those, and
    callers go on without the step. A term that is not well formed is a mistake
    in the code that built it.
    """

    def __init__(
        self, term: Term, rule: str, message: str, stmt: Stmt | None = None
    ) -> None:
        self.kernel = term.name
        self.rule = rule
        #: The id of the statement at fault, or ``None`` for a declaration.
        self.statement = None if stmt is None else stmt.id
        where = ""
        if stmt is not None:
            text = f" ({stmt.text})" if stmt.text else ""
            where = f" in statement {stmt.id}{text} at {stmt.where or term.where}"
        super().__init__(
            f"{term.name} is not well formed{where}: {message}. "
            f"The rule {rule!r} is that {RULES[rule]}"
        )


def validate(term: Term, *, written: bool = True) -> None:
    """Raise :class:`IllFormed` where ``term`` breaks a rule of :data:`RULES`.

    A kernel as its author wrote it is checked with ``written=False``: that it
    reads an array before writing it is a fact about it, which isl refutes with
    the cell. What a transform makes is checked by every rule.
    """
    kept = term.__dict__.setdefault("_well_formed", set())
    if "rules" not in kept:
        _Check(term).run()
        kept.add("rules")
    if written and "written" not in kept:
        _Check(term).written()
        kept.add("written")


class _Check:
    """One term, and the names it declares."""

    def __init__(self, term: Term) -> None:
        self.term = term
        self.statements = (*term.stmts, *term.evaluations)
        self.arrays: dict[str, ArrType] = term.array_types
        self.tables = {name for name, _ in term.tables}
        self.scalars = {
            name: sort for name, sort in term.params if not isinstance(sort, ArrType)
        }
        #: The names of the lengths of ragged rows: a parameter of that name is
        #: the array of them, and otherwise they are read off the offsets.
        self.families = {
            size.name
            for typ in self.arrays.values()
            for size, ragged in zip(typ.axes, typ.ragged, strict=True)
            if ragged and isinstance(size, VAR_TYPES)
        }
        self.reflected = dict(term.reflected)
        #: The variables each reflected name needs, worked out once.
        self.needs: dict[str, frozenset[str]] = {}
        self.sizes = {*term.sizes, *self.scalars}

    def run(self) -> None:
        self.names()
        self.ids()
        self.order()
        for stmt in self.statements:
            self.statement(stmt)

    def refuse(self, rule: str, message: str, stmt: Stmt | None = None) -> None:
        raise IllFormed(self.term, rule, message, stmt)

    # {{{ declarations

    def names(self) -> None:
        """Every declared name is an identifier, and declared once."""
        term = self.term
        found: dict[str, str] = {}
        for role, names in (
            ("a parameter", (name for name, _ in term.params)),
            ("an array the kernel makes", (name for name, _ in term.temporaries)),
            ("a table", (name for name, _ in term.tables)),
            ("a size", term.sizes),
            ("a bound read from an array", self.reflected),
            ("the lengths of stored rows", (name for name, _ in term.stored_counts)),
        ):
            for name in names:
                if not isinstance(name, str) or not name.isidentifier():
                    self.refuse("names", f"{name!r}, {role}, is not an identifier")
                if name in found:
                    self.refuse("names", f"{name} is {found[name]} and {role}")
                found[name] = role
        made = dict(term.temporaries)
        for name in (*term.scratch, *(temp.name for temp in term.scoped_temporaries)):
            if name not in made:
                self.refuse(
                    "arrays",
                    f"the scratch array {name} has no type: nothing declares it",
                )
        loops = {iname for stmt in self.statements for iname in stmt.inames}
        for temp in term.scoped_temporaries:
            for loop in temp.scope:
                if loop not in loops:
                    self.refuse(
                        "arrays",
                        f"the scratch array {temp.name} is scoped to the loop {loop}, "
                        "and no statement is in a loop of that name",
                    )
        for stmt in self.statements:
            for iname in stmt.inames:
                self.free(iname, found, stmt)
        self.declared = found

    def free(self, name: Any, found: Mapping[str, str], stmt: Stmt) -> None:
        """Refuse a loop variable that is no identifier, or that is something else."""
        if not isinstance(name, str) or not name.isidentifier():
            self.refuse("names", f"the loop variable {name!r} is no identifier", stmt)
        if name in found:
            self.refuse("names", f"the loop variable {name} is {found[name]} too", stmt)

    def ids(self) -> None:
        """Every statement has a name of its own."""
        seen: set[str] = set()
        for stmt in self.statements:
            if not stmt.id:
                self.refuse("ids", "the statement has no id", stmt)
            if stmt.id in seen:
                self.refuse("ids", f"two statements have the id {stmt.id}", stmt)
            seen.add(stmt.id)

    # }}}

    def order(self) -> None:
        """The orders place the statements in one tree of loops.

        An order that is left out is the first place at every depth, as
        :func:`loopty.ir.flow.schedule_of` and the interpreter read it.
        """
        #: What stands at each place: a loop, by its name, or a statement.
        at: dict[tuple[Any, ...], tuple[str, Stmt]] = {}
        for stmt in self.statements:
            loops = (*stmt.inames, None)
            order = stmt.order or (0,) * len(loops)
            if len(order) != len(loops):
                self.refuse(
                    "order",
                    f"it is in {len(stmt.inames)} loops and its order {order} has "
                    f"{len(order)} numbers, not {len(loops)}",
                    stmt,
                )
            path: tuple[Any, ...] = ()
            for place, loop in zip(order, loops, strict=True):
                path = (*path, place)
                what = "a statement" if loop is None else f"the loop {loop}"
                there, first = at.setdefault(path, (what, stmt))
                if first is not stmt and (loop is None or there != what):
                    self.refuse(
                        "order",
                        f"its order {order} puts {what} at {path}, where the order "
                        f"{first.order} of {first.id} puts {there}",
                        stmt,
                    )

    # {{{ one statement

    def statement(self, stmt: Stmt) -> None:
        bound = frozenset(stmt.inames)
        if len(bound) != len(stmt.inames):
            self.refuse(
                "loops", f"its loops {', '.join(stmt.inames)} bind a name twice", stmt
            )
        for domain in (stmt.domain, stmt.loop_domain, *(on for _, on in stmt.path)):
            if domain is not None:
                self.domain(domain, stmt.inames, bound, stmt)
        if stmt.kind != "evaluate":
            target = stmt.assignee.array
            if target in self.tables:
                self.refuse("arrays", f"it writes the table {target}", stmt)
            self.access(target, stmt.assignee.indices, bound, stmt)
        sums = self.expression(
            (stmt.assignee.indices, stmt.expr, stmt.guard), bound, stmt
        )
        # A ``let`` is a part of the statement: it can stand inside a sum of it,
        # and can hold a whole sum.
        for part in stmt.lets:
            from loopty.ir.trace.reductions import reductions_in

            own = {name for red in reductions_in(part) for name in red.inames}
            self.expression(part, bound | (sums - own), stmt)
        for condition, _on in stmt.path:
            self.expression(condition, bound, stmt)

    def domain(
        self,
        domain: isl.Set,
        inames: tuple[str, ...],
        bound: frozenset[str],
        stmt: Stmt,
        what: str = "the statement",
    ) -> None:
        """The dimensions of ``domain`` are ``inames``, and its parameters known."""
        names = tuple(domain.get_var_names(isl.dim_type.set))
        if names != tuple(inames):
            self.refuse(
                "domain",
                f"the domain {domain} has the loops ({', '.join(names)}), and "
                f"{what} is in ({', '.join(inames)})",
                stmt,
            )
        for name in domain.get_var_names(isl.dim_type.param):
            if name in names or not self.known(name, bound):
                self.refuse(
                    "domain",
                    f"the domain {domain} depends on {name}, which is no size, no "
                    "scalar parameter and no bound read from an array",
                    stmt,
                )

    def expression(
        self, expr: Any, bound: frozenset[str], stmt: Stmt
    ) -> frozenset[str]:
        """Every name in ``expr`` is bound where it stands, and every array declared.

        Returns the names the sums in ``expr`` bind.
        """
        sums: frozenset[str] = frozenset()
        stack: list[tuple[Any, frozenset[str]]] = [(expr, bound)]
        while stack:
            node, bound = stack.pop()
            if isinstance(node, VAR_TYPES):
                name = node.name
                if not self.known(name, bound):
                    typ = self.arrays.get(name)
                    if typ is None:
                        self.refuse(
                            "loops",
                            f"{name} is used where nothing binds it: it is no loop "
                            "variable here, no size and no parameter",
                            stmt,
                        )
                    self.access(name, (), bound, stmt)
            elif isinstance(node, SUBSCRIPT_TYPES):
                if not isinstance(node.aggregate, VAR_TYPES):
                    self.refuse("arrays", f"{node.aggregate} is no array", stmt)
                self.access(node.aggregate.name, node.index_tuple, bound, stmt)
                stack.append((node.index_tuple, bound))
            elif isinstance(node, Access):
                self.access(node.array, node.indices, bound, stmt)
                stack.append((node.indices, bound))
            elif isinstance(node, Reduction):
                inside = self.reduction(node, bound, stmt)
                sums |= frozenset(node.inames)
                stack.append((node.body, inside))
            elif isinstance(node, CALL_TYPES):
                stack.append((node.parameters, bound))
            elif isinstance(node, EXPR_NODE_TYPES):
                stack.append((fast_init_args(node), bound))
            elif isinstance(node, tuple | list):
                stack.extend((item, bound) for item in node)
        return sums

    def reduction(
        self, node: Reduction, bound: frozenset[str], stmt: Stmt
    ) -> frozenset[str]:
        """The names bound inside a sum, once its binders and domains are right."""
        inside = bound
        for name in node.inames:
            self.free(name, self.declared, stmt)
            if name in inside:
                self.refuse(
                    "loops", f"a sum binds {name}, which is bound around it", stmt
                )
            inside |= {name}
        for domain in (node.domain, node.loop_domain):
            if domain is not None:
                self.domain(
                    domain,
                    # A term written by hand may leave the statement's loops out.
                    node.inames
                    if domain.dim(isl.dim_type.set) == len(node.inames)
                    else (*stmt.inames, *node.inames),
                    # The bound of one binder can be read with the one before it.
                    inside,
                    stmt,
                    "the sum",
                )
        return inside

    def known(self, name: str, bound: Iterable[str]) -> bool:
        """Whether ``name`` has a value where the names ``bound`` do."""
        if name in bound or name in self.sizes:
            return True
        if name in self.reflected:
            return all(
                self.known(need, bound) or need in self.arrays or need in self.families
                for need in self.needed(name)
            )
        # A term written by hand names the length of a row and records nothing.
        return any(
            name in count_param_names(counts, iname)
            for counts in self.families
            for iname in bound
        )

    def needed(self, name: str) -> frozenset[str]:
        """The names the expression of a reflected bound is written in."""
        found = self.needs.get(name)
        if found is None:
            self.needs[name] = frozenset()
            found = frozenset(_variables(self.reflected[name])) - {name}
            self.needs[name] = found
        return found

    def access(
        self, array: str, indices: tuple[Any, ...], bound: frozenset[str], stmt: Stmt
    ) -> None:
        """One cell of ``array``: declared, in scope, one integer per axis."""
        typ = self.arrays.get(array)
        if typ is None:
            if array in self.families and len(indices) == 1:
                return
            self.refuse(
                "arrays",
                f"{array} is no parameter, no table and no array the kernel makes",
                stmt,
            )
        if len(indices) != typ.ndim:
            self.refuse(
                "subscripts",
                f"{array} has {typ.ndim} axes and is subscripted by {len(indices)}",
                stmt,
            )
        for index in indices:
            if not _integral(index, self.arrays, self.scalars):
                self.refuse(
                    "subscripts",
                    f"the subscript {index} of {array} is no integer",
                    stmt,
                )
        outside = [loop for loop in self.term.scope_of(array) if loop not in bound]
        if outside:
            self.refuse(
                "arrays",
                f"{array} is made inside the loop {', '.join(outside)}, and the "
                "statement is not in it",
                stmt,
            )

    # }}}

    def written(self) -> None:
        """A write of each array the kernel makes can come before every read.

        It can when it stands before the read, or shares a loop with it: an
        earlier iteration wrote. Whether the cells are the same ones is a fact.
        """
        made = {name for name, _ in self.term.temporaries}
        if not made:
            return
        writers: dict[str, list[Stmt]] = {}
        for stmt in self.term.stmts:
            if stmt.assignee.array in made:
                writers.setdefault(stmt.assignee.array, []).append(stmt)
        for stmt in self.statements:
            for name in dict.fromkeys(_arrays_read(stmt)):
                if name not in made:
                    continue
                if not any(self.precedes(w, stmt) for w in writers.get(name, ())):
                    self.refuse(
                        "written",
                        f"it reads {name}, which no statement before it writes",
                        stmt,
                    )

    @staticmethod
    def precedes(writer: Stmt, reader: Stmt) -> bool:
        """Whether an instance of ``writer`` can run before one of ``reader``."""
        first = writer.order or (0,)
        second = reader.order or (0,)
        if first[0] != second[0]:
            return first[0] < second[0]
        if writer is reader and writer.kind == "accumulate":
            return False
        return bool(writer.inames) and bool(reader.inames)


class _VariableCollector(ExprVisitor):
    """Collect variable/array names, skipping call targets and reduction clauses."""

    def __init__(self) -> None:
        self.found: list[str] = []

    def visit_Variable(self, node: prim.Variable) -> None:
        self.found.append(node.name)

    def visit_Call(self, node: prim.Call) -> None:
        for param in node.parameters:
            self.visit(param)

    def visit_Access(self, node: Access) -> None:
        self.found.append(node.array)
        for index in node.indices:
            self.visit(index)

    def visit_Reduction(self, node: Reduction) -> None:
        self.visit(node.body)


def _variables(expr: Any) -> Iterator[str]:
    """The names in ``expr``, less those that only name a function."""
    collector = _VariableCollector()
    collector.visit(expr)
    return iter(collector.found)


def _arrays_read(stmt: Stmt) -> Iterator[str]:
    """The names in what ``stmt`` evaluates, the cell it writes left out."""
    return _variables((stmt.expr, stmt.guard, stmt.assignee.indices, stmt.lets))


class _IntegralChecker(ExprVisitor):
    """Single-dispatch check that nothing in an index makes it non-integral."""

    def __init__(
        self, arrays: Mapping[str, ArrType], scalars: Mapping[str, Any]
    ) -> None:
        self._arrays = arrays
        self._scalars = scalars

    def visit_Quotient(self, _node: prim.Quotient) -> bool:
        return False

    def visit_Subscript(self, node: prim.Subscript) -> bool:
        typ = self._arrays.get(node.aggregate.name)
        return typ is None or _whole(typ.dtype)

    def visit_Access(self, node: Access) -> bool:
        typ = self._arrays.get(node.array)
        return typ is None or _whole(typ.dtype)

    def visit_Variable(self, node: prim.Variable) -> bool:
        return node.name not in self._scalars or _whole(self._scalars[node.name])

    def visit_Sum(self, node: prim.Sum) -> bool:
        return all(self.visit(child) for child in node.children)

    def visit_Product(self, node: prim.Product) -> bool:
        return all(self.visit(child) for child in node.children)

    def visit_FloorDiv(self, node: prim.FloorDiv) -> bool:
        return self.visit(node.numerator) and self.visit(node.denominator)

    def visit_Remainder(self, node: prim.Remainder) -> bool:
        return self.visit(node.numerator) and self.visit(node.denominator)

    def visit_If(self, node: prim.If) -> bool:
        return self.visit(node.then) and self.visit(node.else_)

    def generic_visit(self, node: Any) -> bool:
        if isinstance(node, float | complex | np.inexact | bool | np.bool_):
            return False
        return True


def _integral(
    index: Any, arrays: Mapping[str, ArrType], scalars: Mapping[str, Any]
) -> bool:
    """Whether nothing in ``index`` makes it a real number."""
    return bool(_IntegralChecker(arrays, scalars).visit(index))


def _whole(sort: Any) -> bool:
    """Whether values of ``sort`` are integers, or of a sort nobody can tell."""
    from loopty.ir.contract import native_storage

    storage = native_storage(sort)
    return storage is None or storage.kind in "iu"
