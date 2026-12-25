"""The instances of a term, the order it runs them in, and what they share.

A term as it is scheduled first: every loop serial, in the order it was written
in. A schedule starts from this, and a step that makes one term from another
compares the two (:mod:`loopty.schedule.rewrites`).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from functools import cached_property
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.schedule.dependences import (
    _cross_check,
    _Dep,
    _dependences,
    _scoped_indices,
    _union,
    _updates,
    _within_instances,
)
from loopty.schedule.helpers import _set_over
from loopty.schedule.space import (
    _embed_map_cached,
    _instances,
    _Layout,
    _time_map,
)

if TYPE_CHECKING:
    import islpy as isl

    from loopty.ir.term import Stmt, Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")

_flow: Any = _lazy_module("loopty.ir.flow", globals(), "_flow")


def nest_of(term: Term) -> Nest:
    """The :class:`Nest` of ``term``, which is computed once."""
    found = term.__dict__.get("_nest")
    if found is None:
        found = term.__dict__["_nest"] = Nest(term)
    return found


def settled_nest_of(term: Term) -> Nest:
    """The nest of ``term`` with its outermost loops in the order they need.

    Two statements in loops of one name share the loop, though another one was
    placed between them. Where what that one stores is read in the loop, its own
    loop runs first, as the generated code has it. :func:`nest_of` has the loops
    as they are first seen.
    """
    found = term.__dict__.get("_settled_nest")
    if found is None:
        nest = nest_of(term)
        order = _settled(nest)
        same = order == nest.layout.stmt_ids
        found = nest if same else Nest(term, order)
        term.__dict__["_settled_nest"] = found
    return found


def _settled(nest: Nest) -> tuple[str, ...]:
    """The statements, those of an outermost loop together, writers first."""
    stmts = nest.term.stmts
    outer = {
        stmt.id: next((i for i in nest.order if i in stmt.inames), f"{stmt.id}:")
        for stmt in stmts
    }
    after: dict[str, set[str]] = {}
    for name in outer.values():
        after.setdefault(name, set())
    if len(after) == len(stmts):
        return nest.layout.stmt_ids
    shared = {
        stmt.id: {
            (access[0], access[2] != "read")
            for access in _flow.statement_accesses(stmt, nest.term)
        }
        for stmt in stmts
    }
    for first, second in itertools.combinations(stmts, 2):
        if outer[first.id] != outer[second.id] and any(
            array == other and (stores or writes)
            for array, stores in shared[first.id]
            for other, writes in shared[second.id]
        ):
            after[outer[second.id]].add(outer[first.id])
    order: list[str] = []
    while len(order) < len(after):
        ready = next(
            (name for name in after if name not in order and after[name] <= {*order}),
            None,
        )
        if ready is None:  # no order of whole loops does
            return nest.layout.stmt_ids
        order.append(ready)
    if order == list(after):
        return nest.layout.stmt_ids
    return tuple(stmt.id for name in order for stmt in stmts if outer[stmt.id] == name)


def _loop_order(stmts: Iterable[Stmt]) -> list[str]:
    """The loops in an order that every statement nests them in, if there is one.

    Loops that no statement orders come as they are first seen.
    """
    remaining: list[str] = []
    after: dict[str, set[str]] = {}
    for stmt in stmts:
        for name in stmt.inames:
            if name not in after:
                remaining.append(name)
                after[name] = set()
        for outer, inner in zip(stmt.inames, stmt.inames[1:], strict=False):
            after[inner].add(outer)
    order: list[str] = []
    while remaining:
        ready = next((n for n in remaining if after[n] <= set(order)), None)
        if ready is None:
            return order + remaining
        order.append(ready)
        remaining.remove(ready)
    return order


class Nest:
    """The instances of one term, their order and their dependences."""

    def __init__(self, term: Term, order_ids: tuple[str, ...] | None = None) -> None:
        self.term = term
        self.layout = _Layout(
            stmt_ids=tuple(stmt.id for stmt in term.stmts),
            coords={stmt.id: tuple(stmt.inames) for stmt in term.stmts},
            order_ids=order_ids,
        )
        self.domains = {stmt.id: _set_over(stmt) for stmt in term.stmts}
        self.instances = _instances(term, self.layout, self.domains)
        self.order = _loop_order(term.stmts)
        self.params = {
            name
            for domain in self.domains.values()
            for name in domain.get_var_names(isl.dim_type.param)
        }

    def keep(self, found: Mapping[str, Any]) -> None:
        """Take what an earlier run computed of this same term."""
        for name in ("deps", "updates", "within", "checked"):
            self.__dict__[name] = found[name]

    @cached_property
    def time(self) -> isl.Map:
        """Each instance to its logical time."""
        return _time_map(self.layout, self.order, {})

    @cached_property
    def before(self) -> isl.Map:
        """The pairs of instances of which the first runs first."""
        lex = isl.Map.lex_lt(self.time.get_space().range())
        return (
            self.time.apply_range(lex)
            .apply_range(self.time.reverse())
            .intersect_domain(self.instances)
            .intersect_range(self.instances)
        )

    @cached_property
    def deps(self) -> tuple[_Dep, ...]:
        return _dependences(
            self.term, self.layout, self.instances, self.before, self.params
        )

    @cached_property
    def updates(self) -> tuple[_Dep, ...]:
        return _updates(
            self.term, self.layout, self.instances, self.before, self.params
        )

    @cached_property
    def within(self) -> tuple[_Dep, ...]:
        return _within_instances(self.term, self.layout, self.instances, self.params)

    @cached_property
    def value_deps(self) -> tuple[_Dep, ...]:
        """Minimal value-flow dependences (each read after the store it reads)."""
        from loopty.schedule.values import value_dependences

        return value_dependences(self)

    @cached_property
    def storage_deps(self) -> tuple[_Dep, ...]:
        """Storage-reuse dependences (WAR and WAW)."""
        from loopty.schedule.values import storage_dependences

        return storage_dependences(self)

    @cached_property
    def value_order(self) -> isl.Map | None:
        """Union of minimal value-flow dependences, or ``None`` when there are none."""
        return _union(dep.relation for dep in self.value_deps)

    @cached_property
    def storage_order(self) -> isl.Map | None:
        """Storage-reuse pairs not already ordered by :attr:`value_order`."""
        sto = _union(dep.relation for dep in self.storage_deps)
        if sto is None:
            return None
        val = self.value_order
        if val is None:
            return sto
        left = sto.subtract(val).coalesce()
        return None if left.is_empty() else left

    @cached_property
    def checked(self) -> tuple[isl.Map | None, str]:
        """All dependences, those :mod:`loopty.ir.flow` finds too, and a note."""
        return _cross_check(self.term, _union(dep.relation for dep in self.deps))

    @cached_property
    def unnamed(self) -> isl.Map | None:
        """The pairs only :mod:`loopty.ir.flow` finds, which no array is known of."""
        total = self.checked[0]
        named = _union(dep.relation for dep in self.deps)
        if total is None or named is None:
            return total
        left = total.subtract(named)
        return None if left.is_empty() else left

    def embed(self, name: str) -> isl.Map:
        """The loops of the statement ``name`` to its place among all instances."""
        return _embed_map_cached(
            len(self.layout.coords[name]), self.layout.index(name), self.layout.width
        )

    def stores(self, array: str) -> isl.Map | None:
        """The instances that store into ``array``, to the cells they store into."""
        return _union(
            self.embed(stmt.id)
            .reverse()
            .apply_range(
                _flow.access_relation(
                    stmt.inames,
                    _flow.independent_fibers(self.term, self.domains[stmt.id]),
                    _scoped_indices(self.term, array, stmt.assignee.indices),
                )
            )
            for stmt in self.term.stmts
            if stmt.assignee.array == array and stmt.kind != "evaluate"
        )

    def sources(self, stmt: Stmt, access: tuple) -> isl.Map | None:
        """Where the value came from that each point of one read sees.

        ``access`` is one of ``statement_accesses(stmt, term)``. A point is an
        instance of ``stmt`` and one term of the sums around the read. It goes to
        the last instance before that stored into the cell, or to all of them
        where isl cannot tell the cell.
        """
        array, indices, _kind, inames, domain = access
        writers = self._writers(access)
        if writers is None:
            return None
        at = self._instance_of(stmt, inames, domain)
        found = writers.intersect(at.apply_range(self.before.reverse()))
        if found.is_empty():
            return None
        if not self._told(indices) or not all(
            self._told(other.assignee.indices)
            for other in self.term.stmts
            if other.assignee.array == array
        ):
            return found.coalesce()
        return (
            found.apply_range(self.time)
            .lexmax()
            .apply_range(self.time.reverse())
            .intersect_range(self.instances)
            .coalesce()
        )

    def unfilled(self, stmt: Stmt, access: tuple) -> isl.Map | None:
        """The instances that read a cell none stored into, to those that do later."""
        writers = self._writers(access)
        if writers is None:
            return None
        at = self._instance_of(stmt, access[3], access[4])
        late = writers.intersect(at.apply_range(self.before))
        early = writers.intersect(at.apply_range(self.before.reverse()))
        late = late.subtract_domain(early.domain())
        return None if late.is_empty() else at.reverse().apply_range(late)

    def _writers(self, access: tuple) -> isl.Map | None:
        """The points of a read to all instances that store into its cell."""
        array, indices, _kind, inames, domain = access
        stored = self.stores(array)
        if stored is None:
            return None
        return _flow.access_relation(
            inames,
            _flow.independent_fibers(self.term, domain),
            _scoped_indices(self.term, array, indices),
        ).apply_range(stored.reverse())

    def flow(self, stmt: Stmt, access: tuple) -> isl.Map | None:
        """:meth:`sources`, from the instance of ``stmt`` that makes the read."""
        found = self.sources(stmt, access)
        if found is None:
            return None
        within = self._instance_of(stmt, access[3], access[4])
        return within.reverse().apply_range(found)

    def _instance_of(self, stmt: Stmt, inames: tuple, domain: isl.Set) -> isl.Map:
        """The points of a read made over ``inames`` to the instance they are in."""
        k = len(stmt.inames)
        point = isl.Map.identity(domain.get_space().map_from_set())
        if len(inames) > k:
            point = point.project_out(isl.dim_type.out, k, len(inames) - k)
        elif len(inames) < k:  # a read the layout makes once for an outer row
            point = point.add_dims(isl.dim_type.out, k - len(inames))
        return point.apply_range(self.embed(stmt.id))

    @staticmethod
    def _told(indices: Iterable[Any]) -> bool:
        """Whether isl can state every one of ``indices``."""
        try:
            for index in indices:
                _flow.expr_text(index, None, None)
        except (_flow.NonAffine, ValueError):
            return False
        return True
